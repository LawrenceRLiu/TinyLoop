"""OpenAI-compatible BS=1 HTTP server for Inkling-2-Mini (OpenWebUI / OpenCode ready)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .memory_budget import (
    estimate_resources,
    validate_startup_resources,
    warmup_and_hold_gpu_pools,
)
from .runtime import (
    ATTENTION_MODES,
    DECODE_PATHS,
    EXECUTION_MODES,
    GRAPH_SCOPES,
    KV_CACHE_TYPES,
    RMS_NORM_MODES,
    SHORT_CONV_MODES,
    Runtime,
)


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    model_id: str = "inkling-2-mini"
    api_key: str | None = None
    ctx_len: int = 262144
    default_max_tokens: int = 32768
    reasoning_effort: str = "medium"
    reasoning_format: str = "reasoning_content"  # "reasoning_content" | "think_tags"
    # Standardized 256K deployment defaults (AGENTS.md)
    expert_cache_mib: int = 6000
    kv_cache_type: str = "q8_0"
    cluster_kv: bool = True
    cluster_top_k: int = 1024
    cluster_mid_decode_threshold: int = 4096
    spec_draft: int = 3
    spec_conf: float = 0.0
    prefetch_k: int = 0
    prefix_cache_mib: int = 0  # Keep Host RAM free by default; disk LRU handles session caching
    disk_cache: bool = True
    disk_cache_dir: str = "./prev_convos"
    disk_cache_gb: float = 100.0
    execution: str | None = None
    attention: str = "flash"
    short_conv: str | None = None
    rms_norm: str | None = None
    graph_scope: str | None = None
    decode_path: str | None = None
    skip_warmup: bool = False


def _openai_error(status: int, message: str, err_type: str = "invalid_request_error", code: str | None = None):
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type, "param": None, "code": code}},
    )


def _opt_float(body: dict[str, Any], key: str, default: float) -> float:
    val = body.get(key)
    return default if val is None else float(val)


def _opt_int(body: dict[str, Any], key: str, default: int) -> int:
    val = body.get(key)
    return default if val is None else int(val)


def create_app(
    runtime,
    cfg: ServerConfig,
    startup_info: dict[str, Any] | None = None,
    *,
    gpu_executor: ThreadPoolExecutor | None = None,
) -> FastAPI:
    """Create the OpenAI-compatible FastAPI app bound to a BS=1 `runtime`.

    ALL CUDA/runtime operations execute on a single dedicated OS thread (`gpu_executor`)
    so PyTorch/ggml CUDA streams and CUDA graphs retain strict single-thread affinity
    and overlapping GPU execution is physically impossible even on mid-stream cancellation.
    """
    owns_executor = gpu_executor is None
    executor = gpu_executor or ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="inkling-gpu"
    )
    created_ts = int(time.time())
    info = dict(startup_info or {})

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        # Flush active session to disk LRU cleanly on the GPU thread on graceful shutdown
        if hasattr(runtime, "flush_session_to_disk"):
            try:
                executor.submit(runtime.flush_session_to_disk).result(timeout=30)
            except (OSError, RuntimeError, TimeoutError) as exc:
                print(f"[tinyloop-serve] warning: failed to flush session on shutdown: {exc}", file=sys.stderr)
        if owns_executor:
            executor.shutdown(wait=True)

    app = FastAPI(title="TinyLoop — Local Inference Server for Inkling 2 Mini", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _check_auth(authorization: str | None) -> JSONResponse | None:
        if not cfg.api_key:
            return None
        if not authorization or not authorization.startswith("Bearer "):
            return _openai_error(401, "Missing Bearer API key", "authentication_error", "invalid_api_key")
        token = authorization[len("Bearer ") :].strip()
        if token != cfg.api_key:
            return _openai_error(401, "Invalid API key", "authentication_error", "invalid_api_key")
        return None

    @app.get("/health")
    async def health():
        dc = getattr(runtime, "disk_cache", None)
        return {
            "status": "ok",
            "model": cfg.model_id,
            "max_ctx": runtime.max_ctx,
            "disk_cache": dc.stats() if dc is not None else {"enabled": False},
            "startup": info,
        }

    @app.get("/v1/models")
    async def list_models(authorization: str | None = Header(default=None)):
        auth_err = _check_auth(authorization)
        if auth_err is not None:
            return auth_err
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.model_id,
                    "object": "model",
                    "created": created_ts,
                    "owned_by": "tinyloop",
                    "max_model_len": runtime.max_ctx,
                    "context_window": runtime.max_ctx,
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, authorization: str | None = Header(default=None)):
        auth_err = _check_auth(authorization)
        if auth_err is not None:
            return auth_err
        try:
            body = await request.json()
        except (ValueError, RuntimeError):
            return _openai_error(400, "Invalid JSON request body")
        if not isinstance(body, dict):
            return _openai_error(400, "Request body must be a JSON object")

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error(400, "`messages` must be a non-empty list")

        tools = body.get("tools")
        if body.get("tool_choice") == "none":
            tools = None
        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options") or {}
        include_usage = bool(stream_options.get("include_usage", False))
        req_model = body.get("model") or cfg.model_id
        raw_effort = body.get("reasoning_effort")
        effort = cfg.reasoning_effort if raw_effort is None else raw_effort
        temperature = _opt_float(body, "temperature", 1.0)
        top_p = _opt_float(body, "top_p", 1.0)
        top_k = _opt_int(body, "top_k", 0)
        min_p = _opt_float(body, "min_p", 0.0)
        presence_penalty = _opt_float(body, "presence_penalty", 0.0)
        frequency_penalty = _opt_float(body, "frequency_penalty", 0.0)
        seed = body.get("seed")
        stop = body.get("stop")

        req_max = body.get("max_completion_tokens")
        if req_max is None:
            req_max = body.get("max_tokens")

        try:
            prompt_tokens = runtime.prompt_messages(messages, effort=effort, tools=tools)
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            return _openai_error(400, f"Failed to render chat template: {exc}")

        n_prompt = len(prompt_tokens)
        remaining = runtime.max_ctx - n_prompt
        if remaining <= 0:
            return _openai_error(
                400,
                f"Prompt length ({n_prompt} tokens) exceeds context window ({runtime.max_ctx} tokens).",
                "invalid_request_error",
                "context_length_exceeded",
            )
        if req_max is None:
            max_tokens = min(cfg.default_max_tokens, remaining)
        else:
            req_max_i = int(req_max)
            if req_max_i <= 0:
                return _openai_error(400, f"max_tokens must be positive, got {req_max_i}")
            max_tokens = min(req_max_i, remaining)

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        think_tags = cfg.reasoning_format == "think_tags"

        def _usage_payload(ev_usage: dict[str, Any], ev_timings: dict[str, Any]) -> dict[str, Any]:
            p_toks = int(ev_usage.get("prompt_tokens", n_prompt))
            c_toks = int(ev_usage.get("completion_tokens", 0))
            pc_info = ev_timings.get("prefix_cache") or {}
            cached = int(pc_info.get("reused_tokens", 0))
            return {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
                "prompt_tokens_details": {"cached_tokens": cached},
            }

        if not stream:
            cancel_event = threading.Event()
            loop = asyncio.get_running_loop()

            def _run_sync():
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                finish_reason = "stop"
                usage = {"prompt_tokens": n_prompt, "completion_tokens": 0}
                timings: dict[str, Any] = {}
                for ev in runtime.stream_tokens(
                    prompt_tokens,
                    max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    seed=seed,
                    stop=stop,
                    cancel_event=cancel_event,
                ):
                    ch = ev["choices"][0]
                    delta = ch.get("delta", {})
                    if "content" in delta:
                        content_parts.append(delta["content"])
                    if "reasoning_content" in delta:
                        reasoning_parts.append(delta["reasoning_content"])
                    if "tool_calls" in delta:
                        tool_calls.extend(delta["tool_calls"])
                    if "finish_reason" in ch:
                        finish_reason = ch["finish_reason"]
                    if "usage" in ev:
                        usage = ev["usage"]
                    if "timings" in ev:
                        timings = ev["timings"]
                return content_parts, reasoning_parts, tool_calls, finish_reason, usage, timings

            try:
                content_parts, reasoning_parts, tool_calls, finish_reason, usage, timings = (
                    await loop.run_in_executor(executor, _run_sync)
                )
            except asyncio.CancelledError:
                cancel_event.set()
                raise

            reasoning_text = "".join(reasoning_parts)
            content_text = "".join(content_parts)
            if think_tags and reasoning_text:
                content_text = f"<think>{reasoning_text}</think>\n{content_text}"
                reasoning_text = ""

            msg_obj: dict[str, Any] = {
                "role": "assistant",
                "content": content_text if (content_text or not tool_calls) else None,
            }
            if reasoning_text:
                msg_obj["reasoning_content"] = reasoning_text
            if tool_calls:
                msg_obj["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": tc["type"],
                        "function": tc["function"],
                    }
                    for tc in tool_calls
                ]
            return JSONResponse(
                content={
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": _usage_payload(usage, timings),
                }
            )

        # Streaming SSE path serialized on the single dedicated GPU worker thread
        async def _sse_generator():
            cancel_event = threading.Event()
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[dict[str, Any] | None | Exception] = asyncio.Queue()

            def _enqueue(val):
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, val)
                except RuntimeError:
                    pass

            def _producer():
                if cancel_event.is_set():
                    _enqueue(None)
                    return
                try:
                    for ev in runtime.stream_tokens(
                        prompt_tokens,
                        max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        seed=seed,
                        stop=stop,
                        cancel_event=cancel_event,
                    ):
                        _enqueue(ev)
                        if cancel_event.is_set():
                            break
                except Exception as exc:  # noqa: BLE001
                    _enqueue(exc)
                finally:
                    _enqueue(None)

            executor.submit(_producer)

            def _chunk(delta: dict[str, Any], finish_reason: str | None = None, usage: dict | None = None) -> str:
                payload: dict[str, Any] = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": (
                        [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
                        if usage is None
                        else []
                    ),
                }
                if usage is not None:
                    payload["usage"] = usage
                return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"

            in_think = False
            try:
                yield _chunk({"role": "assistant", "content": ""})
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.1)
                    except TimeoutError:
                        continue
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        err_chunk = {"error": {"message": str(item), "type": "server_error"}}
                        yield f"data: {json.dumps(err_chunk)}\n\n"
                        break

                    ch = item["choices"][0]
                    delta = ch.get("delta", {})
                    finish_reason = ch.get("finish_reason")

                    if think_tags:
                        if "reasoning_content" in delta:
                            piece = delta["reasoning_content"]
                            if not in_think:
                                piece = "<think>" + piece
                                in_think = True
                            yield _chunk({"content": piece})
                        elif "content" in delta:
                            piece = delta["content"]
                            if in_think:
                                piece = "</think>\n" + piece
                                in_think = False
                            yield _chunk({"content": piece})
                        elif "tool_calls" in delta:
                            if in_think:
                                yield _chunk({"content": "</think>\n"})
                                in_think = False
                            yield _chunk({"tool_calls": delta["tool_calls"]})
                    else:
                        if delta:
                            yield _chunk(delta)

                    if finish_reason is not None:
                        if think_tags and in_think:
                            yield _chunk({"content": "</think>\n"})
                            in_think = False
                        if finish_reason != "cancelled":
                            yield _chunk({}, finish_reason=finish_reason)
                            if include_usage and "usage" in item:
                                yield _chunk(
                                    {},
                                    usage=_usage_payload(item["usage"], item.get("timings") or {}),
                                )
                if not cancel_event.is_set():
                    yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                cancel_event.set()

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tinyloop-serve",
        description=(
            "OpenAI-compatible BS=1 local inference server for Inkling-2-Mini "
            "(defaults to the standardized 256K deployment profile)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Server & API options
    parser.add_argument("--host", default="0.0.0.0", help="Bind host address")
    parser.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    parser.add_argument("--model-id", default="inkling-2-mini", help="Model ID reported by /v1/models")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key (unset accepts any key)")
    parser.add_argument(
        "--ctx-len",
        type=int,
        default=262144,
        help="Maximum context length in tokens (checked fail-fast at startup)",
    )
    parser.add_argument(
        "--default-max-tokens",
        type=int,
        default=32768,
        help="Default max_tokens when omitted by the client (clamped to remaining context)",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="medium",
        help="Default reasoning effort when omitted (none, minimal, low, medium, high, xhigh, max)",
    )
    parser.add_argument(
        "--reasoning-format",
        choices=("reasoning_content", "think_tags"),
        default="reasoning_content",
        help="How to emit thinking tokens ('reasoning_content' for OpenWebUI/OpenCode, or '<think>' tags)",
    )

    # Disk LRU Radix Tree session cache (Request 3)
    parser.add_argument(
        "--disk-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bounded on-disk LRU Radix Tree KV cache for session offload & resume",
    )
    parser.add_argument(
        "--disk-cache-dir",
        default="./prev_convos",
        help="Directory for on-disk LRU Radix Tree KV snapshots",
    )
    parser.add_argument(
        "--disk-cache-gb",
        type=float,
        default=100.0,
        help="Maximum disk usage in GiB for --disk-cache-dir (oldest sessions permanently evicted)",
    )
    parser.add_argument(
        "--prefix-cache-mib",
        type=int,
        default=0,
        help="Optional pinned host-RAM prefix cache budget in MiB (0 keeps RAM free for 256K context)",
    )

    # Standardized 256K deployment profile settings (with overrides)
    parser.add_argument(
        "--expert-cache-mib",
        type=int,
        default=6000,
        help="Dynamic 2-slab GPU expert cache budget in MiB across all 24 layers (0 uses static 12-loop)",
    )
    parser.add_argument(
        "--kv-cache-type",
        choices=KV_CACHE_TYPES,
        default="q8_0",
        help="KV cache precision/quantization type",
    )
    parser.add_argument(
        "--cluster-kv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable ClusterKV + 256K host-streamed prefill + mid-decode handoff",
    )
    parser.add_argument(
        "--cluster-top-k",
        type=int,
        default=1024,
        help="Target active far tokens per head in ClusterKV",
    )
    parser.add_argument(
        "--cluster-mid-decode-threshold",
        type=int,
        default=4096,
        help="Token threshold for mid-decode dense -> ClusterKV handoff (0 disables mid-decode handoff)",
    )
    parser.add_argument(
        "--spec-draft",
        type=int,
        default=3,
        help="DSpark speculative draft tokens per step (0 disables)",
    )
    parser.add_argument(
        "--spec-conf",
        type=float,
        default=0.0,
        help="Lossless DSpark cumulative confidence gate (0 disables)",
    )
    parser.add_argument("--prefetch-k", type=int, default=0, help="Predicted experts to prefetch (0..8)")
    parser.add_argument("--execution", choices=EXECUTION_MODES, default=None, help="Override execution mode")
    parser.add_argument("--attention", choices=ATTENTION_MODES, default="flash", help="Attention backend")
    parser.add_argument("--short-conv", choices=SHORT_CONV_MODES, default=None, help="Short convolution mode")
    parser.add_argument("--rms-norm", choices=RMS_NORM_MODES, default=None, help="RMSNorm mode")
    parser.add_argument("--graph-scope", choices=GRAPH_SCOPES, default=None, help="CUDA graph scope")
    parser.add_argument("--decode-path", choices=DECODE_PATHS, default=None, help="Decode path override")
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="Skip startup CUDA graph warmup & GPU KV pool hold (not recommended for production)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = ServerConfig(
        host=args.host,
        port=args.port,
        model_id=args.model_id,
        api_key=args.api_key,
        ctx_len=args.ctx_len,
        default_max_tokens=args.default_max_tokens,
        reasoning_effort=args.reasoning_effort,
        reasoning_format=args.reasoning_format,
        expert_cache_mib=args.expert_cache_mib,
        kv_cache_type=args.kv_cache_type,
        cluster_kv=args.cluster_kv,
        cluster_top_k=args.cluster_top_k,
        cluster_mid_decode_threshold=args.cluster_mid_decode_threshold,
        spec_draft=args.spec_draft,
        spec_conf=args.spec_conf,
        prefetch_k=args.prefetch_k,
        prefix_cache_mib=args.prefix_cache_mib,
        disk_cache=args.disk_cache,
        disk_cache_dir=args.disk_cache_dir,
        disk_cache_gb=args.disk_cache_gb,
        execution=args.execution,
        attention=args.attention,
        short_conv=args.short_conv,
        rms_norm=args.rms_norm,
        graph_scope=args.graph_scope,
        decode_path=args.decode_path,
        skip_warmup=args.skip_warmup,
    )

    # Note any explicit deviation from the standardized 256K profile
    deviations = []
    if cfg.expert_cache_mib != 6000:
        deviations.append(f"--expert-cache-mib={cfg.expert_cache_mib}")
    if cfg.kv_cache_type != "q8_0":
        deviations.append(f"--kv-cache-type={cfg.kv_cache_type}")
    if not cfg.cluster_kv:
        deviations.append("--no-cluster-kv")
    if cfg.spec_draft != 3:
        deviations.append(f"--spec-draft={cfg.spec_draft}")
    if cfg.execution is not None:
        deviations.append(f"--execution={cfg.execution}")
    if deviations:
        print(
            f"[tinyloop-serve] Non-default profile overrides active: {', '.join(deviations)}",
            file=sys.stderr,
        )

    use_cluster = bool(cfg.cluster_kv and cfg.execution is None and cfg.kv_cache_type == "q8_0")
    est = estimate_resources(
        ctx_len=cfg.ctx_len,
        expert_cache_mib=cfg.expert_cache_mib,
        kv_cache_type=cfg.kv_cache_type,
        cluster_kv=use_cluster,
        spec_draft=cfg.spec_draft,
        prefix_cache_mib=cfg.prefix_cache_mib,
        execution=cfg.execution,
        disk_cache_enabled=cfg.disk_cache,
        disk_cache_dir=cfg.disk_cache_dir,
        disk_cache_gb=cfg.disk_cache_gb,
    )
    print("[tinyloop-serve] Startup resource check:")
    for line in est.summary_lines():
        print(f"  {line}")
    try:
        validate_startup_resources(est)
    except MemoryError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    cluster_kv_cfg = None
    if use_cluster:
        from .cluster_kv import ClusterKVConfig

        cluster_kv_cfg = ClusterKVConfig(
            top_k_tokens=cfg.cluster_top_k,
            mid_decode_threshold=cfg.cluster_mid_decode_threshold,
        )

    # Run Runtime init, CUDA graph warmup, AND all inference on ONE dedicated OS thread
    gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-gpu")

    def _init_runtime():
        return Runtime(
            execution=cfg.execution,
            attention=cfg.attention,
            short_conv=cfg.short_conv,
            rms_norm=cfg.rms_norm,
            graph_scope=cfg.graph_scope,
            decode_path=cfg.decode_path,
            spec_draft=cfg.spec_draft,
            spec_conf=cfg.spec_conf,
            expert_cache_mib=cfg.expert_cache_mib,
            prefetch_k=cfg.prefetch_k,
            prefix_cache_mib=cfg.prefix_cache_mib,
            kv_cache_type=cfg.kv_cache_type,
            max_ctx=cfg.ctx_len,
            cluster_kv_cfg=cluster_kv_cfg,
            disk_cache_enabled=cfg.disk_cache,
            disk_cache_dir=cfg.disk_cache_dir,
            disk_cache_gb=cfg.disk_cache_gb,
        )

    print("[tinyloop-serve] Loading Inkling-2-Mini runtime...")
    runtime = gpu_executor.submit(_init_runtime).result()

    startup_info: dict[str, Any] = {}
    if not cfg.skip_warmup:
        print("[tinyloop-serve] Warming CUDA graphs & reserving GPU KV headroom...")
        try:
            startup_info = gpu_executor.submit(warmup_and_hold_gpu_pools, runtime, est).result()
        except MemoryError as exc:
            gpu_executor.shutdown(wait=True)
            print(f"\nERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        print(
            f"[tinyloop-serve] Ready! GPU reserved={startup_info['gpu_reserved_mib']:.0f} MiB, "
            f"free={startup_info['gpu_free_mib']:.0f} MiB, KV verified={startup_info['kv_verified_mib']:.0f} MiB"
        )
    else:
        print("[tinyloop-serve] Ready (warmup skipped)!")

    app = create_app(runtime, cfg, startup_info=startup_info, gpu_executor=gpu_executor)
    print(f"[tinyloop-serve] Serving OpenAI API on http://{cfg.host}:{cfg.port}/v1 (model={cfg.model_id})")
    try:
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    finally:
        gpu_executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
