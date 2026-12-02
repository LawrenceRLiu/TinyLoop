"""Unit and GPU tests for OpenAI server, fail-fast memory checks, sampling, and DiskRadixCache."""

from __future__ import annotations

import gc
import json
import time
from types import SimpleNamespace

import pytest
import torch
from starlette.testclient import TestClient

from inference_engine.disk_radix_cache import DiskRadixCache
from inference_engine.memory_budget import (
    estimate_resources,
    validate_startup_resources,
)
from inference_engine.sampling import (
    SamplingParams,
    StopStringMatcher,
    parse_inkling_tool_call,
    safe_multinomial,
    target_probs,
)
from inference_engine.server import ServerConfig, create_app


def test_sampling_filters_stop_matcher_and_tool_parser():
    logits = torch.tensor([1.0, 4.0, 3.0, 2.0, -1.0], dtype=torch.float32)
    # top_k=2 keeps only indices 1 and 2
    p = target_probs(logits, SamplingParams(temperature=1.0, top_k=2))
    assert float(p[1] + p[2]) == pytest.approx(1.0, abs=1e-5)
    assert float(p[0] + p[3] + p[4]) == pytest.approx(0.0, abs=1e-6)

    # presence + frequency penalty pushes index 1 below index 2
    p_pen = target_probs(
        logits,
        SamplingParams(temperature=0.0, presence_penalty=1.0, frequency_penalty=1.0),
        token_counts={1: 2},
    )
    assert int(p_pen.argmax().item()) == 2

    # StopStringMatcher holds back partial match across chunk boundaries without leaking stop text
    m = StopStringMatcher(("STOP!", "###"))
    out = []
    hit = False
    for piece in ("Hello ", "world ST", "OP! trailing"):
        s, h = m.push(piece)
        out.append(s)
        if h:
            hit = True
            break
    assert hit is True
    assert "".join(out) == "Hello world "
    assert m.matched == "STOP!"

    # Tool call parser handles Inkling JSON payload
    tc = parse_inkling_tool_call('{"name":"read_file","args":{"path":"README.md"}}', 0)
    assert tc is not None
    assert tc["index"] == 0
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "read_file"
    assert json.loads(tc["function"]["arguments"]) == {"path": "README.md"}

    # safe_multinomial never crashes on NaN / all-zero distributions
    assert 0 <= safe_multinomial(torch.tensor([float("nan"), 0.0, 0.0])) < 3
    assert 0 <= safe_multinomial(torch.tensor([0.0, 0.0, 0.0])) < 3


def test_startup_resource_fail_fast_checks(tmp_path):
    # Standardized 256K profile fits cleanly on RTX 3080 (9500 MiB free) + 30 GiB RAM + 350 GiB disk
    ok = estimate_resources(
        ctx_len=262144,
        expert_cache_mib=6000,
        kv_cache_type="q8_0",
        cluster_kv=True,
        spec_draft=3,
        prefix_cache_mib=0,
        disk_cache_enabled=True,
        disk_cache_dir=tmp_path,
        disk_cache_gb=100.0,
        gpu_free_mib=9500.0,
        gpu_total_mib=9854.0,
        ram_total_mib=30720.0,
        ram_avail_mib=26000.0,
        disk_free_gib=350.0,
        disk_existing_gib=0.0,
    )
    validate_startup_resources(ok)

    # 256K WITHOUT ClusterKV fails fast on 10 GiB GPU VRAM
    bad_vram = estimate_resources(
        ctx_len=262144,
        expert_cache_mib=6000,
        kv_cache_type="q8_0",
        cluster_kv=False,
        spec_draft=3,
        prefix_cache_mib=0,
        disk_cache_enabled=False,
        gpu_free_mib=9500.0,
        gpu_total_mib=9854.0,
        ram_total_mib=30720.0,
        ram_avail_mib=26000.0,
    )
    with pytest.raises(MemoryError, match="Insufficient GPU VRAM"):
        validate_startup_resources(bad_vram)

    # Oversized RAM prefix cache fails fast on 30 GiB Host RAM
    bad_ram = estimate_resources(
        ctx_len=262144,
        expert_cache_mib=6000,
        kv_cache_type="q8_0",
        cluster_kv=True,
        spec_draft=3,
        prefix_cache_mib=22000,
        disk_cache_enabled=False,
        gpu_free_mib=9500.0,
        gpu_total_mib=9854.0,
        ram_total_mib=30720.0,
        ram_avail_mib=26000.0,
    )
    with pytest.raises(MemoryError, match="Insufficient Host RAM"):
        validate_startup_resources(bad_ram)

    # Disk cache budget exceeding free disk fails fast
    bad_disk = estimate_resources(
        ctx_len=262144,
        expert_cache_mib=6000,
        kv_cache_type="q8_0",
        cluster_kv=True,
        spec_draft=3,
        prefix_cache_mib=0,
        disk_cache_enabled=True,
        disk_cache_dir=tmp_path,
        disk_cache_gb=200.0,
        gpu_free_mib=9500.0,
        gpu_total_mib=9854.0,
        ram_total_mib=30720.0,
        ram_avail_mib=26000.0,
        disk_free_gib=120.0,
        disk_existing_gib=0.0,
    )
    with pytest.raises(MemoryError, match="Insufficient disk space"):
        validate_startup_resources(bad_disk)


def _fake_cache(n_tok: int, fill_val: int):
    layer = SimpleNamespace(
        is_initialized=True,
        is_sliding=False,
        keys=torch.full((1, 8, n_tok, 136), fill_val, dtype=torch.uint8),
        values=torch.full((1, 8, n_tok, 136), fill_val + 1, dtype=torch.uint8),
        conv_states={0: torch.full((1, 16, 4), float(fill_val), dtype=torch.float32)},
        has_previous_state={0: True},
        get_seq_length=lambda: n_tok,
    )
    return SimpleNamespace(layers=[layer], slots={}, cluster_kv=None, host_prefill=None)


def test_disk_radix_cache_tree_split_lru_eviction_and_supersede(tmp_path):
    # Create cache with tight ~0.001 GiB (~1 MiB) budget to force LRU evictions
    dc = DiskRadixCache(cache_dir=tmp_path, budget_gb=1.0 / 1024.0)
    sys_toks = list(range(1, 33))
    conv_a1 = sys_toks + [100, 101, 102, 103]
    conv_a2 = conv_a1 + [104, 105, 106, 107]
    conv_b = sys_toks + [200, 201, 202, 203]

    # Save shared system prompt checkpoint (kept hot across branches)
    n_sys = dc.save(sys_toks, _fake_cache(12, 1), is_prefix_checkpoint=True)
    assert n_sys is not None and n_sys.is_prefix_checkpoint
    time.sleep(0.01)

    # Save conv A turn 1, then turn 2 -> turn 1 should be superseded cleanly!
    n_a1 = dc.save(conv_a1, _fake_cache(12, 2))
    assert n_a1 is not None
    assert dc.superseded == 0
    time.sleep(0.01)

    n_a2 = dc.save(conv_a2, _fake_cache(12, 3))
    assert n_a2 is not None
    assert dc.superseded == 1  # Linear turn 1 superseded by turn 2, sys checkpoint preserved!
    assert dc.match(sys_toks + [999]).node_id == n_sys.node_id

    # Save branching conv B -> shares sys_toks prefix
    n_b = dc.save(conv_b, _fake_cache(12, 4))
    assert n_b is not None
    assert dc.match(conv_b + [999]).node_id == n_b.node_id
    assert dc.match(conv_a2 + [999]).node_id == n_a2.node_id

    # Regression: interleaved Session A prompt checkpoint (is_prefix_checkpoint=True) MUST survive
    # when Session A's post-decode offload (prompt + thinking tail) is saved upon switching to Session B,
    # so Session A Turn 2 with stripped reasoning still hits the Turn 1 prompt checkpoint!
    a_prompt1 = list(range(100, 180))
    a_decode1 = a_prompt1 + list(range(500, 540))  # generated thinking + answer
    a_prompt2_stripped = a_prompt1 + list(range(700, 730))  # stripped thinking + next user turn
    n_p1 = dc.save(a_prompt1, _fake_cache(12, 5), is_prefix_checkpoint=True)
    assert n_p1 is not None
    n_d1 = dc.save(a_decode1, _fake_cache(12, 6), is_prefix_checkpoint=False)
    assert n_d1 is not None
    matched_p1 = dc.match(a_prompt2_stripped)
    assert matched_p1 is not None and matched_p1.node_id == n_p1.node_id and matched_p1.depth == len(a_prompt1)

    # Force LRU eviction by reopening with a budget smaller than current disk usage
    tight_gb = (dc.used_bytes * 0.65) / (1024**3)
    dc2 = DiskRadixCache(cache_dir=tmp_path, budget_gb=tight_gb)
    assert dc2.used_bytes <= dc2.budget_bytes
    assert dc2.evictions > 0

    # Reload index from disk & confirm orphan .tmp cleanup
    orphan = tmp_path / "orphan.tmp"
    orphan.write_bytes(b"junk")
    dc3 = DiskRadixCache(cache_dir=tmp_path, budget_gb=tight_gb)
    assert not orphan.exists()
    assert dc3.used_bytes == dc2.used_bytes


def test_openai_server_endpoints_streaming_tools_and_auth():
    class FakeRuntime:
        max_ctx = 4096
        disk_cache = None

        def prompt_messages(self, messages, effort="medium", *, tools=None):
            n = sum(len(str(m.get("content", ""))) for m in messages) + (10 if tools else 0)
            return list(range(max(1, n)))

        def stream_tokens(self, tokens, max_tokens, **kwargs):
            yield {"choices": [{"delta": {"reasoning_content": "Let me check."}}]}
            yield {"choices": [{"delta": {"content": "Hello!"}}]}
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {"name": "ls", "arguments": '{"path":"."}'},
                                }
                            ]
                        }
                    }
                ]
            }
            yield {
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": len(tokens), "completion_tokens": 5},
                "timings": {"prefix_cache": {"source": "disk", "reused_tokens": len(tokens) // 2}},
            }

    cfg = ServerConfig(model_id="inkling-2-mini", api_key="secret123", ctx_len=4096)
    app = create_app(FakeRuntime(), cfg)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    headers = {"Authorization": "Bearer secret123"}
    models = client.get("/v1/models", headers=headers).json()
    assert models["data"][0]["id"] == "inkling-2-mini"
    assert models["data"][0]["max_model_len"] == 4096

    # Non-streaming response with reasoning_content + tool_calls + cached_tokens
    resp = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "list files"}],
            "tools": [{"type": "function", "function": {"name": "ls", "parameters": {}}}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    assert data["choices"][0]["message"]["reasoning_content"] == "Let me check."
    assert data["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ls"
    assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 10

    # Streaming SSE response with include_usage
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as sresp:
        assert sresp.status_code == 200
        lines = [ln for ln in sresp.iter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    parsed = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert any("reasoning_content" in c["choices"][0]["delta"] for c in parsed if c["choices"])
    assert any("tool_calls" in c["choices"][0]["delta"] for c in parsed if c["choices"])
    assert any(c.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens") == 1 for c in parsed)

    # Context overflow returns clean HTTP 400 OpenAI error
    ovf = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "inkling-2-mini", "messages": [{"role": "user", "content": "x" * 5000}]},
    )
    assert ovf.status_code == 400
    assert ovf.json()["error"]["code"] == "context_length_exceeded"

    # Explicit null optional fields (sent by OpenWebUI) & tool_choice="none" are handled cleanly
    nulls = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "ls", "parameters": {}}}],
            "tool_choice": "none",
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "min_p": None,
            "reasoning_effort": None,
            "stream": False,
        },
    )
    assert nulls.status_code == 200
    # tool_choice="none" strips tools -> FakeRuntime prompt length drops by 10 tokens ("hi" = 2 tokens)
    assert nulls.json()["usage"]["prompt_tokens"] == 2


def test_openai_server_single_gpu_thread_serialization():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    seen_threads: set[int] = set()
    active_count = 0
    max_concurrent = 0
    cancelled_seen = False
    lock = threading.Lock()

    class ThreadCheckingRuntime:
        max_ctx = 4096
        disk_cache = None

        def prompt_messages(self, messages, effort="medium", *, tools=None):
            return [1, 2, 3]

        def stream_tokens(self, tokens, max_tokens, *, cancel_event=None, **kwargs):
            nonlocal active_count, max_concurrent, cancelled_seen
            with lock:
                seen_threads.add(threading.get_ident())
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            try:
                for _ in range(max_tokens):
                    time.sleep(0.01)
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_seen = True
                        break
                    yield {"choices": [{"delta": {"content": "x"}}]}
                yield {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                    "timings": {},
                }
            finally:
                with lock:
                    active_count -= 1

    gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-gpu")
    expected_tid = gpu_exec.submit(threading.get_ident).result()
    try:
        app = create_app(ThreadCheckingRuntime(), ServerConfig(ctx_len=4096), gpu_executor=gpu_exec)
        client = TestClient(app)
        # 1. Fire concurrent streaming + non-streaming requests
        with ThreadPoolExecutor(max_workers=4) as callers:
            futs = [
                callers.submit(
                    client.post,
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stream": i % 2 == 0},
                )
                for i in range(6)
            ]
            for f in futs:
                assert f.result().status_code == 200

        # 2. Real ASGI mid-stream cancellation while a non-streaming request queues -> must abort & never overlap!
        import asyncio

        async def _run_cancel_race():
            req_body = json.dumps(
                {"messages": [{"role": "user", "content": "long"}], "max_tokens": 50, "stream": True}
            ).encode()
            sent_first = asyncio.Event()
            body_sent = False

            async def receive():
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": req_body, "more_body": False}
                await sent_first.wait()
                return {"type": "http.disconnect"}

            chunks = 0

            async def send(msg):
                nonlocal chunks
                if msg["type"] == "http.response.body" and msg.get("body"):
                    chunks += 1
                    if chunks >= 2:
                        sent_first.set()

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
            stream_task = asyncio.create_task(app(scope, receive, send))
            await sent_first.wait()
            # Fire queued non-streaming request concurrently while stream is disconnecting!
            bg_fut = asyncio.to_thread(
                client.post,
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "bg"}], "max_tokens": 3, "stream": False},
            )
            stream_task.cancel()
            try:
                await stream_task
            except asyncio.CancelledError:
                pass
            bg_resp = await bg_fut
            assert bg_resp.status_code == 200

        asyncio.run(_run_cancel_race())
        assert max_concurrent == 1
        assert seen_threads == {expected_tid}
        assert cancelled_seen is True
    finally:
        gpu_exec.shutdown(wait=True)


def test_disk_radix_cache_gpu_session_offload_and_tool_calling(pytestconfig, tmp_path):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("GPU end-to-end DiskRadixCache & tool-calling test, enable with --gpu-parity")

    from inference_engine.cluster_kv import ClusterKVConfig
    from inference_engine.runtime import Runtime

    rt = None
    try:
        cfg = ClusterKVConfig(top_k_tokens=1024, mid_decode_threshold=4096)
        rt = Runtime(
            expert_cache_mib=6000,
            kv_cache_type="q8_0",
            cluster_kv_cfg=cfg,
            spec_draft=3,
            prefix_cache_mib=0,
            disk_cache_enabled=True,
            disk_cache_dir=tmp_path,
            disk_cache_gb=5.0,
        )

        # 1. Session A (>64 tokens) -> then switch to Session B -> Session A offloaded to disk!
        sys_msg = {
            "role": "system",
            "content": "You are a concise math tutor. Always answer clearly and briefly. " * 6,
        }
        msgs_a = [sys_msg, {"role": "user", "content": "Remember secret code ALPHA-42. What is 12 + 13?"}]
        a_out = []
        for ev in rt.stream_messages(msgs_a, max_tokens=128, effort="none", temperature=0.0):
            d = ev["choices"][0]["delta"]
            if "content" in d:
                a_out.append(d["content"])
        a_text = "".join(a_out)
        assert "25" in a_text

        # Session B triggers offload of Session A AND should hit shared sys_msg checkpoint on disk!
        msgs_b = [sys_msg, {"role": "user", "content": "What is 6 * 7?"}]
        b_fin = None
        for ev in rt.stream_messages(msgs_b, max_tokens=64, effort="none", temperature=0.0):
            if "timings" in ev:
                b_fin = ev
        assert b_fin is not None
        assert b_fin["timings"]["prefix_cache"]["source"] == "disk"
        assert b_fin["timings"]["prefix_cache"]["reused_tokens"] >= 32

        # Resume Session A with a follow-up turn -> should restore Session A from disk!
        msgs_a_t2 = msgs_a + [
            {"role": "assistant", "content": a_text},
            {"role": "user", "content": "What was the secret code?"},
        ]
        a2_out = []
        a2_fin = None
        for ev in rt.stream_messages(msgs_a_t2, max_tokens=128, effort="none", temperature=0.0):
            d = ev["choices"][0]["delta"]
            if "content" in d:
                a2_out.append(d["content"])
            if "timings" in ev:
                a2_fin = ev
        assert a2_fin is not None
        assert a2_fin["timings"]["prefix_cache"]["source"] == "disk"
        assert "ALPHA-42" in "".join(a2_out)

        # 2. Verify native Inkling tool calling emits OpenAI delta.tool_calls + finish_reason='tool_calls'
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        tool_calls = []
        t_fin = None
        for ev in rt.stream_messages(
            [{"role": "user", "content": "Call the get_weather tool for Tokyo right now."}],
            max_tokens=128,
            effort="none",
            tools=tools,
            temperature=0.0,
        ):
            d = ev["choices"][0]["delta"]
            if "tool_calls" in d:
                tool_calls.extend(d["tool_calls"])
            if "timings" in ev:
                t_fin = ev
        assert t_fin is not None
        assert len(tool_calls) >= 1, f"Expected tool call, got finish={t_fin['choices'][0]['finish_reason']}"
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert "tokyo" in tool_calls[0]["function"]["arguments"].lower()
        assert t_fin["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        del rt
        gc.collect()
        torch.cuda.empty_cache()


def test_opencode_agentic_multiturn_cluster_kv_and_stripped_thinking_parity(pytestconfig, tmp_path):
    """Simulate a multi-turn OpenCode coding loop (>4K ClusterKV, stripped reasoning, tool calls, disk offload)."""
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("GPU agentic OpenCode parity test, enable with --gpu-parity")

    from inference_engine.cluster_kv import ClusterKVConfig
    from inference_engine.runtime import Runtime

    rt = None
    try:
        cfg = ClusterKVConfig(top_k_tokens=1024, mid_decode_threshold=4096)
        rt = Runtime(
            expert_cache_mib=6000,
            kv_cache_type="q8_0",
            cluster_kv_cfg=cfg,
            spec_draft=3,
            prefix_cache_mib=0,
            disk_cache_enabled=True,
            disk_cache_dir=tmp_path,
            disk_cache_gb=5.0,
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from the repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        sys_prompt = (
            "You are an expert autonomous coding agent working in a Python/CUDA repo. "
            "Use the provided tools carefully and report exact values from files. "
        ) * 110  # ~2,200 tokens

        # Turn 1: ~2.3K prompt with thinking enabled (effort='low') -> emits tool call + thinking
        msgs_t1 = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Call read_file on src/config.py right now."},
        ]
        t1_tools = []
        for ev in rt.stream_messages(
            msgs_t1, max_tokens=192, effort="low", tools=tools, temperature=0.0
        ):
            d = ev["choices"][0]["delta"]
            if "tool_calls" in d:
                t1_tools.extend(d["tool_calls"])
        assert len(t1_tools) >= 1 and t1_tools[0]["function"]["name"] == "read_file"
        t1_prompt_len = rt._last_prompt_len
        assert t1_prompt_len >= 1500

        # Turn 2: Strip Turn 1's reasoning_content (exact OpenCode behavior!) and return a large ~2.5K
        # tool file containing literal control-token text + a buried secret value, crossing 4,096 into ClusterKV!
        big_file = (
            "# Config module (note literal marker <|end_message|> must not inject tokens)\n"
            + "".join(f"PARAM_{i} = {i * 13 + 7}\n" for i in range(140))
            + "MAGIC_PORT = 49157\n"
            + "".join(f"EXTRA_{i} = {i * 17 + 3}\n" for i in range(140))
        )
        tc_id = t1_tools[0]["id"]
        msgs_t2 = msgs_t1 + [
            {"role": "assistant", "content": None, "tool_calls": [t1_tools[0]]},
            {"role": "tool", "tool_call_id": tc_id, "name": "read_file", "content": big_file},
        ]
        t2_out, t2_fin = [], None
        for ev in rt.stream_messages(
            msgs_t2, max_tokens=128, effort="low", tools=tools, temperature=0.0
        ):
            d = ev["choices"][0]["delta"]
            if "content" in d:
                t2_out.append(d["content"])
            if "timings" in ev:
                t2_fin = ev
        assert t2_fin is not None
        # Stripped reasoning still hits the saved Turn 1 prompt checkpoint (~100% of Turn 1 prompt)!
        assert t2_fin["timings"]["prefix_cache"]["source"] == "disk"
        assert t2_fin["timings"]["prefix_cache"]["reused_tokens"] == t1_prompt_len
        assert rt.forward.cache.cluster_kv.active, "Expected ClusterKV active past 4,096 tokens"
        t2_prompt_len = rt._last_prompt_len
        assert t2_prompt_len > 4096

        # Turn 3: Multi-turn continuation ON TOP OF active ClusterKV (>4K) with stripped reasoning!
        msgs_t3 = msgs_t2 + [
            {"role": "assistant", "content": "".join(t2_out) or "Read src/config.py."},
            {
                "role": "user",
                "content": (
                    "Also note these 30 build flags:\n"
                    + "".join(f"FLAG_{i}=enabled\n" for i in range(30))
                    + "What is the exact integer value of MAGIC_PORT in src/config.py? Reply with the number only."
                ),
            },
        ]
        toks_t3 = rt.prompt_messages(msgs_t3, effort="low", tools=tools)
        rt.prefill(toks_t3, chat=True, manage_reset=True)
        assert rt._last_prefill_info["source"] == "disk"
        assert rt._last_prefill_info["reused_tokens"] == t2_prompt_len
        warm_logits = rt.forward.last.float().clone()
        warm_top1 = int(warm_logits.argmax().item())
        assert torch.isfinite(warm_logits).all()

        # Verify actual generation recalls MAGIC_PORT = 49157 (even after switching to Session B & back!)
        for _ in rt.stream("What is 2 + 2?", max_tokens=16, effort="none", temperature=0.0):
            pass
        t3_out, t3_fin = [], None
        for ev in rt.stream_messages(
            msgs_t3, max_tokens=256, effort="low", tools=tools, temperature=0.0
        ):
            d = ev["choices"][0]["delta"]
            if "content" in d:
                t3_out.append(d["content"])
            if "timings" in ev:
                t3_fin = ev
        assert t3_fin is not None
        assert t3_fin["timings"]["prefix_cache"]["source"] == "disk"
        assert t3_fin["timings"]["prefix_cache"]["reused_tokens"] == len(toks_t3)
        assert "49157" in "".join(t3_out), f"Failed to recall MAGIC_PORT=49157: {''.join(t3_out)!r}"

        # Compare Turn 3 warm multi-turn ClusterKV logits against a completely cold prefill!
        rt.disk_cache = None
        rt._live_tokens.clear()
        rt._last_prompt_len = 0
        rt.forward.reset()
        rt.drafter.reset()
        rt.prefill(toks_t3, chat=True, manage_reset=True)
        cold_logits = rt.forward.last.float()
        cold_top1 = int(cold_logits.argmax().item())
        cos = float(
            torch.nn.functional.cosine_similarity(
                warm_logits.unsqueeze(0), cold_logits.unsqueeze(0)
            ).item()
        )
        assert cos > 0.99, f"Agentic multi-turn ClusterKV vs cold cosine too low: {cos}"
        assert warm_top1 == cold_top1 or cos > 0.998, (
            f"Agentic top-1 mismatch: warm={warm_top1} vs cold={cold_top1} (cos={cos:.5f})"
        )
    finally:
        del rt
        gc.collect()
        torch.cuda.empty_cache()
