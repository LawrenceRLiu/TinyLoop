"""Single-user, text-only Inkling generation on the pinned packed forward graph."""

import codecs
import ctypes
import json
import math
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from time import perf_counter

from transformers.utils.chat_template_utils import _compile_jinja_template

from .checkpoint import CHECKPOINT, ROOT, verify
from .sampling import (
    SamplingParams,
    StopStringMatcher,
    parse_inkling_tool_call,
    safe_multinomial,
    sample_from_logits,
    target_probs,
)

ATTENTION_MODES = ("flash", "eager", "eager-fp16-mask")
EXECUTION_MODES = ("eager", "async", "graphs", "async-graphs")
SHORT_CONV_MODES = ("torch", "fused")
RMS_NORM_MODES = ("torch", "fused")
LOOP_GRAPH_SCOPES = ("first-loop", "all-loops", "all-loops-attention")
GRAPH_SCOPES = ("module", "experts", *LOOP_GRAPH_SCOPES)
DECODE_PATHS = ("torch", "packed", "shared", "attention", "native-moe")
KV_CACHE_TYPES = ("f16", "q8_0")


def resolve_decode_settings(
    *,
    backend="transformers",
    diagnostic=False,
    execution=None,
    attention=None,
    short_conv=None,
    rms_norm=None,
    graph_scope=None,
    decode_path=None,
):
    if attention is not None and (
        attention not in ATTENTION_MODES or backend != "transformers"
    ):
        raise ValueError(f"Unsupported attention {attention} for {backend}")
    attention = attention or "flash"
    # Explicit execution modes retain their original ablation settings.
    optimized = (
        backend == "transformers"
        and not diagnostic
        and attention == "flash"
        and execution is None
    )
    if execution is None:
        execution = "async-graphs" if optimized else "eager"
    if execution not in EXECUTION_MODES or (
        execution != "eager" and backend != "transformers"
    ):
        raise ValueError(f"Unsupported execution mode {execution} for {backend}")
    decode_path = decode_path or ("native-moe" if optimized else "torch")
    if decode_path not in DECODE_PATHS or (
        decode_path != "torch"
        and (backend != "transformers" or diagnostic or attention != "flash")
    ):
        raise ValueError(
            f"Unsupported decode path {decode_path} for {backend} {attention}"
        )
    if short_conv is not None and (
        short_conv not in SHORT_CONV_MODES or backend != "transformers" or diagnostic
    ):
        raise ValueError(f"Unsupported short convolution {short_conv} for {backend}")
    if rms_norm is not None and (
        rms_norm not in RMS_NORM_MODES or backend != "transformers" or diagnostic
    ):
        raise ValueError(f"Unsupported RMSNorm {rms_norm} for {backend}")
    short_conv = short_conv or ("fused" if optimized else "torch")
    uses_graphs = execution in ("graphs", "async-graphs")
    if graph_scope is not None and (
        graph_scope not in GRAPH_SCOPES or backend != "transformers" or not uses_graphs
    ):
        raise ValueError(
            f"Unsupported graph scope {graph_scope} for {backend} {execution}"
        )
    if graph_scope is None and uses_graphs:
        if optimized and decode_path == "native-moe" and short_conv == "fused":
            graph_scope = "all-loops-attention"
        else:
            graph_scope = "experts" if optimized else "module"
    if graph_scope in LOOP_GRAPH_SCOPES and (
        execution != "async-graphs"
        or decode_path != "native-moe"
        or short_conv != "fused"
    ):
        raise ValueError(
            "Loop graphs require async-graphs, native-moe, and fused short convolution"
        )
    return {
        "execution": execution,
        "attention": attention,
        "short_conv": short_conv,
        "rms_norm": rms_norm or ("fused" if optimized else "torch"),
        "graph_scope": graph_scope,
        "decode_path": decode_path,
    }


class Runtime:
    def __init__(
        self,
        *,
        backend="transformers",
        diagnostic=False,
        execution=None,
        attention=None,
        short_conv=None,
        rms_norm=None,
        graph_scope=None,
        decode_path=None,
        spec_draft=0,
        spec_conf=0.0,
        expert_cache_mib=0,
        prefetch_k=0,
        prefix_cache_mib=None,
        kv_cache_type="f16",
        max_ctx=None,
        cluster_kv_cfg=None,
        host_stream_prefill=None,
        disk_cache_enabled=False,
        disk_cache_dir="./prev_convos",
        disk_cache_gb=100.0,
    ):
        if spec_draft < 0 or spec_draft > 7:
            raise ValueError(f"spec_draft must be in 0..7, got {spec_draft}")
        if spec_conf < 0.0 or spec_conf > 1.0:
            raise ValueError(f"spec_conf must be in [0, 1], got {spec_conf}")
        if spec_draft and (backend != "transformers" or diagnostic):
            raise ValueError("DSpark speculative decoding requires the custom transformers backend")
        if expert_cache_mib < 0:
            raise ValueError(f"expert_cache_mib must be nonnegative, got {expert_cache_mib}")
        if expert_cache_mib and (backend != "transformers" or diagnostic):
            raise ValueError("Dynamic expert cache requires the custom transformers backend")
        if prefetch_k < 0 or prefetch_k > 8:
            raise ValueError(f"prefetch_k must be in 0..8, got {prefetch_k}")
        if prefetch_k and expert_cache_mib <= 0:
            raise ValueError("Predictor prefetching requires dynamic expert cache (--expert-cache-mib > 0)")
        if kv_cache_type not in KV_CACHE_TYPES:
            raise ValueError(f"Unsupported kv_cache_type: {kv_cache_type}")
        if max_ctx is not None and max_ctx <= 0:
            raise ValueError(f"max_ctx must be positive, got {max_ctx}")
        if prefix_cache_mib is None:
            prefix_cache_mib = (
                4096 if (backend == "transformers" and not diagnostic and expert_cache_mib > 0) else 0
            )
        if prefix_cache_mib < 0:
            raise ValueError(f"prefix_cache_mib must be nonnegative, got {prefix_cache_mib}")
        self.spec_draft = spec_draft
        self.spec_conf = spec_conf
        self.expert_cache_mib = expert_cache_mib
        self.prefetch_k = prefetch_k
        self.prefix_cache_mib = prefix_cache_mib
        self.kv_cache_type = kv_cache_type
        self.max_ctx = (
            max_ctx
            if max_ctx is not None
            else (262144 if kv_cache_type == "q8_0" else 12288)
        )
        self.host_stream_prefill = (
            bool(host_stream_prefill)
            if host_stream_prefill is not None
            else (cluster_kv_cfg is not None and kv_cache_type == "q8_0")
        )
        self.drafter = None
        self.predictor = None
        self.prefix_cache = None
        self.disk_cache = None
        self._live_tokens = []
        self._last_prompt_len = 0
        self._last_prefill_info = {}
        self.decode_settings = resolve_decode_settings(
            backend=backend,
            diagnostic=diagnostic,
            execution=execution,
            attention=attention,
            short_conv=short_conv,
            rms_norm=rms_norm,
            graph_scope=graph_scope,
            decode_path=decode_path,
        )
        attention = self.decode_settings["attention"]
        decode_path = self.decode_settings["decode_path"]
        if kv_cache_type != "f16" and (
            backend != "transformers" or diagnostic or attention != "flash"
        ):
            raise ValueError(
                f"KV cache type {kv_cache_type} requires transformers backend with flash attention"
            )
        if backend == "ggml":
            self.max_ctx = 12288
        self.prefill_chunk = (
            64 if backend == "transformers" and attention == "flash" else 512
        )
        verify()
        library = ROOT / "build/_inkling.so"
        if not library.is_file():
            raise RuntimeError("Build the native backend first (see README)")
        spec = spec_from_file_location("_inkling", library)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        if backend == "transformers" and not diagnostic:
            from .transformers_forward import TransformersForward

            is_q8 = kv_cache_type == "q8_0"
            self.forward = TransformersForward(
                module.Forward(
                    str(CHECKPOINT),
                    False,
                    True,
                    decode_path != "torch",
                    decode_path in ("shared", "attention", "native-moe"),
                    expert_cache_mib,
                    1408 if spec_conf > 0.0 else (1280 if spec_draft > 0 else 1024),
                    prefetch_k > 0,
                ),
                self.decode_settings["execution"],
                attention,
                graph_scope=self.decode_settings["graph_scope"] or "module",
                kv_cache_type=kv_cache_type,
                quantize_q8=module._quantize_kv_q8 if is_q8 else None,
            )
            if decode_path != "torch":
                from .decode_kv import DecodeKV
                from .packed_attention import install_packed_attention

                static_kv = decode_path in ("attention", "native-moe")
                install_packed_attention(
                    self.forward.model,
                    module._prepare_attention_mask if static_kv else None,
                    module._prepare_attention_mask_batch
                    if (static_kv and (spec_draft > 0 or expert_cache_mib > 0))
                    else None,
                    module._prepare_near_bias_batch
                    if (static_kv and expert_cache_mib > 0)
                    else None,
                    module._dequantize_kv_q8_f16
                    if (static_kv and expert_cache_mib > 0)
                    else None,
                )
                if static_kv:
                    self.forward.skip_hf_prefill_masks = bool(
                        expert_cache_mib > 0
                    )
                    self.forward.cache_factory = partial(
                        DecodeKV,
                        launch=module._write_kv_q8 if is_q8 else module._write_kv,
                        gather=module._gather_kv_q8 if is_q8 else module._gather_kv,
                        write_batch=(
                            module._write_kv_batch_q8 if is_q8 else module._write_kv_batch
                        )
                        if spec_draft > 0
                        else None,
                        gather_batch=(
                            module._gather_kv_batch_q8
                            if is_q8
                            else module._gather_kv_batch
                        )
                        if spec_draft > 0
                        else None,
                        rollback_conv=module._rollback_conv_batch
                        if spec_draft > 0
                        else None,
                        spec_ring_pad=16 if spec_draft > 0 else 0,
                        kv_cache_type=kv_cache_type,
                        quantize_q8=module._quantize_kv_q8 if is_q8 else None,
                        max_ctx=self.max_ctx,
                        cluster_kv_cfg=cluster_kv_cfg,
                        dequantize_q8_f16=module._dequantize_kv_q8_f16 if is_q8 else None,
                        cluster_attend_f16=getattr(module, "_cluster_attend_f16", None),
                        cluster_fast_pool_cls=getattr(module, "ClusterFastPool", None),
                        cluster_fast_layer_cls=getattr(module, "ClusterFastLayer", None),
                        host_stream_prefill=self.host_stream_prefill,
                    )
                    self.forward.reset()
                if decode_path == "native-moe":
                    for layer in self.forward.model.model.layers:
                        layer.mlp.experts.enable_native()
            if self.decode_settings["short_conv"] == "fused":
                from .short_convolution import install_short_convolution

                install_short_convolution(
                    self.forward.model,
                    module._short_conv4,
                    module._short_conv4_batch
                    if (spec_draft > 0 or expert_cache_mib > 0)
                    else None,
                )
            if self.decode_settings["rms_norm"] == "fused":
                from .rms_norm import install_rms_norm

                install_rms_norm(
                    self.forward.model,
                    module._rms_norm_2304,
                    module._rms_norm_2304_batch if spec_draft > 0 else None,
                )
            if prefetch_k > 0:
                from .expert_predictor import ExpertPredictor

                self.predictor = ExpertPredictor()
            if self.decode_settings["graph_scope"] in LOOP_GRAPH_SCOPES:
                from .loop_graph import LoopGraph

                self.forward.loop_graph = LoopGraph(
                    self.forward.model.model,
                    self.forward.store,
                    all_passes=self.decode_settings["graph_scope"] != "first-loop",
                    outer_attention=self.decode_settings["graph_scope"]
                    == "all-loops-attention",
                    attention_only=expert_cache_mib > 0,
                    predictor=self.predictor,
                    prefetch_k=prefetch_k,
                    fused_ops=(
                        module._fused_attn_res_f32,
                        module._fused_message_gate_1_f32,
                        module._fused_message_gate_3_f32,
                        module._fused_router_topk8_f32,
                    ),
                )
            if spec_draft > 0:
                from .dspark import DSparkDrafter

                self.forward.enable_dspark_taps()
                self.drafter = DSparkDrafter(
                    self.forward.store, self.forward.model, max_ctx=self.max_ctx
                )
            if prefix_cache_mib > 0:
                from .prefix_cache import PrefixCache

                self.prefix_cache = PrefixCache(budget_mib=prefix_cache_mib)
            if disk_cache_enabled:
                from .disk_radix_cache import DiskRadixCache

                self.disk_cache = DiskRadixCache(
                    cache_dir=disk_cache_dir, budget_gb=disk_cache_gb
                )
        elif backend == "ggml":
            self.forward = module.Forward(str(CHECKPOINT), diagnostic)
        else:
            raise ValueError(f"Unsupported backend or diagnostic mode: {backend}")
        self.template = _compile_jinja_template(self.forward.chat_template())
        (self.user_header,) = self.forward.tokenize("<|message_user|>", True)
        self.counter = getattr(ctypes.CDLL(None), "inkling_cpu_split_ns", None)
        if self.counter:
            self.counter.argtypes = [ctypes.c_bool]
            self.counter.restype = ctypes.c_uint64
        self.headers = {}
        for marker, channel in (
            ("<|content_thinking|>", "reasoning_content"),
            ("<|content_text|>", "content"),
            ("<|content_invoke_tool_json|>", "tool_call"),
            ("<|message_model|>", None),
            ("<|end_message|>", None),
        ):
            toks = self.forward.tokenize(marker, True)
            if len(toks) == 1:
                self.headers[toks[0]] = channel

    def prompt_tokens(self, text, effort="medium"):
        # Render the trusted template with a unique content slot, then tokenize
        # user text as ordinary bytes, including any literal control-token names.
        slot = "__INKLING_USER_CONTENT__"
        rendered = self.template.render(
            messages=[{"role": "user", "content": slot}],
            reasoning_effort=effort,
            add_generation_prompt=True,
        )
        prefix, suffix = rendered.split(slot)
        return (
            self.forward.tokenize(prefix, True)
            + self.forward.tokenize(text, False)
            + self.forward.tokenize(suffix, True)
        )

    def prompt_messages(self, messages, effort="medium", *, tools=None):
        """Render multi-turn OpenAI chat messages & tools with literal-content tokenization safety."""
        placeholders = []
        templated = []
        slot_idx = 0

        def _make_slot(raw: str) -> str:
            nonlocal slot_idx
            slot = f"__INKLING_MSG_CONTENT_{slot_idx}__"
            slot_idx += 1
            placeholders.append((slot, raw))
            return slot

        for msg in messages:
            copy_msg = dict(msg)
            if copy_msg.get("role") == "developer":
                copy_msg["role"] = "system"
            # Preserve literal text safety on reasoning_content if provided in history
            rc = copy_msg.get("reasoning_content")
            if isinstance(rc, str) and rc:
                copy_msg["reasoning_content"] = _make_slot(rc)
            content = copy_msg.get("content")
            if isinstance(content, str):
                copy_msg["content"] = _make_slot(content)
            elif isinstance(content, list):
                new_parts = []
                for part in content:
                    if isinstance(part, str):
                        new_parts.append(_make_slot(part))
                    elif isinstance(part, dict):
                        p = dict(part)
                        if isinstance(p.get("text"), str):
                            p["text"] = _make_slot(p["text"])
                        new_parts.append(p)
                    else:
                        new_parts.append(part)
                copy_msg["content"] = new_parts
            elif content is None:
                copy_msg["content"] = ""
            # Inkling's GGUF template requires assistant tool_call arguments as parsed dicts
            if copy_msg.get("role") == "assistant" and copy_msg.get("tool_calls"):
                norm_tcs = []
                for tc in copy_msg["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = dict(tc_copy.get("function") or {})
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            parsed = {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                    elif raw_args is None:
                        fn["arguments"] = {}
                    tc_copy["function"] = fn
                    norm_tcs.append(tc_copy)
                copy_msg["tool_calls"] = norm_tcs
            templated.append(copy_msg)

        render_kwargs = {
            "messages": templated,
            "reasoning_effort": effort,
            "add_generation_prompt": True,
        }
        if tools:
            render_kwargs["tools"] = tools
        rendered = self.template.render(**render_kwargs)
        tokens = []
        rest = rendered
        for slot, content in placeholders:
            if slot not in rest:
                continue
            before, rest = rest.split(slot, 1)
            if before:
                tokens.extend(self.forward.tokenize(before, True))
            if content:
                tokens.extend(self.forward.tokenize(content, False))
        if rest:
            tokens.extend(self.forward.tokenize(rest, True))
        return tokens

    def _prefill_chunks(
        self, tokens, start, total, *, chat=True, sys_checkpoint=None, cancel_event=None
    ):
        if self.expert_cache_mib > 0:
            # With O(1)-mask Far/Near Flash Attention + HF mask bypass, chunk=512 fits all the way to 256K!
            # When continuing an already-active ClusterKV session, cap chunk at 256 so local ring never wraps.
            cache = getattr(self.forward, "cache", None)
            cluster_active = bool(
                cache is not None
                and getattr(cache, "cluster_kv", None) is not None
                and cache.cluster_kv.active
            )
            max_chunk = 256 if cluster_active else 512
            while start < total:
                if cancel_event is not None and cancel_event.is_set():
                    return start
                stop = min(start + max_chunk, total)
                if sys_checkpoint is not None and start < sys_checkpoint < stop:
                    stop = sys_checkpoint
                self.forward.decode(tokens[start:stop], stop == total)
                if self.drafter is not None:
                    self.drafter.inject(self.forward.last_feats, start)
                start = stop
                if (
                    sys_checkpoint is not None
                    and start == sys_checkpoint
                    and self.prefix_cache is not None
                ):
                    self.prefix_cache.capture(
                        tokens[:start], self.forward.cache, self.drafter
                    )
                if (
                    sys_checkpoint is not None
                    and start == sys_checkpoint
                    and self.disk_cache is not None
                ):
                    self.disk_cache.save(
                        tokens[:start],
                        self.forward.cache,
                        self.drafter,
                        is_prefix_checkpoint=True,
                    )
                if start < total and start >= 1024:
                    if start >= 4096 and hasattr(self.forward.cache, "_prefill_mask_buf"):
                        self.forward.cache._prefill_mask_buf = None
                    import torch

                    torch.cuda.empty_cache()
            return start
        else:
            # Match the reference server's prefill shapes. Its recurrent checkpoint
            # boundaries affect quantized batch kernels even when reuse is disabled.
            ends = {total, total - 4, total - 68}
            if chat and self.user_header in tokens:
                ends.add(tokens.index(self.user_header))
            if sys_checkpoint is not None:
                ends.add(sys_checkpoint)
            for end in sorted(pos for pos in ends if pos > start):
                while start < end:
                    if cancel_event is not None and cancel_event.is_set():
                        return start
                    stop = min(start + self.prefill_chunk, end)
                    self.forward.decode(tokens[start:stop], stop == total)
                    if self.drafter is not None:
                        self.drafter.inject(self.forward.last_feats, start)
                    start = stop
                if (
                    sys_checkpoint is not None
                    and start == sys_checkpoint
                    and self.prefix_cache is not None
                ):
                    self.prefix_cache.capture(
                        tokens[:start], self.forward.cache, self.drafter
                    )
                if (
                    sys_checkpoint is not None
                    and start == sys_checkpoint
                    and self.disk_cache is not None
                ):
                    self.disk_cache.save(
                        tokens[:start],
                        self.forward.cache,
                        self.drafter,
                        is_prefix_checkpoint=True,
                    )
            return start

    def flush_session_to_disk(self) -> bool:
        """Persist the currently active VRAM/ClusterKV session to the disk LRU radix cache."""
        dc = self.disk_cache
        cache = getattr(self.forward, "cache", None)
        live_len = len(self._live_tokens)
        if dc is None or cache is None or live_len < 64:
            return False
        cache_seen = cache.get_seq_length()
        dspark_ok = self.drafter is None or self.drafter.ctx_len == live_len
        if cache_seen != live_len or not dspark_ok:
            return False
        node = dc.save(
            self._live_tokens,
            cache,
            self.drafter,
            last_logits=getattr(self.forward, "last", None),
            is_prefix_checkpoint=False,
            kv_cache_type=self.kv_cache_type,
        )
        return node is not None

    def prefill(self, tokens, *, chat=True, manage_reset=False, cancel_event=None):
        total = len(tokens)
        pc = self.prefix_cache
        dc = self.disk_cache
        source = "cold"
        reused = 0
        restore_ms = 0.0
        start = 0

        if pc is None and dc is None:
            if manage_reset:
                self.forward.reset()
                if self.drafter is not None:
                    self.drafter.reset()
            elif self.drafter is not None:
                self.drafter.reset()
            done_to = self._prefill_chunks(
                tokens, 0, total, chat=chat, cancel_event=cancel_event
            )
            self._live_tokens = list(tokens[:done_to])
            if done_to == total:
                begin_decode = getattr(self.forward, "begin_decode", None)
                if begin_decode is not None:
                    begin_decode()
            self._last_prefill_info = {
                "source": "cold",
                "reused_tokens": 0,
                "computed_tokens": done_to,
                "restore_ms": 0.0,
            }
            return

        if pc is not None:
            pc.total_prompt_tokens += total
        cache = getattr(self.forward, "cache", None)
        live_len = len(self._live_tokens)
        cache_seen = cache.get_seq_length() if cache is not None else 0
        dspark_ok = self.drafter is None or self.drafter.ctx_len == live_len
        cluster_active = bool(
            cache is not None
            and getattr(cache, "cluster_kv", None) is not None
            and cache.cluster_kv.active
        )

        # Tier 1: In-place VRAM continuation (0 ms transfer!)
        if (
            manage_reset
            and live_len > 0
            and cache_seen == live_len
            and dspark_ok
            and total >= live_len
            and tokens[:live_len] == self._live_tokens
            and (live_len < total or self.forward.last is not None)
        ):
            if pc is not None:
                pc.hits_vram += 1
                pc.cached_tokens_reused += live_len
            source = "vram"
            reused = live_len
            start = live_len
            if start < total and hasattr(cache, "materialize_to_prefill"):
                t_mat = perf_counter()
                cache.materialize_to_prefill()
                restore_ms = (perf_counter() - t_mat) * 1000.0
        else:
            if manage_reset:
                # If the incoming turn extends our previous prompt boundary (e.g. an OpenCode /
                # OpenAI client stripped prior reasoning_content), keep the pre-decode prompt
                # checkpoint intact instead of overwriting it with the discarded thinking tail.
                same_conv_stripped_thinking = (
                    self._last_prompt_len >= 64
                    and len(tokens) >= self._last_prompt_len
                    and len(self._live_tokens) >= self._last_prompt_len
                    and tokens[: self._last_prompt_len]
                    == self._live_tokens[: self._last_prompt_len]
                )
                # Offload outgoing live session before resetting VRAM for the new session.
                if (
                    live_len >= 64
                    and cache is not None
                    and cache_seen == live_len
                    and dspark_ok
                ):
                    if (
                        pc is not None
                        and not cluster_active
                        and not pc.has(self._live_tokens)
                    ):
                        pc.capture(self._live_tokens, cache, self.drafter)
                    if dc is not None and not same_conv_stripped_thinking:
                        dc.save(
                            self._live_tokens,
                            cache,
                            self.drafter,
                            last_logits=getattr(self.forward, "last", None),
                            is_prefix_checkpoint=False,
                            kv_cache_type=self.kv_cache_type,
                        )
                self.forward.reset()
                if self.drafter is not None:
                    self.drafter.reset()
                cache = getattr(self.forward, "cache", None)
            elif self.drafter is not None:
                self.drafter.reset()

            # Tier 2 (RAM) & Tier 3 (Disk LRU Radix Tree): pick longest prefix match (RAM breaks ties)
            if cache is not None and cache.get_seq_length() == 0:
                ram_snap = pc.match(tokens, allow_exact=True) if pc is not None else None
                disk_node = (
                    dc.match(tokens, allow_exact=True, kv_cache_type=self.kv_cache_type)
                    if dc is not None
                    else None
                )
                ram_len = ram_snap.n_tokens if ram_snap is not None else 0
                disk_len = disk_node.depth if disk_node is not None else 0
                cfg = getattr(getattr(self.forward, "model", None), "config", None)
                if ram_len > 0 and ram_len >= disk_len:
                    before_r = pc.restore_ms
                    restored_logits = pc.restore(
                        ram_snap, cache, self.drafter, config=cfg
                    )
                    restore_ms = pc.restore_ms - before_r
                    pc.hits_ram += 1
                    pc.cached_tokens_reused += ram_len
                    source = "ram"
                    reused = ram_len
                    start = ram_len
                    if start == total:
                        self.forward.last = restored_logits
                elif disk_len > 0:
                    before_r = dc.restore_ms
                    restored_logits = dc.restore(
                        disk_node, cache, self.drafter, config=cfg
                    )
                    restore_ms = dc.restore_ms - before_r
                    source = "disk"
                    reused = disk_len
                    start = disk_len
                    if start == total:
                        self.forward.last = restored_logits
                else:
                    if pc is not None:
                        pc.misses += 1
                    if dc is not None:
                        dc.misses += 1
            else:
                if pc is not None:
                    pc.misses += 1
                if dc is not None:
                    dc.misses += 1

        done_to = start
        if start < total:
            sys_checkpoint = None
            if chat and start == 0 and self.user_header in tokens:
                sys_end = tokens.index(self.user_header)
                need_sys_ram = pc is not None and not pc.has(tokens[:sys_end])
                need_sys_disk = dc is not None and not dc.has(
                    tokens[:sys_end], kv_cache_type=self.kv_cache_type
                )
                if 32 <= sys_end < total and (need_sys_ram or need_sys_disk):
                    sys_checkpoint = sys_end
            done_to = self._prefill_chunks(
                tokens,
                start,
                total,
                chat=chat,
                sys_checkpoint=sys_checkpoint,
                cancel_event=cancel_event,
            )
            if done_to == total and total >= 64 and cache is not None:
                is_host_pf = (
                    getattr(cache, "host_prefill", None) is not None
                    and bool(cache.host_prefill.layers)
                )
                is_cl = (
                    getattr(cache, "cluster_kv", None) is not None
                    and cache.cluster_kv.active
                )
                if pc is not None and not is_host_pf and not is_cl:
                    pc.capture(tokens, cache, self.drafter, last_logits=self.forward.last)

        self._live_tokens = list(tokens[:done_to])
        self._last_prompt_len = done_to
        if done_to == total:
            begin_decode = getattr(self.forward, "begin_decode", None)
            if begin_decode is not None:
                begin_decode()
            # Persist end-of-prompt checkpoint (post begin_decode so >=4K saves compact ClusterKV)
            # with is_prefix_checkpoint=True so subsequent post-decode offloads (prompt + thinking
            # tail) never supersede/delete this prompt boundary across interleaved sessions!
            if (
                dc is not None
                and total >= 64
                and (done_to - start) >= 32
                and cache is not None
                and cache.get_seq_length() == total
                and (self.drafter is None or self.drafter.ctx_len == total)
            ):
                dc.save(
                    tokens,
                    cache,
                    self.drafter,
                    last_logits=getattr(self.forward, "last", None),
                    is_prefix_checkpoint=True,
                    kv_cache_type=self.kv_cache_type,
                )
        self._last_prefill_info = {
            "source": source,
            "reused_tokens": reused,
            "computed_tokens": done_to - start,
            "restore_ms": round(restore_ms, 2),
        }

    def _make_emitter(self, stop_strings: tuple[str, ...] = ()):
        headers = self.headers
        piece_fn = self.forward.piece

        class _StreamEmitter:
            def __init__(self):
                self.channel = None
                self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                self.tool_buf = []
                self.tool_call_count = 0
                self.stop_matcher = StopStringMatcher(stop_strings)

            def _flush_channel(self) -> tuple[list[dict], bool]:
                events: list[dict] = []
                hit_stop = False
                tail = self.decoder.decode(b"", final=True)
                if self.channel == "tool_call":
                    if tail:
                        self.tool_buf.append(tail)
                    tc = parse_inkling_tool_call("".join(self.tool_buf), self.tool_call_count)
                    self.tool_buf.clear()
                    if tc is not None:
                        self.tool_call_count += 1
                        events.append({"choices": [{"delta": {"tool_calls": [tc]}}]})
                elif self.channel == "content":
                    if tail:
                        safe, hit_stop = self.stop_matcher.push(tail)
                        if safe:
                            events.append({"choices": [{"delta": {"content": safe}}]})
                    if not hit_stop:
                        rem = self.stop_matcher.flush()
                        if rem:
                            events.append({"choices": [{"delta": {"content": rem}}]})
                elif tail and self.channel:
                    events.append({"choices": [{"delta": {self.channel: tail}}]})
                self.decoder.reset()
                return events, hit_stop

            def feed(self, token: int) -> tuple[list[dict], bool]:
                if token in headers:
                    events, hit_stop = self._flush_channel()
                    self.channel = headers[token]
                    return events, hit_stop
                if not self.channel:
                    return [], False
                piece = self.decoder.decode(piece_fn(token))
                if not piece:
                    return [], False
                if self.channel == "tool_call":
                    self.tool_buf.append(piece)
                    return [], False
                if self.channel == "content":
                    safe, hit_stop = self.stop_matcher.push(piece)
                    events = [{"choices": [{"delta": {"content": safe}}]}] if safe else []
                    return events, hit_stop
                return [{"choices": [{"delta": {self.channel: piece}}]}], False

            def flush(self) -> list[dict]:
                events, _ = self._flush_channel()
                return events

        return _StreamEmitter()

    def _sample_initial(self, params: SamplingParams, token_counts, generator):
        if params.is_plain_temperature and params.seed is None:
            return self.forward.sample(params.temperature)
        last = getattr(self.forward, "last", None)
        if last is not None:
            return sample_from_logits(last, params, token_counts, generator)
        return self.forward.sample(params.temperature)

    def _stream_speculative(
        self,
        tokens,
        max_tokens,
        *,
        steady_after=0,
        sampling: SamplingParams,
        cancel_event=None,
    ):
        import torch

        initial = self.cpu_times()
        start = perf_counter()
        self.prefill(tokens, manage_reset=True, cancel_event=cancel_event)
        prefilled = perf_counter()
        after_prefill = self.cpu_times()
        if cancel_event is not None and cancel_event.is_set():
            return
        if hasattr(self.forward, "store") and self.forward.store.has_expert_cache():
            self.forward.store.expert_cache_reset_stats()

        emitter = self._make_emitter(sampling.stop)
        token_counts: dict[int, int] = {}
        gen = None
        if sampling.seed is not None:
            gen = torch.Generator(device="cuda")
            gen.manual_seed(sampling.seed)
        finish = "length"
        steps = 0
        decode_s = 0.0
        skipped_steps = None
        skipped_s = 0.0
        draft_n_total = 0
        draft_acc_total = 0
        spec_steps = 0

        anchor = self._sample_initial(sampling, token_counts, gen)
        if sampling.has_penalties:
            token_counts[anchor] = token_counts.get(anchor, 0) + 1
        count = 1
        if self.forward.is_end(anchor):
            finish = "stop"
        else:
            evs, hit_stop = emitter.feed(anchor)
            for ev in evs:
                yield ev
            if hit_stop:
                finish = "stop"
            else:
                pos0 = len(tokens)
                max_draft = self.spec_draft
                draft_temp = sampling.temperature
                while count < max_tokens:
                    if cancel_event is not None and cancel_event.is_set():
                        finish = "cancelled"
                        break
                    if pos0 + 1 + max_draft > self.max_ctx:
                        break
                    cache = getattr(self.forward, "cache", None)
                    if cache is not None and hasattr(cache, "maybe_activate_cluster_kv"):
                        cache.maybe_activate_cluster_kv(pos0)
                    before = perf_counter()
                    draft_tokens, draft_probs = self.drafter.draft(
                        anchor,
                        pos0,
                        max_draft,
                        temperature=draft_temp,
                        conf_threshold=self.spec_conf,
                    )
                    cur_draft = len(draft_tokens)
                    block_len = 1 + cur_draft
                    verify_logits, verify_feats = self.forward.decode_verify(
                        [anchor, *draft_tokens]
                    )
                    accepted = 0
                    bonus = None
                    # Apply top_p / top_k / min_p / penalties cleanly on verifier target distribution.
                    running_counts = dict(token_counts) if sampling.has_penalties else None
                    for i in range(cur_draft):
                        tgt_logits = verify_logits[i]
                        if sampling.temperature <= 0.0:
                            tgt_tok = sample_from_logits(tgt_logits, sampling, running_counts, gen)
                            if tgt_tok == draft_tokens[i]:
                                accepted += 1
                                if running_counts is not None:
                                    running_counts[tgt_tok] = running_counts.get(tgt_tok, 0) + 1
                            else:
                                bonus = tgt_tok
                                break
                        else:
                            if sampling.is_plain_temperature:
                                p = (tgt_logits / sampling.temperature).softmax(-1)
                            else:
                                p = target_probs(tgt_logits, sampling, running_counts)
                            q = draft_probs[i]
                            d = draft_tokens[i]
                            u = torch.rand((), device=p.device, generator=gen).item()
                            q_d = q[d].item()
                            if q_d > 0.0 and u * q_d <= p[d].item():
                                accepted += 1
                                if running_counts is not None:
                                    running_counts[d] = running_counts.get(d, 0) + 1
                            else:
                                residual = (p - q).clamp_min(0.0)
                                s = float(residual.sum().item())
                                dist = (residual / s) if (math.isfinite(s) and s > 1e-12) else p
                                bonus = safe_multinomial(dist, generator=gen)
                                break
                    if bonus is None:
                        last_logits = verify_logits[cur_draft]
                        if sampling.temperature <= 0.0:
                            bonus = sample_from_logits(last_logits, sampling, running_counts, gen)
                        elif sampling.is_plain_temperature:
                            bonus = safe_multinomial(
                                (last_logits / sampling.temperature).softmax(-1),
                                generator=gen,
                            )
                        else:
                            p_last = target_probs(last_logits, sampling, running_counts)
                            bonus = safe_multinomial(p_last, generator=gen)

                    n_keep = accepted + 1
                    self.forward.rollback_to(pos0 + n_keep, n_keep - 1, block_len)
                    self.drafter.inject(verify_feats[:n_keep], pos0)
                    self._live_tokens.extend([anchor, *draft_tokens[:accepted]])
                    self.forward.last = None
                    torch.cuda.synchronize()
                    decode_s += perf_counter() - before

                    pos0 += n_keep
                    draft_n_total += cur_draft
                    draft_acc_total += accepted
                    spec_steps += 1

                    emitted = draft_tokens[:accepted] + [bonus]
                    stopped = False
                    for tok in emitted:
                        if count >= max_tokens:
                            stopped = True
                            break
                        count += 1
                        steps += 1
                        if sampling.has_penalties:
                            token_counts[tok] = token_counts.get(tok, 0) + 1
                        if self.forward.is_end(tok):
                            finish = "stop"
                            stopped = True
                            break
                        evs, hit_stop = emitter.feed(tok)
                        for ev in evs:
                            yield ev
                        if hit_stop:
                            finish = "stop"
                            stopped = True
                            break

                    if skipped_steps is None and steps >= steady_after:
                        skipped_steps = steps
                        skipped_s = decode_s

                    if stopped:
                        break
                    anchor = bonus

        for ev in emitter.flush():
            yield ev
        if finish == "stop" and emitter.tool_call_count > 0:
            finish = "tool_calls"
        after_decode = self.cpu_times()
        split_ms = {}
        for name in initial:
            split_ms[f"{name}_prefill_ms"] = after_prefill[name] - initial[name]
            split_ms[f"{name}_decode_ms"] = after_decode[name] - after_prefill[name]
        if skipped_steps is None:
            skipped_steps = steps
            skipped_s = decode_s
        cache_stats = {}
        if hasattr(self.forward, "store") and self.forward.store.has_expert_cache():
            cache_stats["expert_cache"] = self.forward.store.expert_cache_stats()
        if self._last_prefill_info:
            cache_stats["prefix_cache"] = dict(self._last_prefill_info)
        yield {
            "choices": [{"delta": {}, "finish_reason": finish}],
            "usage": {"prompt_tokens": len(tokens), "completion_tokens": count},
            "timings": {
                **split_ms,
                **cache_stats,
                "prompt_ms": (prefilled - start) * 1000,
                "predicted_ms": decode_s * 1000,
                "predicted_n": steps + 1,
                "skipped_decode_steps": skipped_steps,
                "skipped_decode_ms": skipped_s * 1000,
                "predicted_per_second": steps / decode_s if steps and decode_s else None,
                "draft_n": draft_n_total,
                "draft_n_accepted": draft_acc_total,
                "spec_steps": spec_steps,
            },
        }

    def stream_tokens(
        self,
        tokens,
        max_tokens,
        *,
        steady_after=0,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=None,
        stop=None,
        cancel_event=None,
    ):
        if not 0 < max_tokens <= self.max_ctx - len(tokens):
            raise ValueError(
                f"The prompt and generation budget must fit the {self.max_ctx}-token context"
            )
        sampling = SamplingParams.coerce(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            stop=stop,
        )
        if self.drafter is not None:
            yield from self._stream_speculative(
                tokens,
                max_tokens,
                steady_after=steady_after,
                sampling=sampling,
                cancel_event=cancel_event,
            )
            return
        import torch

        initial = self.cpu_times()
        start = perf_counter()
        self.prefill(tokens, manage_reset=True, cancel_event=cancel_event)
        prefilled = perf_counter()
        after_prefill = self.cpu_times()
        if cancel_event is not None and cancel_event.is_set():
            return
        if hasattr(self.forward, "store") and self.forward.store.has_expert_cache():
            self.forward.store.expert_cache_reset_stats()
        emitter = self._make_emitter(sampling.stop)
        token_counts: dict[int, int] = {}
        gen = None
        if sampling.seed is not None:
            gen = torch.Generator(device="cuda")
            gen.manual_seed(sampling.seed)
        finish = "length"
        steps = 0
        decode_s = 0.0
        skipped_s = 0.0
        count = 0
        for count in range(1, max_tokens + 1):
            if cancel_event is not None and cancel_event.is_set():
                finish = "cancelled"
                break
            token = self._sample_initial(sampling, token_counts, gen)
            if sampling.has_penalties:
                token_counts[token] = token_counts.get(token, 0) + 1
            if self.forward.is_end(token):
                finish = "stop"
                break
            evs, hit_stop = emitter.feed(token)
            for ev in evs:
                yield ev
            if hit_stop:
                finish = "stop"
                break
            if count < max_tokens:
                cache = getattr(self.forward, "cache", None)
                if cache is not None and hasattr(cache, "maybe_activate_cluster_kv"):
                    cache.maybe_activate_cluster_kv(len(tokens) + count - 1)
                before = perf_counter()
                self.forward.decode([token])
                self._live_tokens.append(token)
                decode_s += perf_counter() - before
                steps += 1
                if steps <= steady_after:
                    skipped_s = decode_s
        for ev in emitter.flush():
            yield ev
        if finish == "stop" and emitter.tool_call_count > 0:
            finish = "tool_calls"
        after_decode = self.cpu_times()
        split_ms = {}
        for name in initial:
            split_ms[f"{name}_prefill_ms"] = after_prefill[name] - initial[name]
            split_ms[f"{name}_decode_ms"] = after_decode[name] - after_prefill[name]
        cache_stats = {}
        if hasattr(self.forward, "store") and self.forward.store.has_expert_cache():
            cache_stats["expert_cache"] = self.forward.store.expert_cache_stats()
        if self._last_prefill_info:
            cache_stats["prefix_cache"] = dict(self._last_prefill_info)
        yield {
            "choices": [{"delta": {}, "finish_reason": finish}],
            "usage": {"prompt_tokens": len(tokens), "completion_tokens": count},
            "timings": {
                **split_ms,
                **cache_stats,
                "prompt_ms": (prefilled - start) * 1000,
                "predicted_ms": decode_s * 1000,
                "predicted_n": steps + 1,
                "skipped_decode_steps": min(steps, steady_after),
                "skipped_decode_ms": skipped_s * 1000,
                "predicted_per_second": steps / decode_s if steps else None,
            },
        }

    def stream(
        self,
        text,
        max_tokens,
        effort="medium",
        *,
        steady_after=0,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=None,
        stop=None,
        cancel_event=None,
    ):
        tokens = self.prompt_tokens(text, effort)
        yield from self.stream_tokens(
            tokens,
            max_tokens,
            steady_after=steady_after,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            stop=stop,
            cancel_event=cancel_event,
        )

    def stream_messages(
        self,
        messages,
        max_tokens,
        effort="medium",
        *,
        tools=None,
        steady_after=0,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=None,
        stop=None,
        cancel_event=None,
    ):
        tokens = self.prompt_messages(messages, effort, tools=tools)
        yield from self.stream_tokens(
            tokens,
            max_tokens,
            steady_after=steady_after,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            stop=stop,
            cancel_event=cancel_event,
        )

    def cpu_times(self):
        if self.counter is None:
            return {}
        return {
            "cpu_expert_split": self.counter(True) / 1e6,
            "cpu_other_split": self.counter(False) / 1e6,
        }
