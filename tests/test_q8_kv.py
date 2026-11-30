"""Q8_0 KV cache kernel, DecodeKV ring, Flash Attention parity, PrefixCache, and VRAM tests."""

import gc
import json
import subprocess
import sys
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_inkling():
    spec = spec_from_file_location("_inkling", ROOT / "build/_inkling.so")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ref_quantize_q8_0(x_cpu: torch.Tensor) -> torch.Tensor:
    """Reference ggml block_q8_0 quantization: [..., D] FP32 -> [..., (D/32)*34] uint8."""
    orig_shape = x_cpu.shape
    d = orig_shape[-1]
    assert d % 32 == 0
    nb = d // 32
    xf = x_cpu.float().reshape(-1, nb, 32)
    amax = xf.abs().amax(dim=-1)
    scale = amax / 127.0
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    # Match C roundf (halfway away from zero)
    scaled = xf * inv.unsqueeze(-1)
    qs = torch.where(scaled >= 0, (scaled + 0.5).floor(), (scaled - 0.5).ceil())
    qs = qs.clamp(-127, 127).to(torch.int8)
    d_bytes = scale.half().numpy().view(np.uint8).reshape(-1, nb, 2)
    q_bytes = qs.numpy().view(np.uint8)
    packed = np.concatenate([d_bytes, q_bytes], axis=-1).reshape(*orig_shape[:-1], nb * 34)
    return torch.from_numpy(packed.copy())


def _ref_dequantize_q8_0(q8_cpu: torch.Tensor) -> torch.Tensor:
    """Dequantize [..., (D/32)*34] uint8 ggml Q8_0 blocks back to [..., D] FP32."""
    orig_shape = q8_cpu.shape
    row_bytes = orig_shape[-1]
    assert row_bytes % 34 == 0
    nb = row_bytes // 34
    arr = q8_cpu.numpy().reshape(-1, nb, 34)
    d = arr[:, :, :2].copy().view(np.float16).astype(np.float32)  # [N, nb, 1]
    qs = arr[:, :, 2:].view(np.int8).astype(np.float32)  # [N, nb, 32]
    out = (d * qs).reshape(*orig_shape[:-1], nb * 32)
    return torch.from_numpy(out)


def _run_kernel_checks():
    from transformers import Inkling2LoopTextConfig

    from inference_engine.decode_kv import DecodeKV

    mod = _load_inkling()
    gen = torch.Generator(device="cuda").manual_seed(42)

    # 1. Exact block_q8_0 byte match & <1e-2 dequant error for _quantize_kv_q8 (D=128 and D=64)
    for head_dim in (128, 64):
        heads, tokens = 8, 17
        x = torch.randn(
            (1, heads, tokens, head_dim),
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        # Include an all-zero block to verify zero-block handling.
        x[0, 0, 0, :32] = 0.0
        row_bytes = (head_dim // 32) * 34
        dst = torch.empty((1, heads, tokens, row_bytes), device="cuda", dtype=torch.uint8)
        mod._quantize_kv_q8(
            x.data_ptr(),
            dst.data_ptr(),
            head_dim,
            heads,
            tokens,
            torch.cuda.current_stream().cuda_stream,
        )
        torch.cuda.synchronize()
        ref_bytes = _ref_quantize_q8_0(x.cpu())
        got_bytes = dst.cpu()
        # Scales must match bit-exact; allow <=1 LSB on exact halfway float ties.
        got_arr = got_bytes.numpy().reshape(-1, 34)
        ref_arr = ref_bytes.numpy().reshape(-1, 34)
        assert np.array_equal(got_arr[:, :2], ref_arr[:, :2]), "Q8_0 scale mismatch"
        q_diff = np.abs(
            got_arr[:, 2:].view(np.int8).astype(np.int32)
            - ref_arr[:, 2:].view(np.int8).astype(np.int32)
        )
        assert int(q_diff.max()) <= 1, f"Q8_0 qs max diff {q_diff.max()} > 1"
        assert np.all(got_arr[0] == 0), "All-zero block must produce all-zero Q8_0 bytes"

        deq = _ref_dequantize_q8_0(got_bytes)
        err = (deq - x.cpu()).abs()
        max_rel_err = float(
            (err / (x.cpu().abs().amax(dim=-1, keepdim=True) + 1e-6)).max().item()
        )
        mean_abs_err = float(err.mean().item())
        assert mean_abs_err < 1e-2, f"Mean dequant error too large: {mean_abs_err}"
        assert max_rel_err < 1e-2, f"Max relative dequant error too large: {max_rel_err}"

    # 2. _write_kv_q8, _write_kv_batch_q8, _gather_kv_q8, _gather_kv_batch_q8 & DecodeKV Q8_0 ring wrap
    config = Inkling2LoopTextConfig()
    for spec_ring_pad in (0, 16):
        for layer in (0, 5):  # SWA (window=1024) and full attention
            ref_kv = DecodeKV(
                config,
                mod._write_kv_q8,
                gather=mod._gather_kv_q8,
                write_batch=mod._write_kv_batch_q8,
                gather_batch=mod._gather_kv_batch_q8,
                spec_ring_pad=0,
                kv_cache_type="q8_0",
                quantize_q8=mod._quantize_kv_q8,
                max_ctx=65536,
            )
            test_kv = DecodeKV(
                config,
                mod._write_kv_q8,
                gather=mod._gather_kv_q8,
                write_batch=mod._write_kv_batch_q8,
                gather_batch=mod._gather_kv_batch_q8,
                spec_ring_pad=spec_ring_pad,
                kv_cache_type="q8_0",
                quantize_q8=mod._quantize_kv_q8,
                max_ctx=65536,
            )
            # Prefill 1022 tokens (both use HalfKV._quantize_q8)
            k0 = torch.randn((1, 8, 1022, 128), device="cuda", dtype=torch.float32, generator=gen)
            v0 = torch.randn((1, 8, 1022, 128), device="cuda", dtype=torch.float32, generator=gen)
            rk, rv = ref_kv.update(k0, v0, layer)
            tk, tv = test_kv.update(k0, v0, layer)
            assert torch.equal(rk, tk) and torch.equal(rv, tv)
            assert tk.dtype == torch.uint8 and tk.shape == (1, 8, 1022, 136)

            # Switch test_kv to decode slots and cross SWA wrap (1022 -> 1030)
            test_kv.enabled = True
            step_sizes = (1, 1, 1, 1, 1, 1) if spec_ring_pad == 0 else (4, 4)
            for n_tok in step_sizes:
                kt = torch.randn((1, 8, n_tok, 128), device="cuda", dtype=torch.float32, generator=gen)
                vt = torch.randn((1, 8, n_tok, 128), device="cuda", dtype=torch.float32, generator=gen)
                rk, rv = ref_kv.update(kt, vt, layer)
                tk, tv = test_kv.update(kt, vt, layer)
                vis = rk.shape[-2]
                assert torch.equal(tk[..., :vis, :], rk), f"K mismatch pad={spec_ring_pad} layer={layer}"
                assert torch.equal(tv[..., :vis, :], rv), f"V mismatch pad={spec_ring_pad} layer={layer}"
                if tk.shape[-2] > vis:
                    assert torch.count_nonzero(tk[..., vis:, :]) == 0
                    assert torch.count_nonzero(tv[..., vis:, :]) == 0

            # CUDA graph replay across additional wrapped tokens
            pos = torch.zeros(1, dtype=torch.int64, device="cuda")
            n_g = 1 if spec_ring_pad == 0 else 4
            kg = torch.randn((1, 8, n_g, 128), device="cuda", dtype=torch.float32, generator=gen)
            vg = torch.randn((1, 8, n_g, 128), device="cuda", dtype=torch.float32, generator=gen)
            g = torch.cuda.CUDAGraph()
            test_kv.graph_position = pos
            with torch.cuda.graph(g):
                gk, gv = test_kv.update(kg, vg, layer)
            test_kv.graph_position = None
            for _ in range(3):
                seen = test_kv.layers[layer].get_seq_length()
                kg.normal_(generator=gen)
                vg.normal_(generator=gen)
                pos.fill_(seen)
                g.replay()
                test_kv.advance_slot(layer, seen, n_g)
                rk, rv = ref_kv.update(kg, vg, layer)
                vis = rk.shape[-2]
                assert torch.equal(gk[..., :vis, :], rk), f"Graph K mismatch pad={spec_ring_pad} layer={layer}"
                assert torch.equal(gv[..., :vis, :], rv), f"Graph V mismatch pad={spec_ring_pad} layer={layer}"

            # Materialize back to prefill DynamicCache tensors and verify exact match!
            test_kv.materialize_to_prefill()
            assert torch.equal(test_kv.layers[layer].keys, ref_kv.layers[layer].keys)
            assert torch.equal(test_kv.layers[layer].values, ref_kv.layers[layer].values)
            assert test_kv.layers[layer].get_seq_length() == ref_kv.layers[layer].get_seq_length()

    # 3. Stage 1B Far/Near O(1)-mask Q8_0 Flash Attention vs exact FP32 reference
    from types import SimpleNamespace

    from inference_engine.packed_attention import far_near_attention

    h_q, h_kv, head_dim = 24, 8, 128
    tokens, pos0, visible, extent = 512, 3072, 3584, 1024
    scale = head_dim**-0.5
    q_fn = torch.randn((1, h_q, tokens, head_dim), device="cuda", dtype=torch.float32, generator=gen)
    k_fp = torch.randn((1, h_kv, visible, head_dim), device="cuda", dtype=torch.float32, generator=gen)
    v_fp = torch.randn((1, h_kv, visible, head_dim), device="cuda", dtype=torch.float32, generator=gen)
    row_bytes = (head_dim // 32) * 34
    k_q8 = torch.empty((1, h_kv, visible, row_bytes), device="cuda", dtype=torch.uint8)
    v_q8 = torch.empty((1, h_kv, visible, row_bytes), device="cuda", dtype=torch.uint8)
    s_cur = torch.cuda.current_stream().cuda_stream
    mod._quantize_kv_q8(k_fp.data_ptr(), k_q8.data_ptr(), head_dim, h_kv, visible, s_cur)
    mod._quantize_kv_q8(v_fp.data_ptr(), v_q8.data_ptr(), head_dim, h_kv, visible, s_cur)
    logits_fn = torch.randn((1, h_q, tokens, extent), device="cuda", dtype=torch.float32, generator=gen) * 0.5
    sinks_fn = torch.randn((1, h_q, tokens, 1), device="cuda", dtype=torch.float32, generator=gen) * 4.0
    pos_ids = torch.arange(pos0, pos0 + tokens, device="cuda", dtype=torch.int64).unsqueeze(0)
    fake_attn = SimpleNamespace(
        num_heads=h_q,
        scaling=scale,
        relative_position_bias=SimpleNamespace(rel_extent=extent),
        prepare_near_bias_batch=mod._prepare_near_bias_batch,
        dequantize_kv_q8_f16=mod._dequantize_kv_q8_f16,
    )
    fake_cache = SimpleNamespace()
    out_fn = far_near_attention(
        fake_attn, q_fn, k_q8, v_q8, logits_fn, sinks_fn, pos_ids, visible, fake_cache
    )
    # Exact FP32 reference using the same Q8_0 dequantized K/V
    kf_ref = torch.empty((1, h_kv, visible, head_dim), device="cuda", dtype=torch.float16)
    vf_ref = torch.empty((1, h_kv, visible, head_dim), device="cuda", dtype=torch.float16)
    mod._dequantize_kv_q8_f16(k_q8.data_ptr(), kf_ref.data_ptr(), head_dim, h_kv, visible, 0, visible, s_cur)
    mod._dequantize_kv_q8_f16(v_q8.data_ptr(), vf_ref.data_ptr(), head_dim, h_kv, visible, 0, visible, s_cur)
    kr = kf_ref.float().repeat_interleave(h_q // h_kv, dim=1)
    vr = vf_ref.float().repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.matmul(q_fn, kr.transpose(-1, -2)) * scale
    q_p = torch.arange(pos0, pos0 + tokens, device="cuda")[:, None]
    k_p = torch.arange(0, visible, device="cuda")[None, :]
    rel = q_p - k_p
    valid = (rel >= 0) & (rel < extent)
    idx = rel.clamp(0, extent - 1).view(1, 1, tokens, visible).expand(1, h_q, tokens, visible)
    bias = torch.where(valid.view(1, 1, tokens, visible), logits_fn.gather(-1, idx), torch.zeros_like(scores))
    scores = (scores + bias).masked_fill(rel.view(1, 1, tokens, visible) < 0, float("-inf"))
    probs = torch.softmax(torch.cat([scores, sinks_fn], dim=-1), dim=-1)[..., :-1]
    out_ref = torch.matmul(probs, vr).transpose(1, 2)
    fn_err = (out_fn.float() - out_ref).abs()
    assert float(fn_err.max().item()) < 5e-3, f"Far/Near max diff too large: {fn_err.max().item()}"
    assert float(fn_err.mean().item()) < 5e-4, f"Far/Near mean diff too large: {fn_err.mean().item()}"


def _kv_cache_bytes(cache) -> int:
    total = 0
    if hasattr(cache, "slots") and cache.slots:
        for slot in cache.slots.values():
            total += slot.keys.numel() * slot.keys.element_size()
            total += slot.values.numel() * slot.values.element_size()
    else:
        for layer in cache.layers:
            if getattr(layer, "is_initialized", False) and layer.keys is not None:
                total += layer.keys.numel() * layer.keys.element_size()
                total += layer.values.numel() * layer.values.element_size()
    return total


def _dspark_kv_bytes(drafter) -> int:
    if drafter is None:
        return 0
    total = 0
    for k, v in zip(drafter.k_cache, drafter.v_cache, strict=True):
        if k is not None:
            total += k.numel() * k.element_size()
        if v is not None:
            total += v.numel() * v.element_size()
    return total


def _load_longbench_tokens(rt, target_len: int) -> list[int]:
    lb_path = ROOT / "data/prefill/longbench_v2_prefill.jsonl"
    if lb_path.is_file():
        recs = [json.loads(line) for line in lb_path.read_text().splitlines() if line.strip()]
        toks: list[int] = []
        for rec in sorted(recs, key=lambda r: -r.get("target_tokens", 0)):
            toks.extend(rt.prompt_tokens(rec["context"]))
            if len(toks) >= target_len:
                return toks[:target_len]
    base = rt.prompt_tokens("The quick brown fox jumps over the lazy dog. " * 200)
    out: list[int] = []
    while len(out) < target_len:
        out.extend(base)
    return out[:target_len]


def _kl_div_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    log_p = torch.log_softmax(p_logits.float(), dim=-1)
    log_q = torch.log_softmax(q_logits.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum().item())


def _run_f16_phase(out_path: Path):
    from inference_engine.runtime import Runtime

    rt = Runtime(
        expert_cache_mib=5500,
        spec_draft=3,
        prefix_cache_mib=0,
        kv_cache_type="f16",
    )
    try:
        short_toks = rt.prompt_tokens("Compute 37 * 41 and show your reasoning step by step.")
        toks_4k = _load_longbench_tokens(rt, 4096)
        toks_8k = _load_longbench_tokens(rt, 8192)
        toks_16k = _load_longbench_tokens(rt, 16384)

        # Warmup (discarded)
        rt.forward.reset()
        rt.prefill(short_toks, chat=False)

        # Short prompt: prefill + Q=1 decode + N=4 DSpark verify (real drafted tokens!)
        rt.forward.reset()
        rt.prefill(short_toks, chat=False)
        short_pf = rt.forward.last.float().cpu().clone()
        t0_tok = int(short_pf.argmax().item())
        rt.forward.decode([t0_tok])
        rt.drafter.inject(rt.forward.last_feats, len(short_toks))
        short_q1 = rt.forward.last.float().cpu().clone()
        s_anchor = int(short_q1.argmax().item())
        s_draft, _ = rt.drafter.draft(s_anchor, len(short_toks) + 1, 3, temperature=0.0)
        short_verify_seq = [s_anchor, *s_draft]
        short_n4, _ = rt.forward.decode_verify(short_verify_seq)
        short_n4 = short_n4.float().cpu().clone()

        # 4K LongBench-v2: prefill + Q=1 decode + N=4 DSpark verify
        rt.forward.reset()
        torch.cuda.synchronize()
        t0 = perf_counter()
        rt.prefill(toks_4k, chat=False)
        torch.cuda.synchronize()
        pf_4k_ms = (perf_counter() - t0) * 1000.0
        pf_4k_logits = rt.forward.last.float().cpu().clone()
        kv_4k_bytes = _kv_cache_bytes(rt.forward.cache)
        dspark_4k_bytes = _dspark_kv_bytes(rt.drafter)
        tok4k_0 = int(pf_4k_logits.argmax().item())
        rt.forward.decode([tok4k_0])
        rt.drafter.inject(rt.forward.last_feats, 4096)
        q1_4k_logits = rt.forward.last.float().cpu().clone()
        anchor_4k = int(q1_4k_logits.argmax().item())
        draft_4k, _ = rt.drafter.draft(anchor_4k, 4097, 3, temperature=0.0)
        verify_4k_seq = [anchor_4k, *draft_4k]
        n4_4k_logits, _ = rt.forward.decode_verify(verify_4k_seq)
        n4_4k_logits = n4_4k_logits.float().cpu().clone()

        # 8K KV VRAM & prefill timing
        rt.forward.reset()
        torch.cuda.synchronize()
        t0 = perf_counter()
        rt.prefill(toks_8k, chat=False)
        torch.cuda.synchronize()
        pf_8k_ms = (perf_counter() - t0) * 1000.0
        kv_8k_bytes = _kv_cache_bytes(rt.forward.cache)
        dspark_8k_bytes = _dspark_kv_bytes(rt.drafter)

        torch.save(
            {
                "short_toks": short_toks,
                "toks_4k": toks_4k,
                "toks_8k": toks_8k,
                "toks_16k": toks_16k,
                "t0_tok": t0_tok,
                "short_verify_seq": short_verify_seq,
                "short_pf": short_pf,
                "short_q1": short_q1,
                "short_n4": short_n4,
                "tok4k_0": tok4k_0,
                "verify_4k_seq": verify_4k_seq,
                "pf_4k_logits": pf_4k_logits,
                "q1_4k_logits": q1_4k_logits,
                "n4_4k_logits": n4_4k_logits,
                "kv_4k_bytes": kv_4k_bytes,
                "dspark_4k_bytes": dspark_4k_bytes,
                "kv_8k_bytes": kv_8k_bytes,
                "dspark_8k_bytes": dspark_8k_bytes,
                "pf_4k_ms": pf_4k_ms,
                "pf_8k_ms": pf_8k_ms,
            },
            out_path,
        )
    finally:
        rt.forward.reset()
        if rt.drafter is not None:
            rt.drafter.reset()
        del rt
        gc.collect()
        torch.cuda.empty_cache()


def _run_q8_phase(f16_path: Path):
    from inference_engine.runtime import Runtime

    ref = torch.load(f16_path, weights_only=True)
    short_toks = ref["short_toks"]
    toks_4k = ref["toks_4k"]
    toks_8k = ref["toks_8k"]
    toks_16k = ref["toks_16k"]

    rt = Runtime(
        expert_cache_mib=5500,
        spec_draft=3,
        prefix_cache_mib=4096,
        kv_cache_type="q8_0",
    )
    try:
        # Warmup (discarded)
        rt.prefix_cache.clear()
        rt.forward.reset()
        rt.prefill(short_toks, chat=False)

        # 1. Short prompt parity (prefill, Q=1, N=4)
        rt.prefix_cache.clear()
        rt.forward.reset()
        rt.prefill(short_toks, chat=False)
        q8_short_pf = rt.forward.last.float().cpu().clone()
        rt.forward.decode([ref["t0_tok"]])
        q8_short_q1 = rt.forward.last.float().cpu().clone()
        q8_short_n4, _ = rt.forward.decode_verify(ref["short_verify_seq"])
        q8_short_n4 = q8_short_n4.float().cpu().clone()

        print("\n=== Q8_0 vs F16 Logit Parity ===", flush=True)
        for label, r_t, g_t in (
            ("short_pf", ref["short_pf"], q8_short_pf),
            ("short_q1", ref["short_q1"], q8_short_q1),
            ("short_n4[0]", ref["short_n4"][0], q8_short_n4[0]),
            ("short_n4[3]", ref["short_n4"][3], q8_short_n4[3]),
        ):
            cos = float(torch.nn.functional.cosine_similarity(r_t.unsqueeze(0), g_t.unsqueeze(0)).item())
            kl = _kl_div_logits(r_t, g_t)
            max_diff = float((r_t - g_t).abs().max().item())
            top1_match = int(r_t.argmax().item()) == int(g_t.argmax().item())
            print(
                f"  {label:12s}: cos={cos:.6f} kl={kl:.6f} max_diff={max_diff:.4f} top1_match={top1_match}",
                flush=True,
            )
            assert cos > 0.999, f"{label} cosine {cos:.6f} too low"
            assert kl < 0.02, f"{label} KL {kl:.6f} too high"
            assert top1_match, f"{label} top-1 mismatch"

        # 2. 4K LongBench-v2 parity (Q=512 prefill, Q=1 decode, N=4 verify)
        rt.prefix_cache.clear()
        rt.forward.reset()
        torch.cuda.synchronize()
        t0 = perf_counter()
        rt.prefill(toks_4k, chat=False)
        torch.cuda.synchronize()
        q8_4k_ms = (perf_counter() - t0) * 1000.0
        q8_4k_pf = rt.forward.last.float().cpu().clone()
        q8_4k_kv_bytes = _kv_cache_bytes(rt.forward.cache)
        q8_4k_dspark_bytes = _dspark_kv_bytes(rt.drafter)
        rt.forward.decode([ref["tok4k_0"]])
        q8_4k_q1 = rt.forward.last.float().cpu().clone()
        q8_4k_n4, _ = rt.forward.decode_verify(ref["verify_4k_seq"])
        q8_4k_n4 = q8_4k_n4.float().cpu().clone()

        for label, r_t, g_t in (
            ("4k_pf", ref["pf_4k_logits"], q8_4k_pf),
            ("4k_q1", ref["q1_4k_logits"], q8_4k_q1),
            ("4k_n4[0]", ref["n4_4k_logits"][0], q8_4k_n4[0]),
            ("4k_n4[3]", ref["n4_4k_logits"][3], q8_4k_n4[3]),
        ):
            cos = float(torch.nn.functional.cosine_similarity(r_t.unsqueeze(0), g_t.unsqueeze(0)).item())
            kl = _kl_div_logits(r_t, g_t)
            max_diff = float((r_t - g_t).abs().max().item())
            top1_match = int(r_t.argmax().item()) == int(g_t.argmax().item())
            print(
                f"  {label:12s}: cos={cos:.6f} kl={kl:.6f} max_diff={max_diff:.4f} top1_match={top1_match}",
                flush=True,
            )
            assert cos > 0.99, f"{label} cosine {cos:.6f} too low"
            assert kl < 0.15, f"{label} KL {kl:.6f} too high"
            if label in ("4k_pf", "4k_q1"):
                assert top1_match, f"{label} top-1 mismatch"

        # 3. 8K and 16K VRAM & Speed
        rt.prefix_cache.clear()
        rt.forward.reset()
        torch.cuda.synchronize()
        t0 = perf_counter()
        rt.prefill(toks_8k, chat=False)
        torch.cuda.synchronize()
        q8_8k_ms = (perf_counter() - t0) * 1000.0
        q8_8k_kv_bytes = _kv_cache_bytes(rt.forward.cache)
        q8_8k_dspark_bytes = _dspark_kv_bytes(rt.drafter)

        ratio_4k = q8_4k_kv_bytes / ref["kv_4k_bytes"]
        ratio_8k = q8_8k_kv_bytes / ref["kv_8k_bytes"]
        assert 0.50 < ratio_4k < 0.56, f"Expected ~0.53125 KV ratio at 4K, got {ratio_4k:.4f}"
        assert 0.50 < ratio_8k < 0.56, f"Expected ~0.53125 KV ratio at 8K, got {ratio_8k:.4f}"
        assert rt.drafter.k_cache[0].shape[2] == 1040
        assert rt.drafter.k_cache[2].shape[2] == 1040
        assert q8_8k_dspark_bytes == ref["dspark_8k_bytes"]
        assert q8_4k_dspark_bytes == ref["dspark_4k_bytes"]

        rt.prefix_cache.clear()
        rt.forward.reset()
        torch.cuda.synchronize()
        t0 = perf_counter()
        rt.prefill(toks_16k, chat=False)
        torch.cuda.synchronize()
        q8_16k_ms = (perf_counter() - t0) * 1000.0
        q8_16k_kv_bytes = _kv_cache_bytes(rt.forward.cache)
        q8_16k_dspark_bytes = _dspark_kv_bytes(rt.drafter)
        free_16k_mib = torch.cuda.mem_get_info()[0] / (1024 * 1024)
        assert rt.forward.cache.get_seq_length() == 16384
        assert q8_16k_kv_bytes < 400 * 1024 * 1024
        anchor_16k = int(rt.forward.last.argmax().item())
        draft_16k, _ = rt.drafter.draft(anchor_16k, 16384, 3, temperature=0.0)
        assert len(draft_16k) == 3
        v16_logits, _ = rt.forward.decode_verify([anchor_16k, *draft_16k])
        assert torch.isfinite(v16_logits).all()

        mib = 1024 * 1024
        print("=== KV VRAM & Prefill Speed ===", flush=True)
        print(
            f"  4K KV: F16={ref['kv_4k_bytes']/mib:.1f} MiB -> Q8_0={q8_4k_kv_bytes/mib:.1f} MiB "
            f"(-{(1-ratio_4k)*100:.1f}%) | DSpark={q8_4k_dspark_bytes/mib:.1f} MiB | "
            f"prefill F16={ref['pf_4k_ms']:.0f}ms ({4096/(ref['pf_4k_ms']/1000):.1f} tok/s) vs "
            f"Q8_0={q8_4k_ms:.0f}ms ({4096/(q8_4k_ms/1000):.1f} tok/s)",
            flush=True,
        )
        print(
            f"  8K KV: F16={ref['kv_8k_bytes']/mib:.1f} MiB -> Q8_0={q8_8k_kv_bytes/mib:.1f} MiB "
            f"(-{(1-ratio_8k)*100:.1f}%) | DSpark={q8_8k_dspark_bytes/mib:.1f} MiB | "
            f"prefill F16={ref['pf_8k_ms']:.0f}ms ({8192/(ref['pf_8k_ms']/1000):.1f} tok/s) vs "
            f"Q8_0={q8_8k_ms:.0f}ms ({8192/(q8_8k_ms/1000):.1f} tok/s)",
            flush=True,
        )
        print(
            f"  16K KV: Q8_0={q8_16k_kv_bytes/mib:.1f} MiB | DSpark={q8_16k_dspark_bytes/mib:.1f} MiB | "
            f"prefill Q8_0={q8_16k_ms:.0f}ms ({16384/(q8_16k_ms/1000):.1f} tok/s) | free={free_16k_mib:.0f} MiB",
            flush=True,
        )

        # 4. Q8_0 PrefixCache bitwise 0.0 restore parity across SWA wrap (P = 512, 1024, 1280)
        toks_1536 = toks_4k[:1536]
        rt.prefix_cache.clear()
        rt._live_tokens = []
        rt.forward.reset()
        rt.prefill(toks_1536, chat=False)
        cold_logits = rt.forward.last.float().clone()
        cold_f_rnn = rt.drafter.last_f_rnn.float().clone()

        for split_p in (512, 1024, 1280):
            rt.prefix_cache.clear()
            rt._live_tokens = []
            rt.forward.reset()
            rt.drafter.reset()
            if split_p in (512, 1024):
                ref_logits = cold_logits
                ref_f_rnn = cold_f_rnn
            else:
                rt.forward.decode(toks_1536[:512], False)
                rt.drafter.inject(rt.forward.last_feats, 0)
                rt.forward.decode(toks_1536[512:1024], False)
                rt.drafter.inject(rt.forward.last_feats, 512)
                rt.forward.decode(toks_1536[1024:split_p], False)
                rt.drafter.inject(rt.forward.last_feats, 1024)
                rt.forward.decode(toks_1536[split_p:], True)
                rt.drafter.inject(rt.forward.last_feats, split_p)
                ref_logits = rt.forward.last.float().clone()
                ref_f_rnn = rt.drafter.last_f_rnn.float().clone()

            rt.prefix_cache.clear()
            rt.forward.reset()
            rt.prefill(toks_1536[:split_p], chat=False)
            snap = rt.prefix_cache.entries[tuple(toks_1536[:split_p])]
            assert snap.kv_dtype == torch.uint8 and snap.u8_slab is not None

            rt._live_tokens = []
            rt.forward.reset()
            rt.prefill(toks_1536, chat=False, manage_reset=True)
            assert rt._last_prefill_info["source"] == "ram"
            assert rt._last_prefill_info["reused_tokens"] == split_p
            exact_diff = float((rt.forward.last.float() - ref_logits).abs().max().item())
            rnn_diff = float((rt.drafter.last_f_rnn.float() - ref_f_rnn).abs().max().item())
            print(
                f"  PrefixCache Q8_0 P={split_p:4d}: logit_diff={exact_diff:.1f} f_rnn_diff={rnn_diff:.1f} snap={snap.nbytes/mib:.1f} MiB",
                flush=True,
            )
            assert exact_diff == 0.0, f"Q8_0 PrefixCache restore diff={exact_diff} at P={split_p}"
            assert rnn_diff == 0.0, f"Q8_0 DSpark f_rnn restore diff={rnn_diff} at P={split_p}"
    finally:
        rt.forward.reset()
        if rt.drafter is not None:
            rt.drafter.reset()
        del rt
        gc.collect()
        torch.cuda.empty_cache()


def test_q8_kv_cuda_kernels(pytestconfig):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("CUDA kernel test, enable with --gpu-parity")
    subprocess.run([sys.executable, __file__, "--kernels-only"], cwd=ROOT, check=True)


def test_q8_vs_f16_gpu_parity_and_vram(pytestconfig):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("Pass --gpu-parity to run full-checkpoint Q8_0 KV parity and VRAM tests")

    with tempfile.TemporaryDirectory() as tmp:
        ref_path = Path(tmp) / "f16_ref.pt"
        subprocess.run(
            [sys.executable, __file__, "--phase-f16", str(ref_path)],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [sys.executable, __file__, "--phase-q8", str(ref_path)],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    if "--kernels-only" in sys.argv:
        _run_kernel_checks()
    elif "--phase-f16" in sys.argv:
        _run_f16_phase(Path(sys.argv[sys.argv.index("--phase-f16") + 1]))
    elif "--phase-q8" in sys.argv:
        _run_q8_phase(Path(sys.argv[sys.argv.index("--phase-q8") + 1]))
