"""Unit and GPU parity tests for ClusterKV (Local 1K + VRAM LRU + Cold Summaries)."""

from __future__ import annotations

import gc
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch

from inference_engine.cluster_kv import ClusterKVConfig, LayerClusterKV

ROOT = Path(__file__).resolve().parents[1]


def _load_inkling():
    spec = spec_from_file_location("_inkling", ROOT / "build/_inkling.so")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _exact_attention(q, k_all, v_all, logits, sinks, pos0, scale, extent):
    t = q.shape[2]
    vis = k_all.shape[2]
    h_q, h_kv = q.shape[1], k_all.shape[1]
    device = q.device
    kr = k_all.float().repeat_interleave(h_q // h_kv, dim=1)
    vr = v_all.float().repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.matmul(q.float(), kr.transpose(-1, -2)) * scale
    qp = torch.arange(pos0, pos0 + t, device=device)[:, None]
    kp = torch.arange(0, vis, device=device)[None, :]
    rel = qp - kp
    valid = (rel >= 0) & (rel < extent)
    idx = rel.clamp(0, extent - 1).view(1, 1, t, vis).expand(1, h_q, t, vis)
    bias = torch.where(valid.view(1, 1, t, vis), logits.gather(-1, idx), torch.zeros_like(scores))
    scores = (scores + bias).masked_fill(rel.view(1, 1, t, vis) < 0, float("-inf"))
    probs = torch.softmax(torch.cat([scores, sinks.float()], dim=-1), dim=-1)[..., :-1]
    return torch.matmul(probs, vr).transpose(1, 2)


def test_cluster_kv_exact_limit_rollback_and_merge(pytestconfig):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("CUDA ClusterKV test, enable with --gpu-parity")

    gen = torch.Generator(device="cuda").manual_seed(123)
    device = torch.device("cuda")
    h_q, h_kv, head_dim, extent = 24, 8, 128, 1024
    scale = head_dim**-0.5

    # 1. Exact limit (pull ALL clusters -> must match exact dense FP32 attention across T=1, T=4 & rollback)
    seen0 = 2048
    k_pf = torch.randn((1, h_kv, seen0, head_dim), device=device, dtype=torch.float16, generator=gen)
    v_pf = torch.randn((1, h_kv, seen0, head_dim), device=device, dtype=torch.float16, generator=gen)
    cfg_all = ClusterKVConfig(
        local_window=1024,
        target_cluster_size=32,
        max_cluster_size=64,
        max_clusters=256,
        lru_slots=256,
        top_k_tokens=100000,
    )
    lckv = LayerClusterKV(5, h_kv, head_dim, cfg_all, device)
    lckv.build_from_prefill(k_pf, v_pf)

    k_hist, v_hist = k_pf.clone(), v_pf.clone()
    pos = seen0
    for step in range(16):
        t = 4 if step in (4, 10) else 1
        q = torch.randn((1, h_q, t, head_dim), device=device, dtype=torch.float32, generator=gen)
        kn = torch.randn((1, h_kv, t, head_dim), device=device, dtype=torch.float32, generator=gen)
        vn = torch.randn((1, h_kv, t, head_dim), device=device, dtype=torch.float32, generator=gen)
        logits = torch.randn((1, h_q, t, extent), device=device, dtype=torch.float32, generator=gen) * 0.5
        sinks = torch.randn((1, h_q, t, 1), device=device, dtype=torch.float32, generator=gen) * 2.0

        lckv.append_local(kn, vn, pos)
        out_c = lckv.attend(q, logits, sinks, pos, scale, extent)
        k_try = torch.cat([k_hist, kn.half()], dim=2)
        v_try = torch.cat([v_hist, vn.half()], dim=2)
        out_ref = _exact_attention(q, k_try, v_try, logits, sinks, pos, scale, extent)
        err = float((out_c.float() - out_ref).abs().max().item())
        assert err < 1e-3, f"Exact-limit ClusterKV error {err} at step={step}, T={t}"

        if step == 4:
            lckv.rollback_to(pos + 2)
            k_hist = torch.cat([k_hist, kn[:, :, :2, :].half()], dim=2)
            v_hist = torch.cat([v_hist, vn[:, :, :2, :].half()], dim=2)
            pos += 2
        else:
            k_hist, v_hist = k_try, v_try
            pos += t

    # 2. Cold-pair merging enforces hard O(1) C_max ceiling during online inserts
    cfg_merge = ClusterKVConfig(
        local_window=64,
        target_cluster_size=8,
        max_cluster_size=16,
        max_clusters=16,
        lru_slots=4,
        top_k_tokens=16,
        novelty_cos_threshold=0.99,
        evict_batch=1,
    )
    lm = LayerClusterKV(5, h_kv, head_dim, cfg_merge, device)
    lm.build_from_prefill(
        torch.randn((1, h_kv, 192, head_dim), device=device, dtype=torch.float16, generator=gen),
        torch.randn((1, h_kv, 192, head_dim), device=device, dtype=torch.float16, generator=gen),
    )
    for i in range(192, 232):
        lm.append_local(
            torch.randn((1, h_kv, 1, head_dim), device=device, dtype=torch.float32, generator=gen),
            torch.randn((1, h_kv, 1, head_dim), device=device, dtype=torch.float32, generator=gen),
            i,
        )
        q = torch.randn((1, h_q, 1, head_dim), device=device, dtype=torch.float32, generator=gen)
        out = lm.attend(
            q,
            torch.zeros((1, h_q, 1, extent), device=device),
            torch.zeros((1, h_q, 1, 1), device=device),
            i,
            scale,
            extent,
        )
        assert torch.isfinite(out).all()
    assert lm.stats["merges"] > 0
    assert max(lm.c_active) <= cfg_merge.max_clusters
    del lckv, lm, k_pf, v_pf, k_hist, v_hist
    gc.collect()
    torch.cuda.empty_cache()


def test_cluster_attend_f16_cuda_parity(pytestconfig):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("CUDA ClusterKV kernel test, enable with --gpu-parity")

    mod = _load_inkling()
    assert hasattr(mod, "_cluster_attend_f16")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(77)
    h_q, h_kv, head_dim, extent = 24, 8, 128, 1024
    scale = head_dim**-0.5

    for use_cold in (True, False):
        cfg = ClusterKVConfig(
            local_window=1024,
            target_cluster_size=32,
            max_cluster_size=64,
            max_clusters=512,
            lru_slots=64,
            top_k_tokens=512,
            use_cold_summary=use_cold,
        )
        ctx_len = 4096
        k_pf = torch.randn((1, h_kv, ctx_len, head_dim), device=device, dtype=torch.float16, generator=gen) * 0.5
        v_pf = torch.randn((1, h_kv, ctx_len, head_dim), device=device, dtype=torch.float16, generator=gen) * 0.5
        l_pt = LayerClusterKV(
            5, h_kv, head_dim, cfg, device,
            quantize_q8=mod._quantize_kv_q8,
            dequantize_q8_f16=mod._dequantize_kv_q8_f16,
            cluster_attend_f16=None,
        )
        l_pt.build_from_prefill(k_pf, v_pf)

        l_cu = LayerClusterKV(
            5, h_kv, head_dim, cfg, device,
            quantize_q8=mod._quantize_kv_q8,
            dequantize_q8_f16=mod._dequantize_kv_q8_f16,
            cluster_attend_f16=mod._cluster_attend_f16,
        )
        l_cu.build_from_prefill(k_pf, v_pf)
        # Align exact initial cluster tables between PyTorch and CUDA instances
        l_cu.local_k.copy_(l_pt.local_k)
        l_cu.local_v.copy_(l_pt.local_v)
        l_cu.local_start_abs = l_pt.local_start_abs
        l_cu.k_centroid.copy_(l_pt.k_centroid)
        l_cu.v_centroid.copy_(l_pt.v_centroid)
        l_cu.counts.copy_(l_pt.counts)
        l_cu.log_counts.copy_(l_pt.log_counts)
        l_cu.radii.copy_(l_pt.radii)
        l_cu.host_k.copy_(l_pt.host_k)
        l_cu.host_v.copy_(l_pt.host_v)
        l_cu.counts_cpu = [list(r) for r in l_pt.counts_cpu]
        l_cu.c_active = list(l_pt.c_active)

        for tokens in (1, 4):
            pos0 = ctx_len
            kn = torch.randn((1, h_kv, tokens, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.5
            vn = torch.randn((1, h_kv, tokens, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.5
            l_pt.append_local(kn, vn, pos0)
            l_cu.append_local(kn, vn, pos0)
            q = torch.randn((1, h_q, tokens, head_dim), device=device, dtype=torch.float32, generator=gen)
            logits = torch.randn((1, h_q, tokens, extent), device=device, dtype=torch.float32, generator=gen) * 0.3
            sinks = torch.randn((1, h_q, tokens, 1), device=device, dtype=torch.float32, generator=gen) * 0.5

            out_pt = l_pt.attend(q, logits, sinks, pos0, scale, extent)
            out_cu = l_cu.attend(q, logits, sinks, pos0, scale, extent)
            assert out_pt.shape == out_cu.shape
            err = float((out_pt - out_cu).abs().max().item())
            assert err < 5e-4, f"CUDA ClusterKV mismatch (cold={use_cold}, T={tokens}): {err}"
            l_pt.rollback_to(ctx_len)
            l_cu.rollback_to(ctx_len)
        del l_pt, l_cu, k_pf, v_pf
    gc.collect()
    torch.cuda.empty_cache()


def test_host_stream_prefill_exact_fp32_parity(pytestconfig):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("CUDA HostStreamPrefill test, enable with --gpu-parity")

    from types import SimpleNamespace

    from inference_engine.host_prefill_kv import HostStreamPrefillManager

    mod = _load_inkling()
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(99)
    h_q, h_kv, head_dim, extent = 24, 8, 128, 1024
    scale = head_dim**-0.5
    row_bytes = (head_dim // 32) * 34

    attn = SimpleNamespace(
        num_heads=h_q,
        scaling=scale,
        relative_position_bias=SimpleNamespace(rel_extent=extent),
        dequantize_kv_q8_f16=mod._dequantize_kv_q8_f16,
        prepare_near_bias_batch=mod._prepare_near_bias_batch,
    )
    cache = SimpleNamespace()
    mgr = HostStreamPrefillManager(max_ctx=16384)
    # Exercise two layers sharing copy_stream + stage_k/stage_v across 10 chunks (5,120 tokens)
    hls = [mgr.get_or_create(li, h_kv, head_dim, device) for li in (5, 11)]
    k_hists = [[], []]
    v_hists = [[], []]
    stream_ptr = torch.cuda.current_stream(device).cuda_stream

    chunk = 512
    for ci in range(10):
        pos0 = ci * chunk
        pos_ids = torch.arange(pos0, pos0 + chunk, device=device).unsqueeze(0)
        for idx, hl in enumerate(hls):
            q = torch.randn((1, h_q, chunk, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.4
            k = torch.randn((1, h_kv, chunk, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.4
            v = torch.randn((1, h_kv, chunk, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.4
            logits = torch.randn((1, h_q, chunk, extent), device=device, dtype=torch.float32, generator=gen) * 0.2
            sinks = torch.randn((1, h_q, chunk, 1), device=device, dtype=torch.float32, generator=gen) * 0.5

            kq = torch.empty((1, h_kv, chunk, row_bytes), dtype=torch.uint8, device=device)
            vq = torch.empty((1, h_kv, chunk, row_bytes), dtype=torch.uint8, device=device)
            mod._quantize_kv_q8(k.data_ptr(), kq.data_ptr(), head_dim, h_kv, chunk, stream_ptr)
            mod._quantize_kv_q8(v.data_ptr(), vq.data_ptr(), head_dim, h_kv, chunk, stream_ptr)

            # Dequantized reference matching exact Q8_0 representation
            kd = torch.empty((1, h_kv, chunk, head_dim), dtype=torch.float16, device=device)
            vd = torch.empty((1, h_kv, chunk, head_dim), dtype=torch.float16, device=device)
            mod._dequantize_kv_q8_f16(kq.data_ptr(), kd.data_ptr(), head_dim, h_kv, chunk, 0, chunk, stream_ptr)
            mod._dequantize_kv_q8_f16(vq.data_ptr(), vd.data_ptr(), head_dim, h_kv, chunk, 0, chunk, stream_ptr)
            k_hists[idx].append(kd)
            v_hists[idx].append(vd)

            hl.append_q8(kq, vq)
            out_host = mgr.far_near_attention(attn, hl, q, logits, sinks, pos_ids, cache)
            if ci in (0, 4, 9):
                out_ref = _exact_attention(
                    q, torch.cat(k_hists[idx], dim=2), torch.cat(v_hists[idx], dim=2),
                    logits, sinks, pos0, scale, extent,
                )
                err = float((out_host.float() - out_ref).abs().max().item())
                assert err < 2e-3, f"HostStreamPrefill error {err} at layer={hl.layer_idx}, chunk={ci}"

    # Verify build_from_host_prefill builds ClusterKV & releases Host prefill archive cleanly
    cfg = ClusterKVConfig(top_k_tokens=1024, target_cluster_size=32, max_cluster_size=64)
    lckv = LayerClusterKV(
        5, h_kv, head_dim, cfg, device,
        quantize_q8=mod._quantize_kv_q8,
        dequantize_q8_f16=mod._dequantize_kv_q8_f16,
        cluster_attend_f16=mod._cluster_attend_f16,
    )
    lckv.build_from_host_prefill(hls[0])
    assert hls[0].host_k is None and hls[0].near_k is None
    assert lckv.seen == 5120 and sum(lckv.c_active) > 0
    mgr.reset()
    del lckv, hls, k_hists, v_hists, mgr, cache
    gc.collect()
    torch.cuda.empty_cache()
