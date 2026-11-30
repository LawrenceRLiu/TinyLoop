"""Unit and GPU parity tests for ClusterKV (Local 1K + VRAM LRU + Cold Summaries)."""

from __future__ import annotations

import pytest
import torch

from inference_engine.cluster_kv import ClusterKVConfig, LayerClusterKV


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
