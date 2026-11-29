"""Step 2: Distilled Tuned Lens (Forward-KL) for mid-depth lossless speculative early-rejection.

Stage 1 (26B model loaded):
  - Collects ~40K on-policy completion tokens via fast prefill from
    `schneewolflabs/Inkling2-compact-thinking-SFT` (strictly excluding any AIME strings)
    plus a small held-out validation split from `validation.jsonl`.
  - Taps intermediate hidden states at 5 natural depths:
      v5  (12.5%, end of pre-loop)
      v18 (37.5%, end of loop pass 1)
      v23 (47.9%, mid loop pass 2)
      v30 (62.5%, end of loop pass 2)
      v41 (85.4%, end of loop pass 3)
    alongside final post-norm state h_v48 and exact top-64 teacher probabilities.
  - Collects 16 held-out non-AIME N=8 temp=1.0 DSpark speculative rollouts (~350-450 steps)
    recording exact (h_v5..h_v41, h_v48), draft probs q_i, cum_q, inv_ppl, and Leviathan
    accept/reject decisions.
  - Extracts exact dequantized lm_head [200058, 2304] BF16 + final_norm weight, then frees
    the 26B model.

Stage 2 (only lm_head + adapters on GPU):
  - Trains two residual Tuned Lens families per depth with exact 200,058-vocab Forward KL
    KL(p_final || p_mid) + MSE alignment:
      (a) Affine residual:  h_hat = final_norm(h_d + W(RMSNorm(h_d)))
      (b) Low-rank MLP:     h_hat = final_norm(h_d + W2(SiLU(W1(RMSNorm(h_d)))))  (r=512)

Stage 3 (held-out speculative evaluation):
  - Evaluates validation Forward KL & top-1 agreement with layer 48 vs zero-shot logit lens.
  - Evaluates held-out rejection ROC-AUC, false-rejection rate (APF impact), true-rejection
    recall, and hardware-calibrated APF-vs-tok/s frontier under 100% lossless Rule A
    (both standalone on N=8 and stacked on top of Step 1's {4, 8} cum_q >= 0.65 gate)
    at 6.5 GiB and 4.5 GiB.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn

from inference_engine.dspark import (
    DSPARK_HEAD_DIM,
    DSPARK_HEADS,
    DSPARK_KV_HEADS,
    DSPARK_SOFTCAP,
    DSPARK_SWA_PATTERN,
    DSPARK_SWA_WINDOW,
    DSPARK_VOCAB,
    _rms_norm,
)
from inference_engine.runtime import Runtime

# True end-of-block AttnRes-aggregated checkpoints (using frozen model.final_input(block_states, out)):
#   5  = end of pre-loop (layers[5] out, 12.5% depth)
#   17 = end of loop pass 1 (layers[17] out, off=0, 37.5% depth)
#   29 = end of loop pass 2 (layers[17] out, off=18, 62.5% depth)
#   41 = end of loop pass 3 (layers[17] out, off=30, 87.5% depth)
#   44 = mid post-loop (layers[20] out, off=0, 93.7% depth)
DEPTHS = (5, 17, 29, 41, 44)
# Fraction of target verify latency remaining AFTER each depth (weighted for fat Q5_K/Q8_0 post-loop layers 42..47)
REMAINING_FRAC = {5: 0.88, 17: 0.65, 29: 0.40, 41: 0.18, 44: 0.09}

# Unseen non-AIME prompts for held-out N=8 speculative rollout evaluation (diverse math/code/prose)
EVAL_PROMPTS = [
    "Prove that sqrt(3) is irrational and explain each step clearly.",
    "Write a Python function to compute the longest increasing subsequence in O(n log n) time and trace it on [3, 1, 5, 2, 6, 4, 9].",
    "Explain how TCP congestion control transitions between slow start, congestion avoidance, and fast recovery.",
    "Find all positive integers n such that n^2 + 3n + 1 is divisible by n + 1, with a short proof.",
    "Implement a lock-free ring buffer in C++17 using std::atomic with acquire/release ordering.",
    "Summarize the biochemical difference between aerobic respiration and lactic acid fermentation in muscle cells.",
    "Solve the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0 = 1, a_1 = 4, and verify for n = 2, 3, 4.",
    "Explain why B+ trees are preferred over red-black trees for on-disk database indexes.",
    "Write a short Python script using dynamic programming to solve the 0/1 knapsack problem and reconstruct the chosen items.",
    "Derive the closed form of sum_{k=1}^n k * 2^k using perturbation or differentiation.",
    "Describe how garbage collection with generational copying works and why the weak generational hypothesis matters.",
    "Compute the eigenvalues and eigenvectors of the 2x2 matrix [[4, 2], [1, 3]] step by step.",
]


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties with average rank
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_sft_rows(split_file: str, max_rows: int) -> list[dict]:
    repo = "schneewolflabs/Inkling2-compact-thinking-SFT"
    path = hf_hub_download(repo, split_file, repo_type="dataset")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            blob = (
                (row.get("prompt") or "")
                + " "
                + (row.get("reasoning") or "")
                + " "
                + (row.get("response") or "")
            ).lower()
            if "aime" in blob:
                continue
            out.append(row)
            if len(out) >= max_rows:
                break
    return out


def install_extra_taps(model, taps: dict):
    """Capture true AttnRes-aggregated end-of-block states via frozen final_input(block_states, out).

    Note: In Inkling2LoopTextModel, each loop pass resets hidden_states to pre-loop h_6 and passes
    prior pass info via `messages`. Tapping the *output* of layers[17] at offsets (0, 18, 30) and
    aggregating with `block_states` via `final_input` gives the exact full representation at the end
    of Pass 1 (v17), Pass 2 (v29), and Pass 3 (v41), plus end of pre-loop (layers[5], v5) and
    mid post-loop (layers[20], v44).
    """
    final_input = model.model.final_input
    lens_taps: dict[int, torch.Tensor] = {}

    def wrap_out(layer_idx: int, offset_to_depth: dict[int, int]):
        layer = model.model.layers[layer_idx]
        orig = layer.forward

        def wrapped(hidden_states, block_states, *args, **kwargs):
            out = orig(hidden_states, block_states, *args, **kwargs)
            off = kwargs.get("cache_offset", 0)
            depth = offset_to_depth.get(off)
            if depth is not None:
                agg = final_input(block_states, out)[0]
                lens_taps[depth] = agg[0]
            return out

        layer.forward = wrapped

    wrap_out(5, {0: 5})
    wrap_out(17, {0: 17, 18: 29, 30: 41})
    wrap_out(20, {0: 44})
    return lens_taps


def softcap_logits(raw_logits: torch.Tensor) -> torch.Tensor:
    return torch.tanh(raw_logits * (1.0 / DSPARK_SOFTCAP)) * DSPARK_SOFTCAP


def extract_lm_head_bf16(lm_head, dim: int = 2304) -> torch.Tensor:
    """Extract exact dequantized lm_head weights [DSPARK_VOCAB, dim] in BF16 via batched identity calls."""
    cols = []
    chunk = 32
    with torch.inference_mode():
        for start in range(0, dim, chunk):
            end = min(dim, start + chunk)
            eye = torch.zeros((end - start, dim), dtype=torch.float32, device="cuda")
            eye[torch.arange(end - start, device="cuda"), torch.arange(start, end, device="cuda")] = 1.0
            out = lm_head(eye)[:, :DSPARK_VOCAB]  # [chunk, V]
            cols.append(out.T.to(torch.bfloat16).cpu())  # [V, chunk] on CPU while 26B model is loaded
    return torch.cat(cols, dim=1).contiguous()  # [V, dim] on CPU


def collect_prefill_split(
    rt: Runtime,
    lens_taps: dict[int, torch.Tensor],
    rows: list[dict],
    target_tokens: int,
    max_seq: int = 512,
    topk: int = 64,
    label: str = "train",
) -> dict[str, torch.Tensor]:
    lm_head = rt.forward.model.lm_head
    tok_think = rt.forward.tokenize("<|content_thinking|>", True)
    tok_text = rt.forward.tokenize("<|content_text|>", True)

    h_lists = {d: [] for d in DEPTHS}
    h48_list = []
    top_ids_list = []
    top_probs_list = []
    total_tok = 0
    t0 = time.perf_counter()

    for idx, row in enumerate(rows):
        if total_tok >= target_tokens:
            break
        prompt = row.get("prompt") or ""
        reasoning = row.get("reasoning") or ""
        response = row.get("response") or ""
        effort = row.get("effort") or "low"
        if effort not in ("none", "low", "medium", "high"):
            effort = "medium"

        p_toks = rt.prompt_tokens(prompt, effort=effort)
        c_toks = []
        if reasoning:
            c_toks += tok_think + rt.forward.tokenize(reasoning, False)
        if response:
            c_toks += tok_text + rt.forward.tokenize(response, False)
        if len(c_toks) < 16:
            continue

        seq = (p_toks + c_toks)[:max_seq]
        comp_start = max(0, len(p_toks) - 1)
        if len(seq) - comp_start < 16:
            continue

        rt.forward.reset()
        # Feed in 64-token prefill chunks (matching Flash Attention prefill microbatch size)
        # and harvest taps on completion positions after every chunk!
        with torch.inference_mode():
            for chunk_start in range(0, len(seq), 64):
                chunk = seq[chunk_start : chunk_start + 64]
                rt.forward.decode(chunk, want_logits=False)
                chunk_end = chunk_start + len(chunk)
                if chunk_end <= comp_start:
                    continue
                local_lo = max(0, comp_start - chunk_start)
                sl = slice(local_lo, len(chunk))
                h48 = rt.forward.dspark_taps[48][sl].float()  # [L, 2304]
                n_comp = h48.shape[0]
                if n_comp == 0:
                    continue
                for d in DEPTHS:
                    h_lists[d].append(lens_taps[d][sl].to(torch.float16).cpu())
                h48_list.append(h48.to(torch.float16).cpu())

                ids_chunks, prob_chunks = [], []
                for cs in range(0, n_comp, 16):
                    lg = softcap_logits(lm_head(h48[cs : cs + 16])[:, :DSPARK_VOCAB].float())
                    probs = F.softmax(lg, dim=-1)
                    tp, ti = torch.topk(probs, k=topk, dim=-1)
                    ids_chunks.append(ti.to(torch.int32).cpu())
                    prob_chunks.append(tp.to(torch.float16).cpu())
                top_ids_list.append(torch.cat(ids_chunks, dim=0))
                top_probs_list.append(torch.cat(prob_chunks, dim=0))
                total_tok += n_comp
                if total_tok >= target_tokens:
                    break

        if (idx + 1) % 25 == 0 or total_tok >= target_tokens:
            dt = time.perf_counter() - t0
            print(
                f"  [{label}] {idx + 1} seqs, {total_tok}/{target_tokens} completion toks ({total_tok / max(1e-6, dt):.0f} tok/s)",
                flush=True,
            )

    out = {f"h_{d}": torch.cat(h_lists[d], dim=0)[:target_tokens] for d in DEPTHS}
    out["h_48"] = torch.cat(h48_list, dim=0)[:target_tokens]
    out["top_ids"] = torch.cat(top_ids_list, dim=0)[:target_tokens]
    out["top_probs"] = torch.cat(top_probs_list, dim=0)[:target_tokens]
    return out


def draft_n8_with_stats(drafter, anchor: int, pos0: int):
    """Run exact DSpark N=8 (7 draft tokens) at temp=1.0 and return tokens, probs, inv_ppl, max_p, cum_q."""
    n_draft = 7
    block_len = 8
    anchor_emb = drafter._anchor_embed(anchor)
    inp = torch.cat([anchor_emb, drafter.mask_embd[:n_draft]], dim=0)
    scale = 1.0 / math.sqrt(DSPARK_HEAD_DIM)
    for il, lw in enumerate(drafter.layer_weights):
        h = _rms_norm(inp, lw["attn_norm"])
        q = drafter._q8_proj(lw["attn_q"], h).view(block_len, DSPARK_HEADS, DSPARK_HEAD_DIM)
        k_blk = drafter._q8_proj(lw["attn_k"], h).view(block_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
        v_blk = drafter._q8_proj(lw["attn_v"], h).view(block_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
        q = _rms_norm(q, lw["attn_q_norm"])
        k_blk = _rms_norm(k_blk, lw["attn_k_norm"])
        q = drafter._apply_rope_neox(q, pos0)
        k_blk = drafter._apply_rope_neox(k_blk, pos0)
        ctx_start = max(0, pos0 - (DSPARK_SWA_WINDOW - 1)) if DSPARK_SWA_PATTERN[il] else 0
        k_ctx = drafter.k_cache[il][:, :, ctx_start:pos0, :]
        v_ctx = drafter.v_cache[il][:, :, ctx_start:pos0, :]
        k_all = torch.cat([k_ctx, k_blk.transpose(0, 1).unsqueeze(0).half()], dim=2)
        v_all = torch.cat([v_ctx, v_blk.transpose(0, 1).unsqueeze(0).half()], dim=2)
        q_half = q.transpose(0, 1).unsqueeze(0).half()
        attn = F.scaled_dot_product_attention(
            q_half, k_all, v_all, attn_mask=None, is_causal=False, scale=scale, enable_gqa=True
        )
        attn_flat = attn[0].transpose(0, 1).reshape(block_len, DSPARK_HEADS * DSPARK_HEAD_DIM).float()
        ffn_inp = inp + drafter._q8_proj(lw["attn_output"], attn_flat)
        h2 = _rms_norm(ffn_inp, lw["ffn_norm"])
        gate = drafter._q8_proj(lw["ffn_gate"], h2)
        up = drafter._q8_proj(lw["ffn_up"], h2)
        inp = ffn_inp + drafter._q8_proj(lw["ffn_down"], F.silu(gate) * up)

    hidden = _rms_norm(inp, drafter.output_norm)
    draft_hidden = hidden[1:]
    base = drafter.lm_head(draft_hidden)[:, :DSPARK_VOCAB]

    prev = anchor
    state = torch.zeros(drafter.markov_w1_cpu.shape[1], device="cuda", dtype=torch.float32)
    f_rnn = drafter.last_f_rnn
    toks, probs_list, max_ps, inv_ppls, q_toks = [], [], [], [], []
    for i in range(n_draft):
        w1_prev = drafter.markov_w1_cpu[prev].to(device="cuda", dtype=torch.float32)
        joint_in = torch.cat([state, w1_prev, draft_hidden[i], f_rnn], dim=0)
        joint = F.linear(joint_in.bfloat16(), drafter.joint_proj_w).float() + drafter.joint_proj_b
        g_raw, c_raw, m_raw = joint.chunk(3, dim=0)
        state = torch.sigmoid(g_raw) * state + (1.0 - torch.sigmoid(g_raw)) * torch.tanh(c_raw)
        bias = drafter._q8_proj("dspark.markov_w2.weight", torch.tanh(m_raw).unsqueeze(0))[0] + drafter.markov_w2_b
        logits = softcap_logits(base[i] + bias)
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * F.log_softmax(logits, dim=-1)).sum().item()
        tok = int(torch.multinomial(probs, 1).item())
        toks.append(tok)
        probs_list.append(probs)
        max_ps.append(probs.max().item())
        inv_ppls.append(math.exp(-ent))
        q_toks.append(probs[tok].item())
        prev = tok
    return toks, probs_list, max_ps, inv_ppls, q_toks


def collect_spec_eval(
    rt: Runtime, lens_taps: dict[int, torch.Tensor], steps_per_prompt: int = 32
) -> list[dict]:
    """Collect held-out N=8 temp=1.0 speculative rollout steps with exact intermediate hidden states."""
    torch.manual_seed(1234)
    records = []
    t0 = time.perf_counter()
    for pi, prompt in enumerate(EVAL_PROMPTS):
        toks = rt.prompt_tokens(prompt)
        rt.drafter.reset()
        rt.forward.reset()
        rt.prefill(toks)
        anchor = rt.forward.sample(1.0)
        pos0 = len(toks)
        for _ in range(steps_per_prompt):
            if pos0 + 8 > 4096 or rt.forward.is_end(anchor):
                break
            with torch.inference_mode():
                d_toks, d_probs, max_ps, inv_ppls, q_toks = draft_n8_with_stats(rt.drafter, anchor, pos0)
                v_logits, v_feats = rt.forward.decode_verify([anchor, *d_toks])
                # Taps [0..6] predict draft tokens d_toks[0..6]!
                taps_cpu = {d: lens_taps[d][:7].to(torch.float16).cpu() for d in DEPTHS}
                h48_cpu = rt.forward.dspark_taps[48][:7].to(torch.float16).cpu()

                p_toks = []
                acc_flags = []
                accepted = 0
                bonus = None
                for i in range(7):
                    p = F.softmax(v_logits[i].float(), dim=-1)
                    q = d_probs[i]
                    dt = d_toks[i]
                    p_dt = p[dt].item()
                    q_dt = q[dt].item()
                    p_toks.append(p_dt)
                    u = torch.rand((), device=p.device).item()
                    ok = q_dt > 0.0 and u * q_dt <= p_dt
                    acc_flags.append(ok)
                    if bonus is None:
                        if ok:
                            accepted += 1
                        else:
                            diff = (p - q).clamp_min(0.0)
                            s = diff.sum().item()
                            dist = diff / s if s > 0.0 else p
                            bonus = int(torch.multinomial(dist, 1).item())
                if bonus is None:
                    p = F.softmax(v_logits[7].float(), dim=-1)
                    bonus = int(torch.multinomial(p, 1).item())

                n_keep = accepted + 1
                rt.forward.rollback_to(pos0 + n_keep, accepted, 8)
                rt.drafter.inject(v_feats[:n_keep], pos0)

            # True prefix acceptance: slots 0..accepted-1 accepted, slot `accepted` rejected (if < 7)
            cum_q3 = q_toks[0] * q_toks[1] * q_toks[2] * max_ps[3]
            records.append(
                {
                    "prompt_idx": pi,
                    "d_toks": d_toks,
                    "max_ps": max_ps,
                    "inv_ppls": inv_ppls,
                    "q_toks": q_toks,
                    "p_toks": p_toks,
                    "acc_flags": acc_flags,
                    "accepted": accepted,
                    "cum_q3": cum_q3,
                    "taps": taps_cpu,
                    "h48": h48_cpu,
                }
            )
            anchor = bonus
            pos0 += n_keep
    dt = time.perf_counter() - t0
    avg_acc = np.mean([r["accepted"] for r in records])
    print(
        f"  [spec-eval] collected {len(records)} N=8 steps across {len(EVAL_PROMPTS)} prompts in {dt:.1f}s "
        f"(mean accepted={avg_acc:.2f}, tok/fwd={1 + avg_acc:.2f})",
        flush=True,
    )
    return records


class AffineTunedLens(nn.Module):
    def __init__(self, dim: int = 2304):
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(dim))
        self.proj = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.norm_w
        return x + self.proj(xn)


class MLPTunedLens(nn.Module):
    def __init__(self, dim: int = 2304, rank: int = 512):
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(dim))
        self.w1 = nn.Linear(dim, rank, bias=True)
        self.w2 = nn.Linear(rank, dim, bias=True)
        nn.init.kaiming_uniform_(self.w1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.norm_w
        return x + self.w2(F.silu(self.w1(xn)))


def apply_final_norm(h: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
    return h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm_w


def eval_kl_and_top1(
    lens: nn.Module | None,
    h_d: torch.Tensor,
    top_ids: torch.Tensor,
    top_probs: torch.Tensor,
    w_lm_bf16: torch.Tensor,
    norm_w: torch.Tensor,
    batch_size: int = 256,
) -> tuple[float, float]:
    """Compute exact 200,058-vocab Forward KL (cross-entropy - teacher entropy) and top-1 match."""
    n = h_d.shape[0]
    tot_kl = 0.0
    tot_top1 = 0
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            x = h_d[s:e].to(device="cuda", dtype=torch.float32)
            ids = top_ids[s:e].to(device="cuda", dtype=torch.int64)
            tp = top_probs[s:e].to(device="cuda", dtype=torch.float32)
            # Normalize top-K teacher probs slightly so KL >= 0 cleanly
            tp_sum = tp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            tp_n = tp / tp_sum

            h_out = x if lens is None else lens(x)
            h_norm = apply_final_norm(h_out, norm_w)
            raw = F.linear(h_norm.to(torch.bfloat16), w_lm_bf16).float()
            logits = softcap_logits(raw)
            log_p = F.log_softmax(logits, dim=-1)
            gathered_lp = log_p.gather(-1, ids)
            teacher_ent = -(tp_n * tp_n.clamp_min(1e-12).log()).sum(dim=-1)
            ce = -(tp_n * gathered_lp).sum(dim=-1)
            tot_kl += (ce - teacher_ent).sum().item()
            pred_top1 = logits.argmax(dim=-1)
            tot_top1 += (pred_top1 == ids[:, 0]).sum().item()
    return tot_kl / n, tot_top1 / n


def train_one_lens(
    kind: str,
    depth: int,
    train_data: dict[str, torch.Tensor],
    val_data: dict[str, torch.Tensor],
    w_lm_bf16: torch.Tensor,
    norm_w: torch.Tensor,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 2e-3,
) -> tuple[nn.Module, dict]:
    lens: nn.Module = AffineTunedLens(2304) if kind == "affine" else MLPTunedLens(2304, rank=512)
    lens = lens.cuda()
    opt = torch.optim.AdamW(lens.parameters(), lr=lr, weight_decay=1e-2)
    h_tr = train_data[f"h_{depth}"]
    h48_tr = train_data["h_48"]
    ids_tr = train_data["top_ids"]
    tp_tr = train_data["top_probs"]
    n = h_tr.shape[0]
    steps_per_ep = max(1, (n + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)

    t0 = time.perf_counter()
    for ep in range(epochs):
        lens.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            x = h_tr[idx].to(device="cuda", dtype=torch.float32)
            y48 = h48_tr[idx].to(device="cuda", dtype=torch.float32)
            ids = ids_tr[idx].to(device="cuda", dtype=torch.int64)
            tp = tp_tr[idx].to(device="cuda", dtype=torch.float32)
            tp_n = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            h_out = lens(x)
            h_norm = apply_final_norm(h_out, norm_w)
            raw = F.linear(h_norm.to(torch.bfloat16), w_lm_bf16).float()
            logits = softcap_logits(raw)
            log_p = F.log_softmax(logits, dim=-1)
            ce = -(tp_n * log_p.gather(-1, ids)).sum(dim=-1).mean()
            mse = F.mse_loss(h_norm, y48)
            loss = ce + 0.25 * mse

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lens.parameters(), 2.0)
            opt.step()
            sched.step()

    lens.eval()
    val_kl, val_top1 = eval_kl_and_top1(
        lens, val_data[f"h_{depth}"], val_data["top_ids"], val_data["top_probs"], w_lm_bf16, norm_w
    )
    dt = time.perf_counter() - t0
    return lens, {"val_kl_nats": round(val_kl, 4), "val_top1_agree": round(val_top1, 4), "train_s": round(dt, 1)}


def score_spec_eval(
    lens: nn.Module | None,
    depth: int,
    records: list[dict],
    w_lm_bf16: torch.Tensor,
    norm_w: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Return p_mid[step, slot] and ratio[step, slot] = min(1, p_mid(x_k) / q(x_k)) across all N=8 steps."""
    n_steps = len(records)
    h_all = torch.stack([r["taps"][depth] for r in records], dim=0).view(n_steps * 7, 2304)
    tok_all = torch.tensor([r["d_toks"] for r in records], dtype=torch.int64).view(n_steps * 7)
    p_mid = np.zeros(n_steps * 7, dtype=np.float32)

    with torch.inference_mode():
        for s in range(0, n_steps * 7, 256):
            e = min(n_steps * 7, s + 256)
            x = h_all[s:e].to(device="cuda", dtype=torch.float32)
            tids = tok_all[s:e].to(device="cuda")
            h_out = x if lens is None else lens(x)
            h_norm = apply_final_norm(h_out, norm_w)
            logits = softcap_logits(F.linear(h_norm.to(torch.bfloat16), w_lm_bf16).float())
            probs = F.softmax(logits, dim=-1)
            p_mid[s:e] = probs.gather(-1, tids.unsqueeze(-1)).squeeze(-1).cpu().numpy()

    p_mid = p_mid.reshape(n_steps, 7)
    q_arr = np.array([r["q_toks"] for r in records], dtype=np.float32)
    ratio = np.minimum(1.0, p_mid / np.maximum(q_arr, 1e-8))
    return p_mid, ratio


def simulate_rule_a_frontier(
    records: list[dict],
    ratio: np.ndarray,
    depth: int,
    step_ms: dict[int, float],
    draft_ms_4: float,
    draft_ms_8: float,
    cum_q_thr: float = 0.65,
) -> dict:
    """Evaluate 100% lossless Rule A mid-depth trimming (keep through x_k, drop x_{k+1}..x_N).

    Compares:
      - Fixed sd=3 (N=4)
      - Fixed sd=7 (N=8)
      - Step 1 {4, 8} cum_q >= 0.65 (no mid-depth trimming)
      - Standalone N=8 + Rule A mid-depth trim (trim to N=4 if any slot k in 0..2 has ratio < thr)
      - Stacked {4, 8} cum_q >= 0.65 + Rule A mid-depth trim on the N=8 steps (trim N=8 -> N=4 or N=2)
    """
    rem = REMAINING_FRAC[depth]
    pre = 1.0 - rem

    # Baselines on exact same trajectories
    acc_all = np.array([r["accepted"] for r in records], dtype=np.int64)
    cum_q3 = np.array([r["cum_q3"] for r in records], dtype=np.float64)

    # Fixed sd=3 (N=4): caps accepted at 3
    apf_sd3 = float(np.mean(1 + np.minimum(acc_all, 3)))
    tps_sd3 = apf_sd3 / ((draft_ms_4 + step_ms[4]) / 1000.0)

    # Fixed sd=7 (N=8)
    apf_sd7 = float(np.mean(1 + acc_all))
    tps_sd7 = apf_sd7 / ((draft_ms_8 + step_ms[8]) / 1000.0)

    # Step 1: {4, 8} cum_q >= cum_q_thr (no mid-depth trimming)
    is_n8 = cum_q3 >= cum_q_thr
    s1_toks = np.where(is_n8, 1 + acc_all, 1 + np.minimum(acc_all, 3))
    s1_ms = np.where(is_n8, draft_ms_8 + step_ms[8], (draft_ms_8 - 0.5) + step_ms[4])
    apf_s1 = float(np.mean(s1_toks))
    tps_s1 = float(np.sum(s1_toks) / (np.sum(s1_ms) / 1000.0))

    # Sweep Rule A threshold on BOTH standalone N=8 and stacked {4, 8}
    # Under lossless Rule A, if slot k (0-indexed in draft_tokens) triggers rejection:
    # we MUST keep through x_k (so block length after trim is at least k + 2 tokens: anchor + x_0..x_k).
    # Bucketing to supported verify sizes {2, 4, 8}:
    #   - If k == 0 triggers: keep [anchor, x_0] -> N_after = 2 (caps accepted at 1)
    #   - If k in {1, 2} triggers: keep [anchor, x_0..x_2] -> N_after = 4 (caps accepted at 3)
    #   - Otherwise keep N_after = 8 (no trim).
    best_standalone = {"tps": tps_sd7, "thr": 0.0, "apf": apf_sd7, "apf_drop": 0.0, "trim_frac": 0.0, "false_rej_rate": 0.0}
    best_stacked = {"tps": tps_s1, "thr": 0.0, "apf": apf_s1, "apf_drop": 0.0, "trim_frac": 0.0, "false_rej_rate": 0.0}
    frontier = []

    for thr in (0.001, 0.003, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60):
        # Standalone N=8
        n_after = np.full(len(records), 8, dtype=np.int64)
        for i in range(len(records)):
            if ratio[i, 0] < thr:
                n_after[i] = 2
            elif min(ratio[i, 1], ratio[i, 2]) < thr:
                n_after[i] = 4
        max_acc = n_after - 1
        eff_acc = np.minimum(acc_all, max_acc)
        # False rejection: trimmed tokens that would have been accepted!
        lost_toks = np.maximum(0, acc_all - max_acc)
        apf_st = float(np.mean(1 + eff_acc))
        ms_st = draft_ms_8 + pre * step_ms[8] + rem * np.vectorize(step_ms.get)(n_after) + 0.15  # +0.15ms lens overhead
        tps_st = float(np.sum(1 + eff_acc) / (np.sum(ms_st) / 1000.0))
        trim_f = float(np.mean(n_after < 8))
        fr_rate = float(np.sum(lost_toks) / max(1, np.sum(acc_all)))

        # Stacked on top of Step 1 {4, 8} cum_q:
        # Only trim the steps that Step 1 expanded to N=8 (or also N=4 -> N=2 if k==0)
        stk_n_after = np.where(is_n8, n_after, np.where(ratio[:, 0] < thr, 2, 4))
        stk_max_acc = stk_n_after - 1
        stk_eff_acc = np.minimum(acc_all, stk_max_acc)
        stk_lost = np.maximum(0, np.where(is_n8, acc_all, np.minimum(acc_all, 3)) - stk_max_acc)
        stk_pre_ms = np.where(is_n8, pre * step_ms[8], pre * step_ms[4])
        stk_rem_ms = rem * np.vectorize(step_ms.get)(stk_n_after)
        stk_draft_ms = np.where(is_n8, draft_ms_8, draft_ms_8 - 0.5)
        stk_ms = stk_draft_ms + stk_pre_ms + stk_rem_ms + 0.15
        apf_stk = float(np.mean(1 + stk_eff_acc))
        tps_stk = float(np.sum(1 + stk_eff_acc) / (np.sum(stk_ms) / 1000.0))
        stk_trim_f = float(np.mean(stk_n_after < np.where(is_n8, 8, 4)))
        stk_fr = float(np.sum(stk_lost) / max(1, np.sum(s1_toks - 1)))

        frontier.append(
            {
                "thr": thr,
                "standalone_tps": round(tps_st, 2),
                "standalone_apf": round(apf_st, 3),
                "standalone_trim_frac": round(trim_f, 3),
                "standalone_lost_acc_frac": round(fr_rate, 3),
                "stacked_tps": round(tps_stk, 2),
                "stacked_apf": round(apf_stk, 3),
                "stacked_trim_frac": round(stk_trim_f, 3),
                "stacked_lost_acc_frac": round(stk_fr, 3),
            }
        )
        if tps_st > best_standalone["tps"]:
            best_standalone = {
                "tps": round(tps_st, 2),
                "thr": thr,
                "apf": round(apf_st, 3),
                "apf_drop": round(apf_sd7 - apf_st, 3),
                "trim_frac": round(trim_f, 3),
                "false_rej_rate": round(fr_rate, 3),
            }
        if tps_stk > best_stacked["tps"]:
            best_stacked = {
                "tps": round(tps_stk, 2),
                "thr": thr,
                "apf": round(apf_stk, 3),
                "apf_drop": round(apf_s1 - apf_stk, 3),
                "trim_frac": round(stk_trim_f, 3),
                "false_rej_rate": round(stk_fr, 3),
            }

    return {
        "baselines": {
            "fixed_sd3_tps": round(tps_sd3, 2),
            "fixed_sd3_apf": round(apf_sd3, 3),
            "fixed_sd7_tps": round(tps_sd7, 2),
            "fixed_sd7_apf": round(apf_sd7, 3),
            "step1_48_tps": round(tps_s1, 2),
            "step1_48_apf": round(apf_s1, 3),
            "step1_n8_frac": round(float(np.mean(is_n8)), 3),
        },
        "best_standalone": best_standalone,
        "best_stacked": best_stacked,
        "frontier": frontier,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-tokens", type=int, default=30000)
    parser.add_argument("--val-tokens", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--eval-steps-per-prompt", type=int, default=32)
    parser.add_argument("--cache-path", type=str, default="/tmp/tuned_lens_stage1_attnres.pt")
    args = parser.parse_args()

    cache_file = Path(args.cache_path)
    if cache_file.exists():
        print(f"=== Loading cached Stage 1 data from {cache_file} ===", flush=True)
        blob = torch.load(cache_file, map_location="cpu", weights_only=False)
        train_data = blob["train_data"]
        val_data = blob["val_data"]
        spec_records = blob["spec_records"]
        w_lm_bf16 = blob["w_lm_bf16"].cuda()
        norm_w = blob["norm_w"].cuda()
    else:
        print("=== Stage 1: Loading Inkling-2-Mini & collecting AttnRes end-of-block hidden states + N=8 rollouts ===", flush=True)
        rt = Runtime(decode_path="native-moe", spec_draft=7, spec_conf=0.0, expert_cache_mib=5500)
        lens_taps = install_extra_taps(rt.forward.model, rt.forward.dspark_taps)

        train_rows = load_sft_rows("train.jsonl", max_rows=300)
        val_rows = load_sft_rows("validation.jsonl", max_rows=60)
        print(f"Loaded {len(train_rows)} train rows and {len(val_rows)} val rows (zero AIME mentions)", flush=True)

        train_data = collect_prefill_split(rt, lens_taps, train_rows, args.train_tokens, label="train")
        val_data = collect_prefill_split(rt, lens_taps, val_rows, args.val_tokens, label="val")
        spec_records = collect_spec_eval(rt, lens_taps, steps_per_prompt=args.eval_steps_per_prompt)

        print("Extracting exact BF16 lm_head [200058, 2304] and final_norm weight...", flush=True)
        w_lm_bf16_cpu = extract_lm_head_bf16(rt.forward.model.lm_head)
        norm_w_cpu = rt.forward.model.model.norm.weight.detach().float().cpu().clone()

        del rt
        gc.collect()
        torch.cuda.empty_cache()
        torch.save(
            {
                "train_data": train_data,
                "val_data": val_data,
                "spec_records": spec_records,
                "w_lm_bf16": w_lm_bf16_cpu,
                "norm_w": norm_w_cpu,
            },
            cache_file,
        )
        print(f"Saved Stage 1 cache to {cache_file}", flush=True)
        w_lm_bf16 = w_lm_bf16_cpu.cuda()
        norm_w = norm_w_cpu.cuda()
    print(f"Ready for Stage 2. Free VRAM: {torch.cuda.mem_get_info()[0] / 1048576:.0f} MiB", flush=True)

    # Labels on held-out N=8 speculative rollouts:
    # Slot-level rejection label: 1 = rejected by target, 0 = accepted (restricted to reachable prefix slots!)
    reach_mask = np.zeros((len(spec_records), 7), dtype=bool)
    y_rej = np.zeros((len(spec_records), 7), dtype=np.int64)
    q_max_arr = np.array([r["max_ps"] for r in spec_records], dtype=np.float32)
    inv_ppl_arr = np.array([r["inv_ppls"] for r in spec_records], dtype=np.float32)
    q_tok_arr = np.array([r["q_toks"] for r in spec_records], dtype=np.float32)
    for i, r in enumerate(spec_records):
        acc = r["accepted"]
        for k in range(min(7, acc + 1)):
            reach_mask[i, k] = True
            y_rej[i, k] = 0 if k < acc else 1

    # Depth-0 DSpark baselines on exact same reachable slots
    d0_inv_ppl_auc = roc_auc(y_rej[reach_mask], -inv_ppl_arr[reach_mask])
    d0_max_p_auc = roc_auc(y_rej[reach_mask], -q_max_arr[reach_mask])
    d0_q_tok_auc = roc_auc(y_rej[reach_mask], -q_tok_arr[reach_mask])
    # Also on ONLY high-confidence DSpark slots (q_tok >= 0.70, i.e. DSpark's "confident mistakes"!)
    conf_mask = reach_mask & (q_tok_arr >= 0.70)
    print(
        f"\nDepth-0 DSpark Rejection ROC-AUC (reachable={int(reach_mask.sum())}, rej_rate={y_rej[reach_mask].mean():.3f}): "
        f"inv_ppl={d0_inv_ppl_auc:.4f}, max_p={d0_max_p_auc:.4f}, q_tok={d0_q_tok_auc:.4f}",
        flush=True,
    )
    print(
        f"High-confidence DSpark subset (q_tok>=0.70: n={int(conf_mask.sum())}, rej_rate={y_rej[conf_mask].mean():.3f})",
        flush=True,
    )

    # Calibrated real RTX 3080 grouped-MoE verify latencies (ms/step) from our live runs:
    # 6.5 GiB: N=2 ~ 39.5 ms, N=4 ~ 47.3 ms, N=8 ~ 60.6 ms (d4=4.43, d8=6.12)
    # 4.5 GiB: N=2 ~ 47.0 ms, N=4 ~ 62.8 ms, N=8 ~ 89.5 ms (d4=4.48, d8=6.23)
    hw_65 = {2: 39.5, 4: 47.3, 8: 60.6}
    hw_45 = {2: 47.0, 4: 62.8, 8: 89.5}

    print("\n=== Stage 2 & 3: Zero-Shot vs Forward-KL Tuned Lens (Affine & Rank-512 MLP) ===", flush=True)
    report = {
        "train_tokens": int(train_data["h_48"].shape[0]),
        "val_tokens": int(val_data["h_48"].shape[0]),
        "eval_steps": len(spec_records),
        "eval_reachable_slots": int(reach_mask.sum()),
        "depth0_baselines": {
            "inv_ppl_auc": round(d0_inv_ppl_auc, 4),
            "max_p_auc": round(d0_max_p_auc, 4),
            "q_tok_auc": round(d0_q_tok_auc, 4),
            "conf_subset_n": int(conf_mask.sum()),
            "conf_subset_rej_rate": round(float(y_rej[conf_mask].mean()), 4),
        },
        "depths": {},
    }

    for depth in DEPTHS:
        z_kl, z_top1 = eval_kl_and_top1(
            None, val_data[f"h_{depth}"], val_data["top_ids"], val_data["top_probs"], w_lm_bf16, norm_w
        )
        _, z_ratio = score_spec_eval(None, depth, spec_records, w_lm_bf16, norm_w)
        z_auc = roc_auc(y_rej[reach_mask], -z_ratio[reach_mask])
        z_conf_auc = roc_auc(y_rej[conf_mask], -z_ratio[conf_mask])

        aff_lens, aff_meta = train_one_lens("affine", depth, train_data, val_data, w_lm_bf16, norm_w, epochs=args.epochs)
        _, aff_ratio = score_spec_eval(aff_lens, depth, spec_records, w_lm_bf16, norm_w)
        aff_auc = roc_auc(y_rej[reach_mask], -aff_ratio[reach_mask])
        aff_conf_auc = roc_auc(y_rej[conf_mask], -aff_ratio[conf_mask])

        mlp_lens, mlp_meta = train_one_lens("mlp", depth, train_data, val_data, w_lm_bf16, norm_w, epochs=args.epochs)
        _, mlp_ratio = score_spec_eval(mlp_lens, depth, spec_records, w_lm_bf16, norm_w)
        mlp_auc = roc_auc(y_rej[reach_mask], -mlp_ratio[reach_mask])
        mlp_conf_auc = roc_auc(y_rej[conf_mask], -mlp_ratio[conf_mask])

        # Use the better of affine / mlp for the Rule A APF-vs-tok/s frontier
        best_ratio = mlp_ratio if mlp_auc >= aff_auc else aff_ratio
        best_kind = "mlp" if mlp_auc >= aff_auc else "affine"
        sim_65 = simulate_rule_a_frontier(spec_records, best_ratio, depth, hw_65, 4.43, 6.12)
        sim_45 = simulate_rule_a_frontier(spec_records, best_ratio, depth, hw_45, 4.48, 6.23)

        print(
            f"\nDepth v{depth:02d} (rem={REMAINING_FRAC[depth]*100:4.0f}%):\n"
            f"  Zero-Shot : val_KL={z_kl:6.3f} | top1={z_top1:5.3f} | rej_AUC={z_auc:.4f} | conf_mistake_AUC={z_conf_auc:.4f}\n"
            f"  Affine TL : val_KL={aff_meta['val_kl_nats']:6.3f} | top1={aff_meta['val_top1_agree']:5.3f} | rej_AUC={aff_auc:.4f} | conf_mistake_AUC={aff_conf_auc:.4f} ({aff_meta['train_s']}s)\n"
            f"  MLP512 TL : val_KL={mlp_meta['val_kl_nats']:6.3f} | top1={mlp_meta['val_top1_agree']:5.3f} | rej_AUC={mlp_auc:.4f} | conf_mistake_AUC={mlp_conf_auc:.4f} ({mlp_meta['train_s']}s)\n"
            f"  6.5GiB ({best_kind}): sd3={sim_65['baselines']['fixed_sd3_tps']} | sd7={sim_65['baselines']['fixed_sd7_tps']} | "
            f"step1={{4,8}}={sim_65['baselines']['step1_48_tps']} | +TL_standalone={sim_65['best_standalone']['tps']} (thr={sim_65['best_standalone']['thr']}, apf_drop={sim_65['best_standalone']['apf_drop']}) | "
            f"+TL_stacked={sim_65['best_stacked']['tps']} (thr={sim_65['best_stacked']['thr']}, apf_drop={sim_65['best_stacked']['apf_drop']})\n"
            f"  4.5GiB ({best_kind}): sd3={sim_45['baselines']['fixed_sd3_tps']} | sd7={sim_45['baselines']['fixed_sd7_tps']} | "
            f"step1={{4,8}}={sim_45['baselines']['step1_48_tps']} | +TL_standalone={sim_45['best_standalone']['tps']} (thr={sim_45['best_standalone']['thr']}, apf_drop={sim_45['best_standalone']['apf_drop']}) | "
            f"+TL_stacked={sim_45['best_stacked']['tps']} (thr={sim_45['best_stacked']['thr']}, apf_drop={sim_45['best_stacked']['apf_drop']})",
            flush=True,
        )

        report["depths"][f"v{depth}"] = {
            "remaining_frac": REMAINING_FRAC[depth],
            "zero_shot": {"val_kl_nats": round(z_kl, 4), "val_top1_agree": round(z_top1, 4), "rej_auc": round(z_auc, 4), "conf_mistake_auc": round(z_conf_auc, 4)},
            "affine": {**aff_meta, "rej_auc": round(aff_auc, 4), "conf_mistake_auc": round(aff_conf_auc, 4)},
            "mlp512": {**mlp_meta, "rej_auc": round(mlp_auc, 4), "conf_mistake_auc": round(mlp_conf_auc, 4)},
            "best_kind": best_kind,
            "sim_6500mib": sim_65,
            "sim_4500mib": sim_45,
        }
        del aff_lens, mlp_lens
        torch.cuda.empty_cache()

    out_path = Path("experiment_results/profiling/tuned-lens-feasibility.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full Step 2 report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
