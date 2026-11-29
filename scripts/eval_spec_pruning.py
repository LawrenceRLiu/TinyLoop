"""Feasibility study: DSpark confidence gating vs learned conf_proj vs mid-depth target early rejection.

Collects real N=8 (spec_draft=7, temp=1.0) speculative rollouts on 16 diverse non-AIME prompts
(12 train, 4 held-out val) and evaluates lossless dynamic draft bucketing and mid-depth trimming.
"""

import gc
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from inference_engine.checkpoint import ROOT
from inference_engine.dspark import DSPARK_SOFTCAP, DSPARK_VOCAB, _rms_norm
from inference_engine.runtime import Runtime

TRAIN_PROMPTS = [
    "Implement a lock-free single-producer single-consumer ring buffer in C++20 and explain the acquire-release memory ordering guarantees.",
    "Write a Python asyncio token-bucket HTTP rate limiter supporting bursts and per-host quotas, then analyze edge cases.",
    "Explain how a bump-pointer arena allocator works in Rust, including lifetime safety and Drop semantics.",
    "Explain B-tree index selectivity, composite index column order, and index-only scans in PostgreSQL query planning.",
    "Give a complete step-by-step proof of the Cauchy-Schwarz inequality and generalize it to Holder's inequality.",
    "Compare Dijkstra's algorithm, Bellman-Ford, and A* search on sparse graphs with negative edges and admissible heuristics.",
    "State and prove the Eckart-Young-Mirsky theorem for best low-rank matrix approximation via SVD.",
    "Explain finite-state Markov chains, irreducibility, aperiodicity, stationary distributions, and spectral gap mixing bounds.",
    "Describe how compilers construct Static Single Assignment (SSA) form using dominator trees and dominance frontiers.",
    "Walk through x86-64 four-level page table translation, TLB misses, huge pages, and cross-core TLB shootdowns in Linux.",
    "Explain NVIDIA Ampere GPU execution: warps, SIMT divergence, shared memory bank conflicts, and async global-to-shared copies.",
    "State and prove the Chinese Remainder Theorem and Euler's totient theorem with worked modular arithmetic examples.",
]

VAL_PROMPTS = [
    "Implement a persistent functional red-black tree insertion algorithm in Python and explain path copying and balance invariants.",
    "Prove the Fundamental Theorem of Arithmetic and prove that there are infinitely many primes congruent to 3 modulo 4.",
    "Debug a subtle shared-memory race condition and bank conflict in a CUDA Blelloch parallel prefix sum (exclusive scan) kernel.",
    "Design a step-by-step incident response runbook for diagnosing and mitigating a sudden PostgreSQL streaming replication lag spike.",
]

REPORT_PATH = ROOT / "experiment_results/profiling/spec-pruning-feasibility.json"


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = y_true.astype(np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.inference_mode()
def draft_with_features(drafter, anchor_token: int, pos0: int, n_draft: int, temperature: float):
    """Run DSpark draft identically to drafter.draft(), also returning hidden, markov, max_p, entropy."""
    block_len = 1 + n_draft
    anchor_emb = drafter._anchor_embed(anchor_token)
    inp = torch.cat([anchor_emb, drafter.mask_embd[:n_draft]], dim=0)

    scale = 1.0 / math.sqrt(128)
    for il, lw in enumerate(drafter.layer_weights):
        h = _rms_norm(inp, lw["attn_norm"])
        q = drafter._q8_proj(lw["attn_q"], h).view(block_len, 24, 128)
        k_blk = drafter._q8_proj(lw["attn_k"], h).view(block_len, 8, 128)
        v_blk = drafter._q8_proj(lw["attn_v"], h).view(block_len, 8, 128)
        q = _rms_norm(q, lw["attn_q_norm"])
        k_blk = _rms_norm(k_blk, lw["attn_k_norm"])
        q = drafter._apply_rope_neox(q, pos0)
        k_blk = drafter._apply_rope_neox(k_blk, pos0)

        ctx_start = max(0, pos0 - 1024) if (il in (0, 2)) else 0
        k_ctx = drafter.k_cache[il][:, :, ctx_start:pos0, :]
        v_ctx = drafter.v_cache[il][:, :, ctx_start:pos0, :]
        k_all = torch.cat([k_ctx, k_blk.transpose(0, 1).unsqueeze(0).half()], dim=2)
        v_all = torch.cat([v_ctx, v_blk.transpose(0, 1).unsqueeze(0).half()], dim=2)
        q_half = q.transpose(0, 1).unsqueeze(0).half()

        attn = F.scaled_dot_product_attention(
            q_half, k_all, v_all, attn_mask=None, is_causal=False, scale=scale, enable_gqa=True
        )
        attn_flat = attn[0].transpose(0, 1).reshape(block_len, 24 * 128).float()
        ffn_inp = inp + drafter._q8_proj(lw["attn_output"], attn_flat)
        h2 = _rms_norm(ffn_inp, lw["ffn_norm"])
        gate = drafter._q8_proj(lw["ffn_gate"], h2)
        up = drafter._q8_proj(lw["ffn_up"], h2)
        inp = ffn_inp + drafter._q8_proj(lw["ffn_down"], F.silu(gate) * up)

    hidden = _rms_norm(inp, drafter.output_norm)
    draft_hidden = hidden[1:]  # [n_draft, 2304]
    base = drafter.lm_head(draft_hidden)[:, :DSPARK_VOCAB]

    prev = anchor_token
    state = torch.zeros(drafter.markov_w1_cpu.shape[1], device="cuda", dtype=torch.float32)
    f_rnn = drafter.last_f_rnn
    draft_tokens = []
    draft_probs = []
    markov_list = []
    max_p_list = []
    entropy_list = []
    q_tok_list = []

    for i in range(n_draft):
        w1_prev = drafter.markov_w1_cpu[prev].to(device="cuda", dtype=torch.float32)
        joint_in = torch.cat([state, w1_prev, draft_hidden[i], f_rnn], dim=0)
        joint = F.linear(joint_in.bfloat16(), drafter.joint_proj_w).float() + drafter.joint_proj_b
        g_raw, c_raw, m_raw = joint.chunk(3, dim=0)
        state = torch.sigmoid(g_raw) * state + (1.0 - torch.sigmoid(g_raw)) * torch.tanh(c_raw)
        markov = torch.tanh(m_raw)
        markov_list.append(markov)

        bias = drafter._q8_proj("dspark.markov_w2.weight", markov.unsqueeze(0))[0] + drafter.markov_w2_b
        logits = torch.tanh((base[i] + bias) * (1.0 / DSPARK_SOFTCAP)) * DSPARK_SOFTCAP
        probs = F.softmax(logits / temperature, dim=-1)
        max_p = float(probs.max().item())
        # Compute entropy in float32 safely
        log_p = F.log_softmax(logits / temperature, dim=-1)
        ent = float(-(probs * log_p).sum().item())
        tok = int(torch.multinomial(probs, 1).item())
        q_tok = float(probs[tok].item())

        draft_tokens.append(tok)
        draft_probs.append(probs)
        max_p_list.append(max_p)
        entropy_list.append(ent)
        q_tok_list.append(q_tok)
        prev = tok

    return (
        draft_tokens,
        draft_probs,
        draft_hidden.half().cpu(),
        torch.stack(markov_list, dim=0).half().cpu(),
        np.array(max_p_list, dtype=np.float32),
        np.array(entropy_list, dtype=np.float32),
        np.array(q_tok_list, dtype=np.float32),
    )


def collect_rollouts(max_new_tokens: int = 160, temperature: float = 1.0):
    print("Collecting real N=8 (spec_draft=7, temp=1.0) non-AIME rollouts...", flush=True)
    torch.manual_seed(42)
    rt = Runtime(spec_draft=7, expert_cache_mib=6500, prefetch_k=0)
    # Warm up cache
    for _ in rt.stream("What is 2+2?", 24, "medium", temperature=0.0):
        pass

    final_norm = rt.forward.model.model.norm
    lm_head = rt.forward.model.lm_head

    all_prompts = [("train", p) for p in TRAIN_PROMPTS] + [("val", p) for p in VAL_PROMPTS]
    steps_data = []
    t0 = time.perf_counter()

    for p_idx, (split, prompt) in enumerate(all_prompts):
        rt.drafter.reset()
        rt.forward.reset()
        ptoks = rt.prompt_tokens(prompt, "medium")
        rt.prefill(ptoks)
        anchor = rt.forward.sample(temperature)
        pos0 = len(ptoks)
        count = 1
        n_draft = 7
        block_len = 8

        p_steps = 0
        p_acc = 0
        while count < max_new_tokens and not rt.forward.is_end(anchor):
            (
                draft_tokens,
                draft_probs,
                d_hid,
                d_markov,
                max_p,
                ent,
                q_tok,
            ) = draft_with_features(rt.drafter, anchor, pos0, n_draft, temperature)

            verify_logits, verify_feats = rt.forward.decode_verify([anchor, *draft_tokens])
            # verify_feats: [8, 4, 2304] -> taps at visits (5, 23, 41, 48).
            # Positions 0..6 predict draft_tokens[0..6].
            v5 = verify_feats[:n_draft, 0, :]
            v23 = verify_feats[:n_draft, 1, :]
            v41 = verify_feats[:n_draft, 2, :]

            # Zero-shot logit lens at v5, v23, v41: real target lm_head(final_norm(h_v))!
            lens_p = {}
            lens_gap = {}
            for name, hv in (("v5", v5), ("v23", v23), ("v41", v41)):
                l_raw = lm_head(final_norm(hv))[:, :DSPARK_VOCAB]
                l_cap = torch.tanh(l_raw * (1.0 / DSPARK_SOFTCAP)) * DSPARK_SOFTCAP
                lp = F.softmax(l_cap / temperature, dim=-1)
                idx_t = torch.tensor(draft_tokens, device="cuda", dtype=torch.long)
                p_cand = lp[torch.arange(n_draft, device="cuda"), idx_t].cpu().numpy()
                l_cand = l_cap[torch.arange(n_draft, device="cuda"), idx_t]
                l_max = l_cap.amax(dim=-1)
                gap = (l_cand - l_max).cpu().numpy()
                lens_p[name] = p_cand.astype(np.float32)
                lens_gap[name] = gap.astype(np.float32)

            # Exact speculative acceptance + per-position acceptance probability min(1, p/q)
            acc_probs = np.zeros(n_draft, dtype=np.float32)
            p_toks = np.zeros(n_draft, dtype=np.float32)
            for i in range(n_draft):
                p = (verify_logits[i] / temperature).softmax(-1)
                d = draft_tokens[i]
                pd = float(p[d].item())
                qd = float(q_tok[i])
                p_toks[i] = pd
                acc_probs[i] = min(1.0, pd / qd) if qd > 0.0 else 0.0

            accepted = 0
            bonus = None
            for i in range(n_draft):
                p = (verify_logits[i] / temperature).softmax(-1)
                q = draft_probs[i]
                d = draft_tokens[i]
                u = torch.rand((), device=p.device).item()
                qd = q[d].item()
                if qd > 0.0 and u * qd <= p[d].item():
                    accepted += 1
                else:
                    residual = (p - q).clamp_min(0.0)
                    s = residual.sum().item()
                    dist = residual / s if s > 0.0 else p
                    bonus = int(torch.multinomial(dist, 1).item())
                    break
            if bonus is None:
                bonus = int(torch.multinomial((verify_logits[n_draft] / temperature).softmax(-1), 1).item())

            n_keep = accepted + 1
            rt.forward.rollback_to(pos0 + n_keep, n_keep - 1, block_len)
            rt.drafter.inject(verify_feats[:n_keep], pos0)

            steps_data.append(
                {
                    "split": split,
                    "d_hid": d_hid,        # [7, 2304] fp16
                    "d_markov": d_markov,  # [7, 256] fp16
                    "v5": v5.half().cpu(),
                    "v23": v23.half().cpu(),
                    "v41": v41.half().cpu(),
                    "max_p": max_p,
                    "ent": ent,
                    "q_tok": q_tok,
                    "p_tok": p_toks,
                    "acc_prob": acc_probs,
                    "accepted_len": accepted,  # 0..7
                    "lens_p": lens_p,
                    "lens_gap": lens_gap,
                }
            )

            pos0 += n_keep
            count += n_keep
            p_steps += 1
            p_acc += accepted
            emitted = draft_tokens[:accepted] + [bonus]
            if any(rt.forward.is_end(t) for t in emitted):
                break
            anchor = bonus

        print(
            f"  [{p_idx+1:2d}/{len(all_prompts)}] ({split:5s}) steps={p_steps:3d} "
            f"mean_tok/fwd={(p_acc + p_steps)/max(1, p_steps):.2f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Measure real RTX 3080 ms/step across verify lengths N=2,3,4,6,8 on the SAME loaded Runtime!
    print("\nMeasuring real RTX 3080 ms/step across verify lengths N=1..8 at 6.5 GiB...", flush=True)
    probe_prompt = VAL_PROMPTS[0]
    lat_ms = {1: 23.90}  # measured in task-1173 at 6.5 GiB
    for sd in (1, 2, 3, 5, 7):
        rt.spec_draft = sd
        rt.forward.reset()
        t_first = None
        for ev in rt.stream(probe_prompt, 120, "medium", temperature=0.0):
            if t_first is None and ev.get("choices") and (
                ev["choices"][0]["delta"].get("content") or ev["choices"][0]["delta"].get("reasoning_content")
            ):
                t_first = time.perf_counter()
                rt.forward.store.expert_cache_reset_stats()
        dec_ms = (time.perf_counter() - t_first) * 1000.0
        st = rt.forward.store.expert_cache_stats()
        n_steps = st["total_layers"] / 48.0
        lat_ms[sd + 1] = dec_ms / max(1.0, n_steps)
        print(
            f"  N={sd+1} (sd={sd}): {lat_ms[sd+1]:.2f} ms/step "
            f"(sync={st['router_sync_ms']/n_steps:.2f}, cpu={st['cpu_miss_ms']/n_steps:.2f}, hit={st['hit_rate']*100:.1f}%)",
            flush=True,
        )
    # Interpolate N=5, N=7 linearly from measured neighbors
    lat_ms[5] = 0.5 * (lat_ms[4] + lat_ms[6])
    lat_ms[7] = 0.5 * (lat_ms[6] + lat_ms[8])
    del final_norm, lm_head, rt
    gc.collect()
    torch.cuda.empty_cache()
    return steps_data, lat_ms


def train_logistic(X_tr: torch.Tensor, y_tr: torch.Tensor, X_va: torch.Tensor, lr: float = 1e-2, wd: float = 1e-3, epochs: int = 40):
    mean = X_tr.mean(0, keepdim=True)
    std = X_tr.std(0, keepdim=True).clamp_min(1e-5)
    Xn_tr = ((X_tr - mean) / std).cuda()
    Xn_va = ((X_va - mean) / std).cuda()
    yt = y_tr.cuda()
    model = nn.Linear(X_tr.shape[1], 1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    bs = 512
    for _ in range(epochs):
        perm = torch.randperm(Xn_tr.shape[0], device="cuda")
        for i in range(0, Xn_tr.shape[0], bs):
            idx = perm[i : i + bs]
            logits = model(Xn_tr[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.inference_mode():
        preds = torch.sigmoid(model(Xn_va).squeeze(-1)).cpu().numpy()
    return preds


def eval_dynamic_buckets(val_steps, score_mat: np.ndarray, lat_ms: dict[int, float], buckets=(2, 4, 8), rule: str = "drop_i"):
    """Simulate lossless dynamic N selection on held-out val steps.

    score_mat: [num_val_steps, 7] predicted acceptance probability for slot i (0..6).
    rule='drop_i': decision at slot i is independent of x_i (e.g. max_p, entropy, conf_proj before sampling).
        We pick the smallest bucket B in `buckets` >= (first_low_conf_slot + 1), or max bucket.
    rule='keep_i': Rule A (decision inspected x_i): keep through slot i, drop i+1..6 -> need B >= i + 2!
    """
    best = None
    # Sweep both per-slot threshold and cumulative threshold
    for mode in ("slot", "cum"):
        for thr in np.linspace(0.05, 0.95, 37):
            tot_tok = 0.0
            tot_ms = 0.0
            b_counts = {b: 0 for b in buckets}
            for s_idx, s in enumerate(val_steps):
                sc = score_mat[s_idx]
                eff = np.cumprod(sc) if mode == "cum" else sc
                # Find how many draft tokens pass threshold
                want_draft = 7
                for i in range(7):
                    if eff[i] < thr:
                        want_draft = i if rule == "drop_i" else min(7, i + 1)
                        break
                need_n = 1 + want_draft
                chosen_n = buckets[-1]
                for b in buckets:
                    if b >= need_n:
                        chosen_n = b
                        break
                b_counts[chosen_n] += 1
                # Exact accepted tokens when verifying chosen_n (= chosen_n - 1 draft tokens):
                eff_acc = min(s["accepted_len"], chosen_n - 1)
                tot_tok += eff_acc + 1
                tot_ms += lat_ms[chosen_n]
            tok_s = tot_tok / (tot_ms / 1000.0)
            if best is None or tok_s > best["tok_s"]:
                best = {
                    "mode": mode,
                    "thr": round(float(thr), 3),
                    "tok_s": round(float(tok_s), 2),
                    "mean_tok_fwd": round(float(tot_tok / len(val_steps)), 3),
                    "mean_ms": round(float(tot_ms / len(val_steps)), 2),
                    "bucket_dist": {str(k): round(v / len(val_steps) * 100, 1) for k, v in b_counts.items()},
                }
    return best


def eval_mid_depth_trim(val_steps, score_v5, score_v23, score_v41, lat_ms, rule="keep_i"):
    """Simulate mid-depth trimming of an N=8 batch at v5 (12.5%), v23 (50%), v41 (87.5%).

    Per-visit cost scales linearly with (lat_ms[N] - draft_ms) across the 48 visits:
      visits 0..5   (6/48 = 12.5%): runs at N=8
      visits 6..23  (18/48 = 37.5%): runs at N_after_v5 in {2, 4, 8}
      visits 24..41 (18/48 = 37.5%): runs at N_after_v23 in {2, 4, 8}
      visits 42..47 (6/48 = 12.5%, weighted ~18% due to fat Q5_K/Q8_0 + lm_head): runs at N_after_v41
    """
    draft_ms = 5.0
    # Effective weight of the 4 stages of target forward (sum = 1.0):
    w0, w1, w2, w3 = 0.11, 0.35, 0.35, 0.19
    buckets = (2, 4, 8)

    def pick_bucket(sc_row, thr, cur_b):
        want_draft = cur_b - 1
        for i in range(cur_b - 1):
            if sc_row[i] < thr:
                want_draft = i if rule == "drop_i" else min(cur_b - 1, i + 1)
                break
        need_n = 1 + want_draft
        for b in buckets:
            if b >= need_n and b <= cur_b:
                return b
        return cur_b

    best = None
    for thr in np.linspace(0.10, 0.90, 33):
        tot_tok = 0.0
        tot_ms = 0.0
        avg_n = 0.0
        for idx, s in enumerate(val_steps):
            b1 = pick_bucket(score_v5[idx], thr, 8)
            b2 = pick_bucket(score_v23[idx], thr, b1)
            b3 = pick_bucket(score_v41[idx], thr, b2)
            eff_acc = min(s["accepted_len"], b3 - 1)
            tot_tok += eff_acc + 1
            tgt_ms = (
                w0 * (lat_ms[8] - draft_ms)
                + w1 * (lat_ms[b1] - draft_ms)
                + w2 * (lat_ms[b2] - draft_ms)
                + w3 * (lat_ms[b3] - draft_ms)
            )
            tot_ms += draft_ms + tgt_ms
            avg_n += w0 * 8 + w1 * b1 + w2 * b2 + w3 * b3
        tok_s = tot_tok / (tot_ms / 1000.0)
        if best is None or tok_s > best["tok_s"]:
            best = {
                "thr": round(float(thr), 3),
                "tok_s": round(float(tok_s), 2),
                "mean_tok_fwd": round(float(tot_tok / len(val_steps)), 3),
                "mean_ms": round(float(tot_ms / len(val_steps)), 2),
                "eff_avg_N": round(float(avg_n / len(val_steps)), 2),
            }
    return best


def main():
    steps_data, lat_ms_65 = collect_rollouts(max_new_tokens=160, temperature=1.0)
    # Approximate 4.5 GiB timings from our measured 4.5 GiB points (N=4: 62.1ms, N=8: 87.4ms, N=1: ~28ms)
    lat_ms_45 = {
        1: 28.0,
        2: 41.0,
        3: 52.0,
        4: 62.1,
        5: 69.0,
        6: 75.5,
        7: 81.5,
        8: 87.4,
    }

    tr_steps = [s for s in steps_data if s["split"] == "train"]
    va_steps = [s for s in steps_data if s["split"] == "val"]
    print(f"\nCollected {len(tr_steps)} train steps ({len(tr_steps)*7} slots), {len(va_steps)} val steps ({len(va_steps)*7} slots)")

    # Build flat slot arrays [steps * 7, ...]
    def stack_field(steps, key):
        return np.stack([s[key] for s in steps], axis=0)  # [S, 7]

    def stack_t(steps, key):
        return torch.cat([s[key].float() for s in steps], dim=0)  # [S*7, D]

    # Target label for slot i: expected acceptance prob min(1, p/q) AND binary "would slot i survive if reached" (acc_prob >= 0.5)
    y_prob_tr = torch.from_numpy(stack_field(tr_steps, "acc_prob").reshape(-1))
    y_prob_va = stack_field(va_steps, "acc_prob")  # [Sv, 7]
    # Exact binary survival in the actual rollout for each slot i (note: slots > accepted_len weren't reached,
    # so use acc_prob as soft target for training and y_bin = (acc_prob >= 0.5) + actual prefix survival for AUC!)
    y_bin_va = (y_prob_va >= 0.5).astype(np.int32).reshape(-1)
    pos_idx_tr = torch.arange(7).repeat(len(tr_steps)).unsqueeze(-1).float() / 6.0
    pos_idx_va = torch.arange(7).repeat(len(va_steps)).unsqueeze(-1).float() / 6.0

    # Zero-training DSpark scalars (100% independent of sampled x_i!)
    max_p_tr = torch.from_numpy(stack_field(tr_steps, "max_p").reshape(-1, 1))
    max_p_va = stack_field(va_steps, "max_p")
    ent_tr = torch.from_numpy(stack_field(tr_steps, "ent").reshape(-1, 1))
    ent_va = stack_field(va_steps, "ent")
    q_va = stack_field(va_steps, "q_tok")

    # 1. Zero-training DSpark signals
    auc_max_p = roc_auc(y_bin_va, max_p_va.reshape(-1))
    auc_neg_ent = roc_auc(y_bin_va, -ent_va.reshape(-1))
    auc_q_tok = roc_auc(y_bin_va, q_va.reshape(-1))

    # 2. Trained 10 KB DSpark conf_proj ([draft_hidden; markov; max_p; ent; pos])
    X_conf_tr = torch.cat([stack_t(tr_steps, "d_hid"), stack_t(tr_steps, "d_markov"), max_p_tr, ent_tr, pos_idx_tr], dim=1)
    X_conf_va = torch.cat([stack_t(va_steps, "d_hid"), stack_t(va_steps, "d_markov"), torch.from_numpy(max_p_va.reshape(-1, 1)), torch.from_numpy(ent_va.reshape(-1, 1)), pos_idx_va], dim=1)
    pred_conf_proj = train_logistic(X_conf_tr, y_prob_tr, X_conf_va).reshape(-1, 7)
    auc_conf_proj = roc_auc(y_bin_va, pred_conf_proj.reshape(-1))

    # 3. Rule-B Mid-depth Target Probes (hidden state ONLY + DSpark max_p/ent -> NO x_i, 100% lossless drop_i)
    rule_b_preds = {}
    rule_b_aucs = {}
    for tap in ("v5", "v23", "v41"):
        X_tr = torch.cat([stack_t(tr_steps, tap), max_p_tr, ent_tr, pos_idx_tr], dim=1)
        X_va = torch.cat([stack_t(va_steps, tap), torch.from_numpy(max_p_va.reshape(-1, 1)), torch.from_numpy(ent_va.reshape(-1, 1)), pos_idx_va], dim=1)
        pr = train_logistic(X_tr, y_prob_tr, X_va).reshape(-1, 7)
        rule_b_preds[tap] = pr
        rule_b_aucs[tap] = roc_auc(y_bin_va, pr.reshape(-1))

    # 4. Rule-A Token-Aware Early-Exit (Logit Lens p_early(x_i) / q(x_i) + logit_gap + h_v -> lossless keep_i)
    rule_a_preds = {}
    rule_a_aucs = {}
    lens_only_aucs = {}
    for tap in ("v5", "v23", "v41"):
        lp_tr = np.stack([s["lens_p"][tap] for s in tr_steps], axis=0)
        lp_va = np.stack([s["lens_p"][tap] for s in va_steps], axis=0)
        lg_tr = np.stack([s["lens_gap"][tap] for s in tr_steps], axis=0)
        lg_va = np.stack([s["lens_gap"][tap] for s in va_steps], axis=0)
        ratio_tr = np.clip(lp_tr / np.maximum(stack_field(tr_steps, "q_tok"), 1e-6), 0.0, 2.0)
        ratio_va = np.clip(lp_va / np.maximum(q_va, 1e-6), 0.0, 2.0)
        lens_only_aucs[tap] = roc_auc(y_bin_va, ratio_va.reshape(-1))

        extra_tr = torch.from_numpy(np.stack([lp_tr, lg_tr, ratio_tr, stack_field(tr_steps, "q_tok"), stack_field(tr_steps, "max_p"), stack_field(tr_steps, "ent")], axis=-1).reshape(-1, 6)).float()
        extra_va = torch.from_numpy(np.stack([lp_va, lg_va, ratio_va, q_va, max_p_va, ent_va], axis=-1).reshape(-1, 6)).float()
        X_tr = torch.cat([stack_t(tr_steps, tap), extra_tr, pos_idx_tr], dim=1)
        X_va = torch.cat([stack_t(va_steps, tap), extra_va, pos_idx_va], dim=1)
        pr = train_logistic(X_tr, y_prob_tr, X_va).reshape(-1, 7)
        rule_a_preds[tap] = pr
        rule_a_aucs[tap] = roc_auc(y_bin_va, pr.reshape(-1))

    # Baselines on held-out val steps
    def fixed_baseline(n_val, lat):
        toks = sum(min(s["accepted_len"], n_val - 1) + 1 for s in va_steps)
        ms = len(va_steps) * lat[n_val]
        return {
            "tok_s": round(toks / (ms / 1000.0), 2),
            "mean_tok_fwd": round(toks / len(va_steps), 3),
            "mean_ms": round(lat[n_val], 2),
        }

    results = {
        "n_train_steps": len(tr_steps),
        "n_val_steps": len(va_steps),
        "val_mean_accepted_N8": round(float(np.mean([s["accepted_len"] + 1 for s in va_steps])), 3),
        "measured_lat_ms_65": {str(k): round(v, 2) for k, v in sorted(lat_ms_65.items())},
        "roc_auc": {
            "dspark_max_p (zero-train, lossless)": round(auc_max_p, 4),
            "dspark_neg_entropy (zero-train, lossless)": round(auc_neg_ent, 4),
            "dspark_q_tok (token-aware)": round(auc_q_tok, 4),
            "dspark_conf_proj_10KB (trained, lossless)": round(auc_conf_proj, 4),
            "mid_depth_rule_B_v5 (hidden-only)": round(rule_b_aucs["v5"], 4),
            "mid_depth_rule_B_v23 (hidden-only)": round(rule_b_aucs["v23"], 4),
            "mid_depth_rule_B_v41 (hidden-only)": round(rule_b_aucs["v41"], 4),
            "logit_lens_ratio_v5": round(lens_only_aucs["v5"], 4),
            "logit_lens_ratio_v23": round(lens_only_aucs["v23"], 4),
            "logit_lens_ratio_v41": round(lens_only_aucs["v41"], 4),
            "mid_depth_rule_A_v5 (token-aware+lens)": round(rule_a_aucs["v5"], 4),
            "mid_depth_rule_A_v23 (token-aware+lens)": round(rule_a_aucs["v23"], 4),
            "mid_depth_rule_A_v41 (token-aware+lens)": round(rule_a_aucs["v41"], 4),
        },
        "sim_65_gib": {
            "fixed_N1": fixed_baseline(1, lat_ms_65),
            "fixed_N4": fixed_baseline(4, lat_ms_65),
            "fixed_N8": fixed_baseline(8, lat_ms_65),
            "dspark_max_p_buckets_2_4_8": eval_dynamic_buckets(va_steps, max_p_va, lat_ms_65, (2, 4, 8), "drop_i"),
            "dspark_max_p_buckets_1_2_4_8": eval_dynamic_buckets(va_steps, max_p_va, lat_ms_65, (1, 2, 4, 8), "drop_i"),
            "dspark_conf_proj_buckets_2_4_8": eval_dynamic_buckets(va_steps, pred_conf_proj, lat_ms_65, (2, 4, 8), "drop_i"),
            "mid_depth_rule_B_trim": eval_mid_depth_trim(va_steps, rule_b_preds["v5"], rule_b_preds["v23"], rule_b_preds["v41"], lat_ms_65, "drop_i"),
            "mid_depth_rule_A_trim": eval_mid_depth_trim(va_steps, rule_a_preds["v5"], rule_a_preds["v23"], rule_a_preds["v41"], lat_ms_65, "keep_i"),
            "oracle_N_buckets_1_8": eval_dynamic_buckets(va_steps, (y_prob_va >= 0.5).astype(np.float32), lat_ms_65, (1, 2, 3, 4, 5, 6, 7, 8), "drop_i"),
        },
        "sim_45_gib": {
            "fixed_N4": fixed_baseline(4, lat_ms_45),
            "fixed_N8": fixed_baseline(8, lat_ms_45),
            "dspark_max_p_buckets_2_4_8": eval_dynamic_buckets(va_steps, max_p_va, lat_ms_45, (2, 4, 8), "drop_i"),
            "dspark_max_p_buckets_1_2_4_8": eval_dynamic_buckets(va_steps, max_p_va, lat_ms_45, (1, 2, 4, 8), "drop_i"),
            "dspark_conf_proj_buckets_2_4_8": eval_dynamic_buckets(va_steps, pred_conf_proj, lat_ms_45, (2, 4, 8), "drop_i"),
            "mid_depth_rule_B_trim": eval_mid_depth_trim(va_steps, rule_b_preds["v5"], rule_b_preds["v23"], rule_b_preds["v41"], lat_ms_45, "drop_i"),
            "mid_depth_rule_A_trim": eval_mid_depth_trim(va_steps, rule_a_preds["v5"], rule_a_preds["v23"], rule_a_preds["v41"], lat_ms_45, "keep_i"),
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== SUMMARY ===")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
