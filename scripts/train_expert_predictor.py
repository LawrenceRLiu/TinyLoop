"""Collect a non-AIME routing corpus and train lightweight expert predictors."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from inference_engine.checkpoint import ROOT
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
    "Use ordinary generating functions to analyze integer partitions and prove Euler's pentagonal number recurrence.",
    "Solve the second-order linear damped harmonic oscillator ODE across underdamped, critically damped, and overdamped regimes.",
    "Compare Raft and Multi-Paxos leader election, log matching, safety invariants, and split-vote recovery.",
    "Compare RSA and Elliptic Curve Diffie-Hellman (X25519) key exchange, mathematical hardness assumptions, and constant-time pitfalls.",
    "A Python pytest suite using multiprocessing hangs intermittently in CI. Diagnose the likely fork/lock causes and design a clean fix.",
    "Produce a structured JSON plan of file-level tool calls to refactor a monolithic Flask app into blueprints with typed schemas and tests.",
    "Give examples distinguishing pointwise convergence from uniform convergence of function sequences and prove the Weierstrass M-test.",
    "Derive the electromagnetic wave equation in vacuum from Maxwell's four equations and compute the wave speed.",
]

VAL_PROMPTS = [
    "Implement a persistent functional red-black tree insertion algorithm in Python and explain path copying and balance invariants.",
    "Prove the Fundamental Theorem of Arithmetic and prove that there are infinitely many primes congruent to 3 modulo 4.",
    "Debug a subtle shared-memory race condition and bank conflict in a CUDA Blelloch parallel prefix sum (exclusive scan) kernel.",
    "Design a step-by-step incident response runbook for diagnosing and mitigating a sudden PostgreSQL streaming replication lag spike.",
]

DEFAULT_OUT = ROOT / "baselines/models/expert_predictor_v1.safetensors"
DEFAULT_REPORT = ROOT / "experiment_results/profiling/expert-predictor-v1.json"


def collect_corpus(corpus_path: Path, max_gen_tokens: int) -> dict:
    if corpus_path.is_file():
        print(f"Reusing cached non-AIME corpus at {corpus_path}", flush=True)
        return json.loads(corpus_path.read_text())

    rt = Runtime(spec_draft=3, expert_cache_mib=6500)
    # Warm up cache once
    for _ in rt.stream("What is 2 + 2?", 32, temperature=0.0):
        pass

    records = []
    all_prompts = [("train", p) for p in TRAIN_PROMPTS] + [("val", p) for p in VAL_PROMPTS]
    t0 = time.perf_counter()
    for idx, (split, prompt) in enumerate(all_prompts):
        ptoks = rt.prompt_tokens(prompt, effort="medium")
        pieces = []
        for ev in rt.stream(prompt, max_gen_tokens, effort="medium", temperature=0.7):
            delta = ev["choices"][0]["delta"]
            if delta:
                pieces.append("".join(delta.values()))
        gen_text = "".join(pieces)
        gtoks = rt.forward.tokenize(gen_text, False)
        full_tokens = ptoks + gtoks
        records.append({"split": split, "prompt_len": len(ptoks), "tokens": full_tokens})
        elapsed = time.perf_counter() - t0
        print(
            f"  [{idx + 1:2d}/{len(all_prompts)}] ({split:5s}) prompt={len(ptoks):3d} gen={len(gtoks):3d} total={len(full_tokens):3d} ({elapsed:.1f}s)",
            flush=True,
        )
    data = {"records": records}
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_path.write_text(json.dumps(data))
    del rt
    gc.collect()
    torch.cuda.empty_cache()
    return data


@torch.inference_mode()
def extract_features(corpus: dict):
    """Run teacher-forcing forward pass to capture per-visit moe_in (FP16) and top-8 IDs."""
    rt = Runtime(spec_draft=0, expert_cache_mib=6500)
    model = rt.forward.model.model
    num_visits = 48

    # Record visit index counter across one forward call (0..47 in exact execution order).
    visit_counter = [0]
    chunk_h = [None] * num_visits
    chunk_ids = [None] * num_visits

    def wrap_gate(gate_mod):
        orig = gate_mod.forward

        def hooked(hidden_states):
            v = visit_counter[0]
            visit_counter[0] = v + 1
            out = orig(hidden_states)
            # hidden_states is [tokens, 2304] post-attention-layernorm input to router & MoE.
            chunk_h[v] = hidden_states.detach().to(device="cpu", dtype=torch.float16)
            chunk_ids[v] = out[2].detach().to(device="cpu", dtype=torch.int16)
            return out

        gate_mod.forward = hooked

    for layer in model.layers:
        wrap_gate(layer.mlp.gate)

    all_h = [[] for _ in range(num_visits)]
    all_ids = [[] for _ in range(num_visits)]
    splits = []
    seq_lens = []
    t0 = time.perf_counter()

    for idx, rec in enumerate(corpus["records"]):
        tokens = rec["tokens"]
        rt.forward.reset()
        start = 0
        seq_h = [[] for _ in range(num_visits)]
        seq_ids = [[] for _ in range(num_visits)]
        while start < len(tokens):
            stop = min(start + 64, len(tokens))
            visit_counter[0] = 0
            rt.forward.decode(tokens[start:stop], want_logits=False)
            assert visit_counter[0] == num_visits, f"Expected 48 visits, got {visit_counter[0]}"
            for v in range(num_visits):
                seq_h[v].append(chunk_h[v])
                seq_ids[v].append(chunk_ids[v])
            start = stop
        for v in range(num_visits):
            all_h[v].append(torch.cat(seq_h[v], dim=0))
            all_ids[v].append(torch.cat(seq_ids[v], dim=0))
        splits.append(rec["split"])
        seq_lens.append(len(tokens))
        print(
            f"  Extracted [{idx + 1:2d}/{len(corpus['records'])}] ({rec['split']:5s}) len={len(tokens):4d} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    train_mask = []
    for sp, ln in zip(splits, seq_lens, strict=True):
        train_mask.extend([sp == "train"] * ln)
    train_mask = torch.tensor(train_mask, dtype=torch.bool)
    H = [torch.cat(all_h[v], dim=0) for v in range(num_visits)]  # 48 x [N, 2304] fp16 CPU
    IDS = [torch.cat(all_ids[v], dim=0) for v in range(num_visits)]  # 48 x [N, 8] int16 CPU
    del rt
    gc.collect()
    torch.cuda.empty_cache()
    return H, IDS, train_mask, splits, seq_lens


def build_targets(ids_tensor: torch.Tensor) -> torch.Tensor:
    y = torch.zeros((ids_tensor.shape[0], 128), dtype=torch.float32, device=ids_tensor.device)
    y.scatter_(1, ids_tensor.long(), 1.0)
    return y


def eval_recall(logits: torch.Tensor, ids: torch.Tensor, ks=(8, 12, 16, 24)) -> dict:
    # logits: [N, 128], ids: [N, 8]
    res = {}
    for k in ks:
        topk = torch.topk(logits, k, dim=-1).indices  # [N, k]
        hits = (ids.unsqueeze(-1) == topk.unsqueeze(1)).any(dim=-1).float().mean().item()
        res[f"r{k}"] = round(hits * 100.0, 2)
    return res


def train_probe(
    x_tr: torch.Tensor,
    ids_tr: torch.Tensor,
    x_va: torch.Tensor,
    ids_va: torch.Tensor,
    *,
    kind: str = "linear",
    hidden_dim: int = 256,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 3e-3,
):
    device = "cuda"
    x_tr_g = x_tr.to(device=device, dtype=torch.float32)
    y_tr_g = build_targets(ids_tr.to(device=device))
    x_va_g = x_va.to(device=device, dtype=torch.float32)
    ids_va_g = ids_va.to(device=device, dtype=torch.long)

    if kind == "linear":
        model = nn.Linear(2304, 128).to(device)
    else:
        model = nn.Sequential(
            nn.Linear(2304, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 128),
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_weight = torch.full((128,), 4.0, device=device)
    n = x_tr_g.shape[0]
    best_r16 = -1.0
    best_state = None
    best_metrics = None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x_tr_g[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr_g[idx], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(x_va_g)
            metrics = eval_recall(va_logits, ids_va_g)
            if metrics["r16"] > best_r16:
                best_r16 = metrics["r16"]
                best_metrics = metrics
                best_state = {k: v.detach().cpu().half().clone() for k, v in model.state_dict().items()}

    return best_state, best_metrics


def simulate_miss_capture(
    val_ids_all: list[torch.Tensor],
    pred_logits_la2: dict[int, torch.Tensor],
    pred_logits_tail: dict[int, torch.Tensor],
    budget_gib: float,
    block_n: int = 4,
    prefetch_k: int = 6,
):
    """Simulate Decaying-LFU hot cache + lookahead-2/tail staging on held-out val tokens."""
    val_n = val_ids_all[0].shape[0]
    # Physical layer mapping for 48 visits: 0..5, 6..17, 6..17, 6..17, 18..23
    visit_to_blk = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    exp_mib = [4.272 if b < 20 else 6.169 for b in range(24)]
    weight_per_hit = [(3.0 if 6 <= b < 18 else 1.0) / exp_mib[b] for b in range(24)]

    s1_slots = max(32, min(512, int((budget_gib * 1024 * 0.185) / 6.169)))
    s0_slots = max(64, min(2560, int((budget_gib * 1024 - s1_slots * 6.169) / 4.272)))
    slab_slots = [s0_slots, s1_slots]
    resident = [set(), set()]  # set of (blk, exp)
    scores = np.zeros((24, 128), dtype=np.float32)

    # Warm up on first 400 val tokens, measure on remaining tokens.
    warmup = min(400, val_n // 4)
    tot_assign = 0
    hot_hits = 0
    stage_hits = 0
    cpu_misses = 0

    for t0 in range(0, val_n - block_n + 1, block_n):
        scores *= 0.92
        measure = t0 >= warmup
        # Precompute tail staging from Pass2_end/Pass3_mid for blk 18..23
        tail_staged = {}
        for v in range(42, 48):
            if v in pred_logits_tail:
                blk = visit_to_blk[v]
                sl = 0 if blk < 20 else 1
                # Aggregate predicted probabilities across the N tokens in the block
                probs = torch.sigmoid(pred_logits_tail[v][t0 : t0 + block_n]).amax(dim=0)
                order = torch.argsort(probs, descending=True).tolist()
                staged = set()
                for e in order:
                    if (blk, e) not in resident[sl]:
                        staged.add(e)
                        if len(staged) >= prefetch_k:
                            break
                tail_staged[v] = staged

        for v in range(48):
            blk = visit_to_blk[v]
            sl = 0 if blk < 20 else 1
            staged = set(tail_staged.get(v, ()))
            if v in pred_logits_la2:
                probs = torch.sigmoid(pred_logits_la2[v][t0 : t0 + block_n]).amax(dim=0)
                order = torch.argsort(probs, descending=True).tolist()
                added = 0
                for e in order:
                    if (blk, e) not in resident[sl] and e not in staged:
                        staged.add(e)
                        added += 1
                        if added >= prefetch_k:
                            break

            block_ids = val_ids_all[v][t0 : t0 + block_n].reshape(-1).tolist()
            misses_unique = []
            for e in block_ids:
                scores[blk, e] += weight_per_hit[blk]
                if (blk, e) in resident[sl]:
                    if measure:
                        hot_hits += 1
                elif e in staged:
                    if measure:
                        stage_hits += 1
                    misses_unique.append(e)
                else:
                    if measure:
                        cpu_misses += 1
                    misses_unique.append(e)
                if measure:
                    tot_assign += 1

            # Update hot cache with Decaying-LFU (1.15x hysteresis, up to 4 promotions/layer)
            seen_u = set()
            prom = 0
            for e in misses_unique:
                if e in seen_u or (blk, e) in resident[sl]:
                    continue
                seen_u.add(e)
                if len(resident[sl]) < slab_slots[sl]:
                    resident[sl].add((blk, e))
                else:
                    victim = min(resident[sl], key=lambda pair: scores[pair[0], pair[1]])
                    if scores[blk, e] > 1.15 * scores[victim[0], victim[1]]:
                        resident[sl].remove(victim)
                        resident[sl].add((blk, e))
                        prom += 1
                        if prom >= 4:
                            break

    base_miss = (stage_hits + cpu_misses) / max(1, tot_assign)
    new_miss = cpu_misses / max(1, tot_assign)
    miss_reduction = (stage_hits / max(1, stage_hits + cpu_misses)) * 100.0
    return {
        "budget_gib": budget_gib,
        "block_n": block_n,
        "prefetch_k": prefetch_k,
        "hot_hit_pct": round(hot_hits / max(1, tot_assign) * 100.0, 2),
        "stage_hit_pct": round(stage_hits / max(1, tot_assign) * 100.0, 2),
        "total_gpu_pct": round((hot_hits + stage_hits) / max(1, tot_assign) * 100.0, 2),
        "base_cpu_miss_pct": round(base_miss * 100.0, 2),
        "new_cpu_miss_pct": round(new_miss * 100.0, 2),
        "miss_reduction_pct": round(miss_reduction, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("/tmp/inkling_non_aime_corpus.json"))
    parser.add_argument("--max-gen-tokens", type=int, default=480)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()

    print("Step 1/4: Collecting non-AIME corpus...", flush=True)
    corpus = collect_corpus(args.corpus, args.max_gen_tokens)
    total_toks = sum(len(r["tokens"]) for r in corpus["records"])
    print(f"Corpus ready: {len(corpus['records'])} sequences, {total_toks} tokens total", flush=True)

    print("Step 2/4: Extracting per-visit hidden states and router targets...", flush=True)
    H, IDS, train_mask, _splits, _seq_lens = extract_features(corpus)
    val_mask = ~train_mask
    n_tr = int(train_mask.sum().item())
    n_va = int(val_mask.sum().item())
    print(f"Split: train={n_tr} tokens, val={n_va} tokens across 48 visits", flush=True)

    # First compare Linear vs MLP(256) on 8 representative lookahead-2 visits.
    print("Step 3/4: Comparing Linear (2304->128) vs MLP (2304->256->128) on held-out val...", flush=True)
    sample_visits = [3, 5, 11, 17, 23, 35, 43, 47]
    comp = {}
    for kind in ("linear", "mlp"):
        rows = []
        for v in sample_visits:
            _, m = train_probe(
                H[v - 2][train_mask],
                IDS[v][train_mask],
                H[v - 2][val_mask],
                IDS[v][val_mask],
                kind=kind,
                epochs=args.epochs,
            )
            rows.append(m)
        avg = {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}
        comp[kind] = {"avg": avg, "per_visit": dict(zip(map(str, sample_visits), rows, strict=True))}
        print(f"  {kind:6s} lookahead-2 avg (8 visits): {avg}", flush=True)

    # Pick architecture: choose MLP if it beats linear by >= 1.5% on R@16, else linear (2x smaller/faster).
    chosen_kind = "mlp" if comp["mlp"]["avg"]["r16"] >= comp["linear"]["avg"]["r16"] + 1.5 else "linear"
    print(f"Selected architecture: {chosen_kind}", flush=True)

    # Train full set of lookahead-2 predictors (v-2 -> v for v=2..47) + lookahead-1 for v=1
    # + mid-loop -> tail predictors (v=35 Pass3_mid -> v=42..47).
    print(f"Step 4/4: Training all {chosen_kind} predictors (lookahead-2 + tail v=35->42..47)...", flush=True)
    tensors_to_save = {}
    val_logits_la2 = {}
    val_logits_tail = {}
    la2_metrics = {}
    tail_metrics = {}

    def infer_val(state, x_va_cpu, kind):
        x = x_va_cpu.cuda().float()
        if kind == "linear":
            return F.linear(x, state["weight"].cuda().float(), state["bias"].cuda().float()).cpu()
        h = F.silu(F.linear(x, state["0.weight"].cuda().float(), state["0.bias"].cuda().float()))
        return F.linear(h, state["2.weight"].cuda().float(), state["2.bias"].cuda().float()).cpu()

    for v in range(1, 48):
        src = 0 if v == 1 else (v - 2)
        state, metrics = train_probe(
            H[src][train_mask],
            IDS[v][train_mask],
            H[src][val_mask],
            IDS[v][val_mask],
            kind=chosen_kind,
            epochs=args.epochs,
        )
        for k, t in state.items():
            tensors_to_save[f"la2.v{v}.{k}"] = t
        val_logits_la2[v] = infer_val(state, H[src][val_mask], chosen_kind)
        la2_metrics[str(v)] = metrics
        if v % 12 == 0 or v in (1, 5, 42, 47):
            print(f"  la2 src={src:2d}->dst={v:2d}: {metrics}", flush=True)

    for v in range(42, 48):
        src = 35  # Pass3 mid (blk.11 pass 3): ~6 visits (~5-6ms) ahead of blk.18!
        state, metrics = train_probe(
            H[src][train_mask],
            IDS[v][train_mask],
            H[src][val_mask],
            IDS[v][val_mask],
            kind=chosen_kind,
            epochs=args.epochs,
        )
        for k, t in state.items():
            tensors_to_save[f"tail.v{v}.{k}"] = t
        val_logits_tail[v] = infer_val(state, H[src][val_mask], chosen_kind)
        tail_metrics[str(v)] = metrics
        print(f"  tail src=35->dst={v:2d}: {metrics}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors_to_save, str(args.out), metadata={"kind": chosen_kind, "tail_src": "35"})
    sha256 = hashlib.sha256(args.out.read_bytes()).hexdigest()
    size_mib = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved {args.out} ({size_mib:.2f} MiB, sha256={sha256})", flush=True)

    # Simulate miss reduction on held-out val at 6.2 GiB and 4.5 GiB for N=4 and N=8.
    val_ids_all = [IDS[v][val_mask] for v in range(48)]
    sims = []
    for budget in (6.2, 4.5):
        for bn in (4, 8):
            for pk in (4, 8):
                s = simulate_miss_capture(val_ids_all, val_logits_la2, val_logits_tail, budget, bn, pk)
                sims.append(s)
                print(
                    f"  Sim {budget:.1f}GiB N={bn} K={pk}: hot={s['hot_hit_pct']}% + stage={s['stage_hit_pct']}% = {s['total_gpu_pct']}% GPU (CPU miss {s['base_cpu_miss_pct']}% -> {s['new_cpu_miss_pct']}%, -{s['miss_reduction_pct']}%)",
                    flush=True,
                )

    avg_la2 = {k: round(float(np.mean([m[k] for m in la2_metrics.values()])), 2) for k in ("r8", "r12", "r16", "r24")}
    avg_tail = {k: round(float(np.mean([m[k] for m in tail_metrics.values()])), 2) for k in ("r8", "r12", "r16", "r24")}
    report = {
        "train_tokens": n_tr,
        "val_tokens": n_va,
        "num_train_prompts": len(TRAIN_PROMPTS),
        "num_val_prompts": len(VAL_PROMPTS),
        "chosen_kind": chosen_kind,
        "artifact": str(args.out.relative_to(ROOT)),
        "artifact_sha256": sha256,
        "artifact_size_mib": round(size_mib, 2),
        "linear_vs_mlp_8visits": comp,
        "la2_avg_val_recall": avg_la2,
        "tail_v35_avg_val_recall": avg_tail,
        "la2_per_visit": la2_metrics,
        "tail_v35_per_visit": tail_metrics,
        "cache_prefetch_simulations": sims,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote report to {args.report}", flush=True)


if __name__ == "__main__":
    main()
