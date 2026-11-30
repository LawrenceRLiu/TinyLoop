"""Unsloth-style multi-domain long-context KL Divergence evaluation for ClusterKV Idea 1.

Evaluates mean / median / p95 / p99 KL(P_oracle || P_cluster), top-1 flip rate, top-5 overlap,
logit cosine similarity, LRU hit rate, PCIe fetch time, and graphed decode throughput across
6 diverse real domains (Code Repo QA, Literary QA, Many-Shot ICL, Agent Dialogue, SWE-Agent
Tool-Calling Coding Trajectory, and 16K Multi-Doc) for 128 tokens per prompt (768 tokens total).
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from inference_engine.cluster_kv import ClusterKVConfig, ClusterKVManager
from inference_engine.prefix_cache import PrefixCache
from inference_engine.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]


def kl_and_metrics(ref_logits: torch.Tensor, approx_logits: torch.Tensor) -> tuple[float, bool, float, float]:
    r = ref_logits.float()
    a = approx_logits.float()
    log_p = torch.log_softmax(r, dim=-1)
    log_q = torch.log_softmax(a, dim=-1)
    kl = float((log_p.exp() * (log_p - log_q)).sum().item())
    top1_eq = int(r.argmax().item()) == int(a.argmax().item())
    top5_r = set(torch.topk(r, 5).indices.tolist())
    top5_a = set(torch.topk(a, 5).indices.tolist())
    top5_ov = len(top5_r & top5_a) / 5.0
    cos = float(torch.nn.functional.cosine_similarity(r.unsqueeze(0), a.unsqueeze(0)).item())
    return kl, top1_eq, top5_ov, cos


def format_swe_prompt(rec: dict) -> str:
    parts = []
    for msg in rec["messages"]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(x) for x in content)
        parts.append(f"[{role.upper()}]\n{content}")
    parts.append("\n[ASSISTANT]\nNext diagnostic step and exact patch:")
    return "\n\n".join(parts)


def restore_and_enter_decode(rt: Runtime, pc: PrefixCache, snap, last_tok: int, cfg: ClusterKVConfig | None) -> float:
    rt.forward.reset()
    pc.restore(snap, rt.forward.cache, None, config=rt.forward.model.config)
    if cfg is not None:
        rt.forward.cache.cluster_kv = ClusterKVManager(
            cfg,
            quantize_q8=rt.forward.cache.quantize_q8,
            dequantize_q8_f16=rt._dequantize_kv_q8_f16,
        )
    else:
        rt.forward.cache.cluster_kv = None
    rt.forward.decode([last_tok], True)
    t0 = perf_counter()
    rt.forward.begin_decode()
    torch.cuda.synchronize()
    return (perf_counter() - t0) * 1000.0


def run_oracle(rt: Runtime, pc: PrefixCache, snap, last_tok: int, n_steps: int) -> dict:
    restore_and_enter_decode(rt, pc, snap, last_tok, None)
    tokens = [int(rt.forward.last.argmax().item())]
    logits = [rt.forward.last.float().cpu().clone()]
    t_steady = None
    for s in range(n_steps - 1):
        if s == 16:
            torch.cuda.synchronize()
            t_steady = perf_counter()
        rt.forward.decode([tokens[-1]], True)
        lg = rt.forward.last.float().cpu().clone()
        logits.append(lg)
        tokens.append(int(lg.argmax().item()))
    torch.cuda.synchronize()
    dt = perf_counter() - t_steady
    steady_tok_s = (n_steps - 1 - 16) / max(dt, 1e-6)
    free_mib = torch.cuda.mem_get_info()[0] / (1024 * 1024)
    return {
        "tokens": tokens,
        "logits": logits,
        "steady_tok_s": steady_tok_s,
        "free_vram_mib": free_mib,
    }


def eval_config(
    rt: Runtime,
    pc: PrefixCache,
    snap,
    last_tok: int,
    oracle: dict,
    cfg: ClusterKVConfig,
    label: str,
) -> dict:
    build_ms = restore_and_enter_decode(rt, pc, snap, last_tok, cfg)
    oracle_tokens = oracle["tokens"]
    oracle_logits = oracle["logits"]
    n_eval = len(oracle_tokens) - 1

    kls: list[float] = []
    flips = 0
    top5s: list[float] = []
    coss: list[float] = []

    t_steady = None
    for i in range(n_eval):
        if i == 16:
            torch.cuda.synchronize()
            t_steady = perf_counter()
        rt.forward.decode([oracle_tokens[i]], True)
        lg = rt.forward.last.float().cpu()
        kl, eq, t5, cos = kl_and_metrics(oracle_logits[i + 1], lg)
        kls.append(kl)
        if not eq:
            flips += 1
        top5s.append(t5)
        coss.append(cos)
    torch.cuda.synchronize()
    dt = perf_counter() - t_steady
    steady_tok_s = (n_eval - 16) / max(dt, 1e-6)
    st = rt.forward.cache.cluster_kv.summary_stats()
    free_mib = torch.cuda.mem_get_info()[0] / (1024 * 1024)

    arr = np.array(kls, dtype=np.float64)
    res = {
        "label": label,
        "n_eval": n_eval,
        "mean_kl": float(arr.mean()),
        "median_kl": float(np.median(arr)),
        "p95_kl": float(np.percentile(arr, 95)),
        "p99_kl": float(np.percentile(arr, 99)),
        "flip_rate": flips / n_eval,
        "agreement_p": 1.0 - (flips / n_eval),
        "top5_overlap": float(np.mean(top5s)),
        "mean_cos": float(np.mean(coss)),
        "steady_tok_s": steady_tok_s,
        "lru_hit_rate": st.get("hit_rate", 1.0),
        "fetch_ms_per_tok": st.get("fetch_ms", 0.0) / n_eval,
        "avg_clusters_per_head": st.get("avg_clusters_per_head", 0.0),
        "build_ms": build_ms,
        "free_vram_mib": free_mib,
        "kls": kls,
    }
    print(
        f"  {label:24s} | KL mean={res['mean_kl']:.4f} med={res['median_kl']:.4f} p95={res['p95_kl']:.4f} | "
        f"agree={res['agreement_p']*100:5.1f}% flip={res['flip_rate']*100:4.1f}% top5={res['top5_overlap']*100:5.1f}% | "
        f"{steady_tok_s:5.1f} tok/s | LRU={res['lru_hit_rate']*100:5.1f}% fetch={res['fetch_ms_per_tok']:.2f}ms/t",
        flush=True,
    )
    return res


def main():
    rt = Runtime(
        expert_cache_mib=6000,
        spec_draft=0,
        kv_cache_type="q8_0",
        prefix_cache_mib=0,
    )
    rt._dequantize_kv_q8_f16 = rt.forward.model.model.layers[5].self_attn.dequantize_kv_q8_f16
    pc = PrefixCache(budget_mib=4096)

    lb = [json.loads(l) for l in (ROOT / "data/prefill/longbench_v2_prefill.jsonl").read_text().splitlines() if l.strip()]
    swe = [json.loads(l) for l in (ROOT / "data/prefill/swe_agent_trajectories.jsonl").read_text().splitlines() if l.strip()]

    def make_lb_prompt(rec: dict, max_len: int) -> list[int]:
        q_part = rt.prompt_tokens(f"\n\nQuestion: {rec['question']}\nAnswer carefully based on the context:\n")
        ctx_part = rt.prompt_tokens(rec["context"])[: max_len - len(q_part)]
        return ctx_part + q_part

    all_long = "\n\n".join(r["context"] for r in lb if r["target_tokens"] >= 4096)
    q16 = rt.prompt_tokens(f"\n\nQuestion: {lb[10]['question']}\nAnswer carefully based on the context:\n")
    toks_16k = rt.prompt_tokens(all_long)[: 16384 - len(q16)] + q16

    swe_toks = rt.prompt_tokens(format_swe_prompt(swe[0]))
    if len(swe_toks) > 8192:
        swe_toks = swe_toks[:8192]

    prompts = [
        ("LB-8K CodeRepo", make_lb_prompt(lb[10], 8192)),
        ("LB-8K Literary", make_lb_prompt(lb[9], 8192)),
        ("LB-8K ManyShot", make_lb_prompt(lb[11], 8192)),
        ("LB-4K Dialogue", make_lb_prompt(lb[6], 4096)),
        ("SWE-Agent ToolCall", swe_toks),
        ("LB-16K MultiDoc", toks_16k),
    ]

    configs = [
        ("k=256  B=32 cold=True", ClusterKVConfig(top_k_tokens=256, target_cluster_size=32, max_cluster_size=64, lru_slots=64, use_cold_summary=True)),
        ("k=512  B=32 cold=True", ClusterKVConfig(top_k_tokens=512, target_cluster_size=32, max_cluster_size=64, lru_slots=64, use_cold_summary=True)),
        ("k=512  B=16 cold=True", ClusterKVConfig(top_k_tokens=512, target_cluster_size=16, max_cluster_size=32, lru_slots=128, use_cold_summary=True)),
        ("k=1024 B=32 cold=True", ClusterKVConfig(top_k_tokens=1024, target_cluster_size=32, max_cluster_size=64, lru_slots=64, use_cold_summary=True)),
        ("k=1024 B=32 cold=False", ClusterKVConfig(top_k_tokens=1024, target_cluster_size=32, max_cluster_size=64, lru_slots=64, use_cold_summary=False)),
    ]

    # Warmup
    rt.forward.reset()
    rt._prefill_chunks(prompts[0][1][:64], 0, 64, chat=False)
    torch.cuda.synchronize()

    n_steps = 129  # 128 evaluated tokens per domain -> 768 tokens total!
    results = {"per_domain": {}, "pooled": {}}
    pooled_kls: dict[str, list[float]] = {lbl: [] for lbl, _ in configs}
    pooled_flips: dict[str, int] = {lbl: 0 for lbl, _ in configs}
    pooled_n: dict[str, int] = {lbl: 0 for lbl, _ in configs}
    pooled_top5: dict[str, list[float]] = {lbl: [] for lbl, _ in configs}
    pooled_tok_s: dict[str, list[float]] = {lbl: [] for lbl, _ in configs}
    pooled_lru: dict[str, list[float]] = {lbl: [] for lbl, _ in configs}
    oracle_speeds: list[float] = []

    for name, toks in prompts:
        print(f"\n=== {name} (L={len(toks)}, eval={n_steps-1} tokens) ===", flush=True)
        pc.clear()
        rt.forward.reset()
        rt._prefill_chunks(toks[:-1], 0, len(toks) - 1, chat=False)
        snap = pc.capture(toks[:-1], rt.forward.cache, None)
        last_tok = toks[-1]

        oracle = run_oracle(rt, pc, snap, last_tok, n_steps)
        oracle_speeds.append(oracle["steady_tok_s"])
        print(
            f"  {'EXACT Q8_0 ORACLE':24s} | KL mean=0.0000 med=0.0000 p95=0.0000 | "
            f"agree=100.0% flip= 0.0% top5=100.0% | {oracle['steady_tok_s']:5.1f} tok/s | free={oracle['free_vram_mib']:.0f} MiB",
            flush=True,
        )

        dom_rows = []
        for lbl, cfg in configs:
            r = eval_config(rt, pc, snap, last_tok, oracle, cfg, lbl)
            pooled_kls[lbl].extend(r["kls"])
            pooled_flips[lbl] += round(r["flip_rate"] * r["n_eval"])
            pooled_n[lbl] += r["n_eval"]
            pooled_top5[lbl].append(r["top5_overlap"])
            pooled_tok_s[lbl].append(r["steady_tok_s"])
            pooled_lru[lbl].append(r["lru_hit_rate"])
            r_save = {k: v for k, v in r.items() if k != "kls"}
            dom_rows.append(r_save)

        results["per_domain"][name] = {
            "prompt_len": len(toks),
            "oracle_steady_tok_s": oracle["steady_tok_s"],
            "oracle_free_vram_mib": oracle["free_vram_mib"],
            "configs": dom_rows,
        }
        pc.clear()
        del snap
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== POOLED ACROSS ALL {len(prompts)} DOMAINS ({pooled_n[configs[0][0]]} TOKENS TOTAL) ===", flush=True)
    print(f"  {'EXACT Q8_0 ORACLE':24s} | mean_speed={np.mean(oracle_speeds):.1f} tok/s", flush=True)
    for lbl, _ in configs:
        arr = np.array(pooled_kls[lbl], dtype=np.float64)
        flip_r = pooled_flips[lbl] / pooled_n[lbl]
        p_row = {
            "n_tokens": pooled_n[lbl],
            "mean_kl": float(arr.mean()),
            "median_kl": float(np.median(arr)),
            "p95_kl": float(np.percentile(arr, 95)),
            "p99_kl": float(np.percentile(arr, 99)),
            "flip_rate": flip_r,
            "agreement_p": 1.0 - flip_r,
            "top5_overlap": float(np.mean(pooled_top5[lbl])),
            "mean_steady_tok_s": float(np.mean(pooled_tok_s[lbl])),
            "mean_lru_hit_rate": float(np.mean(pooled_lru[lbl])),
        }
        results["pooled"][lbl] = p_row
        print(
            f"  {lbl:24s} | KL mean={p_row['mean_kl']:.4f} med={p_row['median_kl']:.4f} "
            f"p95={p_row['p95_kl']:.4f} p99={p_row['p99_kl']:.4f} | "
            f"agree={p_row['agreement_p']*100:5.1f}% flip={p_row['flip_rate']*100:4.1f}% "
            f"top5={p_row['top5_overlap']*100:5.1f}% | {p_row['mean_steady_tok_s']:5.1f} tok/s | "
            f"LRU={p_row['mean_lru_hit_rate']*100:5.1f}%",
            flush=True,
        )

    out_path = ROOT / "experiment_results/cluster_kv_multidomain_kl.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved pooled multi-domain KL results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
