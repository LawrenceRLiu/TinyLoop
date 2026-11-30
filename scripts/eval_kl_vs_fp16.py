"""Measure end-to-end KL(P_FP16_KV || P_approx) across 5 diverse 4K-8K domains (640 tokens total).

Isolates:
  1. Dense Q8_0 KV vs Dense FP16 KV
  2. Q8_0 KV + ClusterKV (k=512 B=16 cold=True) vs Dense FP16 KV
  3. Q8_0 KV + ClusterKV (k=1024 B=32 cold=True) vs Dense FP16 KV
  4. Q8_0 KV + ClusterKV (k=1024 B=32 cold=False) vs Dense FP16 KV
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from inference_engine.cluster_kv import ClusterKVConfig, ClusterKVManager
from inference_engine.prefix_cache import PrefixCache
from inference_engine.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]


def build_prompts(rt: Runtime) -> list[tuple[str, list[int]]]:
    lb = [json.loads(l) for l in (ROOT / "data/prefill/longbench_v2_prefill.jsonl").read_text().splitlines() if l.strip()]
    swe = [json.loads(l) for l in (ROOT / "data/prefill/swe_agent_trajectories.jsonl").read_text().splitlines() if l.strip()]

    def make_lb(rec: dict, max_len: int) -> list[int]:
        q_part = rt.prompt_tokens(f"\n\nQuestion: {rec['question']}\nAnswer carefully based on the context:\n")
        ctx_part = rt.prompt_tokens(rec["context"])[: max_len - len(q_part)]
        return ctx_part + q_part

    parts = []
    for msg in swe[0]["messages"]:
        role = msg.get("role", "user")
        c = msg.get("content", "")
        if isinstance(c, list):
            c = "\n".join(str(x) for x in c)
        parts.append(f"[{role.upper()}]\n{c}")
    parts.append("\n[ASSISTANT]\nNext diagnostic step and exact patch:")
    swe_toks = rt.prompt_tokens("\n\n".join(parts))[:8192]

    return [
        ("LB-8K CodeRepo", make_lb(lb[10], 8192)),
        ("LB-8K Literary", make_lb(lb[9], 8192)),
        ("LB-8K ManyShot", make_lb(lb[11], 8192)),
        ("LB-4K Dialogue", make_lb(lb[6], 4096)),
        ("SWE-Agent ToolCall", swe_toks),
    ]


def kl_and_metrics(ref_logits: torch.Tensor, approx_logits: torch.Tensor) -> tuple[float, bool, float]:
    r = ref_logits.float()
    a = approx_logits.float()
    log_p = torch.log_softmax(r, dim=-1)
    log_q = torch.log_softmax(a, dim=-1)
    kl = float((log_p.exp() * (log_p - log_q)).sum().item())
    top1_eq = int(r.argmax().item()) == int(a.argmax().item())
    top5_r = set(torch.topk(r, 5).indices.tolist())
    top5_a = set(torch.topk(a, 5).indices.tolist())
    return kl, top1_eq, len(top5_r & top5_a) / 5.0


def run_fp16_phase(out_path: Path, n_steps: int = 129) -> None:
    rt = Runtime(expert_cache_mib=5500, spec_draft=0, kv_cache_type="f16", prefix_cache_mib=0)
    prompts = build_prompts(rt)
    rt.forward.reset()
    rt._prefill_chunks(prompts[0][1][:64], 0, 64, chat=False)
    torch.cuda.synchronize()

    saved = {}
    for name, toks in prompts:
        print(f"[FP16 Oracle] {name} (L={len(toks)})...", flush=True)
        rt.forward.reset()
        rt.prefill(toks, chat=False)
        tokens = [int(rt.forward.last.argmax().item())]
        logits_fp16 = [rt.forward.last.half().cpu().clone()]
        for _ in range(n_steps - 1):
            rt.forward.decode([tokens[-1]], True)
            lg = rt.forward.last.half().cpu().clone()
            logits_fp16.append(lg)
            tokens.append(int(lg.argmax().item()))
        saved[name] = {
            "prompt": toks,
            "tokens": tokens,
            "logits": torch.stack(logits_fp16, dim=0),  # [129, vocab] fp16
        }
    torch.save(saved, out_path)


def run_q8_phase(ref_path: Path) -> None:
    ref_data = torch.load(ref_path, weights_only=True)
    rt = Runtime(expert_cache_mib=5500, spec_draft=0, kv_cache_type="q8_0", prefix_cache_mib=0)
    deq_fn = rt.forward.model.model.layers[5].self_attn.dequantize_kv_q8_f16
    q_fn = rt.forward.cache.quantize_q8
    pc = PrefixCache(budget_mib=4096)

    first_prompt = next(iter(ref_data.values()))["prompt"]
    rt.forward.reset()
    rt._prefill_chunks(first_prompt[:64], 0, 64, chat=False)
    torch.cuda.synchronize()

    configs: list[tuple[str, ClusterKVConfig | None]] = [
        ("Dense Q8_0 KV", None),
        ("Q8 + Cluster k=512 B=16", ClusterKVConfig(top_k_tokens=512, target_cluster_size=16, max_cluster_size=32, lru_slots=128, use_cold_summary=True)),
        ("Q8 + Cluster k=1024 B=32", ClusterKVConfig(top_k_tokens=1024, target_cluster_size=32, max_cluster_size=64, lru_slots=64, use_cold_summary=True)),
        ("Q8 + Cluster k=1024 no-cold", ClusterKVConfig(top_k_tokens=1024, target_cluster_size=32, max_cluster_size=64, lru_slots=64, use_cold_summary=False)),
    ]

    pooled_kls: dict[str, list[float]] = {lbl: [] for lbl, _ in configs}
    pooled_flips: dict[str, int] = {lbl: 0 for lbl, _ in configs}
    pooled_top5: dict[str, list[float]] = {lbl: [] for lbl, _ in configs}
    per_domain: dict = {}

    for name, rec in ref_data.items():
        toks = rec["prompt"]
        ref_tokens = rec["tokens"]
        ref_logits = rec["logits"]  # [129, vocab] fp16
        n_eval = len(ref_tokens) - 1

        print(f"\n=== vs DENSE FP16 KV ORACLE: {name} (L={len(toks)}, eval={n_eval}) ===", flush=True)
        pc.clear()
        rt.forward.reset()
        rt._prefill_chunks(toks[:-1], 0, len(toks) - 1, chat=False)
        snap = pc.capture(toks[:-1], rt.forward.cache, None)
        last_tok = toks[-1]

        dom_rows = []
        for lbl, cfg in configs:
            rt.forward.reset()
            pc.restore(snap, rt.forward.cache, None, config=rt.forward.model.config)
            if cfg is not None:
                rt.forward.cache.cluster_kv = ClusterKVManager(cfg, quantize_q8=q_fn, dequantize_q8_f16=deq_fn)
            else:
                rt.forward.cache.cluster_kv = None
            rt.forward.decode([last_tok], True)
            rt.forward.begin_decode()

            kls = []
            flips = 0
            top5s = []
            for i in range(n_eval):
                rt.forward.decode([ref_tokens[i]], True)
                kl, eq, t5 = kl_and_metrics(ref_logits[i + 1], rt.forward.last.cpu())
                kls.append(kl)
                if not eq:
                    flips += 1
                top5s.append(t5)
            arr = np.array(kls, dtype=np.float64)
            pooled_kls[lbl].extend(kls)
            pooled_flips[lbl] += flips
            pooled_top5[lbl].append(float(np.mean(top5s)))
            row = {
                "label": lbl,
                "mean_kl": float(arr.mean()),
                "median_kl": float(np.median(arr)),
                "p95_kl": float(np.percentile(arr, 95)),
                "p99_kl": float(np.percentile(arr, 99)),
                "agreement_p": 1.0 - flips / n_eval,
                "flip_rate": flips / n_eval,
                "top5_overlap": float(np.mean(top5s)),
            }
            dom_rows.append(row)
            print(
                f"  {lbl:28s} | KL mean={row['mean_kl']:.4f} med={row['median_kl']:.4f} "
                f"p95={row['p95_kl']:.4f} p99={row['p99_kl']:.4f} | "
                f"agree={row['agreement_p']*100:5.1f}% flip={row['flip_rate']*100:4.1f}% top5={row['top5_overlap']*100:5.1f}%",
                flush=True,
            )
        per_domain[name] = dom_rows
        pc.clear()
        del snap
        gc.collect()
        torch.cuda.empty_cache()

    n_tot = len(pooled_kls[configs[0][0]])
    print(f"\n=== POOLED vs DENSE FP16 KV ORACLE ACROSS 5 DOMAINS ({n_tot} TOKENS TOTAL) ===", flush=True)
    pooled_out = {}
    for lbl, _ in configs:
        arr = np.array(pooled_kls[lbl], dtype=np.float64)
        flip_r = pooled_flips[lbl] / n_tot
        row = {
            "n_tokens": n_tot,
            "mean_kl": float(arr.mean()),
            "median_kl": float(np.median(arr)),
            "p95_kl": float(np.percentile(arr, 95)),
            "p99_kl": float(np.percentile(arr, 99)),
            "agreement_p": 1.0 - flip_r,
            "flip_rate": flip_r,
            "top5_overlap": float(np.mean(pooled_top5[lbl])),
        }
        pooled_out[lbl] = row
        print(
            f"  {lbl:28s} | KL mean={row['mean_kl']:.4f} med={row['median_kl']:.4f} "
            f"p95={row['p95_kl']:.4f} p99={row['p99_kl']:.4f} | "
            f"agree={row['agreement_p']*100:5.1f}% flip={row['flip_rate']*100:4.1f}% top5={row['top5_overlap']*100:5.1f}%",
            flush=True,
        )

    out_file = ROOT / "experiment_results/cluster_kv_vs_fp16_kl.json"
    out_file.write_text(json.dumps({"per_domain": per_domain, "pooled": pooled_out}, indent=2))
    print(f"\nSaved FP16-oracle KL ladder to {out_file}", flush=True)


def main():
    if "--phase-fp16" in sys.argv:
        run_fp16_phase(Path(sys.argv[sys.argv.index("--phase-fp16") + 1]))
    elif "--phase-q8" in sys.argv:
        run_q8_phase(Path(sys.argv[sys.argv.index("--phase-q8") + 1]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fp16_oracle.pt"
            subprocess.run([sys.executable, __file__, "--phase-fp16", str(p)], cwd=ROOT, check=True)
            subprocess.run([sys.executable, __file__, "--phase-q8", str(p)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
