"""Evaluate Idea 1 ClusterKV (Local 1K + VRAM LRU + Cold Summaries) vs Exact Q8_0 Oracle.

Measures per-token teacher-forced agreement p (and implied speculative acceptance length),
KL divergence, logit cosine similarity, VRAM LRU hit rate, PCIe fetch overhead, decode speed,
and 16K Needle-in-a-Haystack retrieval across ablations.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter

import torch

from inference_engine.cluster_kv import ClusterKVConfig, ClusterKVManager
from inference_engine.prefix_cache import PrefixCache
from inference_engine.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]


def kl_div_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    log_p = torch.log_softmax(p_logits.float(), dim=-1)
    log_q = torch.log_softmax(q_logits.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum().item())


def build_niah_prompt(rt: Runtime, haystack_toks: list[int], total_len: int, depth: float, passkey: str) -> list[int]:
    needle_str = f"\n\n[INTERNAL LOG] The secret verification passkey for project Orion is {passkey}. Remember this number.\n\n"
    question_str = "\n\nQuestion: What is the secret verification passkey for project Orion? Respond with only the 6-digit number.\nAnswer:"
    needle_toks = rt.prompt_tokens(needle_str)
    q_toks = rt.prompt_tokens(question_str)
    body_len = total_len - len(needle_toks) - len(q_toks)
    split = int(body_len * depth)
    return haystack_toks[:split] + needle_toks + haystack_toks[split:body_len] + q_toks


def restore_prefill(rt: Runtime, snap, last_token: int, cfg: ClusterKVConfig | None) -> float:
    """Restore exact prefill KV snapshot from RAM, process last token, and enter decode (with or without ClusterKV)."""
    rt.forward.reset()
    pc = rt.prefix_cache
    pc.restore(snap, rt.forward.cache, None, config=rt.forward.model.config)
    # Attach ClusterKVManager BEFORE begin_decode if requested
    if cfg is not None:
        rt.forward.cache.cluster_kv = ClusterKVManager(
            cfg,
            quantize_q8=rt.forward.cache.quantize_q8,
            dequantize_q8_f16=rt._dequantize_kv_q8_f16,
        )
    else:
        rt.forward.cache.cluster_kv = None
    rt.forward.decode([last_token], True)
    t0 = perf_counter()
    rt.forward.begin_decode()
    torch.cuda.synchronize()
    return (perf_counter() - t0) * 1000.0


def run_oracle(rt: Runtime, snap, last_token: int, n_steps: int):
    """Run exact dense Q8_0 oracle for n_steps greedy tokens, capturing logits & tokens."""
    restore_prefill(rt, snap, last_token, None)
    oracle_tokens: list[int] = []
    oracle_logits: list[torch.Tensor] = []

    # Step 0 prediction comes from prefill's last logits
    logits0 = rt.forward.last.float().cpu().clone()
    tok = int(logits0.argmax().item())
    oracle_tokens.append(tok)
    oracle_logits.append(logits0)

    torch.cuda.synchronize()
    t0 = perf_counter()
    for _ in range(n_steps - 1):
        rt.forward.decode([tok], True)
        lg = rt.forward.last.float().cpu().clone()
        tok = int(lg.argmax().item())
        oracle_tokens.append(tok)
        oracle_logits.append(lg)
    torch.cuda.synchronize()
    dt = perf_counter() - t0
    free_mib = torch.cuda.mem_get_info()[0] / (1024 * 1024)
    return {
        "tokens": oracle_tokens,
        "logits": oracle_logits,
        "decode_tok_s": (n_steps - 1) / max(dt, 1e-6),
        "free_vram_mib": free_mib,
    }


def eval_teacher_forced(
    rt: Runtime,
    snap,
    last_token: int,
    oracle: dict,
    cfg: ClusterKVConfig,
    label: str,
) -> dict:
    """Measure teacher-forced per-token agreement p vs exact Q8_0 oracle."""
    build_ms = restore_prefill(rt, snap, last_token, cfg)
    oracle_tokens = oracle["tokens"]
    oracle_logits = oracle["logits"]
    n_steps = len(oracle_tokens)

    # Step 0 logits come from exact prefill (always match); evaluate steps 1 .. n_steps-1
    # (every single one uses ClusterKV decode attention!)
    matches = 0
    kls: list[float] = []
    coss: list[float] = []
    max_diffs: list[float] = []

    torch.cuda.synchronize()
    t0 = perf_counter()
    for i in range(n_steps - 1):
        rt.forward.decode([oracle_tokens[i]], True)
        lg = rt.forward.last.float().cpu()
        ref = oracle_logits[i + 1]
        if int(lg.argmax().item()) == int(ref.argmax().item()):
            matches += 1
        kls.append(kl_div_logits(ref, lg))
        coss.append(
            float(torch.nn.functional.cosine_similarity(ref.unsqueeze(0), lg.unsqueeze(0)).item())
        )
        max_diffs.append(float((ref - lg).abs().max().item()))
    torch.cuda.synchronize()
    dt = perf_counter() - t0

    n_eval = n_steps - 1
    p = matches / n_eval
    exp_accept = (1.0 / (1.0 - p)) if p < 1.0 else float("inf")
    cstats = rt.forward.cache.cluster_kv.summary_stats()
    free_mib = torch.cuda.mem_get_info()[0] / (1024 * 1024)
    res = {
        "label": label,
        "n_eval": n_eval,
        "matches": matches,
        "agreement_p": p,
        "exp_accept_len": exp_accept,
        "mean_kl": sum(kls) / len(kls),
        "median_kl": sorted(kls)[len(kls) // 2],
        "mean_cos": sum(coss) / len(coss),
        "decode_tok_s": n_eval / max(dt, 1e-6),
        "build_ms": build_ms,
        "free_vram_mib": free_mib,
        "lru_hit_rate": cstats.get("hit_rate", 1.0),
        "fetched_mib": cstats.get("fetched_mib", 0.0),
        "fetch_ms_per_tok": cstats.get("fetch_ms", 0.0) / n_eval,
        "avg_clusters_per_head": cstats.get("avg_clusters_per_head", 0.0),
        "splits": cstats.get("splits", 0),
        "online_inserts": cstats.get("online_inserts", 0),
    }
    print(
        f"  {label:30s} | p={p*100:5.1f}% ({matches:2d}/{n_eval}) E[L]={exp_accept:5.1f} | "
        f"KL={res['mean_kl']:.4f} cos={res['mean_cos']:.5f} | "
        f"LRU={res['lru_hit_rate']*100:5.1f}% fetch={res['fetch_ms_per_tok']:.2f}ms/t | "
        f"{res['decode_tok_s']:5.1f} tok/s | free={free_mib:.0f} MiB | build={build_ms:.0f}ms",
        flush=True,
    )
    return res


def eval_niah_greedy(rt: Runtime, snap, last_token: int, cfg: ClusterKVConfig | None, passkey: str, n_gen: int = 16) -> tuple[bool, str]:
    restore_prefill(rt, snap, last_token, cfg)
    tok = int(rt.forward.last.argmax().item())
    out_toks = [tok]
    for _ in range(n_gen - 1):
        rt.forward.decode([tok], True)
        tok = int(rt.forward.last.argmax().item())
        out_toks.append(tok)
        if rt.forward.is_end(tok):
            break
    text = b"".join(rt.forward.piece(t) for t in out_toks).decode("utf-8", errors="replace").strip()
    return (passkey in text), text


def main():
    rt = Runtime(
        expert_cache_mib=6000,
        spec_draft=0,
        kv_cache_type="q8_0",
        prefix_cache_mib=0,
    )
    # Grab dequant function handle from layer 5 self_attn
    rt._dequantize_kv_q8_f16 = rt.forward.model.model.layers[5].self_attn.dequantize_kv_q8_f16
    rt.prefix_cache = PrefixCache(budget_mib=4096)

    recs = [json.loads(line) for line in (ROOT / "data/prefill/longbench_v2_prefill.jsonl").read_text().splitlines() if line.strip()]
    all_ctx = "\n\n".join(r["context"] for r in recs if r["target_tokens"] >= 4096)
    long_toks = rt.prompt_tokens(all_ctx)
    rec8 = next(r for r in recs if r["target_tokens"] == 8192)
    q_suffix = rt.prompt_tokens("\n\nSummarize the key findings and details from the passage above concisely:\n")
    toks_8k = rt.prompt_tokens(rec8["context"])[: 8192 - len(q_suffix)] + q_suffix
    toks_16k = long_toks[: 16384 - len(q_suffix)] + q_suffix

    # Warmup
    rt.forward.reset()
    rt._prefill_chunks(toks_8k[:64], 0, 64, chat=False)
    torch.cuda.synchronize()

    n_eval_steps = 65  # 64 evaluated decode steps
    all_results: dict = {}

    for name, prompt_toks in (("LongBench-8K", toks_8k), ("LongBench-16K", toks_16k)):
        print(f"\n=== {name} (L={len(prompt_toks)}, eval={n_eval_steps-1} tokens) ===", flush=True)
        rt.prefix_cache.clear()
        rt.forward.reset()
        rt._prefill_chunks(prompt_toks[:-1], 0, len(prompt_toks) - 1, chat=False)
        snap = rt.prefix_cache.capture(prompt_toks[:-1], rt.forward.cache, None)
        last_tok = prompt_toks[-1]

        oracle = run_oracle(rt, snap, last_tok, n_eval_steps)
        oracle_text = b"".join(rt.forward.piece(t) for t in oracle["tokens"][:24]).decode("utf-8", errors="replace").replace("\n", "\\n")
        print(
            f"  {'EXACT Q8_0 ORACLE':30s} | p=100.0% ({n_eval_steps-1}/{n_eval_steps-1}) | "
            f"{oracle['decode_tok_s']:5.1f} tok/s | free={oracle['free_vram_mib']:.0f} MiB | "
            f"sample='{oracle_text[:60]}'",
            flush=True,
        )

        configs = [
            ("k=512  dot  cold=True", ClusterKVConfig(top_k_tokens=512, lru_slots=64, use_cold_summary=True, route_mode="dot")),
            ("k=512  dot  cold=False", ClusterKVConfig(top_k_tokens=512, lru_slots=64, use_cold_summary=False, route_mode="dot")),
            ("k=1024 dot  cold=True", ClusterKVConfig(top_k_tokens=1024, lru_slots=64, use_cold_summary=True, route_mode="dot")),
            ("k=1024 dot  cold=False", ClusterKVConfig(top_k_tokens=1024, lru_slots=64, use_cold_summary=False, route_mode="dot")),
            ("k=1024 mass cold=True", ClusterKVConfig(top_k_tokens=1024, lru_slots=64, use_cold_summary=True, route_mode="mass")),
            ("k=1024 dot  a=0.25 cold=True", ClusterKVConfig(top_k_tokens=1024, lru_slots=64, use_cold_summary=True, route_mode="dot", radius_alpha=0.25)),
            ("k=2048 dot  cold=True", ClusterKVConfig(top_k_tokens=2048, lru_slots=96, use_cold_summary=True, route_mode="dot")),
        ]
        rows = []
        for label, cfg in configs:
            rows.append(eval_teacher_forced(rt, snap, last_tok, oracle, cfg, label))
        all_results[name] = {
            "oracle_decode_tok_s": oracle["decode_tok_s"],
            "oracle_free_vram_mib": oracle["free_vram_mib"],
            "ablations": rows,
        }
        rt.prefix_cache.clear()
        del snap
        gc.collect()
        torch.cuda.empty_cache()

    # 3. 16K Needle-in-a-Haystack Retrieval @ 20% and 50% depths (strictly in Far region!)
    print("\n=== 16K Needle-in-a-Haystack Retrieval ===", flush=True)
    niah_results = {}
    for depth, passkey in ((0.20, "849271"), (0.50, "394815")):
        niah_toks = build_niah_prompt(rt, long_toks, 16384, depth, passkey)
        rt.prefix_cache.clear()
        rt.forward.reset()
        rt._prefill_chunks(niah_toks[:-1], 0, len(niah_toks) - 1, chat=False)
        snap = rt.prefix_cache.capture(niah_toks[:-1], rt.forward.cache, None)
        last_tok = niah_toks[-1]

        ok_o, txt_o = eval_niah_greedy(rt, snap, last_tok, None, passkey)
        print(f"  depth={int(depth*100):2d}% ({passkey}) | {'ORACLE':24s}: hit={ok_o!s:5s} | out={txt_o!r}", flush=True)
        d_rows = {"oracle": {"hit": ok_o, "out": txt_o}}
        for label, cfg in (
            ("k=512  dot  cold=True", ClusterKVConfig(top_k_tokens=512, lru_slots=64, use_cold_summary=True, route_mode="dot")),
            ("k=1024 dot  cold=True", ClusterKVConfig(top_k_tokens=1024, lru_slots=64, use_cold_summary=True, route_mode="dot")),
            ("k=1024 dot  cold=False", ClusterKVConfig(top_k_tokens=1024, lru_slots=64, use_cold_summary=False, route_mode="dot")),
            ("k=1024 mass cold=True", ClusterKVConfig(top_k_tokens=1024, lru_slots=64, use_cold_summary=True, route_mode="mass")),
            ("k=2048 dot  cold=True", ClusterKVConfig(top_k_tokens=2048, lru_slots=96, use_cold_summary=True, route_mode="dot")),
        ):
            ok_c, txt_c = eval_niah_greedy(rt, snap, last_tok, cfg, passkey)
            print(f"  depth={int(depth*100):2d}% ({passkey}) | {label:24s}: hit={ok_c!s:5s} | out={txt_c!r}", flush=True)
            d_rows[label] = {"hit": ok_c, "out": txt_c}
        niah_results[f"depth_{int(depth*100)}"] = d_rows
        rt.prefix_cache.clear()
        del snap
        gc.collect()
        torch.cuda.empty_cache()

    all_results["NIAH-16K"] = niah_results
    out_file = ROOT / "experiment_results/cluster_kv_idea1_eval.json"
    out_file.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
