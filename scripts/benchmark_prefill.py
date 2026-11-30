"""Benchmark long-context cold prefill (LongBench-v2) and multi-turn prefix caching (SWE-agent)."""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

import torch

ROOT = Path(__file__).resolve().parents[1]
LONGBENCH_PATH = ROOT / "data/prefill/longbench_v2_prefill.jsonl"
SWE_AGENT_PATH = ROOT / "data/prefill/swe_agent_trajectories.jsonl"
LLAMA_SERVER = ROOT / "baselines/llama.cpp/build/bin/llama-server"
CHECKPOINT = ROOT / "baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf"


def git_rev(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _swe_turns(record: dict) -> list[list[dict]]:
    """Return progressive multi-turn message prefixes ending at each user message."""
    msgs = record["messages"]
    turns = []
    for idx, msg in enumerate(msgs):
        if msg["role"] == "user":
            turns.append(msgs[: idx + 1])
    return turns


def run_inkling_longbench(args) -> dict:
    from inference_engine.runtime import Runtime

    rt = Runtime(
        expert_cache_mib=args.expert_cache_mib,
        spec_draft=args.spec_draft,
        prefix_cache_mib=0,
        kv_cache_type=args.kv_cache_type,
    )
    recs = load_jsonl(LONGBENCH_PATH)
    buckets = sorted({r["target_tokens"] for r in recs})
    if args.buckets:
        wanted = {int(b) for b in args.buckets.split(",")}
        buckets = [b for b in buckets if b in wanted]

    # Recorded and discarded warmup
    warmup_toks = rt.prompt_tokens(recs[0]["context"])[:64]
    t_w0 = time.perf_counter()
    rt.forward.reset()
    rt.prefill(warmup_toks, chat=False)
    torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    rows = []
    for bucket in buckets:
        bucket_recs = [r for r in recs if r["target_tokens"] == bucket][: args.limit_per_bucket]
        for rec in bucket_recs:
            toks = rt.prompt_tokens(rec["context"])[:bucket]
            rt.forward.reset()
            st0 = dict(rt.forward.store.expert_cache_stats()) if rt.expert_cache_mib else {}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rt.prefill(toks, chat=False)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            st1 = dict(rt.forward.store.expert_cache_stats()) if rt.expert_cache_mib else {}
            free_mib = torch.cuda.mem_get_info()[0] / (1024 * 1024)
            row = {
                "id": rec["id"],
                "bucket": bucket,
                "prompt_tokens": len(toks),
                "ttft_ms": round(ttft_ms, 2),
                "prefill_tok_s": round(len(toks) / (ttft_ms / 1000.0), 2),
                "miss_stream_ms": round(
                    st1.get("cpu_miss_ms", 0.0) - st0.get("cpu_miss_ms", 0.0), 2
                ),
                "top1": int(rt.forward.last.argmax().item()),
                "free_vram_mib": round(free_mib, 1),
            }
            rows.append(row)
            print(
                f"  [inkling LBv2 L={bucket:4d}] {rec['id']}: "
                f"ttft={row['ttft_ms']:7.1f} ms ({row['prefill_tok_s']:6.1f} tok/s) "
                f"miss={row['miss_stream_ms']:6.1f} ms free={row['free_vram_mib']:.0f} MiB",
                flush=True,
            )

    summary = {}
    for bucket in buckets:
        b_rows = [r for r in rows if r["bucket"] == bucket]
        tot_tok = sum(r["prompt_tokens"] for r in b_rows)
        tot_ms = sum(r["ttft_ms"] for r in b_rows)
        summary[str(bucket)] = {
            "count": len(b_rows),
            "mean_ttft_ms": round(tot_ms / len(b_rows), 2),
            "pooled_prefill_tok_s": round(tot_tok / (tot_ms / 1000.0), 2),
            "min_free_vram_mib": round(min(r["free_vram_mib"] for r in b_rows), 1),
        }
    return {
        "suite": "longbench",
        "engine": "inkling",
        "config": {
            "expert_cache_mib": args.expert_cache_mib,
            "spec_draft": args.spec_draft,
            "prefix_cache_mib": 0,
            "kv_cache_type": args.kv_cache_type,
        },
        "warmup_ms": round(warmup_ms, 2),
        "summary_by_bucket": summary,
        "requests": rows,
    }


def run_inkling_swe_agent(args) -> dict:
    from inference_engine.runtime import Runtime

    recs = load_jsonl(SWE_AGENT_PATH)
    # Build per-trajectory tokenized turn lists once using a shared Runtime
    rt = Runtime(
        expert_cache_mib=args.expert_cache_mib,
        spec_draft=args.spec_draft,
        prefix_cache_mib=args.prefix_cache_mib,
        kv_cache_type=args.kv_cache_type,
    )

    # Warmup (discarded)
    w_toks = rt.prompt_messages(recs[0]["messages"][:2], effort="low")[:64]
    t_w0 = time.perf_counter()
    rt.forward.reset()
    rt.prefill(w_toks, chat=False)
    torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    trajs = []
    for rec in recs:
        turn_toks = []
        for msgs in _swe_turns(rec):
            toks = rt.prompt_messages(msgs, effort="low")
            if len(toks) > 8192:
                toks = toks[:8192]
            turn_toks.append(toks)
        trajs.append({"id": rec["instance_id"], "turns": turn_toks})

    def run_mode(mode_name: str, use_cache: bool, interleaved: bool):
        if rt.prefix_cache is not None:
            rt.prefix_cache.clear()
            rt.prefix_cache.reset_stats()
        rt._live_tokens = []
        rt.forward.reset()
        if rt.drafter is not None:
            rt.drafter.reset()

        saved_pc = rt.prefix_cache
        if not use_cache:
            rt.prefix_cache = None

        schedule = []
        if interleaved:
            max_turns = max(len(t["turns"]) for t in trajs)
            for ti in range(max_turns):
                for tj in trajs:
                    if ti < len(tj["turns"]):
                        schedule.append((tj["id"], ti + 1, tj["turns"][ti]))
        else:
            for tj in trajs:
                for ti, toks in enumerate(tj["turns"]):
                    schedule.append((tj["id"], ti + 1, toks))

        rows = []
        for inst_id, turn_no, toks in schedule:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rt.prefill(toks, chat=True, manage_reset=True)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            info = dict(rt._last_prefill_info)
            top1 = int(rt.forward.last.argmax().item())
            rows.append(
                {
                    "instance_id": inst_id,
                    "turn": turn_no,
                    "prompt_tokens": len(toks),
                    "ttft_ms": round(ttft_ms, 2),
                    "eff_prefill_tok_s": round(len(toks) / (ttft_ms / 1000.0), 2),
                    "source": info.get("source", "cold"),
                    "reused_tokens": info.get("reused_tokens", 0),
                    "computed_tokens": info.get("computed_tokens", len(toks)),
                    "restore_ms": info.get("restore_ms", 0.0),
                    "top1": top1,
                }
            )

        pc_stats = rt.prefix_cache.stats() if rt.prefix_cache is not None else {}
        rt.prefix_cache = saved_pc

        tot_tok = sum(r["prompt_tokens"] for r in rows)
        tot_reused = sum(r["reused_tokens"] for r in rows)
        tot_ms = sum(r["ttft_ms"] for r in rows)
        turn2p = [r for r in rows if r["turn"] >= 2]
        t2_tok = sum(r["prompt_tokens"] for r in turn2p)
        t2_ms = sum(r["ttft_ms"] for r in turn2p)
        summary = {
            "turns": len(rows),
            "total_prompt_tokens": tot_tok,
            "total_reused_tokens": tot_reused,
            "token_reuse_pct": round(100.0 * tot_reused / tot_tok, 2),
            "total_ttft_ms": round(tot_ms, 2),
            "mean_ttft_ms": round(tot_ms / len(rows), 2),
            "eff_prefill_tok_s": round(tot_tok / (tot_ms / 1000.0), 2),
            "turn2plus_mean_ttft_ms": round(t2_ms / len(turn2p), 2) if turn2p else 0.0,
            "turn2plus_eff_tok_s": round(t2_tok / (t2_ms / 1000.0), 2) if t2_ms else 0.0,
            "prefix_cache_stats": pc_stats,
        }
        print(
            f"  [inkling SWE {mode_name:17s}] turns={len(rows)} "
            f"mean_ttft={summary['mean_ttft_ms']:7.1f} ms "
            f"(T2+={summary['turn2plus_mean_ttft_ms']:6.1f} ms) | "
            f"eff={summary['eff_prefill_tok_s']:7.1f} tok/s | "
            f"reuse={summary['token_reuse_pct']:5.1f}%",
            flush=True,
        )
        return {"summary": summary, "requests": rows}

    cold = run_mode("cold", use_cache=False, interleaved=False)
    warm_seq = run_mode("warm-sequential", use_cache=True, interleaved=False)
    warm_int = run_mode("warm-interleaved", use_cache=True, interleaved=True)

    # Verify top-1 parity between cold and both warm modes!
    cold_by_key = {(r["instance_id"], r["turn"]): r["top1"] for r in cold["requests"]}
    seq_matches = sum(
        1 for r in warm_seq["requests"] if r["top1"] == cold_by_key[(r["instance_id"], r["turn"])]
    )
    int_matches = sum(
        1 for r in warm_int["requests"] if r["top1"] == cold_by_key[(r["instance_id"], r["turn"])]
    )
    print(
        f"  [parity check] warm-seq top1 match={seq_matches}/{len(cold_by_key)} | "
        f"warm-interleaved top1 match={int_matches}/{len(cold_by_key)}",
        flush=True,
    )
    return {
        "suite": "swe-agent",
        "engine": "inkling",
        "config": {
            "expert_cache_mib": args.expert_cache_mib,
            "spec_draft": args.spec_draft,
            "prefix_cache_mib": args.prefix_cache_mib,
            "kv_cache_type": args.kv_cache_type,
        },
        "warmup_ms": round(warmup_ms, 2),
        "cold": cold,
        "warm_sequential": warm_seq,
        "warm_interleaved": warm_int,
        "parity": {
            "warm_sequential_top1_matches": seq_matches,
            "warm_interleaved_top1_matches": int_matches,
            "total_turns": len(cold_by_key),
        },
    }


def _llama_post(url: str, payload: dict) -> dict:
    req = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode())


def _wait_llama_ready(base_url: str, proc: subprocess.Popen):
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urlopen(base_url + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (OSError, ValueError):
            time.sleep(0.5)
    raise RuntimeError("llama-server did not become ready in time")


def run_llama_longbench(args) -> dict:
    from inference_engine.runtime import Runtime

    # Tokenize identically using our tokenizer (zero GPU load needed: use llama.cpp tokenize endpoint!)
    port = 18089
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(CHECKPOINT),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--parallel", "1",
        "--ctx-size", "12288",
        "--batch-size", "512",
        "--ubatch-size", "64",
        "--n-gpu-layers", "99",
        "--fit", "off",
        "--no-op-offload",
        "--flash-attn", "on",
        "--cache-type-k", args.kv_cache_type,
        "--cache-type-v", args.kv_cache_type,
        "--cache-ram", "0",
        "--no-cache-prompt",
        "--no-context-shift",
        "--no-webui",
        "--threads", "8",
        "--threads-batch", "8",
        "--override-tensor",
        r"^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU",
    ]
    del Runtime
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait_llama_ready(base_url, proc)
        recs = load_jsonl(LONGBENCH_PATH)
        buckets = sorted({r["target_tokens"] for r in recs})
        if args.buckets:
            wanted = {int(b) for b in args.buckets.split(",")}
            buckets = [b for b in buckets if b in wanted]

        # Warmup (discarded)
        w_toks = _llama_post(base_url + "/tokenize", {"content": recs[0]["context"][:500]})["tokens"][:64]
        t_w0 = time.perf_counter()
        _llama_post(base_url + "/completion", {"prompt": w_toks, "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        warmup_ms = (time.perf_counter() - t_w0) * 1000.0

        rows = []
        for bucket in buckets:
            bucket_recs = [r for r in recs if r["target_tokens"] == bucket][: args.limit_per_bucket]
            for rec in bucket_recs:
                toks = _llama_post(base_url + "/tokenize", {"content": rec["context"]})["tokens"][:bucket]
                t0 = time.perf_counter()
                res = _llama_post(
                    base_url + "/completion",
                    {"prompt": toks, "n_predict": 1, "temperature": 0.0, "cache_prompt": False},
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                tim = res.get("timings", {})
                prompt_ms = float(tim.get("prompt_ms", wall_ms))
                prompt_n = int(tim.get("prompt_n", len(toks)))
                row = {
                    "id": rec["id"],
                    "bucket": bucket,
                    "prompt_tokens": prompt_n,
                    "ttft_ms": round(prompt_ms, 2),
                    "wall_ms": round(wall_ms, 2),
                    "prefill_tok_s": round(prompt_n / (prompt_ms / 1000.0), 2),
                }
                rows.append(row)
                print(
                    f"  [llama.cpp LBv2 L={bucket:4d}] {rec['id']}: "
                    f"ttft={row['ttft_ms']:7.1f} ms ({row['prefill_tok_s']:6.1f} tok/s)",
                    flush=True,
                )

        summary = {}
        for bucket in buckets:
            b_rows = [r for r in rows if r["bucket"] == bucket]
            tot_tok = sum(r["prompt_tokens"] for r in b_rows)
            tot_ms = sum(r["ttft_ms"] for r in b_rows)
            summary[str(bucket)] = {
                "count": len(b_rows),
                "mean_ttft_ms": round(tot_ms / len(b_rows), 2),
                "pooled_prefill_tok_s": round(tot_tok / (tot_ms / 1000.0), 2),
            }
        return {
            "suite": "longbench",
            "engine": "llama.cpp",
            "config": {"cmd": " ".join(cmd)},
            "warmup_ms": round(warmup_ms, 2),
            "summary_by_bucket": summary,
            "requests": rows,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    parser = argparse.ArgumentParser(description="Prefill and prefix-caching benchmark suite")
    parser.add_argument("--suite", choices=["longbench", "swe-agent"], required=True)
    parser.add_argument("--engine", choices=["inkling", "llama.cpp"], default="inkling")
    parser.add_argument("--expert-cache-mib", type=int, default=6500)
    parser.add_argument("--spec-draft", type=int, default=3)
    parser.add_argument("--prefix-cache-mib", type=int, default=4096)
    parser.add_argument("--kv-cache-type", choices=["f16", "q8_0"], default="f16")
    parser.add_argument("--buckets", default=None, help="Comma-separated LongBench buckets (e.g. 512,2048,4096,8192)")
    parser.add_argument("--limit-per-bucket", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.engine == "llama.cpp":
        if args.suite != "longbench":
            raise SystemExit("--engine llama.cpp currently supports --suite longbench")
        result = run_llama_longbench(args)
    elif args.suite == "longbench":
        result = run_inkling_longbench(args)
    else:
        result = run_inkling_swe_agent(args)

    result["timestamp_utc"] = datetime.now(UTC).isoformat()
    result["source_commit"] = git_rev(ROOT)
    if args.engine == "llama.cpp":
        result["llama_cpp_commit"] = git_rev(ROOT / "baselines/llama.cpp")

    out_path = args.output
    if out_path is None:
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_path = ROOT / "experiment_results" / f"prefill_{args.suite}_{args.engine.replace('.', '')}_{ts}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
