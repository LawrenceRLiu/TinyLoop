"""Measure sequential streamed requests against a local inference engine."""

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

from inference_engine.checkpoint import CHECKPOINT, IDENTITY, SHA256, verify
from inference_engine.runtime import (
    GRAPH_SCOPES,
    KV_CACHE_TYPES,
    resolve_decode_settings,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiment_results"
AIME = ROOT / "data/aime2026/data/train-00000-of-00001.parquet"
PROMPT_SUFFIX = "\n\nSolve the problem and give your final integer answer in \\boxed{}."


def load_dataset(dataset):
    path = AIME if dataset == "aime2026" else Path(dataset).resolve()
    if path.suffix == ".parquet":
        from pyarrow import parquet

        rows = parquet.read_table(path).to_pylist()
    elif path.suffix == ".jsonl":
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    else:
        raise ValueError("Dataset must be aime2026 or a .jsonl or .parquet file")
    problems = [
        (
            str(row.get("problem_idx", row.get("id", index))),
            row["problem"],
            row.get("answer"),
        )
        for index, row in enumerate(rows, 1)
    ]
    if not problems or len({key for key, _, _ in problems}) != len(problems):
        raise ValueError("Dataset must contain problems with unique IDs")
    if dataset == "aime2026" and len(problems) != 30:
        raise ValueError("Expected all 30 AIME 2026 problems")
    return path, problems


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class ChatEngine:
    """OpenAI-compatible streaming with optional llama.cpp server timings."""

    def __init__(self, args):
        self.args = args

    def generate(self, problem, max_tokens, seed):
        args = self.args
        payload = {
            "messages": [{"role": "user", "content": problem + PROMPT_SUFFIX}],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if seed is not None:
            payload["seed"] = seed
        if args.model:
            payload["model"] = args.model
        if args.engine == "llama.cpp":
            payload.update(
                cache_prompt=False,
                reasoning_format="deepseek",
                top_k=args.top_k,
                min_p=args.min_p,
                timings_per_token=args.steady_after > 0,
            )
        first_token = first_answer = last_token = None
        reasoning, answer = [], []
        usage, timings = {}, {}
        cutoff = (0, 0.0) if args.steady_after == 0 else None
        finish_reason = fingerprint = None
        start = time.perf_counter()
        for event in self.events(payload):
            received = time.perf_counter()
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            if args.engine == "llama.cpp" and cutoff is None and event.get("timings"):
                # llama.cpp counts the token sampled at the end of prefill.
                steps = timings["predicted_n"] - 1
                if steps >= args.steady_after:
                    cutoff = steps, timings["predicted_ms"]
            fingerprint = event.get("system_fingerprint") or fingerprint
            for choice in event.get("choices", []):
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta", {})
                thought = delta.get("reasoning_content") or ""
                content = delta.get("content") or ""
                if thought or content:
                    if first_token is None:
                        first_token = received
                    last_token = received
                    reasoning.append(thought)
                    answer.append(content)
                if content.strip() and first_answer is None:
                    first_answer = received
        elapsed = time.perf_counter() - start
        if finish_reason is None or "completion_tokens" not in usage:
            raise RuntimeError("Incomplete stream or missing completion usage")
        if args.engine == "llama.cpp" and "prompt_ms" not in timings:
            raise RuntimeError("llama.cpp stream did not supply final prefill timings")

        output_tokens = usage["completion_tokens"]
        decode_seconds = last_token - first_token if first_token is not None else None
        answer_text = "".join(answer)
        boxed = re.findall(r"\\boxed\s*\{\s*(\d{1,3})\s*\}", answer_text)
        output = json.dumps(["".join(reasoning), answer_text], ensure_ascii=False)
        if args.engine in ("inkling", "inkling-ggml"):
            cutoff = timings["skipped_decode_steps"], timings["skipped_decode_ms"]
        steady = (
            steady_window(timings, cutoff) if args.engine != "openai-compatible" else {}
        )
        return {
            **steady,
            **{
                k: v
                for k, v in timings.items()
                if k.startswith(("cpu_expert_split_", "cpu_other_split_"))
                or k in ("draft_n", "draft_n_accepted", "spec_steps", "expert_cache")
            },
            "ttft_ms": (first_token - start) * 1000
            if first_token is not None
            else None,
            "ttfat_ms": (first_answer - start) * 1000
            if first_answer is not None
            else None,
            "e2e_ms": elapsed * 1000,
            "prefill_ms": timings.get("prompt_ms"),
            "server_decode_ms": timings.get("predicted_ms"),
            "server_decode_tok_s": timings.get("predicted_per_second"),
            "decode_tok_s": (output_tokens - 1) / decode_seconds
            if decode_seconds and output_tokens > 1
            else None,
            "overall_tok_s": output_tokens / elapsed,
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": output_tokens,
            "finish_reason": finish_reason,
            "boxed_answer": int(boxed[-1]) if boxed else None,
            "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
            "system_fingerprint": fingerprint,
        }

    def events(self, payload):
        request = Request(
            self.args.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        with urlopen(request, timeout=self.args.timeout) as response:
            for line in response:
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        return
                    yield json.loads(data)
        raise RuntimeError("Stream ended before [DONE]")


class LocalEngine(ChatEngine):
    def __init__(self, args):
        from inference_engine.runtime import Runtime

        super().__init__(args)
        cluster_kv_cfg = None
        if args.cluster_kv and args.engine == "inkling":
            from inference_engine.cluster_kv import ClusterKVConfig

            cluster_kv_cfg = ClusterKVConfig(top_k_tokens=args.cluster_top_k)
        self.runtime = Runtime(
            backend="transformers" if args.engine == "inkling" else "ggml",
            execution=args.execution,
            attention=args.attention,
            short_conv=args.short_conv,
            rms_norm=args.rms_norm,
            graph_scope=args.graph_scope,
            decode_path=args.decode_path,
            spec_draft=args.spec_draft,
            spec_conf=args.spec_conf,
            expert_cache_mib=args.expert_cache_mib,
            prefetch_k=args.prefetch_k,
            prefix_cache_mib=args.prefix_cache_mib,
            kv_cache_type=args.kv_cache_type,
            cluster_kv_cfg=cluster_kv_cfg,
        )

    def events(self, payload):
        return self.runtime.stream(
            payload["messages"][0]["content"],
            payload["max_tokens"],
            payload["reasoning_effort"],
            steady_after=self.args.steady_after,
            temperature=payload["temperature"],
        )


def steady_window(timings, cutoff):
    steps = max(0, timings["predicted_n"] - 1)
    skipped, elapsed = cutoff or (steps, timings["predicted_ms"])
    count = steps - skipped
    ms = timings["predicted_ms"] - elapsed if count > 0 else 0.0
    if count < 0 or ms < 0:
        raise ValueError("Nonmonotonic server decode timing")
    return {
        "skipped_decode_steps": skipped,
        "steady_decode_tokens": count,
        "steady_decode_ms": ms,
        "steady_decode_tok_s": 1000 * count / ms if ms > 0 else None,
    }


def distribution(values):
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return dict.fromkeys(("mean", "p50", "p90", "p99")) | {"n": 0}

    def percentile(q):
        index = q * (len(ordered) - 1)
        low, high = math.floor(index), math.ceil(index)
        return ordered[low] + (index - low) * (ordered[high] - ordered[low])

    return {
        "mean": statistics.fmean(ordered),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p99": percentile(0.99),
        "n": len(ordered),
    }


def summarize(rows, elapsed):
    metrics = {
        key: distribution(row[key] for row in rows)
        for key in rows[0]
        if key.endswith(("_ms", "_tok_s", "_tokens"))
    }
    totals = {
        "requests": len(rows),
        "wall_s": elapsed,
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "length_cap_hits": sum(row["finish_reason"] == "length" for row in rows),
    }
    totals["aggregate_output_tok_s"] = totals["output_tokens"] / elapsed
    totals["requests_s"] = len(rows) / elapsed
    if "steady_decode_tokens" in rows[0]:
        tokens = sum(row["steady_decode_tokens"] for row in rows)
        ms = sum(row["steady_decode_ms"] for row in rows)
        totals["pooled_steady_decode_tok_s"] = 1000 * tokens / ms if ms else None
    scored = [row["correct"] for row in rows if row["correct"] is not None]
    totals["accuracy"] = statistics.fmean(scored) if scored else None
    return metrics, totals


def pass_rates(reps):
    outcomes = defaultdict(list)
    for rep in reps:
        for row in rep["requests"]:
            if row["correct"] is not None:
                outcomes[row["problem_id"]].append(row["correct"])

    scores = {}
    for k in (1, 3):
        values = [
            1
            - math.comb(len(attempts) - sum(attempts), k) / math.comb(len(attempts), k)
            for attempts in outcomes.values()
            if len(attempts) >= k
        ]
        scores[f"pass@{k}"] = {
            "rate": statistics.fmean(values) if values else None,
            "problems": len(values),
        }
    return scores


def mean_across_reps(reps):
    averaged = {}
    for metric, fields in reps[0]["metrics"].items():
        averaged[metric] = {}
        for stat in fields:
            values = [rep["metrics"][metric][stat] for rep in reps]
            available = [value for value in values if value is not None]
            averaged[metric][stat] = statistics.fmean(available) if available else None
    return averaged


def print_summary(label, metrics, totals):
    print(f"\n{label}", flush=True)
    print(f"{'metric':<26} {'mean':>12} {'p50':>12} {'p90':>12} {'p99':>12} {'n':>6}")
    for metric, stats in metrics.items():
        columns = [
            f"{stats[key]:>12.3f}" if stats[key] is not None else f"{'n/a':>12}"
            for key in ("mean", "p50", "p90", "p99")
        ]
        print(f"{metric:<26} {' '.join(columns)} {stats['n']:>6g}")
    print(json.dumps(totals, sort_keys=True), flush=True)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def save(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def record(path, result, commit):
    relpath = path.relative_to(ROOT)
    settings = result["settings"]
    with (RESULTS / "log.md").open("a") as log:
        log.write(
            f"\n## {result['id']}\n\n"
            f"- Status: {result['status']}\n"
            f"- Source commit: `{result['source_commit']}`\n"
            f"- Engine: {settings['engine']} · {settings['engine_revision']}\n"
            f"- Checkpoint: {settings['checkpoint']}\n"
            f"- Dataset: {result['dataset']['path']} · {result['dataset']['requests']} requests per rep\n"
            f"- Settings: {settings['reps']} reps, {settings['loop_passes']} loop passes, "
            f"reasoning {settings['reasoning_effort']}, "
            f"cap {settings['max_tokens']} tokens\n"
            f"- Configuration: {settings['server_config']}\n"
            f"- Experiment notes: {settings['notes']}\n"
            f"- [Detailed stats]({path.parent.name}/stats.json)\n"
        )
        if result.get("mean_totals"):
            totals = result["mean_totals"]
            log.write(
                f"- Mean throughput: {totals['aggregate_output_tok_s']:.2f} output tok/s\n"
            )
        for metric, score in result.get("pass_rates", {}).items():
            if score["rate"] is not None:
                log.write(
                    f"- {metric}: {score['rate']:.1%} ({score['problems']} problems)\n"
                )
        if result.get("error"):
            log.write(f"- Error: `{result['error']}`\n")
    if commit:
        git("add", "--", "experiment_results/log.md", str(relpath))
        print(
            git(
                "commit",
                "--only",
                "-m",
                f"Record benchmark {result['id']}",
                "--",
                "experiment_results/log.md",
                str(relpath),
            )
        )
        print(f"Result commit: {git('rev-parse', 'HEAD')}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="aime2026", help="aime2026 or a JSONL/Parquet path"
    )
    parser.add_argument(
        "--engine",
        choices=("llama.cpp", "openai-compatible", "inkling-ggml", "inkling"),
        default="inkling",
        help="Inference engine (default: %(default)s)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", help="Model ID as advertised by the server")
    parser.add_argument(
        "--checkpoint",
        default=IDENTITY,
        choices=(IDENTITY,),
        help="Pinned checkpoint identity and revision",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        default=CHECKPOINT,
        help="Local artifact to hash before timing",
    )
    parser.add_argument(
        "--engine-revision",
        help="Server build revision; defaults to the local llama.cpp HEAD",
    )
    parser.add_argument("--server-config", help="Exact server command or configuration")
    parser.add_argument(
        "--notes",
        default="Baseline",
        help="Hypothesis or change from the comparison run",
    )
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument(
        "--loop-passes",
        type=int,
        default=3,
        help="Architectural passes configured on the server (recorded as metadata)",
    )
    parser.add_argument("--max-tokens", default=8192, type=int)
    parser.add_argument("--reps", default=3, type=int)
    parser.add_argument(
        "--warmup-requests",
        default=1,
        type=int,
        help="Discard this many requests before timing the first rep",
    )
    parser.add_argument(
        "--warmup-tokens",
        default=32,
        type=int,
        help="Independent output cap for each discarded request",
    )
    parser.add_argument(
        "--steady-after",
        default=16,
        type=int,
        help="Exclude this many initial decode steps per request from the additional steady-state rate",
    )
    parser.add_argument(
        "--limit", type=int, help="Maximum number of problems after skipping the offset"
    )
    parser.add_argument(
        "--offset", type=int, default=0, help="Skip this many dataset rows"
    )
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--top-p", default=1.0, type=float)
    parser.add_argument("--top-k", default=0, type=int, help="llama.cpp only")
    parser.add_argument("--min-p", default=0.0, type=float, help="llama.cpp only")
    parser.add_argument(
        "--seed", type=int, help="Optional first rep seed; increments per rep"
    )
    parser.add_argument(
        "--timeout", default=600, type=float, help="Stream read timeout in seconds"
    )
    parser.add_argument(
        "--no-commit", action="store_true", help="Save and log without committing"
    )
    parser.add_argument(
        "--execution",
        choices=("eager", "async", "graphs", "async-graphs"),
    )
    parser.add_argument(
        "--attention",
        choices=("flash", "eager", "eager-fp16-mask"),
        help="Self-attention implementation for the custom engine (default flash)",
    )
    parser.add_argument("--short-conv", choices=("torch", "fused"))
    parser.add_argument("--rms-norm", choices=("torch", "fused"))
    parser.add_argument("--graph-scope", choices=GRAPH_SCOPES)
    parser.add_argument(
        "--decode-path",
        choices=("torch", "packed", "shared", "attention", "native-moe"),
    )
    parser.add_argument(
        "--spec-draft",
        type=int,
        default=None,
        help="DSpark speculative draft tokens per step for the custom engine (default: 3 on optimized path, 0 disables, max 7)",
    )
    parser.add_argument(
        "--spec-conf",
        type=float,
        default=0.0,
        help="Lossless DSpark inverse-perplexity confidence gate exp(-H(q_i)) for dynamic verify bucketing in {1,2,4,8} (0 disables)",
    )
    parser.add_argument(
        "--expert-cache-mib",
        type=int,
        default=6000,
        help="Dynamic 2-slab GPU expert cache budget in MiB across all 24 layers (standardized default: 6000; 0 uses static 12-loop placement)",
    )
    parser.add_argument(
        "--prefetch-k",
        type=int,
        default=0,
        help="Predicted uncached experts to prefetch per layer into ping-pong staging (requires --expert-cache-mib > 0)",
    )
    parser.add_argument(
        "--prefix-cache-mib",
        type=int,
        default=0,
        help="Pinned host-RAM prefix cache budget in MiB (0 keeps single-turn benchmark cold across repetitions)",
    )
    parser.add_argument(
        "--kv-cache-type",
        choices=KV_CACHE_TYPES,
        default="q8_0",
        help="KV cache precision/quantization type for the custom engine (standardized default: q8_0)",
    )
    parser.add_argument(
        "--cluster-kv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable ClusterKV + 256K host-streamed prefill (standardized default: enabled on optimized inkling path)",
    )
    parser.add_argument(
        "--cluster-top-k",
        type=int,
        default=1024,
        help="Target active far tokens per head in ClusterKV (default: 1024)",
    )
    args = parser.parse_args()
    if args.warmup_requests < 0 or args.warmup_tokens < 1 or args.steady_after < 0:
        parser.error(
            "Warm-up requests and skipped steps must be nonnegative; warm-up token cap must be positive"
        )
    custom_options = (
        "attention",
        "short_conv",
        "rms_norm",
        "graph_scope",
        "decode_path",
    )
    if args.engine == "inkling":
        explicit_execution = args.execution
        explicit_attention = args.attention
        try:
            settings = resolve_decode_settings(
                execution=args.execution,
                **{key: getattr(args, key) for key in custom_options},
            )
        except ValueError as error:
            parser.error(str(error))
        vars(args).update(settings)
        if args.spec_draft is None:
            args.spec_draft = (
                3
                if explicit_execution is None
                and explicit_attention in (None, "flash")
                else 0
            )
        if not 0 <= args.spec_draft <= 7:
            parser.error("--spec-draft must be between 0 and 7")
        if args.cluster_kv is None:
            args.cluster_kv = (
                explicit_execution is None
                and explicit_attention in (None, "flash")
                and args.kv_cache_type == "q8_0"
            )
    else:
        for key in custom_options:
            if getattr(args, key) is not None:
                parser.error(f"--{key.replace('_', '-')} applies to the inkling engine")
        if args.spec_draft is not None:
            parser.error("--spec-draft applies to the inkling engine")
        args.spec_draft = 0
        args.cluster_kv = False
        if args.execution not in (None, "eager"):
            parser.error("--execution applies to the inkling engine")
        args.execution = "eager"
    if min(args.reps, args.max_tokens, args.timeout, args.loop_passes) <= 0 or (
        args.limit is not None and args.limit <= 0
    ):
        parser.error(
            "Reps, max tokens, timeout, loop passes, and any limit must be positive"
        )
    if args.offset < 0:
        parser.error("Offset must be nonnegative")
    if args.engine in ("inkling", "inkling-ggml"):
        if (
            args.loop_passes,
            args.temperature,
            args.top_p,
            args.top_k,
            args.min_p,
            args.seed,
        ) != (3, 1, 1, 0, 0, None):
            parser.error(
                "inkling uses three passes and unseeded checkpoint-recommended sampling"
            )
        if (
            args.checkpoint_file.resolve() != CHECKPOINT
            or args.server_config
            or args.model
            or args.engine_revision
        ):
            parser.error(
                "inkling uses its built-in artifact, revision and placement configuration"
            )
        args.engine_revision = (
            git("rev-parse", "HEAD")
            + " / libllama "
            + git("-C", str(ROOT / "baselines/llama.cpp"), "rev-parse", "HEAD")
        )
        args.server_config = "in-process packed forward, loop experts + attention on GPU, ctx 12288, batch 512, ubatch 64, threads 8, FP16 KV"
        if args.engine == "inkling":
            from transformers import __version__

            args.engine_revision += " / transformers " + __version__
            kv_label = "Q8_0 KV" if args.kv_cache_type == "q8_0" else "FP16 KV"
            args.server_config = f"Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, {kv_label}, threads 8"
            args.server_config += (
                f", execution {args.execution}, attention {args.attention}, "
                f"short convolution {args.short_conv}, RMSNorm {args.rms_norm}, "
                f"decode path {args.decode_path}"
            )
            if args.execution in ("graphs", "async-graphs"):
                args.server_config += f", graph scope {args.graph_scope}"
            if args.spec_draft:
                args.server_config += f", DSpark spec_draft {args.spec_draft}"
            if args.spec_conf:
                args.server_config += f", spec_conf {args.spec_conf:g}"
            if args.expert_cache_mib:
                args.server_config += f", dynamic expert cache {args.expert_cache_mib} MiB"
            if args.cluster_kv:
                args.server_config += (
                    f", ClusterKV (k={args.cluster_top_k}, cold=True, fused CUDA, 256K host-stream)"
                )
            if args.prefetch_k:
                args.server_config += f", predictor prefetch_k {args.prefetch_k}"
            if args.prefix_cache_mib:
                args.server_config += f", prefix cache {args.prefix_cache_mib} MiB"
    elif not args.server_config:
        parser.error("--server-config is required for external engines")
    if args.engine_revision is None:
        if args.engine != "llama.cpp":
            parser.error("--engine-revision is required for other engines")
        args.engine_revision = git(
            "-C", str(ROOT / "baselines/llama.cpp"), "rev-parse", "HEAD"
        )
    return args


def main():
    args = parse_args()
    source_commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain")
    if dirty and not args.no_commit:
        raise SystemExit("Commit pending work before a recorded run or use --no-commit")
    dataset_path, problems = load_dataset(args.dataset)
    problems = problems[args.offset :][: args.limit]
    if not problems:
        raise SystemExit("Dataset selection contains no problems")
    engine = (
        LocalEngine(args)
        if args.engine in ("inkling", "inkling-ggml")
        else ChatEngine(args)
    )
    digest = (
        SHA256
        if args.engine in ("inkling", "inkling-ggml")
        else verify(args.checkpoint_file)
    )
    started = datetime.now(UTC)
    identifier = f"{started:%Y%m%dT%H%M%SZ}-{args.engine}-{uuid4().hex[:8]}"
    path = RESULTS / identifier / "stats.json"
    path.parent.mkdir(parents=True)
    result = {
        "schema_version": 2,
        "id": identifier,
        "started_utc": started.isoformat(),
        "status": "running",
        "source_commit": source_commit,
        "source_worktree_status": dirty,
        "platform": platform.platform(),
        "settings": vars(args)
        | {
            "checkpoint_file": str(args.checkpoint_file)
            if args.checkpoint_file
            else None,
            "checkpoint_sha256": digest,
            "concurrency": 1,
            "prompt_suffix": PROMPT_SUFFIX,
        },
        "dataset": {
            "path": str(
                dataset_path.relative_to(ROOT)
                if dataset_path.is_relative_to(ROOT)
                else dataset_path
            ),
            "sha256": sha256_file(dataset_path),
            "requests": len(problems),
        },
        "warmup": [],
        "reps": [],
    }

    save(path, result)
    try:
        for i in range(args.warmup_requests):
            print(
                f"{identifier} · discarded warm-up {i + 1}/{args.warmup_requests}",
                flush=True,
            )
            warm = engine.generate("What is 2 + 2?", args.warmup_tokens, args.seed)
            result["warmup"].append(
                {
                    k: warm[k]
                    for k in (
                        "output_tokens",
                        "prefill_ms",
                        "e2e_ms",
                        "server_decode_tok_s",
                        "finish_reason",
                    )
                }
            )
        save(path, result)
        for rep in range(1, args.reps + 1):
            seed = args.seed + rep - 1 if args.seed is not None else None
            run = {"rep": rep, "seed": seed, "requests": []}
            result["reps"].append(run)
            start = time.perf_counter()
            for key, problem, expected in problems:
                row = engine.generate(problem, args.max_tokens, seed)
                row["correct"] = (
                    row["boxed_answer"] == int(expected)
                    if expected is not None
                    else None
                )
                run["requests"].append({"problem_id": key, **row})
                print(
                    f"Rep {rep}/{args.reps} · {key} · {row['output_tokens']} tokens · "
                    f"{row['e2e_ms'] / 1000:.2f}s · {row['finish_reason']}",
                    flush=True,
                )
            run["metrics"], run["totals"] = summarize(
                run["requests"], time.perf_counter() - start
            )
            save(path, result)
            print_summary(f"Rep {rep}", run["metrics"], run["totals"])

        result["mean_metrics"] = mean_across_reps(result["reps"])
        result["mean_totals"] = {
            key: (
                statistics.fmean(available)
                if (
                    available := [
                        rep["totals"][key]
                        for rep in result["reps"]
                        if rep["totals"][key] is not None
                    ]
                )
                else None
            )
            for key in result["reps"][0]["totals"]
        }
        print_summary(
            "Mean across repetitions", result["mean_metrics"], result["mean_totals"]
        )
        result["pass_rates"] = pass_rates(result["reps"])
        print(json.dumps(result["pass_rates"], sort_keys=True), flush=True)
        result["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        result["status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        )
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["finished_utc"] = datetime.now(UTC).isoformat()
        save(path, result)
        print(f"Results: {path}", flush=True)
        record(path, result, not args.no_commit)


if __name__ == "__main__":
    main()
