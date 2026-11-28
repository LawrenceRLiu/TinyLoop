"""Attribute steady-state batch-one forward time on a shared continuation."""

import argparse
import cProfile
import json
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

import torch
from decode_scopes import DecodeScopes, instrument_decode, launch_scope, nvtx_range

from inference_engine.checkpoint import ROOT
from inference_engine.runtime import (
    ATTENTION_MODES,
    DECODE_PATHS,
    EXECUTION_MODES,
    GRAPH_SCOPES,
    LOOP_GRAPH_SCOPES,
    RMS_NORM_MODES,
    SHORT_CONV_MODES,
    Runtime,
)
from inference_engine.transformers_forward import PackedExperts, PackedLinear


class TimedProjections:
    def __init__(self, store):
        self.store = store
        self.elapsed_ns = Counter()
        self.calls = Counter()

    def matmul(self, name, x, ids):
        group = ("cpu" if not x.is_cuda else "gpu") + (
            "_dense" if ids is None else "_expert"
        )
        start = perf_counter_ns()
        result = self.store.matmul(name, x, ids)
        self.elapsed_ns[group] += perf_counter_ns() - start
        self.calls[group] += 1
        return result


def launch_counts(db, steps):
    events = db.execute("""
        SELECT start AS timestamp, globalTid AS thread, 1 AS phase, substr(text, 9) AS label
        FROM NVTX_EVENTS WHERE end IS NOT NULL AND text GLOB 'inkling:*'
        UNION ALL
        SELECT end, globalTid, 0, substr(text, 9)
        FROM NVTX_EVENTS WHERE end IS NOT NULL AND text GLOB 'inkling:*'
        UNION ALL
        SELECT a.start, a.globalTid, 2, s.value
        FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON s.id=a.nameId
        WHERE s.value GLOB 'cudaLaunchKernel*' OR s.value GLOB 'cudaGraphLaunch*'
           OR s.value GLOB 'cudaMemcpyAsync*'
        ORDER BY timestamp, phase
    """)
    scopes = defaultdict(list)
    counts = defaultdict(Counter)
    for _, thread, phase, label in events:
        active = scopes[thread]
        if phase == 1:
            active.append(label)
        elif phase == 0:
            if not active or active.pop() != label:
                raise ValueError("Model NVTX ranges must be nested on each host thread")
        else:
            scope = active[-1] if active else "outside_scopes"
            counts[scope][label] += 1
    return {
        scope: {api: count / steps for api, count in calls.items()}
        for scope, calls in counts.items()
    }


def timeline(path, steps):
    # Export with "nsys export --type sqlite". Only the timed forward loop is captured.
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    with db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        copies = {}
        if {"CUPTI_ACTIVITY_KIND_MEMCPY", "ENUM_CUDA_MEMCPY_OPER"} <= tables:
            rows = db.execute("""
                SELECT k.label, count(*), sum(a.bytes), sum(a.end-a.start)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY a
                JOIN ENUM_CUDA_MEMCPY_OPER k ON a.copyKind=k.id
                GROUP BY k.label
            """)
            copies = {
                kind: {
                    "calls_per_token": calls / steps,
                    "bytes_per_token": size / steps,
                    "ms_per_token": duration / steps / 1e6,
                }
                for kind, calls, size, duration in rows
            }
        groups = {}
        for table, column in (("KERNEL", "shortName"), ("RUNTIME", "nameId")):
            if "CUPTI_ACTIVITY_KIND_" + table not in tables:
                groups[table.lower()] = {}
                continue
            rows = db.execute(f"""
                SELECT s.value, count(*), sum(a.end-a.start)
                FROM CUPTI_ACTIVITY_KIND_{table} a JOIN StringIds s ON s.id=a.{column}
                GROUP BY s.value ORDER BY sum(a.end-a.start) DESC
            """)
            groups[table.lower()] = {
                n: {
                    "calls_per_token": calls / steps,
                    "ms_per_token": duration / steps / 1e6,
                }
                for n, calls, duration in rows
            }
        if {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME"} <= tables:
            groups["launches_by_scope"] = launch_counts(db, steps)
        query = " UNION ALL ".join(
            "SELECT start,end FROM CUPTI_ACTIVITY_KIND_" + t
            for t in ("KERNEL", "MEMCPY", "MEMSET", "GRAPH_TRACE")
            if "CUPTI_ACTIVITY_KIND_" + t in tables
        )
        spans = db.execute(query + " ORDER BY start")
        start, end = next(spans)
        busy = end - start
        for a, b in spans:
            busy += max(0, b - max(a, end))
            end = max(end, b)
    db.close()
    return {
        "steps": steps,
        "device_copy_activity": copies,
        "first_to_last_gpu_activity_ms_per_token": (end - start) / steps / 1e6,
        "gpu_active_ms_per_token": busy / steps / 1e6,
        "gpu_active_fraction_of_span": busy / (end - start),
        "kernel_launches_per_token": None
        if not groups["kernel"]
        else sum(e["calls_per_token"] for e in groups["kernel"].values()),
        **groups,
    }


def python_times(profile, steps):
    rows = []
    for entry in profile.getstats():
        code = entry.code
        name = (
            code
            if isinstance(code, str)
            else f"{Path(code.co_filename).name}:{code.co_firstlineno} {code.co_qualname}"
        )
        rows.append(
            {
                "name": name,
                "calls_per_token": entry.callcount / steps,
                "self_ms_per_token": entry.inlinetime * 1000 / steps,
                "inclusive_ms_per_token": entry.totaltime * 1000 / steps,
            }
        )
    by_self = sorted(rows, key=lambda row: row["self_ms_per_token"], reverse=True)[:35]
    forward_files = (
        "modeling_inkling2_loop.py:",
        "transformers_forward.py:",
        "attention.py:",
        "decode_graphs.py:",
    )
    model_calls = [row for row in rows if row["name"].startswith(forward_files)]
    by_inclusive = sorted(
        model_calls, key=lambda row: row["inclusive_ms_per_token"], reverse=True
    )
    return by_self, by_inclusive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("ggml", "transformers"), default="transformers"
    )
    parser.add_argument(
        "--nsys",
        action="store_true",
        help="Capture only warmed decode with cudaProfilerApi",
    )
    parser.add_argument(
        "--python-profile",
        action="store_true",
        help="Collect host call-stack timings for one warmed interval",
    )
    parser.add_argument(
        "--component-times",
        action="store_true",
        help="Time exclusive host-wall intervals in the custom model without adding device fences",
    )
    parser.add_argument(
        "--launch-scopes",
        action="store_true",
        help="Mark model regions with NVTX. Capture with nsys --trace=cuda,nvtx.",
    )
    parser.add_argument(
        "--forward-ranges",
        action="store_true",
        help="Mark each measured forward with NVTX for a CUDA timeline",
    )
    parser.add_argument(
        "--summarize-nsys",
        type=Path,
        help="Summarize a CUDA capture using the same trace and warm-up step count",
    )
    parser.add_argument("--execution", choices=EXECUTION_MODES)
    parser.add_argument("--attention", choices=ATTENTION_MODES)
    parser.add_argument("--short-conv", choices=SHORT_CONV_MODES)
    parser.add_argument("--rms-norm", choices=RMS_NORM_MODES)
    parser.add_argument("--graph-scope", choices=GRAPH_SCOPES)
    parser.add_argument("--decode-path", choices=DECODE_PATHS)
    parser.add_argument(
        "--trace",
        type=Path,
        default=ROOT / "experiment_results/profiling/arithmetic-forward-reference.json",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=4,
        help="Discard this many leading reference decode steps before timing the rest",
    )
    parser.add_argument(
        "--prefill-chunk",
        type=int,
        choices=range(1, 513),
        metavar="1..512",
        help="Override the custom prefill chunk for a controlled ablation",
    )
    parser.add_argument(
        "--prefill-tokens",
        type=int,
        help="Pad the recorded prompt to this token length for a long-context microbenchmark",
    )
    args = parser.parse_args()
    if args.forward_ranges and not args.nsys:
        parser.error("--forward-ranges requires --nsys")
    if args.launch_scopes and (
        not args.nsys or args.backend != "transformers" or args.python_profile
    ):
        parser.error("--launch-scopes requires a separate custom --nsys run")
    if args.component_times and (
        args.backend != "transformers" or args.nsys or args.python_profile
    ):
        parser.error("--component-times requires a separate custom forward run")
    trace = json.loads(args.trace.read_text())
    if not 0 <= args.warmup_steps < len(trace["output_ids"]):
        parser.error("Warm-up steps must leave at least one decode step to time")
    if args.prefill_chunk is not None and args.backend != "transformers":
        parser.error("--prefill-chunk applies to the custom forward only")
    warmup = trace["output_ids"][: args.warmup_steps]
    measured = trace["output_ids"][args.warmup_steps :]
    if args.summarize_nsys:
        print(json.dumps(timeline(args.summarize_nsys, len(measured)), indent=2))
        return
    profiler = cProfile.Profile() if args.python_profile else None
    runtime = Runtime(
        backend=args.backend,
        execution=args.execution,
        attention=args.attention,
        short_conv=args.short_conv,
        rms_norm=args.rms_norm,
        graph_scope=args.graph_scope,
        decode_path=args.decode_path,
    )
    if args.prefill_chunk is not None:
        runtime.prefill_chunk = args.prefill_chunk
    chat = "aime_problem_id" in trace
    if chat:
        from benchmark_single_turn import PROMPT_SUFFIX, load_dataset

        problems = load_dataset("aime2026")[1]
        problem = next(
            text for key, text, _ in problems if key == trace["aime_problem_id"]
        )
        prompt_ids = runtime.prompt_tokens(problem + PROMPT_SUFFIX)
    else:
        prompt_ids = trace["input_ids"]
    fwd = runtime.forward
    if args.prefill_tokens is not None:
        if (
            not len(prompt_ids)
            <= args.prefill_tokens
            <= 12288 - len(trace["output_ids"])
        ):
            parser.error("Padded prompt and recorded continuation must fit the context")
        insert = prompt_ids.index(runtime.user_header) + 1 if chat else 1
        pad_token = fwd.tokenize(" a", False)[0]
        padding = [pad_token] * (args.prefill_tokens - len(prompt_ids))
        prompt_ids[insert:insert] = padding
    timer = None
    wrapped = []
    if args.backend == "transformers":
        timer = TimedProjections(fwd.store)
        wrapped = [
            m
            for m in fwd.model.modules()
            if isinstance(m, (PackedLinear, PackedExperts))
        ]
    results = []
    graph_scope = runtime.decode_settings["graph_scope"]
    profiles_loop_graph = graph_scope in LOOP_GRAPH_SCOPES
    profiles_outer_attention = graph_scope == "all-loops-attention"
    # Repeat the same prefix and continuation before each timed interval.
    # Native matmul synchronizes before returning. Its wall time includes any
    # outstanding Torch GPU work it waits for, as well as its own GPU work.
    for measure_calls in (
        [False, True]
        if timer
        and runtime.decode_settings["execution"] == "eager"
        and runtime.decode_settings["decode_path"] == "torch"
        and not (args.nsys or profiler or args.component_times)
        else [False]
    ):
        for m in wrapped:
            m.store = timer if measure_calls else fwd.store
        times = []
        for _ in range(1 if args.nsys or profiler else 3):
            fwd.reset()
            cpu_prefill_start = runtime.cpu_times()
            start_prefill = perf_counter_ns()
            runtime.prefill(prompt_ids, chat=chat)
            prefill_ms = (perf_counter_ns() - start_prefill) / 1e6
            cpu_prefill_end = runtime.cpu_times()
            capture_forward_ms = None
            for token in warmup:
                capture_pending = profiles_loop_graph and fwd.cache.loop_plan is None
                if capture_pending:
                    start_step = perf_counter_ns()
                fwd.decode([token])
                if capture_pending and fwd.cache.loop_plan is not None:
                    capture_forward_ms = (perf_counter_ns() - start_step) / 1e6
            if profiles_loop_graph:
                warmup_replays = fwd.cache.loop_replays
            if profiles_outer_attention:
                warmup_attention_replays = fwd.cache.attention_replays
            if measure_calls:
                timer.elapsed_ns.clear()
                timer.calls.clear()
            cpu_start = runtime.cpu_times()
            if args.nsys:
                torch.cuda.cudart().cudaProfilerStart()
            if profiler:
                profiler.enable()
            scopes = DecodeScopes() if args.component_times else None
            instrumentation = nullcontext()
            if scopes:
                instrumentation = scopes.instrument(fwd)
            elif args.launch_scopes:
                instrumentation = instrument_decode(fwd, nvtx_range, launch_scope)
            with instrumentation:
                start = perf_counter_ns()
                for step, token in enumerate(measured):
                    if args.forward_ranges:
                        with torch.cuda.nvtx.range(f"inkling-forward:{step}"):
                            fwd.decode([token])
                    else:
                        fwd.decode([token])
                elapsed = perf_counter_ns() - start
            if profiler:
                profiler.disable()
            if args.nsys:
                torch.cuda.cudart().cudaProfilerStop()
            count = len(measured)
            row = {"wall_ms_per_token": elapsed / count / 1e6, "prefill_ms": prefill_ms}
            if profiles_loop_graph:
                row["loop_replays"] = fwd.cache.loop_replays - warmup_replays
                row["loop_capture_forward_ms"] = capture_forward_ms
            if profiles_outer_attention:
                row["outer_attention_replays"] = (
                    fwd.cache.attention_replays - warmup_attention_replays
                )
            if scopes:
                row["components"] = scopes.report(elapsed, count)
            for key, value in runtime.cpu_times().items():
                row[key + "_ms_per_token"] = (value - cpu_start[key]) / count
                row[key + "_prefill_ms"] = cpu_prefill_end[key] - cpu_prefill_start[key]
            if profiler:
                row["python_calls"], row["model_calls_by_inclusive_time"] = (
                    python_times(profiler, count)
                )
            if measure_calls:
                row["projection_ms_per_token"] = {
                    k: t / count / 1e6 for k, t in timer.elapsed_ns.items()
                }
                row["calls_per_token"] = {k: n / count for k, n in timer.calls.items()}
                row["outside_projection_ms_per_token"] = (
                    (elapsed - sum(timer.elapsed_ns.values())) / count / 1e6
                )
            times.append(row)
        results.append(
            {
                "time_projections": measure_calls,
                "reps": times,
                "mean_ms_per_token": statistics.mean(
                    x["wall_ms_per_token"] for x in times
                ),
            }
        )
    settings = runtime.decode_settings.copy()
    if args.backend == "ggml":
        settings.update(short_conv=None, rms_norm=None)
    print(
        json.dumps(
            {
                "backend": args.backend,
                **settings,
                "steps_per_rep": count,
                "discarded_prefix_decode_steps_per_rep": len(warmup),
                "prefill_tokens": len(prompt_ids),
                "max_prefill_chunk": runtime.prefill_chunk,
                "trace": args.trace.name,
                "nsys": args.nsys,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
