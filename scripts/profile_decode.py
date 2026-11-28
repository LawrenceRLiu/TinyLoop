"""Attribute steady-state batch-one forward time on a shared continuation."""

import argparse
import cProfile
import json
import sqlite3
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import torch

from inference_engine.checkpoint import ROOT
from inference_engine.runtime import ATTENTION_MODES, EXECUTION_MODES, Runtime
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


def timeline(path, steps):
    # Export with "nsys export --type sqlite". Only the timed forward loop is captured.
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    with db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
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
            else f"{Path(code.co_filename).name}:{code.co_firstlineno} {code.co_name}"
        )
        rows.append(
            {
                "name": name,
                "calls_per_token": entry.callcount / steps,
                "self_ms_per_token": entry.inlinetime * 1000 / steps,
                "inclusive_ms_per_token": entry.totaltime * 1000 / steps,
            }
        )
    return sorted(rows, key=lambda row: row["self_ms_per_token"], reverse=True)[:35]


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
        "--summarize-nsys",
        type=Path,
        help="Summarize the eight-step CUDA capture exported to SQLite",
    )
    parser.add_argument("--execution", choices=EXECUTION_MODES, default="eager")
    parser.add_argument("--attention", choices=ATTENTION_MODES)
    args = parser.parse_args()
    if args.summarize_nsys:
        print(json.dumps(timeline(args.summarize_nsys, 8), indent=2))
        return
    profiler = cProfile.Profile() if args.python_profile else None
    trace = json.loads(
        (
            ROOT / "experiment_results/profiling/arithmetic-forward-reference.json"
        ).read_text()
    )
    runtime = Runtime(
        backend=args.backend, execution=args.execution, attention=args.attention
    )
    fwd = runtime.forward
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
    # Repeat the same prefix and continuation before each timed interval.
    # Native matmul synchronizes before returning. Its wall time includes any
    # outstanding Torch GPU work it waits for, as well as its own GPU work.
    for measure_calls in (
        [False, True]
        if timer and args.execution == "eager" and not args.nsys and not profiler
        else [False]
    ):
        for m in wrapped:
            m.store = timer if measure_calls else fwd.store
        times = []
        for _ in range(1 if args.nsys or profiler else 3):
            fwd.reset()
            runtime.prefill(trace["input_ids"], chat=False)
            for token in trace["output_ids"][:4]:
                fwd.decode([token])
            if measure_calls:
                timer.elapsed_ns.clear()
                timer.calls.clear()
            if args.nsys:
                torch.cuda.cudart().cudaProfilerStart()
            if profiler:
                profiler.enable()
            start = perf_counter_ns()
            for token in trace["output_ids"][4:]:
                fwd.decode([token])
            elapsed = perf_counter_ns() - start
            if profiler:
                profiler.disable()
            if args.nsys:
                torch.cuda.cudart().cudaProfilerStop()
            count = len(trace["output_ids"]) - 4
            row = {"wall_ms_per_token": elapsed / count / 1e6}
            if profiler:
                row["python_calls"] = python_times(profiler, count)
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
    print(
        json.dumps(
            {
                "backend": args.backend,
                "execution": args.execution,
                "attention": args.attention or "flash",
                "steps_per_rep": count,
                "discarded_prefix_decode_steps_per_rep": 4,
                "nsys": args.nsys,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
