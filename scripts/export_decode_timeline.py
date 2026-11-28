"""Export aligned single-token Nsight windows for Perfetto and an optional figure."""

import argparse
import gzip
import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    kind: str
    track: str


def read_capture(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        regions = db.execute("""
            SELECT start,end,text FROM NVTX_EVENTS
            WHERE end IS NOT NULL AND (text GLOB 'inkling*:*' OR text GLOB 'ggml-cpu:*')
            ORDER BY start
        """).fetchall()
        steps = [
            (s, e) for s, e, label in regions if label.startswith("inkling-forward:")
        ]
        if not steps:
            raise ValueError(f"{path} has no marked decode forwards")
        spans = [
            Span(s, e, label.partition(":")[2], kind, kind)
            for s, e, label in regions
            if not label.startswith("inkling-forward:")
            for kind in [
                {
                    "ggml-cpu:expert": "CPU expert graphs",
                    "ggml-cpu:other": "Other ggml CPU graphs",
                }.get(label, "Host model regions")
            ]
        ]
        for s, e, name, thread in db.execute("""
            SELECT a.start,a.end,s.value,a.globalTid
            FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON s.id=a.nameId
        """):
            kind = (
                "Host CUDA synchronization"
                if "Synchronize" in name
                else "Host CUDA API"
            )
            spans.append(Span(s, e, name, kind, f"{kind} ({thread})"))
        gpu_tables = {
            "KERNEL": (
                "GPU kernels and graphs",
                "s.value",
                "JOIN StringIds s ON s.id=a.shortName",
            ),
            "GRAPH_TRACE": ("GPU kernels and graphs", "'CUDA graph ' || a.graphId", ""),
            "MEMCPY": ("GPU copies and memset", "'Copy ' || a.bytes || ' bytes'", ""),
            "MEMSET": ("GPU copies and memset", "'Memset'", ""),
        }
        for suffix, (kind, label, join) in gpu_tables.items():
            table = "CUPTI_ACTIVITY_KIND_" + suffix
            if table not in tables:
                continue
            for s, e, name, stream in db.execute(
                f"SELECT a.start,a.end,{label},a.streamId FROM {table} a {join}"
            ):
                track = (
                    f"{kind} (stream {stream})"
                    if suffix != "GRAPH_TRACE"
                    else f"GPU graph spans (stream {stream})"
                )
                spans.append(Span(s, e, name, kind, track))
    windows = [
        [
            Span(
                max(x.start, start) - start,
                min(x.end, end) - start,
                x.label,
                x.kind,
                x.track,
            )
            for x in spans
            if x.start < end and x.end > start
        ]
        for start, end in steps
    ]
    return [
        (end - start, events)
        for (start, end), events in zip(steps, windows, strict=True)
    ]


def union_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def summarize(windows):
    # Use the union for GPU occupancy because streams may run concurrently.
    records = []
    for duration, spans in windows:
        rows = defaultdict(list)
        for span in spans:
            rows[span.kind].append((span.start, span.end))
            if span.kind.startswith("GPU"):
                rows["Any GPU activity"].append((span.start, span.end))
        records.append(
            {
                "forward_ms": duration / 1e6,
                **{
                    kind: sum(end - start for start, end in union_intervals(intervals))
                    / 1e6
                    for kind, intervals in rows.items()
                },
            }
        )
    return records


def write_trace(captures, path):
    # Both engines start at the same timestamp for each matched token. Inter-window
    # gaps in this export are synthetic. Durations within a window come from Nsight.
    trace = []
    track_ids = {}
    cursor = 0
    for pid, name in enumerate(captures, 1):
        trace.append(
            {"ph": "M", "name": "process_name", "pid": pid, "tid": 0, "args": {"name": name}}
        )
    for pos, forwards in enumerate(zip(*captures.values(), strict=True), 1):
        for pid, (duration, spans) in enumerate(forwards, 1):
            forward = Span(0, duration, f"Forward {pos}", "Forward", "Forward")
            for x in (forward, *spans):
                key = (pid, x.track)
                if key not in track_ids:
                    track_ids[key] = tid = len(track_ids) + 1
                    trace.append(
                        {
                            "ph": "M",
                            "name": "thread_name",
                            "pid": pid,
                            "tid": tid,
                            "args": {"name": x.track},
                        }
                    )
                trace.append(
                    {
                        "ph": "X",
                        "name": x.label,
                        "cat": x.kind,
                        "pid": pid,
                        "tid": track_ids[key],
                        "ts": (cursor + x.start) / 1000,
                        "dur": (x.end - x.start) / 1000,
                    }
                )
        cursor += max(forward[0] for forward in forwards) + 5_000_000
    with gzip.open(path, "wt", encoding="utf-8") as output:
        json.dump({"traceEvents": trace}, output, separators=(",", ":"))


def plot_comparison(captures, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lanes = {
        "CPU expert graphs": "#ce5429",
        "Host CUDA API": "#7b58a5",
        "Host CUDA synchronization": "#ba8ad0",
        "GPU kernels and graphs": "#1168a1",
        "GPU copies and memset": "#238a71",
    }
    step = len(next(iter(captures.values()))) // 2
    fig, axes = plt.subplots(len(captures), 1, sharex=True, figsize=(11.5, 5.2))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.83, bottom=0.17, hspace=0.57)
    fig.suptitle("One matched AIME decode forward", x=0.24, ha="left", fontsize=17)
    for axis, (name, windows) in zip(axes, captures.items(), strict=True):
        duration, spans = windows[step]
        for row, (kind, color) in enumerate(lanes.items()):
            intervals = union_intervals(
                (x.start, x.end) for x in spans if x.kind == kind
            )
            axis.broken_barh(
                [(s / 1e6, (e - s) / 1e6) for s, e in intervals],
                (row - 0.32, 0.64),
                color=color,
                linewidth=0,
            )
        axis.axvline(duration / 1e6, color="#404957", linestyle="--", linewidth=1)
        axis.set_title(
            f"{name}  /  {duration / 1e6:.2f} ms traced", loc="left", fontsize=12
        )
        axis.set_yticks(list(range(len(lanes))), list(lanes))
        axis.invert_yaxis()
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.22)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, labelsize=9)
        axis.set_xlim(0, max(w[step][0] for w in captures.values()) / 1e6 * 1.035)
    axes[-1].set_xlabel("Elapsed milliseconds from forward start")
    fig.text(
        0.24,
        0.045,
        f"Window {step + 1} of {len(next(iter(captures.values())))}  •  "
        "Nsight adds host overhead. GPU graph spans include internal gaps.",
        fontsize=9,
        color="#4a5563",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("custom", type=Path)
    parser.add_argument("llama", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure", action="store_true")
    args = parser.parse_args()
    captures = {
        "Custom engine": read_capture(args.custom),
        "Tuned llama.cpp": read_capture(args.llama),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_trace(captures, args.output / "decode-perfetto.json.gz")
    samples = {name: summarize(windows) for name, windows in captures.items()}
    (args.output / "timeline-windows.json").write_text(
        json.dumps(samples, indent=2) + "\n"
    )
    if args.figure:
        plot_comparison(captures, args.output / "decode-timeline.png")


if __name__ == "__main__":
    main()
