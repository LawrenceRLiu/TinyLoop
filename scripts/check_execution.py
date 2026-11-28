"""Check full logits through graph capture, replay, and a second request's KV reset."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from inference_engine.checkpoint import ROOT
from inference_engine.runtime import ATTENTION_MODES, EXECUTION_MODES, Runtime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("--execution", choices=EXECUTION_MODES, default="eager")
    p.add_argument("--attention", choices=ATTENTION_MODES, default="flash")
    args = p.parse_args()
    trace = json.loads(
        (
            ROOT / "experiment_results/profiling/arithmetic-forward-reference.json"
        ).read_text()
    )
    runtime = Runtime(execution=args.execution, attention=args.attention)
    fwd = runtime.forward
    rows, decode_ms = [], []
    stream = torch.cuda.Stream()
    for prompt in (trace["input_ids"], runtime.prompt_tokens("Explain how birds fly.")):
        fwd.reset()
        runtime.prefill(prompt, chat=False)
        rows.append(fwd.logits().copy())
        for i, token in enumerate(trace["output_ids"]):
            # Enter a different current stream on alternating steps.
            with torch.cuda.stream(stream if i % 2 else torch.cuda.default_stream()):
                start = perf_counter()
                fwd.decode([token])
                decode_ms.append((perf_counter() - start) * 1000)
                rows.append(fwd.logits().copy())
    rows = np.stack(rows)
    if not np.isfinite(rows).all():
        raise RuntimeError("Nonfinite logits")
    if args.execution == "eager":
        np.save(args.reference, rows)
    ref = np.load(args.reference)
    assert ref.shape == rows.shape
    errors = np.abs(ref - rows)
    report = {
        "execution": args.execution,
        "attention": args.attention,
        "positions": len(rows),
        "vocab": rows.shape[-1],
        "max_abs_logit_diff": float(errors.max()),
        "different_values": int(np.count_nonzero(errors)),
        "top1_matches": int((ref.argmax(1) == rows.argmax(1)).sum()),
        "decode_ms": decode_ms,
        "captured_graphs": sum(
            len(m.plans) for m in fwd.model.modules() if hasattr(m, "plans")
        ),
    }
    print(json.dumps(report), flush=True)
    if np.any(errors):
        raise AssertionError("Full logits differ from eager on the validation paths")


if __name__ == "__main__":
    main()
