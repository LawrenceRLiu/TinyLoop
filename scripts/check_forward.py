"""Collect a short upstream trace, then check the packed forward on the same tokens."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from inference_engine.checkpoint import SHA256, verify

PROMPT = "What is 2 + 2?"


def collect(base):
    def post(route, payload):
        req = Request(
            base.rstrip("/") + route,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=60) as response:
            return json.load(response)

    prompt = post(
        "/apply-template",
        {
            "messages": [{"role": "user", "content": PROMPT}],
            "reasoning_effort": "medium",
        },
    )["prompt"]
    ids = post("/tokenize", {"content": prompt, "parse_special": True})["tokens"]
    run = post(
        "/completion",
        {
            "prompt": ids,
            "n_predict": 12,
            "temperature": 0,
            "cache_prompt": False,
            "return_tokens": True,
            "n_probs": 8,
        },
    )
    return {
        "checkpoint_sha256": verify(),
        "prompt": PROMPT,
        "input_ids": ids,
        "steps": run["completion_probabilities"],
        "output_ids": run["tokens"],
    }


def check(trace, backend):
    from inference_engine.runtime import Runtime

    runtime = Runtime(backend=backend)
    assert trace["checkpoint_sha256"] == SHA256
    ids = runtime.prompt_tokens(trace["prompt"])
    np.testing.assert_array_equal(ids, trace["input_ids"])
    assert len(trace["output_ids"]) == len(trace["steps"]) == 12
    worst = 0.0
    matches = 0
    deltas = []
    fwd = runtime.forward
    runtime.prefill(ids, chat=False)
    for token, step in zip(trace["output_ids"], trace["steps"], strict=True):
        logits = fwd.logits().astype(np.float64)
        shifted = logits - logits.max()
        log_probs = shifted - np.log(np.exp(shifted).sum())
        matches += int(token == logits.argmax())
        if not np.isfinite(log_probs).all():
            raise ValueError("Non-finite log probabilities")
        top = step["top_logprobs"]
        assert len(top) == 8
        for candidate in top:
            error = abs(log_probs[candidate["id"]] - candidate["logprob"])
            worst = max(worst, error)
            deltas.append(float(error))
        fwd.decode([token])
    print(
        json.dumps(
            {
                "prompt_tokens": len(trace["input_ids"]),
                "matching_top1": matches,
                "mean_abs_logprob_error": float(np.mean(deltas)),
                "logprobs_checked": 96,
                "max_abs_logprob_error": worst,
            }
        )
    )

    if matches != 12 or worst > 2e-4:
        raise AssertionError("Forward differs from the llama.cpp parity tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--collect-from", help="Root URL of the tuned llama-server")
    parser.add_argument("--backend", choices=("ggml", "transformers"), default="ggml")
    args = parser.parse_args()
    if args.collect_from:
        args.trace.write_text(json.dumps(collect(args.collect_from), indent=2) + "\n")
    else:
        check(json.loads(args.trace.read_text()), args.backend)
