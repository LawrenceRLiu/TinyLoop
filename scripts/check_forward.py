"""Collect a short upstream trace, then check the packed forward on the same tokens."""

import argparse
import hashlib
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


def check(trace, backend, finish=False):
    from inference_engine.runtime import Runtime

    runtime = Runtime(backend=backend)
    assert trace["checkpoint_sha256"] == SHA256
    ids = runtime.prompt_tokens(trace["prompt"])
    np.testing.assert_array_equal(ids, trace["input_ids"])
    assert len(trace["output_ids"]) == len(trace["steps"]) == 12
    worst = 0.0
    matches = 0
    deltas = []
    changes = []
    fwd = runtime.forward
    runtime.prefill(ids, chat=False)
    for position, (token, step) in enumerate(
        zip(trace["output_ids"], trace["steps"], strict=True), 1
    ):
        logits = fwd.logits().astype(np.float64)
        shifted = logits - logits.max()
        log_probs = shifted - np.log(np.exp(shifted).sum())
        matches += int(token == logits.argmax())
        if not np.isfinite(log_probs).all():
            raise ValueError("Non-finite log probabilities")
        top = step["top_logprobs"]
        assert len(top) == 8
        for rank, candidate in enumerate(top, 1):
            error = abs(log_probs[candidate["id"]] - candidate["logprob"])
            worst = max(worst, error)
            deltas.append(float(error))
            changes.append(
                {
                    "position": position,
                    "rank": rank,
                    "token": candidate["token"],
                    "ref_p": float(np.exp(candidate["logprob"])),
                    "local_p": float(np.exp(log_probs[candidate["id"]])),
                    "abs_log_delta": float(error),
                }
            )
        fwd.decode([token])
    report = {
        "prompt_tokens": len(trace["input_ids"]),
        "matching_top1": matches,
        "mean_abs_logprob_error": float(np.mean(deltas)),
        "logprobs_checked": len(deltas),
        "max_abs_logprob_error": worst,
        "largest_log_change": max(changes, key=lambda c: c["abs_log_delta"]),
        "largest_probability_change": max(
            changes, key=lambda c: abs(c["local_p"] - c["ref_p"])
        ),
    }
    if finish and matches == len(trace["steps"]):
        output = trace["output_ids"].copy()
        reason = "length"
        while len(output) < 256:
            token = int(fwd.logits().argmax())
            if fwd.is_end(token):
                reason = "stop"
                break
            output.append(token)
            fwd.decode([token])
        answer = bytearray()
        channel = None
        for token in output:
            if token in runtime.headers:
                channel = runtime.headers[token]
            elif channel == "content":
                answer.extend(fwd.piece(token))
        report["greedy"] = {
            "tokens": len(output),
            "finish": reason,
            "answer": answer.decode(errors="replace"),
            "token_sha256": hashlib.sha256(
                np.asarray(output, dtype="<i4").tobytes()
            ).hexdigest(),
        }
    print(json.dumps(report))
    if matches != 12 or worst > 2e-4:
        raise AssertionError("Forward differs from the llama.cpp parity tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--collect-from", help="Root URL of the tuned llama-server")
    parser.add_argument("--backend", choices=("ggml", "transformers"), default="ggml")
    parser.add_argument(
        "--finish",
        action="store_true",
        help="Continue a matching greedy path to EOS or 256 tokens",
    )
    args = parser.parse_args()
    if args.collect_from:
        args.trace.write_text(json.dumps(collect(args.collect_from), indent=2) + "\n")
    else:
        check(json.loads(args.trace.read_text()), args.backend, args.finish)
