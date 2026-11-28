"""Save short BS=1 traces in isolated processes for the parity regression tests."""

import argparse
import hashlib
import json

import numpy as np
from benchmark_single_turn import PROMPT_SUFFIX, load_dataset

from inference_engine.checkpoint import ROOT, SHA256
from inference_engine.runtime import (
    DECODE_PATHS,
    GRAPH_SCOPES,
    RMS_NORM_MODES,
    SHORT_CONV_MODES,
    Runtime,
)

AIME_PROBLEM_ID = "5"


def collect(runtime, prompt, count, *, chat, continuation=None):
    fwd = runtime.forward
    fwd.reset()
    runtime.prefill(prompt, chat=chat)
    outputs = []
    for i in range(count):
        logits = fwd.logits().copy()
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits at position {i}")
        outputs.append(logits)
        token = int(logits.argmax() if continuation is None else continuation[i])
        if fwd.is_end(token) or i + 1 == count:
            break
        fwd.decode([token])
    return np.stack(outputs)


def loop_boundary(runtime, prompt, continuation):
    fwd = runtime.forward
    fwd.reset()
    # Decode positions 251–258, including the transition to the next KV bucket.
    runtime.prefill((prompt * (251 // len(prompt) + 1))[-251:], chat=False)
    config = fwd.model.model.config
    start, stop = config.loop_layer_index_start, config.loop_layer_index_end
    total = config.num_hidden_layers
    indices = [
        *range(start, stop),
        *range(total, total + (stop - start) * (config.loop_num_passes - 1)),
    ]
    logits, states, replays = [], [], []
    for token in continuation[:8]:
        fwd.decode([token])
        logits.append(fwd.logits().copy())
        digest = hashlib.sha256()
        for i in indices:
            layer = fwd.cache.layers[i]
            digest.update(layer.get_seq_length().to_bytes(4, "little"))
            histories = [layer.conv_states[key] for key in sorted(layer.conv_states)]
            for tensor in (layer.keys, layer.values, *histories):
                digest.update(tensor.cpu().contiguous().numpy().tobytes())
        states.append(digest.hexdigest())
        replays.append(fwd.cache.loop_replays)
    return {
        "boundary_logits": logits,
        "boundary_states": states,
        "boundary_replays": replays,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("ggml", "transformers"))
    parser.add_argument("out")
    parser.add_argument("--execution")
    parser.add_argument("--short-conv", choices=SHORT_CONV_MODES)
    parser.add_argument("--rms-norm", choices=RMS_NORM_MODES)
    parser.add_argument("--graph-scope", choices=GRAPH_SCOPES)
    parser.add_argument("--decode-path", choices=DECODE_PATHS)
    parser.add_argument("--reference", help="NPZ produced by the ggml run")
    parser.add_argument("--aime-steps", type=int, default=32)
    parser.add_argument("--loop-boundary", action="store_true")
    args = parser.parse_args()
    runtime = Runtime(
        backend=args.backend,
        execution=args.execution,
        short_conv=args.short_conv,
        rms_norm=args.rms_norm,
        graph_scope=args.graph_scope,
        decode_path=args.decode_path,
    )
    golden = json.loads(
        (
            ROOT / "experiment_results/profiling/arithmetic-forward-reference.json"
        ).read_text()
    )
    assert golden["checkpoint_sha256"] == SHA256
    assert runtime.prompt_tokens(golden["prompt"]) == golden["input_ids"]
    _, problems = load_dataset("aime2026")
    aime = next(text for key, text, _ in problems if key == AIME_PROBLEM_ID)
    cases = [
        ("arithmetic", golden["input_ids"], 12, False),
        ("aime", runtime.prompt_tokens(aime + PROMPT_SUFFIX), args.aime_steps, True),
    ]
    saved = {}
    reference = np.load(args.reference) if args.reference else None
    for name, ids, count, chat in cases:
        greedy = collect(runtime, ids, count, chat=chat)
        saved[name + "_greedy"] = greedy.argmax(-1)
        repeat = collect(runtime, ids, count, chat=chat)
        np.testing.assert_array_equal(
            repeat.view("u4"),
            greedy.view("u4"),
            err_msg=f"{name} greedy logits changed after cache reset",
        )
        if reference is not None:
            path = reference[name + "_greedy"]
            if not np.array_equal(path, saved[name + "_greedy"]):
                greedy = collect(runtime, ids, len(path), chat=chat, continuation=path)
        saved[name] = greedy
    if reference is not None:
        reference.close()
    if args.loop_boundary:
        saved.update(loop_boundary(runtime, golden["input_ids"], golden["output_ids"]))
    np.savez(args.out, **saved)


if __name__ == "__main__":
    main()
