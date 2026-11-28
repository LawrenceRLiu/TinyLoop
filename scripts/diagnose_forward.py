"""Trace one teacher-forced decode step, then intervene on routing with the same prefix."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from inference_engine.runtime import Runtime

SLOTS = [*range(18), *range(24, 48), *range(18, 24)]


def prefix(runtime, trace):
    runtime.forward.reset()
    runtime.prefill(trace["input_ids"], chat=False)
    for token in trace["output_ids"][:9]:
        runtime.forward.decode([token])
    return trace["output_ids"][9]


def capture(trace, path):
    runtime = Runtime(backend="ggml", diagnostic=True)
    token = prefix(runtime, trace)
    names = [
        "q_linear",
        "flash",
        "embd",
        "Qcur-0",
        "Kcur-0",
        "Vcur-0",
        "ffn_inp-0",
        "ffn_moe_out-0",
    ]
    names += [
        f"{field}-{slot}" for slot in SLOTS for field in ("l_out", "ffn_moe_topk")
    ]
    fwd = runtime.forward
    fwd.capture(names)
    fwd.decode([token])
    np.savez(path, logits=fwd.logits(), **fwd.block_trace())


def compare(trace, path):
    runtime = Runtime()
    fwd = runtime.forward
    model = fwd.model.model
    reference = np.load(path)
    token = prefix(runtime, trace)
    handles, activations, routes = [], {}, {}
    call = 0

    def save(name):
        def callback(module, inputs, output):
            activations[name] = output.detach().flatten().cpu().numpy()

        return callback

    layer0 = model.layers[0]
    q = layer0.self_attn.q_proj
    for name, module in (
        ("bias", layer0.self_attn.relative_position_bias),
        ("sink", layer0.self_attn.sink_proj),
        ("q_linear", q.linear),
        ("Qcur-0", q),
        ("Kcur-0", layer0.self_attn.k_proj),
        ("Vcur-0", layer0.self_attn.v_proj),
        ("ffn_inp-0", layer0.post_attention_convolution),
        ("ffn_moe_out-0", layer0.mlp),
    ):
        handles.append(module.register_forward_hook(save(name)))

    def save_q_input(module, inputs):
        activations["q_input"] = inputs[0].detach().flatten().cpu().numpy()

    handles.append(q.linear.register_forward_pre_hook(save_q_input))

    def save_attention(module, inputs):
        activations["flash"] = inputs[0].detach().flatten().cpu().numpy()

    handles.append(layer0.self_attn.o_proj.register_forward_pre_hook(save_attention))

    def route(module, inputs, output):
        slot = SLOTS[call]
        routes[slot] = output[2].detach().flatten().cpu().numpy()

    def layer_output(module, inputs, output):
        nonlocal call
        save(f"l_out-{SLOTS[call]}")(module, inputs, output)
        call += 1

    for layer in model.layers:
        handles.extend(
            [
                layer.register_forward_hook(layer_output),
                layer.mlp.gate.register_forward_hook(route),
            ]
        )
    try:
        fwd.decode([token])
    finally:
        for handle in handles:
            handle.remove()
    assert call == len(SLOTS)
    unmodified = fwd.logits()
    activations["logits"] = unmodified
    diffs = {
        name: errors(y, reference[name])
        for name, y in activations.items()
        if name in reference
    }
    missed = {}
    for slot, ids in routes.items():
        expected = reference[f"ffn_moe_topk-{slot}"].flatten()
        missing = set(expected.tolist()) - set(ids.tolist())
        if missing:
            missed[slot] = len(missing)

    # Rerun only the target step with identical HF history. Keep the HF router
    # scores but condition every selection on the reference's eight expert IDs.
    token = prefix(runtime, trace)
    forced_call = 0

    def force_route(module, inputs, output):
        nonlocal forced_call
        logits = output[0]
        ids = torch.as_tensor(
            reference[f"ffn_moe_topk-{SLOTS[forced_call]}"].reshape(1, 8),
            device=logits.device,
            dtype=torch.long,
        )
        forced_call += 1
        scores = logits.sigmoid().gather(-1, ids)
        return (
            logits,
            module.routed_scaling_factor * (scores / scores.sum(-1, keepdim=True)),
            ids,
        )

    handles = [
        layer.mlp.gate.register_forward_hook(force_route) for layer in model.layers
    ]
    try:
        fwd.decode([token])
    finally:
        for handle in handles:
            handle.remove()
    assert forced_call == len(SLOTS)
    with torch.inference_mode():
        x = torch.tensor(reference["q_input"].reshape(1, 1, -1), device="cuda")
        replay = q.linear(x).flatten().cpu().numpy()
        block_input = torch.tensor(reference["input"].reshape(1, 1, -1), device="cuda")
        shared_moe = layer0.mlp(block_input).flatten().cpu().numpy()
        # Use the fused kernel's actual Q, FP16 KV, and FP16 mask. Inkling
        # subtracts its sink from the mask so the extra sink logit is zero.
        query, key, value, mask = [
            torch.tensor(reference[f"flash_input_{i}"].copy(), device="cuda").float()
            for i in range(4)
        ]
        key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
        value = value.repeat_interleave(query.shape[1] // value.shape[1], dim=1)
        dots = (query @ key.transpose(-2, -1)) * query.shape[-1] ** -0.5

        def attend(additive_mask):
            scores = dots + additive_mask
            probs = torch.nn.functional.pad(scores, (0, 1)).softmax(dim=-1)[..., :-1]
            return (probs @ value).transpose(1, 2).flatten().cpu().numpy()

        shared_attention = attend(mask)
        # Replay the learned relative bias and per-head sink from the HF step.
        # All three calculations use the same reference Q, K, V and FP32 math.
        bias = torch.tensor(activations["bias"].reshape(1, 24, 1, -1), device="cuda")
        sink = torch.tensor(activations["sink"].reshape(1, 24, 1, 1), device="cuda")
        hf_mask = mask.clone()
        hf_mask[..., : bias.shape[-1]] = bias - sink
        hf_mask_rounded = hf_mask.half().float()
        valid = mask.isfinite()
        mask_match = (mask[valid] == hf_mask_rounded[valid]).float().mean().item()
        before_rounding = errors(attend(hf_mask), reference["flash"])
        after_rounding = errors(attend(hf_mask_rounded), reference["flash"])
    print(
        json.dumps(
            {
                "step": 11,
                "layer_slots": SLOTS,
                "errors": diffs,
                "missing_reference_experts_by_slot": missed,
                "hf_mask_on_reference_qkv": before_rounding,
                "hf_mask_rounded_on_reference_qkv": after_rounding,
                "rounded_hf_mask_fraction_equal": mask_match,
                "shared_input_attention_eager_vs_flash": errors(
                    shared_attention, reference["flash"]
                ),
                "shared_input_cpu_moe": errors(shared_moe, reference["output"]),
                "shared_input_q_projection": errors(replay, reference["q_linear"]),
                "forced_routing_logits": errors(fwd.logits(), reference["logits"]),
                "traced_reference_top8_logp_error_vs_server": trace_error(
                    reference["logits"], trace
                ),
                "regular_hf_top8_logp_error_vs_server": trace_error(unmodified, trace),
                "forced_hf_top8_logp_error_vs_server": trace_error(fwd.logits(), trace),
            },
            indent=2,
        )
    )


def mask_ablation(trace):
    from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

    eager = inkling.eager_attention_forward

    def rounded_mask(*args, position_bias=None, sinks=None, **kwargs):
        if sinks is not None:
            # Subtracting the sink logit from all scores preserves softmax in
            # real arithmetic. llama.cpp then stores the combined mask as FP16.
            position_bias = (position_bias - sinks).half().float()
            sinks = torch.zeros_like(sinks)
        return eager(*args, position_bias=position_bias, sinks=sinks, **kwargs)

    runtime = Runtime()
    results = {}
    for label, attention in (("standard", eager), ("rounded_mask", rounded_mask)):
        fwd = runtime.forward
        fwd.reset()
        with patch.object(inkling, "eager_attention_forward", attention):
            runtime.prefill(trace["input_ids"], chat=False)
            changes, prob_changes, top1 = [], [], 0
            for token, step in zip(trace["output_ids"], trace["steps"], strict=True):
                logits = fwd.logits().astype(np.float64)
                shifted = logits - logits.max()
                logp = shifted - np.log(np.exp(shifted).sum())
                top1 += int(logits.argmax() == token)
                for c in step["top_logprobs"]:
                    changes.append(abs(logp[c["id"]] - c["logprob"]))
                    prob_changes.append(
                        abs(np.exp(logp[c["id"]]) - np.exp(c["logprob"]))
                    )
                fwd.decode([token])
            results[label] = {
                "matching_top1": top1,
                "mean_abs_logp": float(np.mean(changes)),
                "max_abs_logp": float(max(changes)),
                "max_abs_probability": float(max(prob_changes)),
            }
    print(json.dumps(results, indent=2))


def errors(x, ref):
    ref = ref.ravel().astype(np.float64)
    delta = x.ravel().astype(np.float64) - ref
    return {
        "rms": float(np.sqrt(np.mean(delta**2))),
        "ref_rms": float(np.sqrt(np.mean(ref**2))),
        "max_abs": float(np.max(np.abs(delta))),
    }


def trace_error(logits, trace):
    shifted = logits.astype(np.float64) - logits.max()
    logp = shifted - np.log(np.exp(shifted).sum())
    top = trace["steps"][10]["top_logprobs"]
    return float(np.abs([logp[c["id"]] - c["logprob"] for c in top]).mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "compare", "mask-ablation"))
    parser.add_argument("trace", type=Path)
    parser.add_argument("activations", type=Path, nargs="?")
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text())
    if args.mode == "mask-ablation":
        mask_ablation(trace)
    elif args.activations is None:
        parser.error("capture and compare require an activation file")
    else:
        (capture if args.mode == "capture" else compare)(trace, args.activations)
