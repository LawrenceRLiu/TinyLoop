"""Replay the first CPU expert block on a real decode activation."""

import json
import sys

import numpy as np
import torch

from inference_engine.checkpoint import CHECKPOINT, ROOT
from inference_engine.runtime import Runtime


def main():
    sys.path.insert(0, str(ROOT / "baselines/llama.cpp/gguf-py"))
    from gguf import GGUFReader

    model = Runtime(backend="ggml", diagnostic=True)
    fwd = model.forward
    fwd.decode(model.prompt_tokens("What is 2 + 2?"))
    token = int(np.argmax(fwd.logits()))
    fwd.decode([token])
    trace = fwd.block_trace()
    ids = trace["ids"].reshape(-1)
    tensors = {
        t.name: t.data
        for t in GGUFReader(str(CHECKPOINT)).tensors
        if t.name.startswith("blk.0.")
    }

    def project(gate, inputs):
        name = "ffn_gate_up_exps" if gate else "ffn_down_exps"
        scales = tensors[f"blk.0.{name}.scale"].reshape(-1)[ids]
        return torch.from_numpy(
            fwd.project(gate, inputs.numpy(), ids)
        ) * torch.from_numpy(scales[:, None])

    x = torch.from_numpy(trace["input"])
    # Independently compute routing from the checkpoint and captured FFN input.
    router = torch.from_numpy(tensors["blk.0.ffn_gate_inp.weight"].copy())
    bias = torch.from_numpy(tensors["blk.0.exp_probs_b.bias"].copy())
    scores = (router @ x.flatten()).sigmoid()
    selected = (scores + bias).topk(8).indices
    np.testing.assert_array_equal(selected.numpy(), ids)
    weights = scores[selected]
    weights = 8 * (weights / weights.sum())
    gate, up = project(True, x).chunk(2, dim=-1)
    activated = (4 * (gate / 4).tanh()) * gate.sigmoid() * (25 * (up / 25).tanh())
    experts = project(False, activated) * weights[:, None]
    result = experts[0].clone()
    for expert in experts[1:]:
        result += expert
    reference = torch.from_numpy(trace["output"]).flatten()
    error = (reference - result).abs()
    print(
        json.dumps(
            {
                "decode_token": token,
                "selected_experts": ids.tolist(),
                "max_abs": error.max().item(),
                "rms": error.square().mean().sqrt().item(),
                "reference_abs_max": reference.abs().max().item(),
            }
        )
    )
    torch.testing.assert_close(result, reference, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    main()
