"""Use reference to collect, then variants followed by the desired ablation names."""

import json
import sys
from unittest.mock import patch

import numpy as np
import torch
from benchmark_single_turn import PROMPT_SUFFIX, load_dataset
from diagnose_forward import rounded_attention
from transformers.models.inkling2_loop import modeling_inkling2_loop as hf

from inference_engine.checkpoint import ROOT
from inference_engine.runtime import Runtime

base = json.loads(
    (
        ROOT / "experiment_results/profiling/arithmetic-forward-reference.json"
    ).read_text()
)
p = load_dataset("aime2026")[1][0][1] + PROMPT_SUFFIX
mode = sys.argv[1]
r = Runtime(backend="ggml" if mode == "reference" else "transformers")
inputs = [base["input_ids"], r.prompt_tokens(p)]
if mode == "reference":
    out = {}
    for i, prompt in enumerate(inputs):
        r.forward.reset()
        r.prefill(prompt, chat=bool(i))
        for j in range(12 if i == 0 else 32):
            logits = r.forward.logits()
            out[f"{i}_{j}"] = logits.copy()
            r.forward.decode([int(logits.argmax())])
    np.savez("/tmp/inkling-probe-refs.npz", **out)
else:
    ref = np.load("/tmp/inkling-probe-refs.npz")

    def lp(x):
        x = x.astype("d") - x.max()
        return x - np.log(np.exp(x).sum())

    eager = hf.eager_attention_forward

    def route(m, x):
        x = x.reshape(-1, m.hidden_dim)
        logits = (
            r.forward.store.matmul(
                f"blk.{m.layer}.ffn_gate_inp.weight",
                x.reshape(-1, 1, m.hidden_dim).contiguous(),
                None,
            ).reshape(-1, m.num_experts)
            if "native" in v
            else torch.nn.functional.linear(x, m.weight)
        )
        s = m.score_fn(logits)
        ids = torch.topk(s + m.e_score_correction_bias, m.top_k, sorted=True).indices
        w = s.gather(1, ids)
        return (
            logits,
            (w / (w.sum(-1, keepdim=True) + 1e-20)) * m.routed_scaling_factor,
            ids,
        )

    for i, l in enumerate(r.forward.model.model.layers):
        l.mlp.gate.layer = i

    def rms(m, x):
        return r.forward.store.rms_norm(
            x.contiguous(),
            getattr(m, "weight", None),
            getattr(m, "eps", getattr(m, "variance_epsilon", None)),
            torch.cuda.current_stream().cuda_stream,
        )

    def flash(
        m, q, k, val, attention_mask, scaling, position_bias=None, sinks=None, **kw
    ):
        if sinks is None:
            return eager(
                m,
                q,
                k,
                val,
                attention_mask,
                scaling,
                position_bias=position_bias,
                sinks=sinks,
                **kw,
            )
        mask = position_bias - sinks
        if attention_mask is not None:
            mask = mask + attention_mask
        pad = (-k.shape[-2]) % 256

        def kv(t):
            return torch.nn.functional.pad(t.half(), (0, 0, 0, pad)).contiguous()

        out = r.forward.store.attention(
            q.contiguous(),
            kv(k),
            kv(val),
            torch.nn.functional.pad(
                mask.half(), (0, pad), value=-float("inf")
            ).contiguous(),
            q.new_zeros(q.shape[1]),
            scaling,
        )
        return out, None

    orig_decode = r.forward.decode

    def chunked(tokens, want_logits=True):
        for a in range(0, len(tokens), 64):
            orig_decode(tokens[a : a + 64], want_logits and a + 64 >= len(tokens))

    def depth(m, blocks, x, idx=None):
        states = torch.cat([blocks.flip([-2]), x.unsqueeze(-2)], dim=-2).squeeze(0)
        query = (
            (m.query if idx is None else m.query[idx])
            .reshape(-1, x.shape[-1])
            .contiguous()
        )
        out = r.forward.store.depth_mix(states.contiguous(), query).unsqueeze(0)
        return out.unbind(-2) if idx is None else out

    block, message = (
        hf.Inkling2LoopBlockAttentionResidual,
        hf.Inkling2LoopMessageAttentionResidual,
    )
    block_forward, message_forward = block.forward, message.forward
    weighted, unweighted = hf.Inkling2LoopRMSNorm, hf.Inkling2LoopUnweightedRMSNorm
    weighted_forward, unweighted_forward = weighted.forward, unweighted.forward
    original = hf.Inkling2LoopTopKRouter.forward
    for v in sys.argv[2:]:
        weighted.forward, unweighted.forward = (
            (rms, rms) if "rms" in v else (weighted_forward, unweighted_forward)
        )
        block.forward, message.forward = (
            (depth, depth) if "depth" in v else (block_forward, message_forward)
        )
        r.forward.decode = chunked if "chunk" in v else orig_decode
        with (
            patch.object(
                hf,
                "eager_attention_forward",
                flash
                if "flash" in v
                else rounded_attention(eager)
                if "mask" in v
                else eager,
            ),
            patch.object(
                hf.Inkling2LoopTopKRouter, "forward", route if "sort" in v else original
            ),
        ):
            for i, prompt in enumerate(inputs):
                r.forward.reset()
                r.prefill(prompt, chat=bool(i))
                stats = []
                for j in range(12 if i == 0 else 32):
                    expected = lp(ref[f"{i}_{j}"])
                    z = lp(r.forward.logits())
                    token = int(expected.argmax())
                    top = np.argsort(expected)[-8:]
                    d = np.abs(np.exp(z) - np.exp(expected))
                    stats.append(
                        [
                            int(z.argmax() == token),
                            float(d.max()),
                            float(np.abs(z[top] - expected[top]).mean()),
                            float(np.abs(z[top] - expected[top]).max()),
                            float(d.sum() / 2),
                        ]
                    )
                    r.forward.decode([token])
                a = np.array(stats)
                print(
                    json.dumps(
                        {
                            "mode": v,
                            "prompt": i,
                            "match": int(a[:, 0].sum()),
                            "n": len(a),
                            "max_dp": a[:, 1].max(),
                            "mean_log": a[:, 2].mean(),
                            "max_log": a[:, 3].max(),
                            "mean_tv": a[:, 4].mean(),
                            "first_diff": next(
                                (k + 1 for k, x in enumerate(a) if x[0] == 0), None
                            ),
                        }
                    ),
                    flush=True,
                )
