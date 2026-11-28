"""Exclusive host wall time in the serial, single-token Transformers forward."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from unittest.mock import patch

import torch


def module_scope(path, module):
    name = path.rsplit(".", 1)[-1]
    kind = type(module).__name__
    if kind == "PackedExperts":
        return f"{module.device}_experts"
    if kind in ("Inkling2LoopShortConvolution", "Inkling2LoopDynamicShortConvolution"):
        return "short_convolutions"
    if kind == "Inkling2LoopRMSNorm":
        return "rms_norm"
    if kind == "DecodeGraph":
        return "router" if name == "gate" else "residual_and_message_mixing"
    if ".self_attn." in path:
        if name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            return "attention_projections"
        if name == "relative_position_bias":
            return "relative_position_bias"
    if name == "self_attn":
        return "attention_other"
    if name in ("lm_head", "embed_tokens"):
        return "embedding_and_output"
    if name == "mlp":
        return "moe_other"
    if kind.endswith("DecoderLayer"):
        return "decoder_layer_other"
    return None


class DecodeScopes:
    def __init__(self):
        self.exclusive_ns = Counter()
        self.calls = Counter()
        self.active = []

    def wrap(self, label, original):
        def timed(*args, **kwargs):
            self.active.append(0)
            start = perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = perf_counter_ns() - start
                children = self.active.pop()
                self.exclusive_ns[label] += elapsed - children
                self.calls[label] += 1
                if self.active:
                    self.active[-1] += elapsed

        return timed

    @contextmanager
    def instrument(self, forward):
        with ExitStack() as stack:
            for path, module in forward.model.named_modules():
                label = module_scope(path, module)
                if label:
                    stack.enter_context(
                        patch.object(
                            module, "forward", self.wrap(label, module.forward)
                        )
                    )
            for target, name, label in (
                (forward.cache, "update", "kv_update"),
                (torch.cuda, "synchronize", "device_synchronize"),
            ):
                stack.enter_context(
                    patch.object(target, name, self.wrap(label, getattr(target, name)))
                )
            yield

    def report(self, wall_ns, steps):
        outside = wall_ns - sum(self.exclusive_ns.values())
        return {
            "exclusive_ms_per_token": {
                **{k: v / steps / 1e6 for k, v in self.exclusive_ns.items()},
                "outside_scopes": outside / steps / 1e6,
            },
            "calls_per_token": {k: v / steps for k, v in self.calls.items()},
        }
