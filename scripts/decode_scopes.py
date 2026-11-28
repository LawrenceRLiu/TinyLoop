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
        if name in ("activate", "combine"):
            return None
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


def launch_scope(path, module):
    kind = type(module).__name__
    if kind == "Inkling2LoopShortConvolution":
        return "static_short_convolution"
    if kind == "Inkling2LoopDynamicShortConvolution":
        return "dynamic_short_convolution"
    if kind == "Inkling2LoopTextModel":
        return "model_setup_and_loop_bookkeeping"
    scope = module_scope(path, module)
    if scope in ("attention_projections", "embedding_and_output"):
        return path.rsplit(".", 1)[-1]
    return scope


@contextmanager
def instrument_decode(forward, wrap, scope=module_scope):
    with ExitStack() as stack:
        for path, module in forward.model.named_modules():
            label = scope(path, module)
            if label:
                stack.enter_context(
                    patch.object(module, "forward", wrap(label, module.forward))
                )
        for target, name, label in (
            (forward.cache, "update", "kv_update"),
            (torch.cuda, "synchronize", "device_synchronize"),
        ):
            stack.enter_context(
                patch.object(target, name, wrap(label, getattr(target, name)))
            )
        yield


def nvtx_range(label, original):
    def marked(*args, **kwargs):
        with torch.cuda.nvtx.range("inkling:" + label):
            return original(*args, **kwargs)

    return marked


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

    def instrument(self, forward):
        return instrument_decode(forward, self.wrap)

    def report(self, wall_ns, steps):
        outside = wall_ns - sum(self.exclusive_ns.values())
        return {
            "exclusive_ms_per_token": {
                **{k: v / steps / 1e6 for k, v in self.exclusive_ns.items()},
                "outside_scopes": outside / steps / 1e6,
            },
            "calls_per_token": {k: v / steps for k, v in self.calls.items()},
        }
