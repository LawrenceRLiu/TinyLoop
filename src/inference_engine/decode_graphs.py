"""Replay fixed-shape, stateless parts of a single-token Inkling forward."""

import torch
from torch import nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopMessageGate,
    Inkling2LoopTopKRouter,
)


class DecodeGraph(nn.Module):
    def __init__(self, module, capture_stream, pool, *, tokens_first=False):
        super().__init__()
        self.inner = module
        self.stream = capture_stream
        self.pool = pool
        self.tokens_first = tokens_first
        self.plans = {}
        self.inside_loop_capture = False

    def forward(self, *args):
        # A router sees [tokens, width]; the other modules start with [1, seq, ...].
        x = args[0]
        seq = x.shape[0 if self.tokens_first or x.ndim == 2 else 1]
        if self.inside_loop_capture or not (1 <= seq <= 8):
            return self.inner(*args)
        key = tuple(
            (v.shape, v.stride(), v.dtype) if isinstance(v, torch.Tensor) else v
            for v in args
        )
        if key not in self.plans:
            static = tuple(
                v.clone() if isinstance(v, torch.Tensor) else v for v in args
            )
            caller = torch.cuda.current_stream()
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                self.inner(*static)  # initialize library handles on the capture stream
                self.stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                # BS=1 serializes replay, and every returned output is cloned before
                # the next replay. Capture temporaries can share one allocator pool.
                graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
                try:
                    outputs = self.inner(*static)
                finally:
                    graph.capture_end()
            caller.wait_stream(self.stream)
            self.plans[key] = graph, static, outputs
        graph, static, outputs = self.plans[key]
        for value, dst in zip(args, static, strict=True):
            if isinstance(value, torch.Tensor):
                dst.copy_(value)
        graph.replay()
        # A physical layer may be visited again before the caller releases its output.
        if isinstance(outputs, tuple):
            return tuple(v.clone() for v in outputs)
        return outputs.clone()


def install_decode_graphs(model, graph_scope):
    from .transformers_forward import PackedExperts, PackedLinear

    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    types = (
        Inkling2LoopBlockAttentionResidual,
        Inkling2LoopMessageAttentionResidual,
        Inkling2LoopMessageGate,
        Inkling2LoopTopKRouter,
    )
    for name, module in list(model.named_modules()):
        if isinstance(module, types) and not any(
            isinstance(m, PackedLinear) for m in module.modules()
        ):
            model.set_submodule(name, DecodeGraph(module, stream, pool))
        if (
            graph_scope != "module"
            and isinstance(module, PackedExperts)
            and module.device == "cuda"
        ):
            module.activate = DecodeGraph(
                module.activate, stream, pool, tokens_first=True
            )
            module.combine = DecodeGraph(
                module.combine, stream, pool, tokens_first=True
            )
