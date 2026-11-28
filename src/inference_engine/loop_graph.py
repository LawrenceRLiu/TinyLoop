"""Capture the first Inkling loop pass for single-token, unpadded decode."""

from functools import partial

import torch

from .decode_graphs import DecodeGraph
from .decode_kv import DecodeKV, padded_keys


class FirstLoopGraph:
    def __init__(self, model, store):
        config = model.config
        self.indices = range(config.loop_layer_index_start, config.loop_layer_index_end)
        self.layers = tuple(model.layers[i] for i in self.indices)
        self.forwards = tuple(layer.forward for layer in self.layers)
        self.inner_graphs = tuple(
            module
            for layer in self.layers
            for module in layer.modules()
            if isinstance(module, DecodeGraph)
        )
        self.store = store
        self.stream = torch.cuda.Stream()
        for offset, layer in enumerate(self.layers):
            layer.forward = partial(self.forward, offset)

    def capture(self, cache, hidden, blocks, position):
        static = tuple(tensor.clone() for tensor in (hidden, blocks, position))
        hidden, blocks, position = static
        graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        outputs = []
        self.store.record_loop(True)
        cache.graph_position = position
        for module in self.inner_graphs:
            module.inside_loop_capture = True
        try:
            with torch.cuda.graph(graph, stream=self.stream):
                for layer, forward in zip(self.layers, self.forwards, strict=True):
                    result = forward(
                        hidden,
                        blocks,
                        attention_mask=None,
                        relative_distance=None,
                        cache=cache,
                        position_ids=position,
                    )
                    outputs.append(result)
                    if layer.is_block_boundary:
                        blocks = torch.cat([blocks, hidden.unsqueeze(-2)], dim=-2)
                    hidden = result
        finally:
            cache.graph_position = None
            self.store.record_loop(False)
            for module in self.inner_graphs:
                module.inside_loop_capture = False
        return graph, static, outputs

    def forward(self, offset, hidden, blocks, *args, **kwargs):
        ordinary = self.forwards[offset]
        cache = kwargs.get("cache")
        if (
            args
            or kwargs.get("cache_offset", 0)
            or not isinstance(cache, DecodeKV)
            or not cache.allow_loop_capture
            or hidden.shape[:2] != (1, 1)
            or kwargs.get("conv_mask") is not None
        ):
            return ordinary(hidden, blocks, *args, **kwargs)

        if offset:
            if cache.loop_outputs is not None:
                output = cache.loop_outputs[offset]
                if offset == len(self.layers) - 1:
                    cache.loop_outputs = None
                return output
            return ordinary(hidden, blocks, **kwargs)

        slot = cache.slots.get(self.indices.start)
        # Use one padded Flash Attention shape, before any sliding ring wraps.
        # Two ordinary forwards initialize KV slots, convolution histories and
        # ggml scratch allocations before recording.
        if (
            cache.loop_warmup < 2
            or slot is None
            or not 0 < slot.visible < padded_keys(1)
            or any(
                i not in cache.slots or cache.slots[i].visible != slot.visible
                for i in self.indices
            )
        ):
            cache.loop_warmup += 1
            return ordinary(hidden, blocks, **kwargs)

        position = kwargs["position_ids"]
        if cache.loop_plan is None:
            cache.loop_plan = self.capture(cache, hidden, blocks, position)
        graph, static, outputs = cache.loop_plan
        for dst, src in zip(static, (hidden, blocks, position), strict=True):
            dst.copy_(src)
        graph.replay()
        seen = slot.visible
        for i in self.indices:
            cache.advance_slot(i, seen)
        cache.loop_replays += 1
        # The upstream schedule still collects block residuals from the layer
        # outputs, then runs both message-conditioned passes as usual.
        cache.loop_outputs = outputs
        return outputs[0]
