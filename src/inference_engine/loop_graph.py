"""Capture the GPU-resident Inkling loop for single-token, unpadded decode."""

from functools import partial

import torch

from .decode_graphs import DecodeGraph
from .decode_kv import DecodeKV, padded_keys


class LoopGraph:
    def __init__(self, model, store, *, all_passes):
        config = model.config
        self.indices = range(config.loop_layer_index_start, config.loop_layer_index_end)
        self.layers = tuple(model.layers[i] for i in self.indices)
        self.forwards = tuple(layer.forward for layer in self.layers)
        self.offsets = (0,)
        if all_passes:
            self.offsets += tuple(
                config.num_hidden_layers - self.indices.start + i * len(self.layers)
                for i in range(config.loop_num_passes - 1)
            )
        self.pass_by_offset = {offset: i for i, offset in enumerate(self.offsets)}
        self.cache_indices = tuple(
            i + offset for offset in self.offsets for i in self.indices
        )
        self.message_forward = model.message_input.forward
        self.inner_graphs = tuple(
            module
            for layer in (*self.layers, model.message_input)
            for module in layer.modules()
            if isinstance(module, DecodeGraph)
        )
        self.store = store
        self.stream = torch.cuda.Stream()
        self.active_cache = None
        for offset, layer in enumerate(self.layers):
            layer.forward = partial(self.forward, offset)
        if all_passes:
            model.message_input.forward = self.message

    def message(self, *args, **kwargs):
        if self.active_cache is not None and self.active_cache.loop_outputs is not None:
            # The captured pass has already used the original message function.
            return None
        return self.message_forward(*args, **kwargs)

    def capture(self, cache, hidden, blocks, position):
        static = tuple(tensor.clone() for tensor in (hidden, blocks, position))
        initial_hidden, initial_blocks, position = static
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
                previous_blocks = previous_hidden = None
                for cache_offset in self.offsets:
                    hidden, blocks = initial_hidden, initial_blocks
                    pass_outputs = []
                    for i, (layer, forward) in enumerate(
                        zip(self.layers, self.forwards, strict=True)
                    ):
                        messages = (
                            self.message_forward(previous_blocks, previous_hidden, i)
                            if cache_offset
                            else None
                        )
                        result = forward(
                            hidden,
                            blocks,
                            messages,
                            attention_mask=None,
                            relative_distance=None,
                            cache=cache,
                            cache_offset=cache_offset,
                            position_ids=position,
                        )
                        pass_outputs.append(result)
                        if layer.is_block_boundary:
                            blocks = torch.cat([blocks, hidden.unsqueeze(-2)], dim=-2)
                        hidden = result
                    # Match the locked Transformers schedule: restart each pass
                    # and skip the first block appended by the previous pass.
                    previous_blocks = blocks[..., initial_blocks.shape[-2] + 1 :, :]
                    previous_hidden = hidden
                    outputs.append(tuple(pass_outputs))
        finally:
            cache.graph_position = None
            self.store.record_loop(False)
            for module in self.inner_graphs:
                module.inside_loop_capture = False
        return graph, static, outputs

    def forward(self, offset, hidden, blocks, *args, **kwargs):
        ordinary = self.forwards[offset]
        cache = kwargs.get("cache")
        pass_index = self.pass_by_offset.get(kwargs.get("cache_offset", 0))
        if (
            not isinstance(cache, DecodeKV)
            or cache is not self.active_cache
            or pass_index is None
            or hidden.shape[:2] != (1, 1)
            or kwargs.get("conv_mask") is not None
        ):
            return ordinary(hidden, blocks, *args, **kwargs)

        if pass_index or offset:
            if cache.loop_outputs is not None:
                output = cache.loop_outputs[pass_index][offset]
                if (
                    pass_index == len(self.offsets) - 1
                    and offset == len(self.layers) - 1
                ):
                    cache.loop_outputs = None
                return output
            return ordinary(hidden, blocks, *args, **kwargs)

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
                for i in self.cache_indices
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
        for i in self.cache_indices:
            cache.advance_slot(i, seen)
        cache.loop_replays += 1
        # The upstream schedule collects block residuals from the layer outputs.
        cache.loop_outputs = outputs
        return outputs[0][0]
