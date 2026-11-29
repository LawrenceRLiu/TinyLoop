"""Capture the GPU-resident parts of single-token, unpadded decode."""

import gc
from contextlib import contextmanager
from functools import partial

import torch

from .decode_graphs import DecodeGraph
from .decode_kv import DecodeKV, padded_keys


class LoopGraph:
    def __init__(
        self, model, store, *, all_passes, outer_attention=False, attention_only=False
    ):
        config = model.config
        self.sliding_window = config.sliding_window_size
        self.attention_only = attention_only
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
        self.pool = torch.cuda.graph_pool_handle()
        self.active_cache = None
        if attention_only:
            for i, layer in enumerate(model.layers):
                attn = layer.self_attn
                attn.forward = partial(self.attention, i, attn.forward)
        else:
            for offset, layer in enumerate(self.layers):
                layer.forward = partial(self.forward, offset)
            if all_passes:
                model.message_input.forward = self.message
            if outer_attention:
                for i, layer in enumerate(model.layers):
                    if i not in self.indices:
                        attn = layer.self_attn
                        attn.forward = partial(self.attention, i, attn.forward)

    def begin(self, cache):
        self.active_cache = cache
        if self.attention_only:
            self.attention_ready = cache.loop_warmup >= 2
            if cache.loop_warmup < 2:
                cache.loop_warmup += 1
        else:
            self.attention_ready = cache.loop_warmup >= 2

    def message(self, *args, **kwargs):
        if self.active_cache is not None and self.active_cache.loop_outputs is not None:
            # The captured pass has already used the original message function.
            return None
        return self.message_forward(*args, **kwargs)

    @contextmanager
    def capture_kv(self, cache, position):
        graph = torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.store.record_loop(True)
        cache.graph_position = position
        try:
            with torch.cuda.graph(
                graph,
                stream=self.stream,
                pool=self.pool,
                capture_error_mode="thread_local",
            ):
                yield graph
        finally:
            cache.graph_position = None
            self.store.record_loop(False)

    def capture(self, cache, hidden, blocks, position):
        static = tuple(tensor.clone() for tensor in (hidden, blocks, position))
        initial_hidden, initial_blocks, position = static
        # A shape change may recapture graphs in a different order from their
        # serial replays. Keep their inputs and outputs outside the shared pool.
        outputs = initial_hidden.new_empty(
            (len(self.offsets), len(self.layers), *initial_hidden.shape)
        )
        # Capture mid-loop DSpark feature taps (visits 23 and 41) inside the graph
        # when all passes are captured: visit 23 = pass 1, layer i=5 (blk.11);
        # visit 41 = pass 2, layer i=11 (blk.17).
        taps = (
            initial_hidden.new_empty((2, *initial_hidden.shape))
            if len(self.offsets) >= 3
            else None
        )
        for module in self.inner_graphs:
            module.inside_loop_capture = True
        try:
            with self.capture_kv(cache, position) as graph:
                previous_blocks = previous_hidden = None
                for pass_index, cache_offset in enumerate(self.offsets):
                    hidden, blocks = initial_hidden, initial_blocks
                    for i, (layer, forward) in enumerate(
                        zip(self.layers, self.forwards, strict=True)
                    ):
                        if taps is not None:
                            if pass_index == 1 and i == 5:
                                taps[0].copy_(hidden)
                            elif pass_index == 2 and i == 11:
                                taps[1].copy_(hidden)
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
                        outputs[pass_index, i].copy_(result)
                        if layer.is_block_boundary:
                            blocks = torch.cat([blocks, hidden.unsqueeze(-2)], dim=-2)
                        hidden = result
                    # Match the locked Transformers schedule: restart each pass
                    # and skip the first block appended by the previous pass.
                    previous_blocks = blocks[..., initial_blocks.shape[-2] + 1 :, :]
                    previous_hidden = hidden
        finally:
            for module in self.inner_graphs:
                module.inside_loop_capture = False
        return graph, static, outputs, taps

    def attention(self, index, ordinary, hidden_states, *args, **kwargs):
        cache = kwargs.get("cache")
        tokens = hidden_states.shape[1] if hidden_states.ndim == 3 else 0
        if (
            args
            or cache is None
            or cache is not self.active_cache
            or not self.attention_ready
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
            or not (1 <= tokens <= 8)
            or hidden_states.dtype != torch.float32
            or not hidden_states.is_contiguous()
            or kwargs.get("conv_mask") is not None
        ):
            return ordinary(hidden_states, *args, **kwargs)

        cache_offset = kwargs.get("cache_offset", 0)
        cache_layer = index + cache_offset
        slot = cache.slots.get(cache_layer)
        if slot is None:
            return ordinary(hidden_states, **kwargs)
        seen = cache.layers[cache_layer].get_seq_length()
        cur_shape = (tokens, *cache.graph_shape(cache_layer, seen, tokens))
        if tokens == 1:
            if cache.graph_shape(cache_layer, seen, 1) != cache.graph_shape(
                cache_layer, seen - 1, 1
            ):
                cache.attention_plans.pop(cache_layer, None)
                return ordinary(hidden_states, **kwargs)
        else:
            layer = cache.layers[cache_layer]
            window = layer.sliding_window if layer.is_sliding else 0
            existing = cache.attention_plans.get(cache_layer)
            if (not window and cur_shape[1] > slot.keys.shape[-2]) or (
                existing is not None and existing[0] != cur_shape
            ):
                cache.attention_plans.pop(cache_layer, None)
                return ordinary(hidden_states, **kwargs)

        keys = kwargs.get("key_hidden_states")
        values = kwargs.get("value_hidden_states")
        position = kwargs["position_ids"]
        inputs = (hidden_states, keys, values, position)
        if cache_layer not in cache.attention_plans:
            copies = {id(t): t.clone() for t in inputs if t is not None}
            static = tuple(copies.get(id(t)) for t in inputs)
            query, static_keys, static_values, static_position = static
            output = torch.empty_like(hidden_states)
            with self.capture_kv(cache, static_position) as graph:
                result, _ = ordinary(
                    query,
                    cache=cache,
                    cache_offset=cache_offset,
                    attention_mask=None,
                    relative_distance=None,
                    key_hidden_states=static_keys,
                    value_hidden_states=static_values,
                    position_ids=static_position,
                )
                output.copy_(result)
            cache.attention_plans[cache_layer] = cur_shape, graph, static, output
        _, graph, static, output = cache.attention_plans[cache_layer]
        for dst, src in zip(static, inputs, strict=True):
            if dst is not None:
                dst.copy_(src)
        graph.replay()
        cache.advance_slot(cache_layer, seen, tokens)
        cache.attention_replays += 1
        return output, None

    def forward(self, offset, hidden, blocks, *args, **kwargs):
        ordinary = self.forwards[offset]
        cache = kwargs.get("cache")
        pass_index = self.pass_by_offset.get(kwargs.get("cache_offset", 0))
        tokens = hidden.shape[1] if hidden.ndim == 3 else 0
        if (
            not isinstance(cache, DecodeKV)
            or cache is not self.active_cache
            or pass_index is None
            or hidden.ndim != 3
            or hidden.shape[0] != 1
            or not (1 <= tokens <= 8)
            or kwargs.get("conv_mask") is not None
        ):
            return ordinary(hidden, blocks, *args, **kwargs)

        if pass_index or offset:
            if cache.loop_outputs is not None:
                output = cache.loop_outputs[pass_index, offset]
                if (
                    pass_index == len(self.offsets) - 1
                    and offset == len(self.layers) - 1
                ):
                    cache.loop_outputs = None
                return output
            return ordinary(hidden, blocks, *args, **kwargs)

        seen = cache.layers[self.indices.start].get_seq_length()
        # Two ordinary forwards initialize KV slots, convolution histories and
        # ggml scratch allocations before recording.
        if cache.loop_warmup < 2 or any(
            i not in cache.slots for i in self.cache_indices
        ):
            cache.loop_warmup += 1
            return ordinary(hidden, blocks, **kwargs)

        # Let the ordinary path grow the KV buffers and warm ggml scratch on
        # the first forward that uses a new attention shape.
        cur_loop_shape = (
            tokens,
            padded_keys(seen + tokens),
            bool(seen >= self.sliding_window),
        )
        if tokens == 1:
            if padded_keys(seen + 1) != padded_keys(seen) or seen == self.sliding_window:
                cache.loop_plan = None
                return ordinary(hidden, blocks, **kwargs)
        else:
            needs_grow = any(
                not cache.layers[i].is_sliding
                and cur_loop_shape[1] > cache.slots[i].keys.shape[-2]
                for i in self.cache_indices
            )
            if needs_grow or (
                cache.loop_plan is not None and cache.loop_plan[0] != cur_loop_shape
            ):
                cache.loop_plan = None
                gc.collect()
                torch.cuda.empty_cache()
                return ordinary(hidden, blocks, **kwargs)

        position = kwargs["position_ids"]
        if cache.loop_plan is None:
            if any(
                cache.layers[i].get_seq_length() != seen for i in self.cache_indices
            ):
                return ordinary(hidden, blocks, **kwargs)
            if tokens > 1:
                gc.collect()
                torch.cuda.empty_cache()
            cache.loop_plan = (
                cur_loop_shape,
                *self.capture(cache, hidden, blocks, position),
            )
        _, graph, static, outputs, taps = cache.loop_plan
        for dst, src in zip(static, (hidden, blocks, position), strict=True):
            dst.copy_(src)
        graph.replay()
        for i in self.cache_indices:
            cache.advance_slot(i, seen, tokens)
        cache.loop_replays += 1
        # The upstream schedule collects block residuals from the layer outputs.
        cache.loop_outputs = outputs
        cache.loop_taps = taps
        return outputs[0, 0]
