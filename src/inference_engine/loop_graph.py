"""Capture the GPU-resident parts of single-token, unpadded decode."""

import gc
from contextlib import contextmanager
from functools import partial

import torch

from .decode_graphs import DecodeGraph
from .decode_kv import DecodeKV, padded_keys
from .expert_predictor import TAIL_SRC_VISIT, to_visit


class LoopGraph:
    def __init__(
        self,
        model,
        store,
        *,
        all_passes,
        outer_attention=False,
        attention_only=False,
        predictor=None,
        prefetch_k=0,
    ):
        config = model.config
        self.sliding_window = config.sliding_window_size
        self.attention_only = attention_only
        self.predictor = predictor
        self.prefetch_k = prefetch_k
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
            for layer in (
                (*model.layers, model.message_input)
                if attention_only
                else (*self.layers, model.message_input)
            )
            for module in layer.modules()
            if isinstance(module, DecodeGraph)
        )
        self.all_layers = tuple(model.layers)
        self.all_layer_forwards = tuple(layer.forward for layer in model.layers)
        self.store = store
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        self.active_cache = None
        if attention_only:
            for i, layer in enumerate(model.layers):
                layer.forward = partial(self.layer_segment, i)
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

    @staticmethod
    def _run_pre_moe(layer, hidden_states, block_states, messages, cache, cache_offset, position_ids):
        dtype = hidden_states.dtype
        block_residual = hidden_states
        mlp_message = None
        if hasattr(layer, "q_input_layernorm"):
            if layer.attention_input is None:
                q_in = k_in = v_in = hidden_states
            else:
                q_in, k_in, v_in = layer.attention_input(block_states, hidden_states)
            if messages is not None:
                q_m, k_m, v_m, mlp_message = messages.unbind(-2)
                q_in = layer.q_message_gate(q_in, q_m)
                k_in = layer.k_message_gate(k_in, k_m)
                v_in = layer.v_message_gate(v_in, v_m)
            attn_out, _ = layer.self_attn(
                hidden_states=layer.q_input_layernorm(q_in).to(dtype),
                key_hidden_states=layer.k_input_layernorm(k_in).to(dtype),
                value_hidden_states=layer.v_input_layernorm(v_in).to(dtype),
                attention_mask=None,
                relative_distance=None,
                conv_mask=None,
                cache=cache,
                cache_offset=cache_offset,
                position_ids=position_ids,
            )
        else:
            h = (
                hidden_states
                if layer.attention_input is None
                else layer.attention_input(block_states, hidden_states)[0]
            )
            if messages is not None:
                q_m, k_m, v_m, mlp_message = messages.unbind(-2)
                q_in = layer.input_layernorm(layer.q_message_gate(h, q_m)).to(dtype)
                k_in = layer.input_layernorm(layer.k_message_gate(h, k_m)).to(dtype)
                v_in = layer.input_layernorm(layer.v_message_gate(h, v_m)).to(dtype)
            else:
                q_in = k_in = v_in = layer.input_layernorm(h).to(dtype)
            attn_out, _ = layer.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=None,
                relative_distance=None,
                conv_mask=None,
                cache=cache,
                cache_offset=cache_offset,
                position_ids=position_ids,
            )
        attn_out = layer.post_attention_convolution(
            attn_out, cache=cache, conv_mask=None, cache_offset=cache_offset
        )
        residual = h_mid = attn_out.float()
        if layer.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            residual = h_mid = block_residual.float() + h_mid
        mlp_h = layer.mlp_input(block_states, h_mid)[0]
        if mlp_message is not None:
            mlp_h = layer.mlp_message_gate(mlp_h, mlp_message)
        moe_in = (
            layer.post_attention_layernorm(mlp_h)
            .to(dtype)
            .view(-1, hidden_states.shape[-1])
        )
        _, routing_weights, selected_experts = layer.mlp.gate(moe_in)
        return (
            moe_in.contiguous(),
            selected_experts.to(dtype=torch.int32).contiguous(),
            routing_weights.contiguous(),
            residual,
        )

    def layer_segment(self, index, hidden_states, block_states, *args, **kwargs):
        ordinary = self.all_layer_forwards[index]
        cache = kwargs.get("cache")
        tokens = hidden_states.shape[1] if hidden_states.ndim == 3 else 0
        if (
            cache is None
            or cache is not self.active_cache
            or not self.attention_ready
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
            or not (1 <= tokens <= 8)
            or hidden_states.dtype != torch.float32
            or not hidden_states.is_contiguous()
            or kwargs.get("conv_mask") is not None
        ):
            return ordinary(hidden_states, block_states, *args, **kwargs)

        layer = self.all_layers[index]
        is_loop = index in self.indices
        messages = args[0] if (is_loop and args) else kwargs.get("messages")
        cache_offset = kwargs.get("cache_offset", 0)
        cache_layer = index + cache_offset
        slot = cache.slots.get(cache_layer)
        if slot is None:
            return ordinary(hidden_states, block_states, *args, **kwargs)

        seen = cache.layers[cache_layer].get_seq_length()
        cur_shape = (
            tokens,
            *cache.graph_shape(cache_layer, seen, tokens),
            block_states.shape[-2],
            messages is not None,
        )
        plan_key = (cache_layer, tokens)
        kv_layer = cache.layers[cache_layer]
        window = kv_layer.sliding_window if kv_layer.is_sliding else 0
        existing = cache.attention_plans.get(plan_key)
        if tokens == 1:
            if (
                (not window and cur_shape[1] > slot.keys.shape[-2])
                or cache.graph_shape(cache_layer, seen, 1)
                != cache.graph_shape(cache_layer, seen - 1, 1)
                or (existing is not None and existing[0] != cur_shape)
            ):
                cache.attention_plans.pop(plan_key, None)
                return ordinary(hidden_states, block_states, *args, **kwargs)
        else:
            if (not window and cur_shape[1] > slot.keys.shape[-2]) or (
                existing is not None and existing[0] != cur_shape
            ):
                cache.attention_plans.pop(plan_key, None)
                return ordinary(hidden_states, block_states, *args, **kwargs)

        position = kwargs["position_ids"]
        visit_idx = to_visit(index, cache_offset)
        plan = cache.attention_plans.get(plan_key)
        if plan is None:
            if not cache.attention_plans and cache.loop_plan is None:
                self.pool = torch.cuda.graph_pool_handle()
            pre_static = (
                hidden_states.clone(),
                block_states.clone(),
                messages.clone() if messages is not None else None,
                position.clone(),
            )
            sh, sb, sm, sp = pre_static
            moe_in_buf = hidden_states.new_empty((tokens, hidden_states.shape[-1]))
            sel_buf = torch.empty((tokens, 8), dtype=torch.int32, device=hidden_states.device)
            rt_buf = hidden_states.new_empty((tokens, 8))
            res_buf = hidden_states.new_empty(hidden_states.shape)
            pred_meta = None
            pred_buf = None
            tail_buf = None
            if self.predictor is not None and self.prefetch_k > 0:
                if visit_idx in self.predictor.la2:
                    dst_v, dst_l, _, _ = self.predictor.la2[visit_idx]
                    pred_meta = (dst_v, dst_l)
                    pred_buf = torch.empty((16,), dtype=torch.int32, device=hidden_states.device)
                if visit_idx == TAIL_SRC_VISIT:
                    tail_buf = torch.empty((6, 16), dtype=torch.int32, device=hidden_states.device)
            for m in self.inner_graphs:
                m.inside_loop_capture = True
            try:
                with self.capture_kv(cache, sp) as pre_graph:
                    m_in, sel, rt, res = self._run_pre_moe(
                        layer, sh, sb, sm, cache, cache_offset, sp
                    )
                    moe_in_buf.copy_(m_in)
                    sel_buf.copy_(sel)
                    rt_buf.copy_(rt)
                    res_buf.copy_(res)
                    if pred_buf is not None:
                        _, _, p_ids = self.predictor.predict_la2(visit_idx, m_in, 16)
                        pred_buf.copy_(p_ids)
                    if tail_buf is not None:
                        tail_buf.copy_(self.predictor.predict_tail(m_in, 16))
            finally:
                for m in self.inner_graphs:
                    m.inside_loop_capture = False

            pre_out = (moe_in_buf, sel_buf, rt_buf, res_buf, pred_meta, pred_buf, tail_buf)
            # Capture post-MoE (post_mlp_convolution + residual add) outside pool lifetime.
            post_moe_in = torch.empty_like(moe_in_buf)
            post_out = torch.empty_like(hidden_states)
            post_graph = torch.cuda.CUDAGraph()
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(
                post_graph,
                stream=self.stream,
                pool=self.pool,
                capture_error_mode="thread_local",
            ):
                conv_out = layer.post_mlp_convolution(
                    post_moe_in.view(res_buf.shape),
                    cache=cache,
                    conv_mask=None,
                    cache_offset=cache_offset,
                )
                post_out.copy_((res_buf + conv_out).to(hidden_states.dtype))

            plan = (
                cur_shape,
                pre_graph,
                pre_static,
                pre_out,
                post_graph,
                post_moe_in,
                post_out,
            )
            cache.attention_plans[plan_key] = plan

        _, pre_graph, pre_static, pre_out, post_graph, post_moe_in, post_out = plan
        sh, sb, sm, sp = pre_static
        sh.copy_(hidden_states)
        sb.copy_(block_states)
        if sm is not None:
            sm.copy_(messages)
        sp.copy_(position)
        pre_graph.replay()
        cache.advance_slot(cache_layer, seen, tokens)
        cache.attention_replays += 1

        moe_in, selected_i32, routing_weights, _, pred_meta, pred_buf, tail_buf = pre_out
        if self.predictor is not None and self.prefetch_k > 0:
            experts = layer.mlp.experts
            dst_v, dst_l = pred_meta if pred_meta is not None else (-1, -1)
            moe_out = self.store.cached_experts(
                index,
                moe_in,
                selected_i32,
                routing_weights,
                experts.gate_cap,
                experts.up_cap,
                visit_idx,
                dst_v,
                dst_l,
                pred_buf,
                self.prefetch_k,
                tail_buf,
            )
        else:
            moe_out = layer.mlp.experts(moe_in, selected_i32, routing_weights)

        post_moe_in.copy_(moe_out)
        post_graph.replay()
        return post_out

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
