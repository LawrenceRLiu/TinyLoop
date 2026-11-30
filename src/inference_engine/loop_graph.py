"""Capture the GPU-resident parts of single-token, unpadded decode."""

import gc
from contextlib import contextmanager
from functools import partial

import torch

from .decode_graphs import DecodeGraph
from .decode_kv import DecodeKV, padded_keys
from .expert_predictor import TAIL_SRC_VISIT, to_visit
from .packed_attention import finish_cluster_attn, prepare_cluster_qkv


def _unwrap(module):
    return module.inner if isinstance(module, DecodeGraph) else module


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
        fused_ops=None,
    ):
        config = model.config
        self.sliding_window = config.sliding_window_size
        self.attention_only = attention_only
        self.predictor = predictor
        self.prefetch_k = prefetch_k
        self.fused_ops = fused_ops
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
        self.text_model = model
        self.inner_graphs = tuple(
            module
            for layer in (
                (*model.layers, model.message_input, model.final_input)
                if attention_only
                else (*self.layers, model.message_input)
            )
            for module in layer.modules()
            if isinstance(module, DecodeGraph)
        )
        # Fixed 48-visit schedule matching Inkling2LoopTextModel.forward:
        # (visit_idx, layer_idx, cache_offset, loop_layer_idx_or_-1)
        schedule = []
        loop_start = config.loop_layer_index_start
        loop_end = config.loop_layer_index_end
        for li in range(loop_start):
            schedule.append((len(schedule), li, 0, -1))
        for li in range(loop_start, loop_end):
            schedule.append((len(schedule), li, 0, -1))
        for pass_idx in range(1, config.loop_num_passes):
            off = config.num_hidden_layers + (pass_idx - 1) * (loop_end - loop_start) - loop_start
            for lli, li in enumerate(range(loop_start, loop_end)):
                schedule.append((len(schedule), li, off, lli))
        for li in range(loop_end, config.num_hidden_layers):
            schedule.append((len(schedule), li, 0, -1))
        self.visit_schedule = tuple(schedule)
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

    def _run_pre_attn_fused(
        self,
        layer,
        hidden_states,
        block_states,
        messages_4td,
        tokens,
        bufs,
    ):
        fn_ar, fn_mg1, fn_mg3, _ = self.fused_ops
        stream_ptr = torch.cuda.current_stream(hidden_states.device).cuda_stream
        dtype = hidden_states.dtype
        ar_out = bufs["ar_out"]
        q_mg_out, k_mg_out, v_mg_out, _ = bufs["mg_outs"]
        sc_ir = bufs["sc_ir"]
        sc_gh = bufs["sc_gh"]

        if hasattr(layer, "q_input_layernorm"):
            if layer.attention_input is None:
                q_in = k_in = v_in = hidden_states
            else:
                q_in, k_in, v_in = layer.attention_input(block_states, hidden_states)
            if messages_4td is not None:
                qg = _unwrap(layer.q_message_gate)
                kg = _unwrap(layer.k_message_gate)
                vg = _unwrap(layer.v_message_gate)
                for src, msg, gmod, dst in (
                    (q_in, messages_4td[0], qg, q_mg_out),
                    (k_in, messages_4td[1], kg, k_mg_out),
                    (v_in, messages_4td[2], vg, v_mg_out),
                ):
                    fn_mg1(
                        src.contiguous().data_ptr(),
                        msg.data_ptr(),
                        gmod.down_proj.weight.data_ptr(),
                        gmod.forget_gate_proj.weight.data_ptr(),
                        gmod.message_gate_proj.weight.data_ptr(),
                        dst.data_ptr(),
                        sc_ir.data_ptr(),
                        sc_gh.data_ptr(),
                        tokens,
                        gmod.norm.eps,
                        stream_ptr,
                    )
                q_in, k_in, v_in = q_mg_out, k_mg_out, v_mg_out
            q_in = layer.q_input_layernorm(q_in).to(dtype)
            k_in = layer.k_input_layernorm(k_in).to(dtype)
            v_in = layer.v_input_layernorm(v_in).to(dtype)
        else:
            if layer.attention_input is None:
                h = hidden_states
            else:
                ai = _unwrap(layer.attention_input)
                k_blk = block_states.shape[-2]
                fn_ar(
                    block_states.data_ptr() if k_blk > 0 else 0,
                    hidden_states.data_ptr(),
                    ai.query.data_ptr(),
                    ar_out.data_ptr(),
                    tokens,
                    k_blk,
                    1,
                    ai.norm.eps,
                    stream_ptr,
                )
                h = ar_out

            if messages_4td is not None:
                qg = _unwrap(layer.q_message_gate)
                kg = _unwrap(layer.k_message_gate)
                vg = _unwrap(layer.v_message_gate)
                fn_mg3(
                    h.data_ptr(),
                    messages_4td[0].data_ptr(),
                    messages_4td[1].data_ptr(),
                    messages_4td[2].data_ptr(),
                    qg.down_proj.weight.data_ptr(),
                    qg.forget_gate_proj.weight.data_ptr(),
                    qg.message_gate_proj.weight.data_ptr(),
                    kg.down_proj.weight.data_ptr(),
                    kg.forget_gate_proj.weight.data_ptr(),
                    kg.message_gate_proj.weight.data_ptr(),
                    vg.down_proj.weight.data_ptr(),
                    vg.forget_gate_proj.weight.data_ptr(),
                    vg.message_gate_proj.weight.data_ptr(),
                    q_mg_out.data_ptr(),
                    k_mg_out.data_ptr(),
                    v_mg_out.data_ptr(),
                    sc_ir.data_ptr(),
                    sc_gh.data_ptr(),
                    tokens,
                    qg.norm.eps,
                    stream_ptr,
                )
                q_in = layer.input_layernorm(q_mg_out).to(dtype)
                k_in = layer.input_layernorm(k_mg_out).to(dtype)
                v_in = layer.input_layernorm(v_mg_out).to(dtype)
            else:
                q_in = k_in = v_in = layer.input_layernorm(h).to(dtype)
        return q_in, k_in, v_in

    def _run_post_attn_fused(
        self,
        layer,
        attn_out,
        block_residual,
        block_states,
        messages_4td,
        cache,
        cache_offset,
        tokens,
        bufs,
        moe_in_buf,
        sel_buf,
        rt_buf,
        res_buf,
    ):
        fn_ar, fn_mg1, _, fn_rtr = self.fused_ops
        stream_ptr = torch.cuda.current_stream(block_residual.device).cuda_stream
        dtype = block_residual.dtype
        ar_out = bufs["ar_out"]
        _, _, _, mlp_mg_out = bufs["mg_outs"]
        sc_ir = bufs["sc_ir"]
        sc_gh = bufs["sc_gh"]
        sc_rtr = bufs["sc_rtr"]

        attn_out = layer.post_attention_convolution(
            attn_out, cache=cache, conv_mask=None, cache_offset=cache_offset
        )
        h_mid = attn_out.float()
        if layer.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            res_buf.copy_(h_mid)
        else:
            h_mid = block_residual.float() + h_mid
            res_buf.copy_(h_mid)

        mi = _unwrap(layer.mlp_input)
        k_blk = block_states.shape[-2]
        fn_ar(
            block_states.data_ptr() if k_blk > 0 else 0,
            res_buf.data_ptr(),
            mi.query.data_ptr(),
            ar_out.data_ptr(),
            tokens,
            k_blk,
            1,
            mi.norm.eps,
            stream_ptr,
        )
        if messages_4td is not None:
            mg = _unwrap(layer.mlp_message_gate)
            fn_mg1(
                ar_out.data_ptr(),
                messages_4td[3].data_ptr(),
                mg.down_proj.weight.data_ptr(),
                mg.forget_gate_proj.weight.data_ptr(),
                mg.message_gate_proj.weight.data_ptr(),
                mlp_mg_out.data_ptr(),
                sc_ir.data_ptr(),
                sc_gh.data_ptr(),
                tokens,
                mg.norm.eps,
                stream_ptr,
            )
            mlp_h = mlp_mg_out
        else:
            mlp_h = ar_out

        moe_in_buf.copy_(
            layer.post_attention_layernorm(mlp_h).to(dtype).view(-1, block_residual.shape[-1])
        )
        gate = _unwrap(layer.mlp.gate)
        fn_rtr(
            moe_in_buf.data_ptr(),
            gate.weight.data_ptr(),
            gate.e_score_correction_bias.data_ptr(),
            sel_buf.data_ptr(),
            rt_buf.data_ptr(),
            sc_rtr.data_ptr(),
            tokens,
            float(gate.routed_scaling_factor),
            stream_ptr,
        )

    def _run_pre_moe_fused(
        self,
        layer,
        hidden_states,
        block_states,
        messages_4td,
        cache,
        cache_offset,
        position_ids,
        tokens,
        bufs,
        moe_in_buf,
        sel_buf,
        rt_buf,
        res_buf,
    ):
        q_in, k_in, v_in = self._run_pre_attn_fused(
            layer, hidden_states, block_states, messages_4td, tokens, bufs
        )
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
        self._run_post_attn_fused(
            layer,
            attn_out,
            hidden_states,
            block_states,
            messages_4td,
            cache,
            cache_offset,
            tokens,
            bufs,
            moe_in_buf,
            sel_buf,
            rt_buf,
            res_buf,
        )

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
            self.store.has_expert_cache()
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

            experts = layer.mlp.experts
            raw_args = None
            if self.store.has_expert_cache():
                dst_v, dst_l = pred_meta if pred_meta is not None else (-1, -1)
                raw_args = (
                    index,
                    tokens,
                    moe_in_buf.data_ptr(),
                    sel_buf.data_ptr(),
                    rt_buf.data_ptr(),
                    post_moe_in.data_ptr(),
                    experts.gate_cap,
                    experts.up_cap,
                    visit_idx,
                    dst_v,
                    dst_l,
                    pred_buf.data_ptr() if pred_buf is not None else 0,
                    16 if pred_buf is not None else 0,
                    self.prefetch_k if pred_buf is not None else 0,
                    tail_buf.data_ptr() if tail_buf is not None else 0,
                    16 if tail_buf is not None else 0,
                )

            plan = (
                cur_shape,
                pre_graph,
                pre_static,
                pre_out,
                post_graph,
                post_moe_in,
                post_out,
                raw_args,
            )
            cache.attention_plans[plan_key] = plan

        _, pre_graph, pre_static, pre_out, post_graph, post_moe_in, post_out, raw_args = plan
        sh, sb, sm, sp = pre_static
        sh.copy_(hidden_states)
        sb.copy_(block_states)
        if sm is not None:
            sm.copy_(messages)
        sp.copy_(position)
        pre_graph.replay()
        cache.advance_slot(cache_layer, seen, tokens)
        cache.attention_replays += 1

        if raw_args is not None:
            (
                r_idx,
                r_toks,
                r_x,
                r_ids,
                r_rt,
                r_out,
                r_gcap,
                r_ucap,
                r_v,
                r_dv,
                r_dl,
                r_p,
                r_np,
                r_pk,
                r_t,
                r_tc,
            ) = raw_args
            stream_ptr = torch.cuda.current_stream(hidden_states.device).cuda_stream
            self.store.cached_experts_raw(
                r_idx,
                r_toks,
                r_x,
                r_ids,
                r_rt,
                r_out,
                r_gcap,
                r_ucap,
                stream_ptr,
                r_v,
                r_dv,
                r_dl,
                r_p,
                r_np,
                r_pk,
                r_t,
                r_tc,
            )
        else:
            moe_in, selected_i32, routing_weights, *_ = pre_out
            moe_out = layer.mlp.experts(moe_in, selected_i32, routing_weights)
            post_moe_in.copy_(moe_out)
        post_graph.replay()
        return post_out

    def run_fused_verify(self, causal_lm, cache, tokens_list, want_feats=True):
        """Run all 48 visits as 49 fused inter-MoE CUDA graphs with zero Python/mask/copy gaps.

        Returns (logits [tokens, vocab], feats [tokens, 4, 2304] | None) or None if the caller
        should fall back to the ordinary forward (e.g. warmup, KV bucket growth, SWA wrap step).
        """
        tokens = len(tokens_list)
        cluster_mgr = getattr(cache, "cluster_kv", None)
        cluster_layers = (
            cluster_mgr.layers
            if (cluster_mgr is not None and cluster_mgr.active)
            else {}
        )
        if (
            not self.attention_only
            or not self.store.has_expert_cache()
            or not isinstance(cache, DecodeKV)
            or not cache.enabled
            or not (1 <= tokens <= 8)
            or len(cache.slots) + len(cluster_layers) != len(self.visit_schedule)
            or not self.attention_ready
            or tokens not in cache.fused_warmed
        ):
            return None

        seen = cache.layers[0].get_seq_length()
        # Check every layer's KV bucket / SWA wrap safety before reusing or capturing.
        shapes = []
        for _, li, off, _ in self.visit_schedule:
            cl = li + off
            if cl in cluster_layers:
                shapes.append(("cluster",))
                continue
            slot = cache.slots[cl]
            kv_layer = cache.layers[cl]
            window = kv_layer.sliding_window if kv_layer.is_sliding else 0
            gs = cache.graph_shape(cl, seen, tokens)
            if not window and gs[0] > slot.keys.shape[-2]:
                cache.fused_plans.pop(tokens, None)
                return None
            if tokens == 1 and gs != cache.graph_shape(cl, seen - 1, 1):
                cache.fused_plans.pop(tokens, None)
                return None
            shapes.append(gs)
        shape_sig = (tokens, bool(want_feats), tuple(shapes))

        plan = cache.fused_plans.get(tokens)
        if plan is not None and plan[0] != shape_sig:
            cache.fused_plans.pop(tokens, None)
            plan = None
            gc.collect()
            # Let one ordinary step run across the boundary (e.g. SWA wrap) if needed.
            if tokens == 1:
                return None

        if plan is None:
            if not cache.attention_plans and not cache.fused_plans and cache.loop_plan is None:
                self.pool = torch.cuda.graph_pool_handle()
                torch.cuda.empty_cache()
            plan = self._capture_fused_plan(
                causal_lm, cache, tokens, seen, want_feats, shape_sig, cluster_layers
            )
            cache.fused_plans[tokens] = plan

        (
            _,
            h_embed_buf,
            pos_buf,
            seg_graphs,
            tail_graph,
            raw_args,
            h_norm_buf,
            feats_buf,
            cluster_bufs,
            _,
        ) = plan

        ids = torch.tensor([tokens_list], dtype=torch.int64, device=h_embed_buf.device)
        h_embed_buf.copy_(self.text_model.embed_tokens(ids))
        pos_buf[0].copy_(
            torch.arange(seen, seen + tokens, dtype=torch.int64, device=pos_buf.device),
            non_blocking=True,
        )
        stream_ptr = torch.cuda.current_stream(h_embed_buf.device).cuda_stream
        cached_raw = self.store.cached_experts_raw
        if cluster_bufs is not None:
            c_q_buf, c_k_buf, c_v_buf, c_logits_buf, c_sinks_buf, c_aout_buf = cluster_bufs
        for v in range(len(seg_graphs)):
            seg = seg_graphs[v]
            if isinstance(seg, tuple):
                pre_g, lckv, scaling, rel_extent, post_g = seg
                pre_g.replay()
                lckv.append_local(c_k_buf, c_v_buf, seen)
                c_aout_buf.copy_(
                    lckv.attend(c_q_buf, c_logits_buf, c_sinks_buf, seen, scaling, rel_extent)
                )
                post_g.replay()
            else:
                seg.replay()
            r = raw_args[v]
            cached_raw(
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                stream_ptr,
                r[8],
                r[9],
                r[10],
                r[11],
                r[12],
                r[13],
                r[14],
                r[15],
            )
        tail_graph.replay()
        logits = causal_lm.logit_softcap(causal_lm.lm_head(h_norm_buf).float())[0]
        for cl in cache.slots:
            cache.advance_slot(cl, seen, tokens)
        cache.attention_replays += len(seg_graphs)
        return logits, feats_buf

    def _capture_fused_plan(
        self, causal_lm, cache, tokens, seen, want_feats, shape_sig, cluster_layers=()
    ):
        text_model = self.text_model
        cfg = text_model.config
        hidden_size = cfg.hidden_size
        device = text_model.norm.weight.device
        dtype = torch.float32
        loop_start = cfg.loop_layer_index_start

        h_embed_buf = torch.empty((1, tokens, hidden_size), dtype=dtype, device=device)
        pos_buf = torch.arange(seen, seen + tokens, dtype=torch.int64, device=device).unsqueeze(0)
        moe_in_buf = torch.empty((tokens, hidden_size), dtype=dtype, device=device)
        sel_buf = torch.empty((tokens, 8), dtype=torch.int32, device=device)
        rt_buf = torch.empty((tokens, 8), dtype=dtype, device=device)
        moe_out_buf = torch.empty((tokens, hidden_size), dtype=dtype, device=device)
        res_buf = torch.empty((1, tokens, hidden_size), dtype=dtype, device=device)
        h_in_buf = torch.empty((1, tokens, hidden_size), dtype=dtype, device=device)

        # Track block counts statically so every cross-graph buffer has a fixed address.
        blocks_bufs = {
            k: torch.empty((1, tokens, k, hidden_size), dtype=dtype, device=device)
            for k in range(6)
        }
        pre_loop_hidden = torch.empty((1, tokens, hidden_size), dtype=dtype, device=device)
        pre_loop_blocks = None
        prev_hidden = torch.empty((1, tokens, hidden_size), dtype=dtype, device=device)
        prev_blocks = None
        num_pre_loop_blocks = 0

        feats_buf = (
            torch.empty((tokens, 4, hidden_size), dtype=dtype, device=device)
            if want_feats
            else None
        )
        h_norm_buf = torch.empty((1, tokens, hidden_size), dtype=dtype, device=device)

        pred_buf = (
            torch.empty((16,), dtype=torch.int32, device=device)
            if (self.predictor is not None and self.prefetch_k > 0)
            else None
        )
        tail_buf = (
            torch.empty((6, 16), dtype=torch.int32, device=device)
            if (self.predictor is not None and self.prefetch_k > 0)
            else None
        )

        use_fused = self.fused_ops is not None and hidden_size == 2304
        fused_bufs = (
            {
                "ar_out": torch.empty((1, tokens, hidden_size), dtype=dtype, device=device),
                "msg_out": torch.empty((4, tokens, hidden_size), dtype=dtype, device=device),
                "mg_outs": tuple(
                    torch.empty((1, tokens, hidden_size), dtype=dtype, device=device)
                    for _ in range(4)
                ),
                "sc_ir": torch.empty((32,), dtype=dtype, device=device),
                "sc_gh": torch.empty((3 * 8 * 64,), dtype=dtype, device=device),
                "sc_rtr": torch.empty((8, 128), dtype=dtype, device=device),
            }
            if use_fused
            else None
        )
        msg_res_mod = _unwrap(text_model.message_input) if use_fused else None
        final_res_mod = _unwrap(text_model.final_input) if use_fused else None

        has_cluster = bool(cluster_layers)
        if has_cluster:
            sample_attn = self.all_layers[5].self_attn
            n_q_heads = sample_attn.num_heads
            n_kv_heads = sample_attn.k_proj.linear.width // sample_attn.q_proj.head_dim
            head_dim = sample_attn.q_proj.head_dim
            rel_ext = sample_attn.relative_position_bias.rel_extent
            gate_w = sample_attn.o_proj.gate_proj.width
            c_q_buf = torch.zeros((1, n_q_heads, tokens, head_dim), dtype=dtype, device=device)
            c_k_buf = torch.zeros((1, n_kv_heads, tokens, head_dim), dtype=dtype, device=device)
            c_v_buf = torch.zeros((1, n_kv_heads, tokens, head_dim), dtype=dtype, device=device)
            c_logits_buf = torch.zeros((1, n_q_heads, tokens, rel_ext), dtype=dtype, device=device)
            c_sinks_buf = torch.zeros((1, n_q_heads, tokens, 1), dtype=dtype, device=device)
            c_gate_buf = torch.zeros((1, tokens, gate_w), dtype=dtype, device=device)
            c_aout_buf = torch.zeros((1, tokens, n_q_heads, head_dim), dtype=dtype, device=device)
            c_hidden_buf = torch.zeros((1, tokens, hidden_size), dtype=dtype, device=device)
            c_mlp_msg_buf = (
                torch.zeros((1, tokens, hidden_size), dtype=dtype, device=device)
                if not use_fused
                else None
            )
            cluster_bufs = (c_q_buf, c_k_buf, c_v_buf, c_logits_buf, c_sinks_buf, c_aout_buf)
        else:
            c_q_buf = c_k_buf = c_v_buf = c_logits_buf = c_sinks_buf = None
            c_gate_buf = c_aout_buf = c_hidden_buf = c_mlp_msg_buf = None
            cluster_bufs = None

        seg_graphs = []
        raw_args = []
        cur_n_blk = 0

        for m in self.inner_graphs:
            m.inside_loop_capture = True
        try:
            for v, li, off, lli in self.visit_schedule:
                layer = self.all_layers[li]
                cl = li + off
                is_cluster_visit = cl in cluster_layers
                prev_li = self.visit_schedule[v - 1][1] if v > 0 else -1
                prev_off = self.visit_schedule[v - 1][2] if v > 0 else 0
                prev_layer = self.all_layers[prev_li] if v > 0 else None

                # Compute next block count after prev_layer's post-MoE + pass boundary resets.
                if v == 0:
                    n_blk_after_prev = 0
                else:
                    n_blk_after_prev = cur_n_blk + (1 if prev_layer.is_block_boundary else 0)
                    if v == loop_start:
                        num_pre_loop_blocks = n_blk_after_prev
                        pre_loop_blocks = torch.empty(
                            (1, tokens, num_pre_loop_blocks, hidden_size),
                            dtype=dtype,
                            device=device,
                        )
                    elif lli == 0:  # Start of Pass 2 or Pass 3 (v == 18 or v == 30)
                        n_prev_pass_blks = n_blk_after_prev - (num_pre_loop_blocks + 1)
                        if prev_blocks is None:
                            prev_blocks = torch.empty(
                                (1, tokens, n_prev_pass_blks, hidden_size),
                                dtype=dtype,
                                device=device,
                            )

                src_blk_buf = blocks_bufs[cur_n_blk]
                dst_blk_buf = blocks_bufs[n_blk_after_prev]

                if is_cluster_visit:
                    with self.capture_kv(cache, pos_buf) as pre_g:
                        if v == 0:
                            hidden = h_embed_buf
                            blocks = blocks_bufs[0]
                        else:
                            conv_out = prev_layer.post_mlp_convolution(
                                moe_out_buf.view(res_buf.shape),
                                cache=cache,
                                conv_mask=None,
                                cache_offset=prev_off,
                            )
                            hidden = (res_buf + conv_out).to(dtype)
                            if prev_layer.is_block_boundary:
                                dst_blk_buf.copy_(
                                    torch.cat([src_blk_buf, h_in_buf.unsqueeze(-2)], dim=-2)
                                )
                                blocks = dst_blk_buf
                            else:
                                blocks = src_blk_buf

                            if v == loop_start:
                                pre_loop_hidden.copy_(hidden)
                                pre_loop_blocks.copy_(blocks)
                            elif lli == 0:
                                prev_blocks.copy_(blocks[..., num_pre_loop_blocks + 1 :, :])
                                prev_hidden.copy_(hidden)
                                hidden = pre_loop_hidden
                                blocks_bufs[num_pre_loop_blocks].copy_(pre_loop_blocks)
                                blocks = blocks_bufs[num_pre_loop_blocks]

                        if want_feats:
                            if v == 5:
                                feats_buf[:, 0, :].copy_(hidden[0])
                            elif v == 23:
                                feats_buf[:, 1, :].copy_(hidden[0])
                            elif v == 41:
                                feats_buf[:, 2, :].copy_(hidden[0])

                        if layer.is_block_boundary:
                            h_in_buf.copy_(hidden)
                        c_hidden_buf.copy_(hidden)

                        if use_fused:
                            if lli >= 0:
                                stream_ptr = torch.cuda.current_stream(device).cuda_stream
                                self.fused_ops[0](
                                    prev_blocks.data_ptr() if prev_blocks.shape[-2] > 0 else 0,
                                    prev_hidden.data_ptr(),
                                    msg_res_mod.query[lli].data_ptr(),
                                    fused_bufs["msg_out"].data_ptr(),
                                    tokens,
                                    prev_blocks.shape[-2],
                                    4,
                                    msg_res_mod.norm.eps,
                                    stream_ptr,
                                )
                                messages_4td = fused_bufs["msg_out"]
                            else:
                                messages_4td = None
                            q_in, k_in, v_in = self._run_pre_attn_fused(
                                layer, hidden, blocks, messages_4td, tokens, fused_bufs
                            )
                        else:
                            messages = (
                                text_model.message_input(prev_blocks, prev_hidden, lli)
                                if lli >= 0
                                else None
                            )
                            if hasattr(layer, "q_input_layernorm"):
                                q_in, k_in, v_in = (
                                    (hidden, hidden, hidden)
                                    if layer.attention_input is None
                                    else layer.attention_input(blocks, hidden)
                                )
                                if messages is not None:
                                    q_m, k_m, v_m, mlp_m = messages.unbind(-2)
                                    q_in = layer.q_message_gate(q_in, q_m)
                                    k_in = layer.k_message_gate(k_in, k_m)
                                    v_in = layer.v_message_gate(v_in, v_m)
                                    c_mlp_msg_buf.copy_(mlp_m)
                                q_in = layer.q_input_layernorm(q_in).to(dtype)
                                k_in = layer.k_input_layernorm(k_in).to(dtype)
                                v_in = layer.v_input_layernorm(v_in).to(dtype)
                            else:
                                h_in = (
                                    hidden
                                    if layer.attention_input is None
                                    else layer.attention_input(blocks, hidden)[0]
                                )
                                if messages is not None:
                                    q_m, k_m, v_m, mlp_m = messages.unbind(-2)
                                    q_in = layer.input_layernorm(layer.q_message_gate(h_in, q_m)).to(dtype)
                                    k_in = layer.input_layernorm(layer.k_message_gate(h_in, k_m)).to(dtype)
                                    v_in = layer.input_layernorm(layer.v_message_gate(h_in, v_m)).to(dtype)
                                    c_mlp_msg_buf.copy_(mlp_m)
                                else:
                                    q_in = k_in = v_in = layer.input_layernorm(h_in).to(dtype)

                        cq, ck, cv, clog, csink, cgate = prepare_cluster_qkv(
                            layer.self_attn, q_in, k_in, v_in, pos_buf, cache, off
                        )
                        c_q_buf.copy_(cq)
                        c_k_buf.copy_(ck)
                        c_v_buf.copy_(cv)
                        c_logits_buf.copy_(clog)
                        c_sinks_buf.copy_(csink)
                        c_gate_buf.copy_(cgate)

                    blocks_for_post = (
                        blocks_bufs[0]
                        if v == 0
                        else (
                            blocks_bufs[num_pre_loop_blocks]
                            if lli == 0
                            else (dst_blk_buf if prev_layer.is_block_boundary else src_blk_buf)
                        )
                    )
                    with self.capture_kv(cache, pos_buf) as post_g:
                        c_attn_proj = finish_cluster_attn(layer.self_attn, c_aout_buf, c_gate_buf)
                        if use_fused:
                            self._run_post_attn_fused(
                                layer,
                                c_attn_proj,
                                c_hidden_buf,
                                blocks_for_post,
                                fused_bufs["msg_out"] if lli >= 0 else None,
                                cache,
                                off,
                                tokens,
                                fused_bufs,
                                moe_in_buf,
                                sel_buf,
                                rt_buf,
                                res_buf,
                            )
                            m_in = moe_in_buf
                        else:
                            ao = layer.post_attention_convolution(
                                c_attn_proj, cache=cache, conv_mask=None, cache_offset=off
                            )
                            residual = h_mid = ao.float()
                            if layer.is_block_boundary:
                                b_post = torch.cat(
                                    [blocks_for_post, c_hidden_buf.unsqueeze(-2)], dim=-2
                                )
                            else:
                                b_post = blocks_for_post
                                residual = h_mid = c_hidden_buf.float() + h_mid
                            mlp_h = layer.mlp_input(b_post, h_mid)[0]
                            if lli >= 0:
                                mlp_h = layer.mlp_message_gate(mlp_h, c_mlp_msg_buf)
                            m_in = (
                                layer.post_attention_layernorm(mlp_h)
                                .to(dtype)
                                .view(-1, hidden_size)
                            )
                            _, rw, se = layer.mlp.gate(m_in)
                            moe_in_buf.copy_(m_in.contiguous())
                            sel_buf.copy_(se.to(dtype=torch.int32).contiguous())
                            rt_buf.copy_(rw.contiguous())
                            res_buf.copy_(residual)

                        pred_meta = None
                        if pred_buf is not None and v in self.predictor.la2:
                            dst_v, dst_l, _, _ = self.predictor.la2[v]
                            pred_meta = (dst_v, dst_l)
                            _, _, p_ids = self.predictor.predict_la2(v, m_in, 16)
                            pred_buf.copy_(p_ids)
                        if tail_buf is not None and v == TAIL_SRC_VISIT:
                            tail_buf.copy_(self.predictor.predict_tail(m_in, 16))

                    attn_mod = layer.self_attn
                    seg_graphs.append(
                        (
                            pre_g,
                            cluster_layers[cl],
                            attn_mod.scaling,
                            attn_mod.relative_position_bias.rel_extent,
                            post_g,
                        )
                    )
                else:
                    with self.capture_kv(cache, pos_buf) as g:
                        if v == 0:
                            hidden = h_embed_buf
                            blocks = blocks_bufs[0]
                        else:
                            conv_out = prev_layer.post_mlp_convolution(
                                moe_out_buf.view(res_buf.shape),
                                cache=cache,
                                conv_mask=None,
                                cache_offset=prev_off,
                            )
                            hidden = (res_buf + conv_out).to(dtype)
                            if prev_layer.is_block_boundary:
                                dst_blk_buf.copy_(
                                    torch.cat([src_blk_buf, h_in_buf.unsqueeze(-2)], dim=-2)
                                )
                                blocks = dst_blk_buf
                            else:
                                blocks = src_blk_buf

                            if v == loop_start:
                                pre_loop_hidden.copy_(hidden)
                                pre_loop_blocks.copy_(blocks)
                            elif lli == 0:
                                prev_blocks.copy_(blocks[..., num_pre_loop_blocks + 1 :, :])
                                prev_hidden.copy_(hidden)
                                hidden = pre_loop_hidden
                                blocks = pre_loop_blocks
                                blocks_bufs[num_pre_loop_blocks].copy_(pre_loop_blocks)
                                blocks = blocks_bufs[num_pre_loop_blocks]

                        if want_feats:
                            if v == 5:
                                feats_buf[:, 0, :].copy_(hidden[0])
                            elif v == 23:
                                feats_buf[:, 1, :].copy_(hidden[0])
                            elif v == 41:
                                feats_buf[:, 2, :].copy_(hidden[0])

                        if layer.is_block_boundary:
                            h_in_buf.copy_(hidden)

                        if use_fused:
                            if lli >= 0:
                                stream_ptr = torch.cuda.current_stream(device).cuda_stream
                                self.fused_ops[0](
                                    prev_blocks.data_ptr() if prev_blocks.shape[-2] > 0 else 0,
                                    prev_hidden.data_ptr(),
                                    msg_res_mod.query[lli].data_ptr(),
                                    fused_bufs["msg_out"].data_ptr(),
                                    tokens,
                                    prev_blocks.shape[-2],
                                    4,
                                    msg_res_mod.norm.eps,
                                    stream_ptr,
                                )
                                messages_4td = fused_bufs["msg_out"]
                            else:
                                messages_4td = None
                            self._run_pre_moe_fused(
                                layer,
                                hidden,
                                blocks,
                                messages_4td,
                                cache,
                                off,
                                pos_buf,
                                tokens,
                                fused_bufs,
                                moe_in_buf,
                                sel_buf,
                                rt_buf,
                                res_buf,
                            )
                            m_in = moe_in_buf
                        else:
                            messages = (
                                text_model.message_input(prev_blocks, prev_hidden, lli)
                                if lli >= 0
                                else None
                            )
                            m_in, sel, rt, res = self._run_pre_moe(
                                layer, hidden, blocks, messages, cache, off, pos_buf
                            )
                            moe_in_buf.copy_(m_in)
                            sel_buf.copy_(sel)
                            rt_buf.copy_(rt)
                            res_buf.copy_(res)

                        pred_meta = None
                        if pred_buf is not None and v in self.predictor.la2:
                            dst_v, dst_l, _, _ = self.predictor.la2[v]
                            pred_meta = (dst_v, dst_l)
                            _, _, p_ids = self.predictor.predict_la2(v, m_in, 16)
                            pred_buf.copy_(p_ids)
                        if tail_buf is not None and v == TAIL_SRC_VISIT:
                            tail_buf.copy_(self.predictor.predict_tail(m_in, 16))

                    seg_graphs.append(g)
                experts = layer.mlp.experts
                dst_v, dst_l = pred_meta if pred_meta is not None else (-1, -1)
                raw_args.append(
                    (
                        li,
                        tokens,
                        moe_in_buf.data_ptr(),
                        sel_buf.data_ptr(),
                        rt_buf.data_ptr(),
                        moe_out_buf.data_ptr(),
                        experts.gate_cap,
                        experts.up_cap,
                        v,
                        dst_v,
                        dst_l,
                        pred_buf.data_ptr() if pred_meta is not None else 0,
                        16 if pred_meta is not None else 0,
                        self.prefetch_k if pred_meta is not None else 0,
                        tail_buf.data_ptr()
                        if (tail_buf is not None and v == TAIL_SRC_VISIT)
                        else 0,
                        16 if (tail_buf is not None and v == TAIL_SRC_VISIT) else 0,
                    )
                )
                cur_n_blk = num_pre_loop_blocks if (v > 0 and lli == 0) else n_blk_after_prev

            # Tail graph: post-MoE of final visit (layer 23) + final_input + norm + lm_head + softcap.
            last_li = self.visit_schedule[-1][1]
            last_off = self.visit_schedule[-1][2]
            last_layer = self.all_layers[last_li]
            last_blk_buf = blocks_bufs[cur_n_blk]
            with self.capture_kv(cache, pos_buf) as tail_graph:
                conv_out = last_layer.post_mlp_convolution(
                    moe_out_buf.view(res_buf.shape),
                    cache=cache,
                    conv_mask=None,
                    cache_offset=last_off,
                )
                hidden = (res_buf + conv_out).to(dtype)
                if last_layer.is_block_boundary:
                    blocks = torch.cat([last_blk_buf, h_in_buf.unsqueeze(-2)], dim=-2)
                else:
                    blocks = last_blk_buf
                if use_fused:
                    stream_ptr = torch.cuda.current_stream(device).cuda_stream
                    self.fused_ops[0](
                        blocks.data_ptr() if blocks.shape[-2] > 0 else 0,
                        hidden.data_ptr(),
                        final_res_mod.query.data_ptr(),
                        fused_bufs["ar_out"].data_ptr(),
                        tokens,
                        blocks.shape[-2],
                        1,
                        final_res_mod.norm.eps,
                        stream_ptr,
                    )
                    h_final = fused_bufs["ar_out"]
                else:
                    h_final = text_model.final_input(blocks, hidden)[0]
                h_norm = text_model.norm(h_final).to(dtype)
                h_norm_buf.copy_(h_norm)
                if want_feats:
                    feats_buf[:, 3, :].copy_(h_norm[0])
        finally:
            for m in self.inner_graphs:
                m.inside_loop_capture = False

        # Keep references to every static tensor alive inside the plan tuple!
        keepalive = (
            moe_in_buf,
            sel_buf,
            rt_buf,
            moe_out_buf,
            res_buf,
            h_in_buf,
            blocks_bufs,
            pre_loop_hidden,
            pre_loop_blocks,
            prev_hidden,
            prev_blocks,
            pred_buf,
            tail_buf,
            fused_bufs,
            cluster_bufs,
            c_gate_buf,
            c_hidden_buf,
            c_mlp_msg_buf,
        )
        return (
            shape_sig,
            h_embed_buf,
            pos_buf,
            tuple(seg_graphs),
            tail_graph,
            tuple(raw_args),
            h_norm_buf,
            feats_buf,
            cluster_bufs,
            keepalive,
        )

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
