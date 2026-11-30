"""Single-token Inkling attention with the checkpoint's Q8_0 rows packed by input."""

from functools import partial

import torch
from torch.nn import functional as F

from .attention import flash


def kv_projection(projection, values, source, cache, conv_mask, cache_offset, kwargs):
    values = projection.sconv(
        values.contiguous(),
        source,
        cache=cache,
        conv_mask=conv_mask,
        cache_offset=cache_offset,
        **kwargs,
    )
    values = values.view(*values.shape[:-1], -1, projection.head_dim)
    return projection.norm(values).transpose(1, 2).contiguous()


def relative_logits(bias, values, position_ids):
    states = values.reshape(*values.shape[:-1], bias.num_heads, -1)
    normed = bias.norm(states, position_ids)
    if values.shape[1] > 8:
        return normed.transpose(1, 2) @ bias.proj
    return (normed @ bias.proj).transpose(1, 2)


def prepared_attention(attn, q, k, v, slot, logits, sinks, distance, causal, position):
    if position is None and (
        distance.numel() != slot.visible
        or distance.dtype != torch.int64
        or (
            causal is not None
            and (causal.dtype != torch.float32 or causal.numel() != slot.visible)
        )
    ):
        return None
    if position is None:
        k, v = slot.padded()
    shape = (1, attn.num_heads, 1, k.shape[-2])
    mask = q.new_empty(shape, dtype=torch.float16)
    distance = distance.contiguous() if distance is not None else None
    causal = causal.contiguous() if causal is not None else None
    logits = logits.contiguous()
    sinks = sinks.contiguous()
    attn.prepare_decode_mask(
        logits.data_ptr(),
        sinks.data_ptr(),
        distance.data_ptr() if distance is not None else 0,
        causal.data_ptr() if causal is not None else 0,
        mask.data_ptr(),
        logits.shape[-1],
        slot.visible,
        shape[-1],
        attn.num_heads,
        torch.cuda.current_stream(q.device).cuda_stream,
        position.data_ptr() if position is not None else 0,
        attn.sliding_window or 0,
    )
    return attn.packed_store.attention(
        q.contiguous(), k, v, mask, attn.zero_sinks, attn.scaling
    )


def prepared_attention_batch(
    attn, q, k, v, logits, sinks, position_ids, graph_position, cache=None
):
    tokens = q.shape[2]
    padded = k.shape[-2]
    needed = attn.num_heads * tokens * padded
    if graph_position is None and cache is not None:
        buf = getattr(cache, "_prefill_mask_buf", None)
        if buf is None or buf.numel() < needed:
            had_old = buf is not None
            cache._prefill_mask_buf = None
            buf = None
            if had_old:
                torch.cuda.empty_cache()
            buf = torch.empty((needed,), dtype=torch.float16, device=q.device)
            cache._prefill_mask_buf = buf
        mask = buf[:needed].view(1, attn.num_heads, tokens, padded)
    else:
        mask = q.new_empty((1, attn.num_heads, tokens, padded), dtype=torch.float16)
    logits = logits.contiguous()
    sinks = sinks.contiguous()
    base_pos = 0 if graph_position is not None else int(position_ids[0, 0].item())
    attn.prepare_decode_mask_batch(
        logits.data_ptr(),
        sinks.data_ptr(),
        mask.data_ptr(),
        logits.shape[-1],
        padded,
        attn.num_heads,
        tokens,
        base_pos,
        torch.cuda.current_stream(q.device).cuda_stream,
        graph_position.data_ptr() if graph_position is not None else 0,
        attn.sliding_window or 0,
    )
    del logits
    return attn.packed_store.attention(
        q.contiguous(), k, v, mask, attn.zero_sinks, attn.scaling
    )


def decode_attention(
    attn,
    hidden_states,
    attention_mask,
    relative_distance,
    conv_mask=None,
    cache=None,
    key_hidden_states=None,
    value_hidden_states=None,
    cache_offset=0,
    **kwargs,
):
    tokens = hidden_states.shape[1]
    key_source = hidden_states if key_hidden_states is None else key_hidden_states
    value_source = hidden_states if value_hidden_states is None else value_hidden_states
    single_source = key_source is hidden_states and value_source is hidden_states
    q_proj, k_proj, v_proj = attn.q_proj, attn.k_proj, attn.v_proj
    rb, out_proj = attn.relative_position_bias, attn.o_proj
    query_sizes = (q_proj.linear.width, rb.linear.width, out_proj.gate_proj.width)
    kv_sizes = (k_proj.linear.width, v_proj.linear.width)
    group = "qrgkv" if single_source else "qrg"
    widths = query_sizes + kv_sizes if single_source else query_sizes
    x = hidden_states.view(tokens, 1, -1)
    projected = attn.packed_store.matmul(attn.packed_prefix + group, x, None).view(
        1, tokens, -1
    )
    q, r, gate, *kv = projected.split(widths, dim=-1)
    if single_source:
        k, v = kv
    else:
        k, v = k_proj.linear(key_source), v_proj.linear(value_source)

    position = kwargs["position_ids"]
    q = q_proj.norm(q.reshape(1, tokens, -1, q_proj.head_dim), position).transpose(1, 2)
    k = kv_projection(k_proj, k, key_source, cache, conv_mask, cache_offset, kwargs)
    v = kv_projection(v_proj, v, value_source, cache, conv_mask, cache_offset, kwargs)
    cache_layer = attn.layer_idx + cache_offset
    if cache is not None:
        k, v = cache.update(k, v, cache_layer, kwargs=kwargs)

    logits = relative_logits(rb, r, position)
    sinks = attn.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
    slot = cache.slots.get(cache_layer) if hasattr(cache, "slots") else None
    output = None
    if slot is not None:
        if (
            tokens > 1 or getattr(cache, "spec_ring_pad", 0) > 0
        ) and attn.prepare_decode_mask_batch is not None:
            output = prepared_attention_batch(
                attn,
                q,
                k,
                v,
                logits,
                sinks,
                position,
                cache.graph_position,
            )
        elif tokens == 1 and attn.prepare_decode_mask is not None:
            output = prepared_attention(
                attn,
                q,
                k,
                v,
                slot,
                logits,
                sinks,
                relative_distance,
                attention_mask,
                cache.graph_position,
            )
    elif tokens > 1 and attn.prepare_decode_mask_batch is not None:
        # Prefill fast path: fused FP16 mask directly into ggml Flash Attention (zero FP32 [H,Q,K] blowup!).
        pos0 = int(position[0, 0].item())
        window = attn.sliding_window or 0
        start_abs = (pos0 - window + 1) if (window > 0 and pos0 >= window) else 0
        visible = pos0 + tokens - start_abs
        if k.shape[-2] == visible:
            pad = -visible % 256
            k_h = k.half() if k.dtype != torch.float16 else k
            v_h = v.half() if v.dtype != torch.float16 else v
            if pad:
                k_h = F.pad(k_h, (0, 0, 0, pad))
                v_h = F.pad(v_h, (0, 0, 0, pad))
            output = prepared_attention_batch(
                attn,
                q,
                k_h.contiguous(),
                v_h.contiguous(),
                logits,
                sinks,
                position,
                None,
                cache=cache,
            )
    if output is None:
        indices = relative_distance.clamp(0, rb.rel_extent - 1)
        bias = logits.gather(-1, indices.expand(*logits.shape[:2], -1, -1))
        bias = bias.masked_fill(
            (relative_distance < 0) | (relative_distance >= rb.rel_extent), 0.0
        )
        output, _ = flash(
            attn,
            q,
            k,
            v,
            attention_mask,
            scaling=attn.scaling,
            position_bias=bias,
            sinks=sinks,
        )
    output = output.reshape(1, tokens, -1).contiguous()
    return out_proj.linear(output * torch.sigmoid(gate)), None


def forward(attn, fallback, hidden_states, *args, **kwargs):
    cache = kwargs.get("cache") or kwargs.get("past_key_values")
    tokens = hidden_states.shape[1] if hidden_states.ndim == 3 else 0
    if (
        not args
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and (
            tokens == 1
            or (2 <= tokens <= 8 and getattr(cache, "enabled", False))
            or (2 <= tokens <= 512 and attn.prepare_decode_mask_batch is not None)
        )
        and hidden_states.dtype == torch.float32
        and hidden_states.is_cuda
        and hidden_states.is_contiguous()
        and kwargs.get("conv_mask") is None
    ):
        return decode_attention(attn, hidden_states, **kwargs)
    return fallback(hidden_states, *args, **kwargs)


def install_packed_attention(
    model, prepare_decode_mask, prepare_decode_mask_batch=None
):
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.packed_prefix = f"blk.{i}.attn_"
        attn.prepare_decode_mask = prepare_decode_mask
        attn.prepare_decode_mask_batch = prepare_decode_mask_batch
        attn.forward = partial(forward, attn, attn.forward)
