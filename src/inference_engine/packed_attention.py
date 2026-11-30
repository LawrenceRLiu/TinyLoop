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


def _dequant_kv_slice(attn, k, v, tok_start, count, buf_k, buf_v, stream):
    """Return contiguous FP16 [1, H_kv, count, head_dim] views for keys/values[tok_start:tok_start+count]."""
    if k.dtype == torch.uint8:
        heads = k.shape[1]
        src_pitch = k.shape[2]
        head_dim = (k.shape[-1] // 34) * 32
        numel = heads * count * head_dim
        dst_k = buf_k[:numel].view(1, heads, count, head_dim)
        dst_v = buf_v[:numel].view(1, heads, count, head_dim)
        attn.dequantize_kv_q8_f16(
            k.data_ptr(), dst_k.data_ptr(), head_dim, heads, src_pitch, tok_start, count, stream
        )
        attn.dequantize_kv_q8_f16(
            v.data_ptr(), dst_v.data_ptr(), head_dim, heads, src_pitch, tok_start, count, stream
        )
        return dst_k, dst_v
    k_s = k[:, :, tok_start : tok_start + count, :]
    v_s = v[:, :, tok_start : tok_start + count, :]
    if k_s.dtype != torch.float16:
        k_s = k_s.half()
        v_s = v_s.half()
    return k_s.contiguous(), v_s.contiguous()


def far_near_attention(attn, q, k, v, logits, sinks, position_ids, visible, cache):
    """O(1)-mask exact full attention: unmasked Far FlashAttn + bounded Near bias + 3-way LSE merge.

    Exploits Inkling-2-Mini's rel_extent=1024: every key at distance >= 1024 has identically 0
    relative bias and is strictly past, so Far attention needs 0 bytes of mask even at 256K context.
    """
    tokens = q.shape[2]
    head_dim = q.shape[3]
    kv_heads = k.shape[1]
    pos0 = int(position_ids[0, 0].item())
    split = pos0 - attn.relative_position_bias.rel_extent
    near_valid = visible - split
    near_pad = ((near_valid + 7) // 8) * 8
    stream = torch.cuda.current_stream(q.device).cuda_stream
    q_half = q.half().contiguous()

    # Reusable flat FP16 scratch for chunked Q8_0 -> FP16 dequantization (<= 16 MiB total).
    far_chunk = 2048
    buf_k = buf_v = None
    if k.dtype == torch.uint8:
        need_elems = kv_heads * max(far_chunk, near_pad) * head_dim
        fbuf = getattr(cache, "_far_kv_buf", None)
        if fbuf is None or fbuf[0].numel() < need_elems:
            if cache is not None:
                cache._far_kv_buf = None
            buf_k = torch.empty((need_elems,), dtype=torch.float16, device=q.device)
            buf_v = torch.empty((need_elems,), dtype=torch.float16, device=q.device)
            if cache is not None:
                cache._far_kv_buf = (buf_k, buf_v)
        else:
            buf_k, buf_v = fbuf

    # 1. Far pass: keys [0 .. split), pure unmasked FlashAttention-2 with native GQA & exact LSE.
    o_far = None
    lse_far = None
    off = 0
    while off < split:
        cnt = min(far_chunk, split - off)
        kf, vf = _dequant_kv_slice(attn, k, v, off, cnt, buf_k, buf_v, stream)
        o_blk, lse_blk = torch.ops.aten._scaled_dot_product_flash_attention(
            q_half, kf, vf, dropout_p=0.0, is_causal=False, scale=attn.scaling
        )[:2]
        lse_blk = lse_blk[:, :, :tokens]
        if o_far is None:
            o_far = o_blk.float()
            lse_far = lse_blk
        else:
            m = torch.maximum(lse_far, lse_blk)
            w0 = torch.exp(lse_far - m)
            w1 = torch.exp(lse_blk - m)
            denom = w0 + w1
            o_far = (w0.unsqueeze(-1) * o_far + w1.unsqueeze(-1) * o_blk.float()) / denom.unsqueeze(-1)
            lse_far = m + torch.log(denom)
        off += cnt

    # 2. Near pass: keys [split .. visible), bounded length <= 1024 + tokens (<= 36 MiB mask forever!).
    kn, vn = _dequant_kv_slice(attn, k, v, split, near_valid, buf_k, buf_v, stream)
    if near_pad > near_valid:
        kn = F.pad(kn, (0, 0, 0, near_pad - near_valid))
        vn = F.pad(vn, (0, 0, 0, near_pad - near_valid))
    gqa = attn.num_heads // kv_heads
    if gqa > 1:
        kn = kn.repeat_interleave(gqa, dim=1)
        vn = vn.repeat_interleave(gqa, dim=1)

    needed_mask = attn.num_heads * tokens * near_pad
    mbuf = getattr(cache, "_prefill_mask_buf", None)
    if mbuf is None or mbuf.numel() < needed_mask:
        if cache is not None:
            cache._prefill_mask_buf = None
        mbuf = torch.empty((needed_mask,), dtype=torch.float16, device=q.device)
        if cache is not None:
            cache._prefill_mask_buf = mbuf
    bias_near = mbuf[:needed_mask].view(1, attn.num_heads, tokens, near_pad)
    logits_c = logits.contiguous()
    attn.prepare_near_bias_batch(
        logits_c.data_ptr(),
        bias_near.data_ptr(),
        logits_c.shape[-1],
        near_valid,
        near_pad,
        attn.num_heads,
        tokens,
        pos0,
        split,
        stream,
    )
    del logits_c
    o_near, lse_near = torch.ops.aten._scaled_dot_product_efficient_attention(
        q_half, kn, vn, bias_near, compute_log_sumexp=True, scale=attn.scaling
    )[:2]
    lse_near = lse_near[:, :, :tokens]

    # 3. Exact 3-way LSE merge: Far + Near + learned virtual sink!
    sink_lse = sinks.squeeze(-1).float()  # [1, 24, tokens]
    m = torch.maximum(torch.maximum(lse_far, lse_near), sink_lse)
    wf = torch.exp(lse_far - m).unsqueeze(-1)
    wn = torch.exp(lse_near - m).unsqueeze(-1)
    ws = torch.exp(sink_lse - m).unsqueeze(-1)
    out = (wf * o_far + wn * o_near.float()) / (wf + wn + ws)
    return out.transpose(1, 2)


def prepare_cluster_qkv(
    attn,
    hidden_states,
    key_hidden_states,
    value_hidden_states,
    position,
    cache,
    cache_offset,
):
    """Graph-capturable Q/K/V/R/Gate projection, shortconv, norms, relative logits, and sinks."""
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

    q = q_proj.norm(q.reshape(1, tokens, -1, q_proj.head_dim), position).transpose(1, 2)
    kw = {"position_ids": position}
    k = kv_projection(k_proj, k, key_source, cache, None, cache_offset, kw)
    v = kv_projection(v_proj, v, value_source, cache, None, cache_offset, kw)
    logits = relative_logits(rb, r, position)
    sinks = attn.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
    return q, k, v, logits, sinks, gate


def finish_cluster_attn(attn, output, gate):
    """Graph-capturable gated output projection after ClusterKV.attend()."""
    tokens = gate.shape[1]
    return attn.o_proj.linear(output.reshape(1, tokens, -1).contiguous() * torch.sigmoid(gate))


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
    cluster_mgr = getattr(cache, "cluster_kv", None)
    lckv = (
        cluster_mgr.layers.get(cache_layer)
        if (cluster_mgr is not None and cluster_mgr.active)
        else None
    )
    slot = cache.slots.get(cache_layer) if hasattr(cache, "slots") else None
    host_pf = getattr(cache, "host_prefill", None)
    hl = (
        host_pf.layers.get(cache_layer)
        if (host_pf is not None and slot is None and lckv is None)
        else None
    )
    output = None
    if lckv is not None:
        pos0 = getattr(cache, "_cluster_pos0", None)
        if pos0 is None:
            pos0 = int(position[0, 0].item())
        output = lckv.attend(
            q,
            logits,
            sinks,
            pos0,
            attn.scaling,
            rb.rel_extent,
        )
    elif hl is not None and hl.near_k is not None:
        output = host_pf.far_near_attention(
            attn, hl, q, logits, sinks, position, cache
        )
    elif slot is not None:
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
        # Prefill fast path: O(1)-mask Far/Near LSE Flash Attention for long full-attn,
        # or fused FP16 mask directly into ggml Flash Attention for short / SWA layers.
        pos0 = int(position[0, 0].item())
        window = attn.sliding_window or 0
        start_abs = (pos0 - window + 1) if (window > 0 and pos0 >= window) else 0
        visible = pos0 + tokens - start_abs
        if k.shape[-2] == visible:
            if (
                window == 0
                and pos0 >= attn.relative_position_bias.rel_extent + 256
                and visible > 2048
                and attn.prepare_near_bias_batch is not None
                and (k.dtype != torch.uint8 or attn.dequantize_kv_q8_f16 is not None)
            ):
                output = far_near_attention(
                    attn, q, k, v, logits, sinks, position, visible, cache
                )
            else:
                pad = -visible % 256
                k_h = k if k.dtype in (torch.float16, torch.uint8) else k.half()
                v_h = v if v.dtype in (torch.float16, torch.uint8) else v.half()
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
    model,
    prepare_decode_mask,
    prepare_decode_mask_batch=None,
    prepare_near_bias_batch=None,
    dequantize_kv_q8_f16=None,
):
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.packed_prefix = f"blk.{i}.attn_"
        attn.prepare_decode_mask = prepare_decode_mask
        attn.prepare_decode_mask_batch = prepare_decode_mask_batch
        attn.prepare_near_bias_batch = prepare_near_bias_batch
        attn.dequantize_kv_q8_f16 = dequantize_kv_q8_f16
        attn.forward = partial(forward, attn, attn.forward)
