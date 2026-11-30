"""Inkling self-attention using the mask and sink convention of the pinned GGUF engine."""

from copy import copy

import torch
from torch.nn import functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    ALL_ATTENTION_FUNCTIONS,
    eager_attention_forward,
)


def rounded_eager(module, q, k, v, mask, *, position_bias, sinks, **kwargs):
    return eager_attention_forward(
        module,
        q,
        k,
        v,
        mask,
        position_bias=(position_bias - sinks).half().float(),
        sinks=torch.zeros_like(sinks),
        **kwargs,
    )


def flash(module, q, k, v, attention_mask, *, scaling, position_bias, sinks, **kwargs):
    # Subtract each query's learned sink logit from every real key. The extra
    # zero-valued sink in the fused softmax then has logit zero on every head.
    mask = position_bias - sinks
    if attention_mask is not None:
        mask = mask + attention_mask
    pad = -k.shape[-2] % 256

    def pad_kv(x):
        if x.dtype != torch.uint8:
            x = x.half()
        return (F.pad(x, (0, 0, 0, pad)) if pad else x).contiguous()

    mask = mask.half()
    if pad:
        mask = F.pad(mask, (0, pad), value=-torch.inf)
    result = module.packed_store.attention(
        q.contiguous(),
        pad_kv(k),
        pad_kv(v),
        mask.contiguous(),
        module.zero_sinks,
        scaling,
    )
    return result, None


def install_attention(model, store, implementation):
    if implementation == "eager":
        return
    config = copy(model.config)
    name = "inkling_gguf_" + implementation
    ALL_ATTENTION_FUNCTIONS.register(
        name, flash if implementation == "flash" else rounded_eager
    )
    config._attn_implementation = name
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.config = config
        if implementation == "flash":
            attn.packed_store = store
            attn.register_buffer(
                "zero_sinks",
                torch.zeros(attn.num_heads, device="cuda"),
                persistent=False,
            )
