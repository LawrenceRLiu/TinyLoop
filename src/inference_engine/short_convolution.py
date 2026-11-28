"""Fused static four-tap convolution for single-token CUDA decode."""

from functools import partial

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopShortConvolution,
)


def short_conv4(launch, x, state, weight):
    output = torch.empty_like(x)
    launch(
        x.data_ptr(),
        state.data_ptr(),
        weight.data_ptr(),
        output.data_ptr(),
        x.shape[-1],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return output


def forward(module, launch, fallback, hidden_states, dynamic_input=None, *args, **kwargs):
    cache = kwargs.get("cache")
    if (
        not args
        and hidden_states.ndim == 3
        and hidden_states.shape[:2] == (1, 1)
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.float32
        and hidden_states.is_contiguous()
        and kwargs.get("conv_mask") is None
        and kwargs.get("seq_idx") is None
        and cache is not None
    ):
        layer = module.layer_idx + kwargs.get("cache_offset", 0)
        state = cache.get_conv_state(layer, state_idx=module.conv_idx)
        if (
            state is not None
            and not cache.is_recording_past(layer)
            and state.dtype == torch.float32
            and state.device == hidden_states.device
            and state.shape == (1, hidden_states.shape[-1], 4)
            and state.is_contiguous()
        ):
            return short_conv4(launch, hidden_states, state, module.conv1d.weight)
    return fallback(hidden_states, dynamic_input, *args, **kwargs)


def install_short_convolution(model, launch):
    for module in model.modules():
        if isinstance(module, Inkling2LoopShortConvolution):
            weight = module.conv1d.weight
            if (
                module.conv_kernel_size == 4
                and weight.shape[-2:] == (1, 4)
                and module.conv1d.bias is None
                and weight.is_cuda
                and weight.dtype == torch.float32
                and weight.is_contiguous()
            ):
                module.forward = partial(forward, module, launch, module.forward)
