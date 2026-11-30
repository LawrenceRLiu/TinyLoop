"""Fused static four-tap convolution for single-token CUDA decode."""

from functools import partial

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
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


def _conv_snapshot_buffer(cache, key, tokens, channels, device):
    buf = cache.conv_snapshots.get(key)
    cap = max(8, tokens)
    if buf is None or buf.shape[0] < cap or buf.shape[1:] != (channels, 4):
        buf = torch.empty((cap, channels, 4), dtype=torch.float32, device=device)
        cache.conv_snapshots[key] = buf
    return buf


def forward(
    module, launch, launch_batch, fallback, hidden_states, dynamic_input=None, *args, **kwargs
):
    cache = kwargs.get("cache")
    if (
        not args
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and 1 <= hidden_states.shape[1] <= 512
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.float32
        and hidden_states.is_contiguous()
        and kwargs.get("conv_mask") is None
        and kwargs.get("seq_idx") is None
        and cache is not None
    ):
        layer = module.layer_idx + kwargs.get("cache_offset", 0)
        tokens = hidden_states.shape[1]
        channels = hidden_states.shape[-1]
        state = cache.get_conv_state(layer, state_idx=module.conv_idx)
        if (
            state is None
            and launch_batch is not None
            and not cache.is_recording_past(layer)
        ):
            cache_layer = cache.layers[layer]
            state = torch.zeros(
                (1, channels, 4), dtype=torch.float32, device=hidden_states.device
            )
            cache_layer.conv_states[module.conv_idx] = state
            cache_layer.is_conv_states_initialized[module.conv_idx] = True
            cache_layer.has_previous_state[module.conv_idx] = True
            cache_layer.conv_kernel_size[module.conv_idx] = 4
            cache_layer.device = hidden_states.device
            cache_layer.dtype = torch.float32
        if (
            state is not None
            and not cache.is_recording_past(layer)
            and state.dtype == torch.float32
            and state.device == hidden_states.device
            and state.shape == (1, channels, 4)
            and state.is_contiguous()
        ):
            recording = getattr(cache, "recording_conv_snapshots", False) and tokens <= 8
            if tokens == 1 and not recording:
                return short_conv4(launch, hidden_states, state, module.conv1d.weight)
            if launch_batch is not None:
                output = torch.empty_like(hidden_states)
                snap_ptr = 0
                if recording:
                    snap = _conv_snapshot_buffer(
                        cache, (layer, module.conv_idx), tokens, channels, hidden_states.device
                    )
                    snap_ptr = snap.data_ptr()
                launch_batch(
                    hidden_states.data_ptr(),
                    state.data_ptr(),
                    module.conv1d.weight.data_ptr(),
                    output.data_ptr(),
                    snap_ptr,
                    channels,
                    tokens,
                    torch.cuda.current_stream(hidden_states.device).cuda_stream,
                )
                return output
    return fallback(hidden_states, dynamic_input, *args, **kwargs)


def dynamic_forward(module, fallback, hidden_states, dynamic_input, *args, **kwargs):
    cache = kwargs.get("cache")
    if (
        cache is not None
        and getattr(cache, "recording_conv_snapshots", False)
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and 1 <= hidden_states.shape[1] <= 8
    ):
        layer = module.layer_idx + kwargs.get("cache_offset", 0)
        state = cache.get_conv_state(layer, state_idx=module.conv_idx)
        if state is not None and state.shape[-1] == 4:
            tokens = hidden_states.shape[1]
            channels = hidden_states.shape[-1]
            snap = _conv_snapshot_buffer(
                cache, (layer, module.conv_idx), tokens, channels, hidden_states.device
            )
            full = torch.cat([state, hidden_states.float().transpose(1, 2)], dim=-1)
            # full[0]: [C, 4 + tokens]; sliding windows starting at offset 1..tokens give per-step 4-tap states.
            snap[:tokens].copy_(full[0].unfold(-1, 4, 1)[:, 1:, :].permute(1, 0, 2))
    return fallback(hidden_states, dynamic_input, *args, **kwargs)


def install_short_convolution(model, launch, launch_batch=None):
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
                module.forward = partial(
                    forward, module, launch, launch_batch, module.forward
                )
        elif (
            isinstance(module, Inkling2LoopDynamicShortConvolution)
            and module.conv_kernel_size == 4
        ):
            module.forward = partial(dynamic_forward, module, module.forward)
