"""Torch-compatible fused RMSNorm for the pinned single-token decode path."""

from functools import partial

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm


def forward(launch, launch_batch, fallback, weight, eps, hidden_states):
    if (
        hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and hidden_states.shape[2] == 2304
        and hidden_states.dtype == torch.float32
        and hidden_states.device == weight.device
        and hidden_states.is_contiguous()
        and (address := hidden_states.data_ptr()) % 16 == 0
    ):
        tokens = hidden_states.shape[1]
        if tokens == 1:
            output = torch.empty_like(hidden_states)
            launch(
                address,
                weight.data_ptr(),
                output.data_ptr(),
                eps,
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
            )
            return output
        if 2 <= tokens <= 8 and launch_batch is not None:
            output = torch.empty_like(hidden_states)
            launch_batch(
                address,
                weight.data_ptr(),
                output.data_ptr(),
                tokens,
                eps,
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
            )
            return output
    return fallback(hidden_states)


def install_rms_norm(model, launch, launch_batch=None):
    for module in model.modules():
        if isinstance(module, Inkling2LoopRMSNorm):
            weight = module.weight
            if (
                weight.shape == (2304,)
                and weight.is_cuda
                and weight.dtype == torch.float32
                and weight.is_contiguous()
            ):
                module.forward = partial(
                    forward,
                    launch,
                    launch_batch,
                    module.forward,
                    weight,
                    module.variance_epsilon,
                )
