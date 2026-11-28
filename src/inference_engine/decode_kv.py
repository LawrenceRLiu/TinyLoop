"""FP16 decode cache with in-place writes and chronological sliding-window views."""

from dataclasses import dataclass

import torch

from .transformers_forward import HalfKV


def padded_keys(length):
    return (length + 255) // 256 * 256


@dataclass
class CacheSlot:
    keys: torch.Tensor
    values: torch.Tensor
    start: int = 0
    visible: int = 0

    def padded(self):
        stop = self.start + padded_keys(self.visible)
        return self.keys[..., self.start : stop, :], self.values[
            ..., self.start : stop, :
        ]


def seed_ring(target, history, seen, window):
    count = history.shape[-2]
    start = (seen - count) % window if window else 0
    first = min(count, window - start) if window else count
    target[..., start : start + first, :].copy_(history[..., :first, :])
    if window:
        target[..., start + window : start + window + first, :].copy_(
            history[..., :first, :]
        )
        tail = count - first
        if tail:
            target[..., :tail, :].copy_(history[..., first:, :])
            target[..., window : window + tail, :].copy_(history[..., first:, :])


class DecodeKV(HalfKV):
    def __init__(self, config, launch, fp16_output=True, *, gather=None):
        super().__init__(config, fp16_output=fp16_output)
        self.write = launch
        self.gather = gather
        self.slots = {}
        self.enabled = False
        self.graph_position = None
        self.loop_plan = None
        self.loop_outputs = None
        self.loop_warmup = 0
        self.loop_replays = 0
        self.attention_plans = {}
        self.attention_replays = 0

    def write_slot(self, key, value, slot, index, window):
        _, heads, pitch, width = slot.keys.shape
        self.write(
            key.data_ptr(),
            value.data_ptr(),
            slot.keys.data_ptr(),
            slot.values.data_ptr(),
            width,
            heads,
            pitch,
            index,
            window,
            torch.cuda.current_stream(key.device).cuda_stream,
            self.graph_position.data_ptr() if self.graph_position is not None else 0,
        )

    def advance_slot(self, layer_idx, seen):
        layer, slot = self.layers[layer_idx], self.slots[layer_idx]
        window = layer.sliding_window if layer.is_sliding else 0
        slot.visible = visible = min(seen + 1, window) if window else seen + 1
        slot.start = start = (seen + 1 - visible) % window if window else 0
        end = start + visible
        keep = min(visible, window - 1) if window else visible
        if window:
            layer.cumulative_length = seen + 1
        layer.is_initialized = True
        layer.keys = slot.keys[..., end - keep : end, :]
        layer.values = slot.values[..., end - keep : end, :]
        return slot.keys[..., start:end, :], slot.values[..., start:end, :]

    def graph_shape(self, layer_idx, seen):
        layer = self.layers[layer_idx]
        window = layer.sliding_window if layer.is_sliding else 0
        count = min(seen + 1, window) if window else seen + 1
        return padded_keys(count), bool(window and seen >= window)

    def graph_view(self, layer_idx, slot, window):
        width, wrapped = self.graph_shape(
            layer_idx, self.layers[layer_idx].get_seq_length()
        )
        if not wrapped:
            return slot.keys[..., :width, :], slot.values[..., :width, :]

        _, heads, _, head_width = slot.keys.shape
        keys = slot.keys.new_empty((1, heads, window, head_width))
        values = torch.empty_like(keys)
        self.gather(
            slot.keys.data_ptr(),
            slot.values.data_ptr(),
            keys.data_ptr(),
            values.data_ptr(),
            head_width,
            heads,
            window,
            torch.cuda.current_stream(keys.device).cuda_stream,
            self.graph_position.data_ptr(),
        )
        return keys, values

    def update(self, key_states, value_states, layer_idx, **kwargs):
        layer = self.layers[layer_idx]
        if self.graph_position is not None:
            slot = self.slots[layer_idx]
            window = layer.sliding_window if layer.is_sliding else 0
            self.write_slot(key_states, value_states, slot, 0, window)
            return self.graph_view(layer_idx, slot, window)
        if (
            not self.enabled
            or key_states.shape[0] != 1
            or key_states.shape[-2] != 1
            or key_states.shape != value_states.shape
            or not key_states.is_cuda
            or key_states.dtype != torch.float32
            or value_states.dtype != torch.float32
            or not key_states.is_contiguous()
            or not value_states.is_contiguous()
            or getattr(layer, "record_past", False)
        ):
            self.slots.pop(layer_idx, None)
            if self.loop_plan is not None or self.attention_plans:
                self.loop_plan = None
                self.attention_plans.clear()
                self.loop_warmup = 0
            return super().update(key_states, value_states, layer_idx, **kwargs)

        seen = layer.get_seq_length()
        if not layer.is_initialized:
            layer.lazy_initialization(key_states.half(), value_states.half())
        window = layer.sliding_window if layer.is_sliding else 0
        slot = self.slots.get(layer_idx)
        if slot is None or (not window and padded_keys(seen + 1) > slot.keys.shape[-2]):
            if not window:
                # The layer's current views retain the old KV while growing.
                # Drop the slot so the old keys can be freed before growing values.
                self.slots.pop(layer_idx, None)
                slot = None
            capacity = (
                2 * window
                if window
                else max(
                    padded_keys(seen + 1), min(12288, max(256, 1 << seen.bit_length()))
                )
            )
            batch, heads, _, width = key_states.shape
            keys = key_states.new_zeros(
                (batch, heads, capacity, width), dtype=torch.float16
            )
            if seen:
                seed_ring(keys, layer.keys, seen, window)
                if not window:
                    layer.keys = keys[..., :seen, :]
            values = torch.zeros_like(keys)
            if seen:
                seed_ring(values, layer.values, seen, window)
            slot = self.slots[layer_idx] = CacheSlot(keys, values)

        self.write_slot(
            key_states, value_states, slot, seen % window if window else seen, window
        )
        return self.advance_slot(layer_idx, seen)
