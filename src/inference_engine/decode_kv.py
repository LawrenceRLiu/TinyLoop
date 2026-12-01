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
    head_dim: int = 128

    def padded(self):
        stop = self.start + padded_keys(self.visible)
        return self.keys[..., self.start : stop, :], self.values[
            ..., self.start : stop, :
        ]


def seed_ring(target, history, seen, window, *, mirrored=True):
    count = history.shape[-2]
    start = (seen - count) % window if window else 0
    first = min(count, window - start) if window else count
    target[..., start : start + first, :].copy_(history[..., :first, :])
    if window:
        if mirrored:
            target[..., start + window : start + window + first, :].copy_(
                history[..., :first, :]
            )
        tail = count - first
        if tail:
            target[..., :tail, :].copy_(history[..., first:, :])
            if mirrored:
                target[..., window : window + tail, :].copy_(history[..., first:, :])


class DecodeKV(HalfKV):
    def __init__(
        self,
        config,
        launch,
        fp16_output=True,
        *,
        gather=None,
        write_batch=None,
        gather_batch=None,
        rollback_conv=None,
        spec_ring_pad=0,
        kv_cache_type="f16",
        quantize_q8=None,
        max_ctx=None,
        cluster_kv_cfg=None,
        dequantize_q8_f16=None,
        cluster_attend_f16=None,
        cluster_fast_pool_cls=None,
        cluster_fast_layer_cls=None,
        host_stream_prefill=False,
    ):
        super().__init__(
            config,
            fp16_output=fp16_output,
            kv_cache_type=kv_cache_type,
            quantize_q8=quantize_q8,
        )
        self.is_q8 = kv_cache_type == "q8_0"
        self.max_ctx = max_ctx if max_ctx is not None else (262144 if self.is_q8 else 12288)
        self.cluster_kv = None
        if cluster_kv_cfg is not None:
            from .cluster_kv import ClusterKVManager

            self.cluster_kv = ClusterKVManager(
                cluster_kv_cfg,
                quantize_q8=quantize_q8,
                dequantize_q8_f16=dequantize_q8_f16,
                cluster_attend_f16=cluster_attend_f16,
                fast_pool_cls=cluster_fast_pool_cls,
                fast_layer_cls=cluster_fast_layer_cls,
            )
        self.host_prefill = None
        if host_stream_prefill and self.is_q8:
            from .host_prefill_kv import HostStreamPrefillManager

            self.host_prefill = HostStreamPrefillManager(max_ctx=self.max_ctx)
        self.write = launch
        self.gather = gather
        self.write_batch = write_batch
        self.gather_batch = gather_batch
        self.rollback_conv = rollback_conv
        self.spec_ring_pad = spec_ring_pad
        self.slots = {}
        self.enabled = False
        self.graph_position = None
        self.loop_plan = None
        self.loop_outputs = None
        self.loop_taps = None
        self.loop_warmup = 0
        self.loop_replays = 0
        self.attention_plans = {}
        self.fused_plans = {}
        self.fused_warmed = set()
        self.attention_replays = 0
        self.recording_conv_snapshots = False
        self.conv_snapshots = {}
        self._rollback_table = None
        self._gather_bufs = {}

    def _mirror(self, window):
        return (window + self.spec_ring_pad) if window else 0

    def _ring_arg(self, mirror):
        # Negative period signals single non-mirrored ring in speculative mode (halves SWA VRAM!).
        return -mirror if (mirror and self.spec_ring_pad > 0) else mirror

    def write_slot(self, key, value, slot, index, mirror):
        _, heads, pitch, _ = slot.keys.shape
        self.write(
            key.data_ptr(),
            value.data_ptr(),
            slot.keys.data_ptr(),
            slot.values.data_ptr(),
            slot.head_dim,
            heads,
            pitch,
            index,
            0 if self.spec_ring_pad > 0 else mirror,
            torch.cuda.current_stream(key.device).cuda_stream,
            self.graph_position.data_ptr() if self.graph_position is not None else 0,
        )

    def write_slot_batch(self, key, value, slot, base_pos, mirror, tokens):
        _, heads, pitch, _ = slot.keys.shape
        self.write_batch(
            key.data_ptr(),
            value.data_ptr(),
            slot.keys.data_ptr(),
            slot.values.data_ptr(),
            slot.head_dim,
            heads,
            pitch,
            base_pos,
            self._ring_arg(mirror),
            tokens,
            torch.cuda.current_stream(key.device).cuda_stream,
            self.graph_position.data_ptr() if self.graph_position is not None else 0,
        )

    def advance_slot_to(self, layer_idx, new_seen):
        layer, slot = self.layers[layer_idx], self.slots[layer_idx]
        window = layer.sliding_window if layer.is_sliding else 0
        mirror = self._mirror(window)
        slot.visible = visible = min(new_seen, window) if window else new_seen
        slot.start = start = (new_seen - visible) % mirror if window else 0
        end = start + visible
        keep = min(visible, window - 1) if window else visible
        if window:
            layer.cumulative_length = new_seen
        layer.is_initialized = True
        if window and self.spec_ring_pad > 0:
            # Non-mirrored ring: layer.keys is only used for get_seq_length() via cumulative_length.
            layer.keys = slot.keys[..., :1, :]
            layer.values = slot.values[..., :1, :]
            return slot.keys, slot.values
        layer.keys = slot.keys[..., end - keep : end, :]
        layer.values = slot.values[..., end - keep : end, :]
        return slot.keys[..., start:end, :], slot.values[..., start:end, :]

    def advance_slot(self, layer_idx, seen, tokens=1):
        return self.advance_slot_to(layer_idx, seen + tokens)

    def materialize_to_prefill(self):
        """Convert active decode ring slots back to chronological prefill DynamicCache tensors."""
        if not self.slots:
            self.enabled = False
            self.graph_position = None
            return
        for layer_idx, slot in list(self.slots.items()):
            layer = self.layers[layer_idx]
            seen = layer.get_seq_length()
            if seen <= 0:
                continue
            window = layer.sliding_window if layer.is_sliding else 0
            if window:
                mirror = self._mirror(window)
                keep = min(seen, window - 1)
                r_start = (seen - keep) % mirror
                if r_start + keep <= mirror:
                    k_mat = slot.keys[..., r_start : r_start + keep, :].contiguous().clone()
                    v_mat = slot.values[..., r_start : r_start + keep, :].contiguous().clone()
                else:
                    first = mirror - r_start
                    tail = keep - first
                    k_mat = torch.cat(
                        [slot.keys[..., r_start:mirror, :], slot.keys[..., :tail, :]],
                        dim=-2,
                    ).contiguous()
                    v_mat = torch.cat(
                        [slot.values[..., r_start:mirror, :], slot.values[..., :tail, :]],
                        dim=-2,
                    ).contiguous()
                layer.keys = k_mat
                layer.values = v_mat
                layer.cumulative_length = seen
            else:
                layer.keys = slot.keys[..., :seen, :].contiguous().clone()
                layer.values = slot.values[..., :seen, :].contiguous().clone()
            layer.is_initialized = True
        self.slots.clear()
        self._gather_bufs.clear()
        self.loop_plan = None
        self.attention_plans.clear()
        self.fused_plans.clear()
        self.fused_warmed.clear()
        self.loop_warmup = 0
        self._rollback_table = None
        self.conv_snapshots.clear()
        self.recording_conv_snapshots = False
        self.enabled = False
        self.graph_position = None
        torch.cuda.empty_cache()

    def get_seq_length(self, layer_idx=0):
        if (
            self.cluster_kv is not None
            and self.cluster_kv.active
            and layer_idx in self.cluster_kv.layers
        ):
            return self.cluster_kv.layers[layer_idx].seen
        if (
            self.host_prefill is not None
            and layer_idx in self.host_prefill.layers
            and self.host_prefill.layers[layer_idx].near_k is not None
        ):
            return self.host_prefill.layers[layer_idx].seen
        return super().get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length, layer_idx):
        if (
            self.cluster_kv is not None
            and self.cluster_kv.active
            and layer_idx in self.cluster_kv.layers
        ):
            return self.cluster_kv.layers[layer_idx].seen + query_length, 0
        if (
            self.host_prefill is not None
            and layer_idx in self.host_prefill.layers
            and self.host_prefill.layers[layer_idx].near_k is not None
        ):
            return self.host_prefill.layers[layer_idx].seen + query_length, 0
        return super().get_mask_sizes(query_length, layer_idx)

    def maybe_activate_cluster_kv(self, seen: int) -> bool:
        """Promote dense full-attention slots to ClusterKV mid-decode once seen crosses threshold."""
        if (
            self.cluster_kv is None
            or self.cluster_kv.active
            or self.cluster_kv.cfg.mid_decode_threshold <= 0
            or seen < self.cluster_kv.cfg.mid_decode_threshold
        ):
            return False
        if not self.cluster_kv.build_from_slots(self, seen):
            return False
        self.fused_plans.clear()
        self.attention_plans.clear()
        self.loop_plan = None
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        return True

    def rollback_to(self, new_seen, keep_index, block_tokens):
        for layer_idx in self.slots:
            self.advance_slot_to(layer_idx, new_seen)
        if self.cluster_kv is not None and self.cluster_kv.active:
            self.cluster_kv.rollback_to(new_seen)
        if keep_index + 1 < block_tokens and self.conv_snapshots:
            if self.rollback_conv is not None:
                n_snaps = len(self.conv_snapshots)
                table = self._rollback_table
                if table is None or table[0] != n_snaps:
                    dsts, srcs, lens = [], [], []
                    device = None
                    for (layer_idx, conv_idx), snap in self.conv_snapshots.items():
                        state = self.get_conv_state(layer_idx, state_idx=conv_idx)
                        if state is not None:
                            device = state.device
                            dsts.append(state[0].data_ptr())
                            srcs.append(snap.data_ptr())
                            lens.append(state[0].numel() // 4)
                    if dsts:
                        t_dst = torch.tensor(dsts, dtype=torch.int64, device=device)
                        t_src = torch.tensor(srcs, dtype=torch.int64, device=device)
                        t_len = torch.tensor(lens, dtype=torch.int32, device=device)
                        table = (n_snaps, len(dsts), t_dst, t_src, t_len, device)
                        self._rollback_table = table
                if table is not None:
                    _, count, t_dst, t_src, t_len, device = table
                    self.rollback_conv(
                        t_dst.data_ptr(),
                        t_src.data_ptr(),
                        t_len.data_ptr(),
                        count,
                        keep_index,
                        torch.cuda.current_stream(device).cuda_stream,
                    )
                    return
            for (layer_idx, conv_idx), snap in self.conv_snapshots.items():
                state = self.get_conv_state(layer_idx, state_idx=conv_idx)
                if state is not None:
                    state[0].copy_(snap[keep_index])

    def graph_shape(self, layer_idx, seen, tokens=1):
        layer = self.layers[layer_idx]
        window = layer.sliding_window if layer.is_sliding else 0
        wrapped = bool(window and seen >= window)
        if tokens == 1:
            count = min(seen + 1, window) if window else seen + 1
        else:
            count = (window + tokens - 1) if wrapped else (seen + tokens)
        return padded_keys(count), wrapped

    def graph_view(self, layer_idx, slot, window, tokens=1, seen=None):
        if seen is None:
            seen = self.layers[layer_idx].get_seq_length()
        width, wrapped = self.graph_shape(layer_idx, seen, tokens)
        if not wrapped and width <= slot.keys.shape[-2]:
            return slot.keys[..., :width, :], slot.values[..., :width, :]

        _, heads, src_pitch, row_width = slot.keys.shape
        if tokens == 1 and self.spec_ring_pad == 0:
            keys = slot.keys.new_empty((1, heads, window, row_width))
            values = torch.empty_like(keys)
            self.gather(
                slot.keys.data_ptr(),
                slot.values.data_ptr(),
                keys.data_ptr(),
                values.data_ptr(),
                slot.head_dim,
                heads,
                window,
                torch.cuda.current_stream(keys.device).cuda_stream,
                self.graph_position.data_ptr(),
            )
            return keys, values

        mirror = self._mirror(window)
        count = (window + tokens - 1) if wrapped else min(mirror, width)
        buf_key = (heads, width, row_width, slot.keys.dtype)
        buf = self._gather_bufs.get(buf_key)
        if buf is None:
            keys = slot.keys.new_zeros((1, heads, width, row_width))
            values = torch.zeros_like(keys)
            buf = self._gather_bufs[buf_key] = (keys, values)
        keys, values = buf
        pos_ptr = (
            self.graph_position.data_ptr()
            if self.graph_position is not None
            else torch.tensor([seen], dtype=torch.int64, device=keys.device).data_ptr()
        )
        self.gather_batch(
            slot.keys.data_ptr(),
            slot.values.data_ptr(),
            keys.data_ptr(),
            values.data_ptr(),
            slot.head_dim,
            heads,
            src_pitch,
            width,
            window,
            self._ring_arg(mirror),
            count,
            torch.cuda.current_stream(keys.device).cuda_stream,
            pos_ptr,
        )
        return keys, values

    def update(self, key_states, value_states, layer_idx, **kwargs):
        if (
            self.enabled
            and self.cluster_kv is not None
            and self.cluster_kv.active
            and layer_idx in self.cluster_kv.layers
        ):
            lckv = self.cluster_kv.layers[layer_idx]
            pos0 = getattr(self, "_cluster_pos0", None)
            if pos0 is None:
                pos = kwargs.get("position_ids")
                if pos is None and isinstance(kwargs.get("kwargs"), dict):
                    pos = kwargs["kwargs"].get("position_ids")
                pos0 = int(pos[0, 0].item()) if pos is not None else lckv.seen
            lckv.append_local(key_states, value_states, pos0)
            return key_states, value_states
        layer = self.layers[layer_idx]
        tokens = key_states.shape[-2]
        if (
            not self.enabled
            and self.host_prefill is not None
            and not layer.is_sliding
            and self.is_q8
            and key_states.is_cuda
        ):
            k_q8 = self._quantize_q8(key_states)
            v_q8 = self._quantize_q8(value_states)
            hl = self.host_prefill.get_or_create(
                layer_idx, key_states.shape[1], key_states.shape[-1], key_states.device
            )
            hl.append_q8(k_q8, v_q8)
            layer.is_initialized = True
            layer.keys = None
            layer.values = None
            layer.get_seq_length = lambda _hl=hl: _hl.seen
            return hl.near_k[:, :, : hl.near_len, :], hl.near_v[:, :, : hl.near_len, :]
        if self.graph_position is not None:
            slot = self.slots[layer_idx]
            window = layer.sliding_window if layer.is_sliding else 0
            mirror = self._mirror(window)
            if tokens == 1 and self.spec_ring_pad == 0:
                self.write_slot(key_states, value_states, slot, 0, mirror)
            else:
                self.write_slot_batch(key_states, value_states, slot, 0, mirror, tokens)
            return self.graph_view(layer_idx, slot, window, tokens)
        if (
            not self.enabled
            or key_states.shape[0] != 1
            or not (1 <= tokens <= 8)
            or (tokens > 1 and self.write_batch is None)
            or key_states.shape != value_states.shape
            or not key_states.is_cuda
            or key_states.dtype != torch.float32
            or value_states.dtype != torch.float32
            or not key_states.is_contiguous()
            or not value_states.is_contiguous()
            or getattr(layer, "record_past", False)
        ):
            self.slots.pop(layer_idx, None)
            if self.loop_plan is not None or self.attention_plans or self.fused_plans:
                self.loop_plan = None
                self.attention_plans.clear()
                self.fused_plans.clear()
                self.loop_warmup = 0
            return super().update(key_states, value_states, layer_idx, **kwargs)

        seen = layer.get_seq_length()
        if not layer.is_initialized:
            if self.is_q8:
                empty_q8 = key_states.new_empty(
                    (*key_states.shape[:-1], (key_states.shape[-1] // 32) * 34),
                    dtype=torch.uint8,
                )
                layer.lazy_initialization(empty_q8, empty_q8)
            else:
                layer.lazy_initialization(key_states.half(), value_states.half())
        window = layer.sliding_window if layer.is_sliding else 0
        mirror = self._mirror(window)
        slot = self.slots.get(layer_idx)
        needed_padded = padded_keys(seen + tokens)
        if slot is None or (not window and needed_padded > slot.keys.shape[-2]):
            if not window:
                # The layer's current views retain the old KV while growing.
                # Drop the slot so the old keys can be freed before growing values.
                if self.spec_ring_pad > 0 and (
                    self.loop_plan is not None
                    or self.attention_plans
                    or self.fused_plans
                ):
                    self.loop_plan = None
                    self.attention_plans.clear()
                    self.fused_plans.clear()
                    self.loop_warmup = 0
                self.slots.pop(layer_idx, None)
                slot = None
                if self.spec_ring_pad > 0:
                    torch.cuda.empty_cache()
            mirrored = self.spec_ring_pad == 0
            if window:
                capacity = 2 * mirror if mirrored else mirror
            elif self.spec_ring_pad > 0:
                capacity = min(self.max_ctx, ((needed_padded + 511) // 512) * 512)
            else:
                capacity = max(
                    needed_padded,
                    min(self.max_ctx, max(256, 1 << (seen + tokens - 1).bit_length())),
                )
            batch, heads, _, width = key_states.shape
            row_width = (width // 32) * 34 if self.is_q8 else width
            slot_dtype = torch.uint8 if self.is_q8 else torch.float16
            keys = key_states.new_zeros(
                (batch, heads, capacity, row_width), dtype=slot_dtype
            )
            if seen:
                seed_ring(keys, layer.keys, seen, mirror, mirrored=mirrored)
                if not window:
                    layer.keys = keys[..., :seen, :]
            values = torch.zeros_like(keys)
            if seen:
                seed_ring(values, layer.values, seen, mirror, mirrored=mirrored)
            slot = self.slots[layer_idx] = CacheSlot(keys, values, head_dim=width)

        if tokens == 1 and self.spec_ring_pad == 0:
            self.write_slot(
                key_states, value_states, slot, seen % mirror if window else seen, mirror
            )
            return self.advance_slot(layer_idx, seen, 1)

        self.write_slot_batch(key_states, value_states, slot, seen, mirror, tokens)
        self.advance_slot(layer_idx, seen, tokens)
        return self.graph_view(layer_idx, slot, window, tokens, seen=seen)
