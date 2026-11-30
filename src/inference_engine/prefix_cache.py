"""Lossless hybrid prefix cache (KV + 192 ShortConv states + DSpark KV/RNN) in pinned host RAM."""

import copy
from collections import OrderedDict
from dataclasses import dataclass
from time import perf_counter

import torch

from .dspark import (
    DSPARK_BLOCK_SIZE,
    DSPARK_NUM_LAYERS,
    DSPARK_SWA_PATTERN,
    DSPARK_SWA_RING,
)


@dataclass
class PrefixSnapshot:
    tokens: tuple[int, ...]
    n_tokens: int
    fp16_slab: torch.Tensor
    fp32_slab: torch.Tensor
    kv_meta: list[tuple[int, int, int, tuple[int, ...], int, bool]]
    conv_meta: list[tuple[int, int, int, tuple[int, ...]]]
    dspark_meta: tuple[int, list[tuple[int, int, tuple[int, ...]]], tuple[int, tuple[int, ...]] | None] | None
    logits_meta: tuple[int, tuple[int, ...]] | None
    nbytes: int
    u8_slab: torch.Tensor | None = None
    kv_dtype: torch.dtype = torch.float16


class PrefixCache:
    """LRU pinned host-RAM prefix cache storing exact hybrid KV + ShortConv + DSpark snapshots."""

    def __init__(self, budget_mib: int = 4096):
        self.budget_bytes = max(0, int(budget_mib)) * 1024 * 1024
        self.entries: OrderedDict[tuple[int, ...], PrefixSnapshot] = OrderedDict()
        self.used_bytes = 0
        self.reset_stats()

    def reset_stats(self):
        self.hits_vram = 0
        self.hits_ram = 0
        self.misses = 0
        self.cached_tokens_reused = 0
        self.total_prompt_tokens = 0
        self.restore_ms = 0.0
        self.capture_ms = 0.0
        self.evictions = 0

    def clear(self):
        self.entries.clear()
        self.used_bytes = 0

    def has(self, tokens) -> bool:
        return tuple(tokens) in self.entries

    def match(self, tokens, *, allow_exact: bool = True) -> PrefixSnapshot | None:
        """Return the longest cached snapshot matching a prefix of `tokens`."""
        if not self.entries or not tokens:
            return None
        tok_tuple = tuple(tokens)
        n = len(tok_tuple)
        best: PrefixSnapshot | None = None
        best_len = 0
        for key, snap in self.entries.items():
            klen = snap.n_tokens
            if klen <= best_len or klen > n:
                continue
            if klen == n and (not allow_exact or snap.logits_meta is None):
                continue
            if tok_tuple[:klen] == key:
                best = snap
                best_len = klen
        if best is not None:
            self.entries.move_to_end(best.tokens)
        return best

    def _evict_for(self, needed: int) -> bool:
        if needed > self.budget_bytes:
            return False
        while self.entries and self.used_bytes + needed > self.budget_bytes:
            _, evicted = self.entries.popitem(last=False)
            self.used_bytes -= evicted.nbytes
            self.evictions += 1
        return self.used_bytes + needed <= self.budget_bytes

    @torch.inference_mode()
    def capture(self, tokens, cache, drafter=None, last_logits=None) -> PrefixSnapshot | None:
        """Capture exact KV + ShortConv + DSpark state at `tokens` into pinned host RAM."""
        if self.budget_bytes <= 0 or not tokens:
            return None
        key = tuple(tokens)
        n_tokens = len(key)
        existing = self.entries.get(key)
        if existing is not None:
            if existing.logits_meta is not None or last_logits is None:
                self.entries.move_to_end(key)
                return existing
            # Replace entry without logits with one that includes logits.
            self.used_bytes -= existing.nbytes
            del self.entries[key]

        t0 = perf_counter()
        if hasattr(cache, "slots") and cache.slots:
            cache.materialize_to_prefill()

        # First pass: collect tensors & compute exact flat slab sizes (minimal pin_memory allocs).
        kv_tensors: list[tuple[int, torch.Tensor, torch.Tensor, int, bool]] = []
        conv_tensors: list[tuple[int, int, torch.Tensor]] = []
        u8_elems = 0
        fp16_elems = 0
        fp32_elems = 0
        kv_dtype = torch.float16

        for layer_idx, layer in enumerate(cache.layers):
            if getattr(layer, "is_initialized", False) and layer.keys is not None and layer.values is not None:
                if layer.keys.dtype == torch.uint8:
                    kv_dtype = torch.uint8
                    k = layer.keys.contiguous()
                    v = layer.values.contiguous()
                    u8_elems += k.numel() + v.numel()
                else:
                    k = layer.keys if layer.keys.dtype == torch.float16 else layer.keys.half()
                    v = layer.values if layer.values.dtype == torch.float16 else layer.values.half()
                    k = k.contiguous()
                    v = v.contiguous()
                    fp16_elems += k.numel() + v.numel()
                seen = layer.get_seq_length()
                is_sliding = bool(getattr(layer, "is_sliding", False))
                kv_tensors.append((layer_idx, k, v, seen, is_sliding))
            conv_states = getattr(layer, "conv_states", None)
            has_prev = getattr(layer, "has_previous_state", None)
            if conv_states is not None and has_prev is not None:
                for state_idx, st in conv_states.items():
                    if has_prev.get(state_idx, False) and st is not None:
                        st_c = st.float().contiguous()
                        conv_tensors.append((layer_idx, state_idx, st_c))
                        fp32_elems += st_c.numel()

        dspark_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        dspark_f_rnn: torch.Tensor | None = None
        dspark_ctx = 0
        if drafter is not None and drafter.ctx_len > 0 and drafter.k_cache[0] is not None:
            dspark_ctx = drafter.ctx_len
            for il in range(DSPARK_NUM_LAYERS):
                keep = min(dspark_ctx, DSPARK_SWA_RING) if DSPARK_SWA_PATTERN[il] else dspark_ctx
                dk = drafter.k_cache[il][:, :, :keep, :].contiguous()
                dv = drafter.v_cache[il][:, :, :keep, :].contiguous()
                dspark_kv.append((dk, dv))
                fp16_elems += dk.numel() + dv.numel()
            if drafter.last_f_rnn is not None:
                dspark_f_rnn = drafter.last_f_rnn.float().contiguous()
                fp32_elems += dspark_f_rnn.numel()

        logits_c: torch.Tensor | None = None
        if last_logits is not None:
            logits_c = last_logits.float().contiguous()
            fp32_elems += logits_c.numel()

        nbytes = u8_elems + fp16_elems * 2 + fp32_elems * 4
        if nbytes == 0 or not self._evict_for(nbytes):
            return None

        u8_slab = torch.empty((u8_elems,), dtype=torch.uint8, pin_memory=True) if u8_elems > 0 else None
        fp16_slab = torch.empty((max(1, fp16_elems),), dtype=torch.float16, pin_memory=True)
        fp32_slab = torch.empty((max(1, fp32_elems),), dtype=torch.float32, pin_memory=True)

        kv_meta = []
        off8 = 0
        off16 = 0
        for layer_idx, k, v, seen, is_sliding in kv_tensors:
            kn = k.numel()
            vn = v.numel()
            if k.dtype == torch.uint8:
                u8_slab[off8 : off8 + kn].copy_(k.view(-1), non_blocking=True)
                k_off = off8
                off8 += kn
                u8_slab[off8 : off8 + vn].copy_(v.view(-1), non_blocking=True)
                v_off = off8
                off8 += vn
            else:
                fp16_slab[off16 : off16 + kn].copy_(k.view(-1), non_blocking=True)
                k_off = off16
                off16 += kn
                fp16_slab[off16 : off16 + vn].copy_(v.view(-1), non_blocking=True)
                v_off = off16
                off16 += vn
            kv_meta.append((layer_idx, k_off, v_off, tuple(k.shape), seen, is_sliding))

        conv_meta = []
        off32 = 0
        for layer_idx, state_idx, st_c in conv_tensors:
            sn = st_c.numel()
            fp32_slab[off32 : off32 + sn].copy_(st_c.view(-1), non_blocking=True)
            conv_meta.append((layer_idx, state_idx, off32, tuple(st_c.shape)))
            off32 += sn

        dspark_meta = None
        if dspark_kv:
            dkv_meta = []
            for dk, dv in dspark_kv:
                kn = dk.numel()
                vn = dv.numel()
                fp16_slab[off16 : off16 + kn].copy_(dk.view(-1), non_blocking=True)
                k_off = off16
                off16 += kn
                fp16_slab[off16 : off16 + vn].copy_(dv.view(-1), non_blocking=True)
                v_off = off16
                off16 += vn
                dkv_meta.append((k_off, v_off, tuple(dk.shape)))
            f_rnn_meta = None
            if dspark_f_rnn is not None:
                fn = dspark_f_rnn.numel()
                fp32_slab[off32 : off32 + fn].copy_(dspark_f_rnn.view(-1), non_blocking=True)
                f_rnn_meta = (off32, tuple(dspark_f_rnn.shape))
                off32 += fn
            dspark_meta = (dspark_ctx, dkv_meta, f_rnn_meta)

        logits_meta = None
        if logits_c is not None:
            ln = logits_c.numel()
            fp32_slab[off32 : off32 + ln].copy_(logits_c.view(-1), non_blocking=True)
            logits_meta = (off32, tuple(logits_c.shape))
            off32 += ln

        torch.cuda.synchronize()
        snap = PrefixSnapshot(
            tokens=key,
            n_tokens=n_tokens,
            fp16_slab=fp16_slab,
            fp32_slab=fp32_slab,
            kv_meta=kv_meta,
            conv_meta=conv_meta,
            dspark_meta=dspark_meta,
            logits_meta=logits_meta,
            nbytes=nbytes,
            u8_slab=u8_slab,
            kv_dtype=kv_dtype,
        )
        self.entries[key] = snap
        self.used_bytes += nbytes
        self.capture_ms += (perf_counter() - t0) * 1000.0
        return snap

    @torch.inference_mode()
    def restore(
        self,
        snap: PrefixSnapshot,
        cache,
        drafter=None,
        device: str = "cuda",
        config=None,
    ) -> torch.Tensor | None:
        """Restore `snap` into a freshly-reset `cache` (prefill mode) and optional `drafter`."""
        t0 = perf_counter()
        dev = torch.device(device)
        fp16_slab = snap.fp16_slab
        fp32_slab = snap.fp32_slab

        # Match Inkling2LoopModel.forward's lazy loop-cache expansion (24 -> 48 layers).
        if (
            config is not None
            and len(cache.layers) == getattr(config, "num_hidden_layers", -1)
            and getattr(config, "loop_num_passes", 1) > 1
        ):
            loop_start = config.loop_layer_index_start
            loop_end = config.loop_layer_index_end
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [
                copy.deepcopy(layer)
                for layer in loop_cache_layers * (config.loop_num_passes - 1)
            ]

        for layer_idx, state_idx, off, shape in snap.conv_meta:
            numel = 1
            for d in shape:
                numel *= d
            st_gpu = fp32_slab[off : off + numel].view(shape).to(dev, non_blocking=True)
            layer = cache.layers[layer_idx]
            layer.conv_states[state_idx] = st_gpu
            layer.is_conv_states_initialized[state_idx] = True
            layer.has_previous_state[state_idx] = True
            layer.conv_kernel_size[state_idx] = shape[-1]
            layer.device = dev
            layer.dtype = torch.float32

        kv_slab = snap.u8_slab if snap.kv_dtype == torch.uint8 else fp16_slab
        for layer_idx, k_off, v_off, shape, seen, is_sliding in snap.kv_meta:
            numel = 1
            for d in shape:
                numel *= d
            k_gpu = kv_slab[k_off : k_off + numel].view(shape).to(dev, non_blocking=True)
            v_gpu = kv_slab[v_off : v_off + numel].view(shape).to(dev, non_blocking=True)
            layer = cache.layers[layer_idx]
            layer.keys = k_gpu
            layer.values = v_gpu
            layer.is_initialized = True
            layer.device = dev
            layer.dtype = snap.kv_dtype
            if is_sliding:
                layer.cumulative_length = seen
                if hasattr(layer, "_sliding_window_tensor"):
                    layer._sliding_window_tensor = layer._sliding_window_tensor.to(dev)

        if drafter is not None and snap.dspark_meta is not None:
            dspark_ctx, dkv_meta, f_rnn_meta = snap.dspark_meta
            drafter.reset()
            drafter._ensure_kv_capacity(dspark_ctx + DSPARK_BLOCK_SIZE)
            for il, (k_off, v_off, shape) in enumerate(dkv_meta):
                numel = 1
                for d in shape:
                    numel *= d
                keep = shape[2]
                drafter.k_cache[il][:, :, :keep, :].copy_(
                    fp16_slab[k_off : k_off + numel].view(shape), non_blocking=True
                )
                drafter.v_cache[il][:, :, :keep, :].copy_(
                    fp16_slab[v_off : v_off + numel].view(shape), non_blocking=True
                )
            drafter.ctx_len = dspark_ctx
            if f_rnn_meta is not None:
                f_off, f_shape = f_rnn_meta
                fn = 1
                for d in f_shape:
                    fn *= d
                drafter.last_f_rnn = fp32_slab[f_off : f_off + fn].view(f_shape).to(
                    dev, non_blocking=True
                )

        restored_logits = None
        if snap.logits_meta is not None:
            l_off, l_shape = snap.logits_meta
            ln = 1
            for d in l_shape:
                ln *= d
            restored_logits = fp32_slab[l_off : l_off + ln].view(l_shape).to(dev, non_blocking=True)

        torch.cuda.synchronize()
        self.restore_ms += (perf_counter() - t0) * 1000.0
        return restored_logits

    def stats(self) -> dict:
        total_reqs = self.hits_vram + self.hits_ram + self.misses
        return {
            "hits_vram": self.hits_vram,
            "hits_ram": self.hits_ram,
            "misses": self.misses,
            "hit_rate": (self.hits_vram + self.hits_ram) / total_reqs if total_reqs else 0.0,
            "cached_tokens_reused": self.cached_tokens_reused,
            "total_prompt_tokens": self.total_prompt_tokens,
            "token_reuse_rate": (
                self.cached_tokens_reused / self.total_prompt_tokens
                if self.total_prompt_tokens
                else 0.0
            ),
            "restore_ms": round(self.restore_ms, 2),
            "capture_ms": round(self.capture_ms, 2),
            "entries": len(self.entries),
            "used_mib": round(self.used_bytes / (1024 * 1024), 2),
            "budget_mib": round(self.budget_bytes / (1024 * 1024), 2),
            "evictions": self.evictions,
        }
