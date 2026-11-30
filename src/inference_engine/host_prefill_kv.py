"""O(1)-VRAM Host-Streamed Q8_0 Prefill KV cache for full-attention layers (up to 256K+).

Keeps only a bounded Near window (<= 2,048 Q8_0 tokens = 4.25 MiB/layer) in GPU VRAM during
prefill and asynchronously evicts finished Far tokens (distance >= 1,024) into pinned Host RAM
(16.6 MiB / 1K tokens across all 8 full-attention layers -> 4.15 GiB at 256K).

During Far/Near Flash Attention, double-buffers 2,048-token Q8_0 blocks from pinned Host RAM
on a dedicated CUDA copy stream overlapped with GPU dequantization and FlashAttention-2.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


class HostStreamLayerKV:
    """Single full-attention layer's Host-RAM Far Q8_0 archive + bounded VRAM Near window."""

    NEAR_CAP = 2048
    LOCAL_KEEP = 1024

    def __init__(
        self,
        layer_idx: int,
        kv_heads: int,
        head_dim: int,
        device: torch.device,
        max_ctx: int = 262144,
    ):
        self.layer_idx = layer_idx
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q8_row_bytes = (head_dim // 32) * 34
        self.device = device
        self.max_ctx = max_ctx

        # Bounded VRAM Near window: [1, H_kv, 2048, 136] uint8 (~4.25 MiB per layer forever!)
        self.near_k = torch.empty(
            (1, kv_heads, self.NEAR_CAP, self.q8_row_bytes), dtype=torch.uint8, device=device
        )
        self.near_v = torch.empty(
            (1, kv_heads, self.NEAR_CAP, self.q8_row_bytes), dtype=torch.uint8, device=device
        )
        self.near_len = 0

        # Lazily-grown pinned Host RAM Far store: [1, H_kv, host_cap, 136] uint8
        self.host_cap = 0
        self.host_len = 0
        self.host_k: torch.Tensor | None = None
        self.host_v: torch.Tensor | None = None

    @property
    def seen(self) -> int:
        return self.host_len + self.near_len

    def _ensure_host_capacity(self, needed: int) -> None:
        if needed <= self.host_cap:
            return
        # Grow geometrically in 8K blocks up to max_ctx (minimizes reallocs & keeps RAM tight)
        new_cap = max(8192, self.host_cap * 2)
        while new_cap < needed:
            new_cap *= 2
        new_cap = min(max(new_cap, needed), self.max_ctx)
        # Note: pin_memory() accelerates H2D DMA up to ~20+ GB/s on PCIe 4.0 x16
        new_hk = torch.empty(
            (1, self.kv_heads, new_cap, self.q8_row_bytes), dtype=torch.uint8, pin_memory=True
        )
        new_hv = torch.empty(
            (1, self.kv_heads, new_cap, self.q8_row_bytes), dtype=torch.uint8, pin_memory=True
        )
        if self.host_len > 0 and self.host_k is not None:
            new_hk[:, :, : self.host_len, :].copy_(self.host_k[:, :, : self.host_len, :])
            new_hv[:, :, : self.host_len, :].copy_(self.host_v[:, :, : self.host_len, :])
        self.host_k = new_hk
        self.host_v = new_hv
        self.host_cap = new_cap

    def append_q8(self, k_q8: torch.Tensor, v_q8: torch.Tensor) -> None:
        """Append [1, H_kv, tokens, row_bytes] Q8_0 uint8 into the VRAM Near window."""
        tokens = k_q8.shape[2]
        if self.near_len + tokens > self.NEAR_CAP:
            # Flush excess tokens older than LOCAL_KEEP before appending
            self.evict_to_host(keep=self.LOCAL_KEEP)
        assert self.near_len + tokens <= self.NEAR_CAP, (
            f"Near window overflow: near_len={self.near_len} + tokens={tokens} > {self.NEAR_CAP}"
        )
        self.near_k[:, :, self.near_len : self.near_len + tokens, :].copy_(k_q8)
        self.near_v[:, :, self.near_len : self.near_len + tokens, :].copy_(v_q8)
        self.near_len += tokens

    def evict_to_host(self, keep: int = LOCAL_KEEP) -> None:
        """Move oldest (near_len - keep) Q8_0 tokens from VRAM Near window to pinned Host RAM."""
        evict = self.near_len - keep
        if evict <= 0:
            return
        self._ensure_host_capacity(self.host_len + evict)
        # Synchronous D2H slice copy before shifting Near window in-place
        self.host_k[:, :, self.host_len : self.host_len + evict, :].copy_(
            self.near_k[:, :, :evict, :]
        )
        self.host_v[:, :, self.host_len : self.host_len + evict, :].copy_(
            self.near_v[:, :, :evict, :]
        )
        self.host_len += evict
        rem = self.near_len - evict
        if rem > 0:
            # Non-overlapping or safe copy via clone when regions overlap
            if evict >= rem:
                self.near_k[:, :, :rem, :].copy_(self.near_k[:, :, evict : evict + rem, :])
                self.near_v[:, :, :rem, :].copy_(self.near_v[:, :, evict : evict + rem, :])
            else:
                self.near_k[:, :, :rem, :].copy_(self.near_k[:, :, evict : evict + rem, :].clone())
                self.near_v[:, :, :rem, :].copy_(self.near_v[:, :, evict : evict + rem, :].clone())
        self.near_len = rem

    def release_host(self) -> None:
        self.host_k = None
        self.host_v = None
        self.host_cap = 0
        self.host_len = 0

    def release_all(self) -> None:
        self.release_host()
        self.near_k = None
        self.near_v = None
        self.near_len = 0


class HostStreamPrefillManager:
    """Shared double-buffered H2D copy stream and per-layer HostStreamLayerKV registry."""

    FAR_CHUNK = 2048

    def __init__(self, max_ctx: int = 262144):
        self.max_ctx = max_ctx
        self.layers: dict[int, HostStreamLayerKV] = {}
        self.copy_stream: torch.cuda.Stream | None = None
        self.stage_k: list[torch.Tensor] | None = None
        self.stage_v: list[torch.Tensor] | None = None
        self.ev_ready: list[torch.cuda.Event] | None = None
        self.ev_done: list[torch.cuda.Event] | None = None

    def reset(self) -> None:
        for hl in self.layers.values():
            hl.release_all()
        self.layers.clear()
        self.stage_k = None
        self.stage_v = None
        self.ev_ready = None
        self.ev_done = None

    def get_or_create(self, layer_idx: int, kv_heads: int, head_dim: int, device: torch.device) -> HostStreamLayerKV:
        hl = self.layers.get(layer_idx)
        if hl is None:
            hl = HostStreamLayerKV(layer_idx, kv_heads, head_dim, device, max_ctx=self.max_ctx)
            self.layers[layer_idx] = hl
        return hl

    def _ensure_staging(self, kv_heads: int, q8_row_bytes: int, device: torch.device) -> None:
        if self.stage_k is not None:
            return
        self.copy_stream = torch.cuda.Stream(device=device)
        self.stage_k = [
            torch.empty((1, kv_heads, self.FAR_CHUNK, q8_row_bytes), dtype=torch.uint8, device=device)
            for _ in range(2)
        ]
        self.stage_v = [
            torch.empty((1, kv_heads, self.FAR_CHUNK, q8_row_bytes), dtype=torch.uint8, device=device)
            for _ in range(2)
        ]
        self.ev_ready = [torch.cuda.Event() for _ in range(2)]
        self.ev_done = [torch.cuda.Event() for _ in range(2)]

    def far_near_attention(
        self,
        attn,
        hl: HostStreamLayerKV,
        q: torch.Tensor,
        logits: torch.Tensor,
        sinks: torch.Tensor,
        position_ids: torch.Tensor,
        cache,
    ) -> torch.Tensor:
        """Exact O(1)-VRAM Far/Near Flash Attention streaming Far Q8_0 blocks from pinned Host RAM."""
        tokens = q.shape[2]
        head_dim = q.shape[3]
        kv_heads = hl.kv_heads
        pos0 = int(position_ids[0, 0].item())
        visible = hl.seen
        split = max(0, pos0 - attn.relative_position_bias.rel_extent)
        stream = torch.cuda.current_stream(q.device)
        stream_ptr = stream.cuda_stream
        q_half = q.half().contiguous()

        # Shared flat FP16 scratch for 2K dequantization (<= 16 MiB total)
        near_valid = visible - split
        near_pad = ((near_valid + 7) // 8) * 8
        need_elems = kv_heads * max(self.FAR_CHUNK, near_pad) * head_dim
        fbuf = getattr(cache, "_far_kv_buf", None)
        if fbuf is None or fbuf[0].numel() < need_elems:
            cache._far_kv_buf = None
            buf_k = torch.empty((need_elems,), dtype=torch.float16, device=q.device)
            buf_v = torch.empty((need_elems,), dtype=torch.float16, device=q.device)
            cache._far_kv_buf = (buf_k, buf_v)
        else:
            buf_k, buf_v = fbuf

        def dequant_gpu_slice(src_k, src_v, src_pitch, tok_start, cnt):
            numel = kv_heads * cnt * head_dim
            dk = buf_k[:numel].view(1, kv_heads, cnt, head_dim)
            dv = buf_v[:numel].view(1, kv_heads, cnt, head_dim)
            attn.dequantize_kv_q8_f16(
                src_k.data_ptr(), dk.data_ptr(), head_dim, kv_heads, src_pitch, tok_start, cnt, stream_ptr
            )
            attn.dequantize_kv_q8_f16(
                src_v.data_ptr(), dv.data_ptr(), head_dim, kv_heads, src_pitch, tok_start, cnt, stream_ptr
            )
            return dk, dv

        o_far = None
        lse_far = None

        def accum_far(kf, vf):
            nonlocal o_far, lse_far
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

        # 1A. Stream Far blocks [0 .. min(split, host_len)) from pinned Host RAM with double buffering!
        host_far = min(split, hl.host_len)
        if host_far > 0:
            self._ensure_staging(kv_heads, hl.q8_row_bytes, q.device)
            cs = self.copy_stream
            blocks = [(off, min(self.FAR_CHUNK, host_far - off)) for off in range(0, host_far, self.FAR_CHUNK)]

            # Prime block 0 on copy stream — wait for compute stream to finish any
            # prior layer's reads from the shared stage_k/stage_v buffers first!
            cs.wait_stream(stream)
            off0, cnt0 = blocks[0]
            with torch.cuda.stream(cs):
                self.stage_k[0][:, :, :cnt0, :].copy_(hl.host_k[:, :, off0 : off0 + cnt0, :], non_blocking=True)
                self.stage_v[0][:, :, :cnt0, :].copy_(hl.host_v[:, :, off0 : off0 + cnt0, :], non_blocking=True)
                self.ev_ready[0].record(cs)

            for bi, (_, cnt) in enumerate(blocks):
                cur = bi & 1
                nxt = cur ^ 1
                # Enqueue next block H2D transfer overlapped with GPU FlashAttention-2!
                if bi + 1 < len(blocks):
                    off_n, cnt_n = blocks[bi + 1]
                    with torch.cuda.stream(cs):
                        if bi >= 1:
                            cs.wait_event(self.ev_done[nxt])
                        self.stage_k[nxt][:, :, :cnt_n, :].copy_(
                            hl.host_k[:, :, off_n : off_n + cnt_n, :], non_blocking=True
                        )
                        self.stage_v[nxt][:, :, :cnt_n, :].copy_(
                            hl.host_v[:, :, off_n : off_n + cnt_n, :], non_blocking=True
                        )
                        self.ev_ready[nxt].record(cs)

                stream.wait_event(self.ev_ready[cur])
                kf, vf = dequant_gpu_slice(self.stage_k[cur], self.stage_v[cur], self.FAR_CHUNK, 0, cnt)
                self.ev_done[cur].record(stream)
                accum_far(kf, vf)

            # Ensure staging buffers aren't touched until final copy completes
            stream.wait_stream(cs)

        # 1B. Any remaining Far tokens [host_len .. split) already resident at head of VRAM Near window
        if split > hl.host_len:
            vram_far_cnt = split - hl.host_len
            kf, vf = dequant_gpu_slice(hl.near_k, hl.near_v, hl.NEAR_CAP, 0, vram_far_cnt)
            accum_far(kf, vf)

        # 2. Near pass: [split .. visible) strictly inside VRAM Near window (<= 1,536 tokens, <= 36 MiB mask!)
        near_off = split - hl.host_len
        assert near_off >= 0, f"Near window underflow: split={split} < host_len={hl.host_len}"
        kn, vn = dequant_gpu_slice(hl.near_k, hl.near_v, hl.NEAR_CAP, near_off, near_valid)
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
            cache._prefill_mask_buf = None
            mbuf = torch.empty((needed_mask,), dtype=torch.float16, device=q.device)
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
            stream_ptr,
        )
        del logits_c
        o_near, lse_near = torch.ops.aten._scaled_dot_product_efficient_attention(
            q_half, kn, vn, bias_near, compute_log_sumexp=True, scale=attn.scaling
        )[:2]
        lse_near = lse_near[:, :, :tokens]

        # 3. Exact 3-way FP32 LSE merge: Far + Near + virtual sink_proj!
        sink_lse = sinks.squeeze(-1).float()
        if o_far is not None:
            m = torch.maximum(torch.maximum(lse_far, lse_near), sink_lse)
            wf = torch.exp(lse_far - m).unsqueeze(-1)
            wn = torch.exp(lse_near - m).unsqueeze(-1)
            ws = torch.exp(sink_lse - m).unsqueeze(-1)
            out = (wf * o_far + wn * o_near.float()) / (wf + wn + ws)
        else:
            m = torch.maximum(lse_near, sink_lse)
            wn = torch.exp(lse_near - m).unsqueeze(-1)
            ws = torch.exp(sink_lse - m).unsqueeze(-1)
            out = (wn * o_near.float()) / (wn + ws)

        # 4. Evict finished Far tokens (> 1,024 behind tip) from VRAM Near window to pinned Host RAM!
        hl.evict_to_host(keep=hl.LOCAL_KEEP)
        return out.transpose(1, 2)
