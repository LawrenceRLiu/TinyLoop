"""Cluster-based sparse KV cache for full-attention layers (Local 1K + VRAM LRU + Cold Summaries).

Exploits Inkling-2-Mini's architecture:
- No RoPE (rope_dim = 0) and zero relative bias beyond distance 1024 -> far keys are strictly
  position-invariant, so semantically similar tokens anywhere in the context cluster cleanly.
- Keeps the last `local_window` (1024) tokens dense in VRAM with exact relative position bias.
- Clusters all far tokens per KV head on GPU (Euclidean K-means + 2-means split to B_max=64),
  packs exact KV into pinned Host RAM (Q8_0 when available for 2x lower RAM & PCIe traffic),
  maintains a fixed-size FP16 VRAM LRU cache of hot clusters with batched async H2D miss loads,
  and attends to un-pulled cold clusters via (k_centroid, v_centroid, +log(n_c)) summaries.
- Combines Local + Far-Hot + Far-Cold + learned virtual sink via an exact FP32 4-way LSE merge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass
class ClusterKVConfig:
    local_window: int = 1024
    target_cluster_size: int = 32
    max_cluster_size: int = 64
    max_clusters: int = 4096
    lru_slots: int = 64  # per KV head (64 * 64 = 4096 token slots/head)
    top_k_tokens: int = 1024  # target active far tokens -> M = ceil(top_k_tokens / target_cluster_size)
    radius_alpha: float = 0.0  # Cauchy-Schwarz radius bonus weight in routing
    use_cold_summary: bool = True
    route_mode: str = "dot"  # "dot" (peak key match) or "mass" (dot + log(n_c))
    kmeans_iters: int = 8
    novelty_cos_threshold: float = 0.35
    spec_ring_pad: int = 16
    evict_batch: int = 256  # Defer eviction into batches of 256 tokens (4x fewer online syncs!)
    mid_decode_threshold: int = 4096  # Activate ClusterKV mid-decode if short prompt grows past this!


class LayerClusterKV:
    """Per-layer cluster index, pinned Host RAM store, VRAM LRU cache, and Local 1K ring."""

    def __init__(
        self,
        layer_idx: int,
        kv_heads: int,
        head_dim: int,
        cfg: ClusterKVConfig,
        device: torch.device,
        *,
        quantize_q8=None,
        dequantize_q8_f16=None,
        cluster_attend_f16=None,
        fast_pool=None,
        fast_layer_cls=None,
    ):
        self.layer_idx = layer_idx
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.cfg = cfg
        self.device = device
        self.quantize_q8 = quantize_q8
        self.dequantize_q8_f16 = dequantize_q8_f16
        self.cluster_attend_f16 = cluster_attend_f16
        self.host_is_q8 = (quantize_q8 is not None) and (dequantize_q8_f16 is not None)
        self.q8_row_bytes = (head_dim // 32) * 34
        self._fast_pool = fast_pool
        self._fast_layer = (
            fast_layer_cls(
                kv_heads,
                cfg.lru_slots,
                cfg.max_clusters,
                cfg.max_cluster_size,
                self.q8_row_bytes,
            )
            if (
                fast_pool is not None
                and fast_layer_cls is not None
                and self.host_is_q8
                and head_dim == 128
                and device.type == "cuda"
            )
            else None
        )

        self.local_cap = cfg.local_window + cfg.evict_batch + cfg.spec_ring_pad + 32
        self.local_k = torch.zeros(
            (kv_heads, self.local_cap, head_dim), dtype=torch.float16, device=device
        )
        self.local_v = torch.zeros(
            (kv_heads, self.local_cap, head_dim), dtype=torch.float16, device=device
        )
        self.local_start_abs = 0
        self.seen = 0

        # Active cluster summaries in VRAM
        self.c_cap = 0
        self.c_active = [0] * kv_heads
        self.k_centroid: torch.Tensor | None = None  # [H, C_cap, D] fp16 GPU
        self.v_centroid: torch.Tensor | None = None  # [H, C_cap, D] fp16 GPU
        self.counts: torch.Tensor | None = None  # [H, C_cap] int32 GPU
        self.log_counts: torch.Tensor | None = None  # [H, C_cap] fp32 GPU
        self.radii: torch.Tensor | None = None  # [H, C_cap] fp32 GPU (RMS radius)
        self.counts_cpu: list[list[int]] = [[] for _ in range(kv_heads)]

        # Pinned Host RAM exact KV store packed by cluster:
        # Q8_0: [H, C_cap, B_max, q8_row_bytes] uint8 (2x smaller RAM & PCIe!)
        # FP16: [H, C_cap, B_max, D] float16 (fallback when native Q8 kernels absent)
        self.host_k: torch.Tensor | None = None
        self.host_v: torch.Tensor | None = None

        # Fixed-size VRAM LRU cache of hot clusters: [H, S_lru, B_max, D] fp16
        self.lru_slots = cfg.lru_slots
        self.vram_k = torch.zeros(
            (kv_heads, self.lru_slots, cfg.max_cluster_size, head_dim),
            dtype=torch.float16,
            device=device,
        )
        self.vram_v = torch.zeros(
            (kv_heads, self.lru_slots, cfg.max_cluster_size, head_dim),
            dtype=torch.float16,
            device=device,
        )
        # Preallocated reusable index helpers & pinned transfer buffers (zero per-step cudaHostAlloc!)
        self._h_arange = torch.arange(kv_heads, device=device).unsqueeze(1)
        self._pos_in_slab = torch.arange(cfg.max_cluster_size, device=device).view(1, 1, -1)
        self._deq_scratch_k: torch.Tensor | None = None
        self._deq_scratch_v: torch.Tensor | None = None
        self._slot_cpu = torch.empty((kv_heads * self.lru_slots,), dtype=torch.int32, pin_memory=True)
        self._len_cpu = torch.empty((kv_heads * self.lru_slots,), dtype=torch.int32, pin_memory=True)
        self._slot_gpu = torch.empty((kv_heads * self.lru_slots,), dtype=torch.int32, device=device)
        self._len_gpu = torch.empty((kv_heads * self.lru_slots,), dtype=torch.int32, device=device)
        self._hot_mask_gpu = torch.empty((kv_heads * cfg.max_clusters,), dtype=torch.uint8, device=device)
        self._out_gpu: torch.Tensor | None = None

        # Per-head LRU bookkeeping (tiny Python dicts/lists: S_lru <= 128)
        self.cid_to_slot: list[dict[int, int]] = [{} for _ in range(kv_heads)]
        self.slot_to_cid: list[list[int]] = [[-1] * self.lru_slots for _ in range(kv_heads)]
        self.slot_last_used: list[list[int]] = [[-1] * self.lru_slots for _ in range(kv_heads)]
        self.step_counter = 0

        # Telemetry
        self.stats = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "bytes_fetched": 0,
            "fetch_ms": 0.0,
            "splits": 0,
            "merges": 0,
            "online_inserts": 0,
            "build_ms": 0.0,
        }

    def _quantize_fp_to_q8_cpu(self, x_gpu: torch.Tensor) -> torch.Tensor:
        """Quantize [N, D] FP16/FP32 GPU tensor -> [N, q8_row_bytes] uint8 CPU tensor."""
        n = x_gpu.shape[0]
        xf = x_gpu.float().contiguous()
        out_gpu = torch.empty((1, 1, n, self.q8_row_bytes), dtype=torch.uint8, device=self.device)
        self.quantize_q8(
            xf.data_ptr(),
            out_gpu.data_ptr(),
            self.head_dim,
            1,
            n,
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        return out_gpu[0, 0].cpu()

    def _dequant_q8_rows_gpu(self, q8_gpu: torch.Tensor) -> torch.Tensor:
        """Dequantize [N, q8_row_bytes] uint8 GPU -> [N, D] FP16 GPU."""
        n = q8_gpu.shape[0]
        qc = q8_gpu.contiguous()
        out = torch.empty((n, self.head_dim), dtype=torch.float16, device=self.device)
        self.dequantize_q8_f16(
            qc.data_ptr(),
            out.data_ptr(),
            self.head_dim,
            1,
            n,
            0,
            n,
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        return out

    def _dequant_to_fp16(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [1, H, T, D] FP16/FP32 or [1, H, T, row_bytes] Q8_0 uint8 -> [H, T, D] FP16."""
        if x.dtype == torch.uint8:
            assert self.dequantize_q8_f16 is not None
            _, heads, tokens, _ = x.shape
            out = torch.empty((1, heads, tokens, self.head_dim), dtype=torch.float16, device=x.device)
            xc = x.contiguous()
            self.dequantize_q8_f16(
                xc.data_ptr(),
                out.data_ptr(),
                self.head_dim,
                heads,
                tokens,
                0,
                tokens,
                torch.cuda.current_stream(x.device).cuda_stream,
            )
            return out[0]
        return x[0].half().contiguous()

    def build_from_prefill(self, k_all: torch.Tensor, v_all: torch.Tensor) -> None:
        """Split prefill [1, H, seen, *] into Local 1K ring + GPU K-means far clusters."""
        t0 = perf_counter()
        seen = k_all.shape[2]
        self.seen = seen
        k_fp16 = self._dequant_to_fp16(k_all)  # [H, seen, D]
        v_fp16 = self._dequant_to_fp16(v_all)  # [H, seen, D]

        far_len = max(0, seen - self.cfg.local_window)
        self.local_start_abs = far_len

        # Seed Local 1K ring buffer with chronological [far_len .. seen)
        loc_len = seen - far_len
        if loc_len > 0:
            start_idx = far_len % self.local_cap
            first = min(loc_len, self.local_cap - start_idx)
            self.local_k[:, start_idx : start_idx + first, :].copy_(
                k_fp16[:, far_len : far_len + first, :]
            )
            self.local_v[:, start_idx : start_idx + first, :].copy_(
                v_fp16[:, far_len : far_len + first, :]
            )
            tail = loc_len - first
            if tail > 0:
                self.local_k[:, :tail, :].copy_(k_fp16[:, far_len + first : seen, :])
                self.local_v[:, :tail, :].copy_(v_fp16[:, far_len + first : seen, :])

        if far_len == 0:
            self._alloc_cluster_storage(max(64, self.cfg.lru_slots))
            self.stats["build_ms"] = (perf_counter() - t0) * 1000.0
            return

        k_far = k_fp16[:, :far_len, :]  # [H, N, D]
        v_far = v_fp16[:, :far_len, :]  # [H, N, D]
        k_far_q8 = k_all[0, :, :far_len, :].contiguous() if (self.host_is_q8 and k_all.dtype == torch.uint8) else None
        v_far_q8 = v_all[0, :, :far_len, :].contiguous() if (self.host_is_q8 and v_all.dtype == torch.uint8) else None
        self._build_initial_clusters(k_far, v_far, k_far_q8=k_far_q8, v_far_q8=v_far_q8)
        torch.cuda.synchronize()
        self.stats["build_ms"] = (perf_counter() - t0) * 1000.0

    def build_from_host_prefill(self, hl) -> None:
        """Build Local 1K + clusters directly from HostStreamLayerKV in O(1) GPU VRAM (up to 256K+)."""
        t0 = perf_counter()
        seen = hl.seen
        self.seen = seen
        far_len = max(0, seen - self.cfg.local_window)
        # Ensure exact boundary: host holds [0 .. far_len), near holds [far_len .. seen)
        hl.evict_to_host(keep=seen - far_len)
        self.local_start_abs = far_len

        # 1. Dequantize Near window (<= 1,024 tokens) directly into VRAM Local ring
        loc_len = hl.near_len
        if loc_len > 0:
            near_k_fp16 = self._dequant_to_fp16(hl.near_k[:, :, :loc_len, :])
            near_v_fp16 = self._dequant_to_fp16(hl.near_v[:, :, :loc_len, :])
            start_idx = far_len % self.local_cap
            first = min(loc_len, self.local_cap - start_idx)
            self.local_k[:, start_idx : start_idx + first, :].copy_(near_k_fp16[:, :first, :])
            self.local_v[:, start_idx : start_idx + first, :].copy_(near_v_fp16[:, :first, :])
            tail = loc_len - first
            if tail > 0:
                self.local_k[:, :tail, :].copy_(near_k_fp16[:, first:, :])
                self.local_v[:, :tail, :].copy_(near_v_fp16[:, first:, :])

        if far_len == 0:
            self._alloc_cluster_storage(max(64, self.cfg.lru_slots))
            hl.release_all()
            self.stats["build_ms"] = (perf_counter() - t0) * 1000.0
            return

        h, d, bmax = self.kv_heads, self.head_dim, self.cfg.max_cluster_size
        # For <= 16K far tokens, full GPU K-means fits in ~34 MiB scratch and runs exact splits
        if far_len <= 16384:
            k_far_q8 = hl.host_k[:, :, :far_len, :].to(self.device)
            v_far_q8 = hl.host_v[:, :, :far_len, :].to(self.device)
            k_far = self._dequant_to_fp16(k_far_q8)
            v_far = self._dequant_to_fp16(v_far_q8)
            self._build_initial_clusters(
                k_far, v_far, k_far_q8=k_far_q8[0] if self.host_is_q8 else None,
                v_far_q8=v_far_q8[0] if self.host_is_q8 else None,
            )
            hl.release_all()
            torch.cuda.synchronize()
            self.stats["build_ms"] = (perf_counter() - t0) * 1000.0
            return

        # Streaming O(1)-VRAM GPU K-means for 32K..256K+:
        # 1. Stratified 16K subsample on GPU to fit initial centroids (C <= max_clusters)
        c_target = max(
            1,
            min(
                self.cfg.max_clusters,
                (far_len + self.cfg.target_cluster_size - 1) // self.cfg.target_cluster_size,
            ),
        )
        n_sub = min(far_len, 16384)
        sub_idx = torch.linspace(0, far_len - 1, steps=n_sub).long()
        k_sub_q8 = hl.host_k[:, :, sub_idx, :].contiguous().to(self.device)
        k_sub = self._dequant_to_fp16(k_sub_q8)  # [H, n_sub, D]
        del k_sub_q8
        sub_assign = self._kmeans_batched(k_sub, c_target)
        # Compute centroids [H, c_target, D] fp32 from subsample
        centroids = torch.zeros((h, c_target, d), dtype=torch.float32, device=self.device)
        sub_cnt = torch.zeros((h, c_target), dtype=torch.float32, device=self.device)
        centroids.scatter_add_(1, sub_assign.unsqueeze(-1).expand(h, n_sub, d), k_sub.float())
        sub_cnt.scatter_add_(1, sub_assign, torch.ones((h, n_sub), dtype=torch.float32, device=self.device))
        centroids = centroids / sub_cnt.clamp(min=1.0).unsqueeze(-1)
        c_norm2 = (centroids * centroids).sum(dim=-1).unsqueeze(1)  # [H, 1, C]
        del k_sub, sub_assign, sub_cnt

        # 2. Stream ALL far_len Q8_0 tokens in bounded-VRAM chunks through GPU -> exact assignments & sums!
        assign_cpu = torch.empty((h, far_len), dtype=torch.int32)
        dist2_cpu = torch.empty((h, far_len), dtype=torch.float32)
        k_sum = torch.zeros((h, c_target, d), dtype=torch.float32, device=self.device)
        v_sum = torch.zeros((h, c_target, d), dtype=torch.float32, device=self.device)
        rad_sum = torch.zeros((h, c_target), dtype=torch.float32, device=self.device)
        cnt_gpu = torch.zeros((h, c_target), dtype=torch.int32, device=self.device)
        # Keep [H, chunk, c_target] fp32 <= 32 MiB even at c_target=4096 (256K context!)
        chunk = max(256, min(4096, (8 * 1024 * 1024) // (h * max(1, c_target))))
        for s in range(0, far_len, chunk):
            e = min(far_len, s + chunk)
            cnt_c = e - s
            kq_g = hl.host_k[:, :, s:e, :].contiguous().to(self.device)
            vq_g = hl.host_v[:, :, s:e, :].contiguous().to(self.device)
            kf = self._dequant_to_fp16(kq_g).float()
            vf = self._dequant_to_fp16(vq_g).float()
            del kq_g, vq_g
            k_n2 = (kf * kf).sum(dim=-1, keepdim=True)
            d2 = torch.bmm(kf, centroids.transpose(1, 2))
            d2.mul_(-2.0).add_(c_norm2).add_(k_n2).clamp_(min=0.0)
            min_d2, best_c = d2.min(dim=-1)  # [H, cnt_c]
            del d2, k_n2
            assign_cpu[:, s:e].copy_(best_c.to(torch.int32).cpu())
            dist2_cpu[:, s:e].copy_(min_d2.cpu())
            idx_exp = best_c.unsqueeze(-1).expand(h, cnt_c, d)
            k_sum.scatter_add_(1, idx_exp, kf)
            v_sum.scatter_add_(1, idx_exp, vf)
            rad_sum.scatter_add_(1, best_c, min_d2)
            cnt_gpu.scatter_add_(1, best_c, torch.ones((h, cnt_c), dtype=torch.int32, device=self.device))
            del kf, vf

        # 3. Split any oversized clusters (> bmax) when headroom < max_clusters exists,
        # so unique outlier tokens (e.g., NIAH needles) are preserved losslessly up to 256K!
        head_groups: list[list[torch.Tensor]] = []
        max_c = c_target
        c_limit = self.cfg.max_clusters
        for head in range(h):
            a_h = assign_cpu[head]
            d2_h = dist2_cpu[head]
            order = torch.argsort(a_h)
            cnt_list = cnt_gpu[head].cpu().tolist()
            groups: list[torch.Tensor] = []
            cursor = 0
            for nc in cnt_list:
                if nc > 0:
                    groups.append(order[cursor : cursor + nc])
                    cursor += nc
            # Split oversized groups by radial distance (core vs outlier shell) until <= bmax or c_limit
            idx_g = 0
            while idx_g < len(groups) and len(groups) < c_limit:
                g_ids = groups[idx_g]
                if g_ids.numel() <= bmax:
                    idx_g += 1
                    continue
                sub_ord = torch.argsort(d2_h[g_ids])
                half = g_ids.numel() // 2
                groups[idx_g] = g_ids[sub_ord[:half]]
                groups.append(g_ids[sub_ord[half:]])
                self.stats["splits"] += 1
            head_groups.append(groups)
            max_c = max(max_c, len(groups))

        c_cap = min(c_limit, max(max_c + 256, 512, self.cfg.lru_slots))
        c_cap = max(c_cap, max_c)
        self._alloc_cluster_storage(c_cap)

        # 4. Pack exact Q8_0 slabs into Host RAM and compute exact centroids/counts/radii on GPU
        for head in range(h):
            groups = head_groups[head]
            c_h = len(groups)
            self.c_active[head] = c_h
            kh_h = hl.host_k[0, head]
            vh_h = hl.host_v[0, head]
            d2_h = dist2_cpu[head]
            # Fast path when no splits occurred on this head: reuse GPU-accumulated sums directly!
            if c_h == c_target and all(cnt_gpu[head, ci].item() > 0 for ci in range(c_target)):
                denom = cnt_gpu[head].float().clamp(min=1.0).unsqueeze(-1)
                self.k_centroid[head, :c_h].copy_((k_sum[head] / denom).half())
                self.v_centroid[head, :c_h].copy_((v_sum[head] / denom).half())
                self.counts[head, :c_h].copy_(cnt_gpu[head])
                self.log_counts[head, :c_h].copy_(torch.log(cnt_gpu[head].float().clamp(min=1.0)))
                self.radii[head, :c_h].copy_(torch.sqrt(rad_sum[head] / cnt_gpu[head].float().clamp(min=1.0)))
                for cid, tok_ids in enumerate(groups):
                    nc = tok_ids.numel()
                    if nc > bmax:
                        sub_ord = torch.argsort(d2_h[tok_ids])
                        half_b = bmax // 2
                        tok_ids = torch.cat([tok_ids[sub_ord[:half_b]], tok_ids[sub_ord[-(bmax - half_b) :]]])
                    keep = tok_ids.numel()
                    self.host_k[head, cid, :keep].copy_(kh_h[tok_ids])
                    self.host_v[head, cid, :keep].copy_(vh_h[tok_ids])
                    self.counts_cpu[head][cid] = keep
            else:
                # Recompute exact per-cluster centroids/radii from packed slabs (O(1) VRAM batched dequant!)
                cnt_arr = torch.empty((c_h,), dtype=torch.int32)
                for cid, tok_ids in enumerate(groups):
                    nc = tok_ids.numel()
                    cnt_arr[cid] = nc
                    if nc > bmax:
                        # Preserve BOTH core tokens and outlier tokens (e.g. needles!)
                        sub_ord = torch.argsort(d2_h[tok_ids])
                        half_b = bmax // 2
                        tok_ids = torch.cat([tok_ids[sub_ord[:half_b]], tok_ids[sub_ord[-(bmax - half_b) :]]])
                    keep = tok_ids.numel()
                    self.host_k[head, cid, :keep].copy_(kh_h[tok_ids])
                    self.host_v[head, cid, :keep].copy_(vh_h[tok_ids])
                    self.counts_cpu[head][cid] = keep
                self.counts[head, :c_h].copy_(cnt_arr.to(self.device))
                self.log_counts[head, :c_h].copy_(torch.log(cnt_arr.float().clamp(min=1.0)).to(self.device))
                # Batch dequantize packed slabs on GPU in 256-cluster chunks to compute exact centroids
                c_blk = 256
                for cs in range(0, c_h, c_blk):
                    ce = min(c_h, cs + c_blk)
                    nb = ce - cs
                    hk_b = self.host_k[head, cs:ce].to(self.device)  # [nb, bmax, 136]
                    hv_b = self.host_v[head, cs:ce].to(self.device)
                    kf_b = self._dequant_q8_rows_gpu(hk_b.view(nb * bmax, self.q8_row_bytes)).view(
                        nb, bmax, d
                    ).float()
                    vf_b = self._dequant_q8_rows_gpu(hv_b.view(nb * bmax, self.q8_row_bytes)).view(
                        nb, bmax, d
                    ).float()
                    lens = torch.tensor(self.counts_cpu[head][cs:ce], dtype=torch.int32, device=self.device)
                    mask = (torch.arange(bmax, device=self.device)[None, :] < lens[:, None]).float()
                    den = lens.float().clamp(min=1.0).unsqueeze(-1)
                    km = (kf_b * mask.unsqueeze(-1)).sum(dim=1) / den
                    vm = (vf_b * mask.unsqueeze(-1)).sum(dim=1) / den
                    rad = torch.sqrt((((kf_b - km.unsqueeze(1)) ** 2).sum(dim=-1) * mask).sum(dim=1) / den.squeeze(-1))
                    self.k_centroid[head, cs:ce].copy_(km.half())
                    self.v_centroid[head, cs:ce].copy_(vm.half())
                    self.radii[head, cs:ce].copy_(rad)

        # Free prefill host archive immediately so Host RAM stays minimal!
        hl.release_all()
        if self._fast_layer is not None:
            self._fast_layer.set_counts_2d(self.counts_cpu)
        torch.cuda.synchronize()
        self.stats["build_ms"] = (perf_counter() - t0) * 1000.0

    def _alloc_cluster_storage(self, c_cap: int) -> None:
        h, d, bmax = self.kv_heads, self.head_dim, self.cfg.max_cluster_size
        self.c_cap = c_cap
        self.k_centroid = torch.zeros((h, c_cap, d), dtype=torch.float16, device=self.device)
        self.v_centroid = torch.zeros((h, c_cap, d), dtype=torch.float16, device=self.device)
        self.counts = torch.zeros((h, c_cap), dtype=torch.int32, device=self.device)
        self.log_counts = torch.full((h, c_cap), float("-inf"), dtype=torch.float32, device=self.device)
        self.radii = torch.zeros((h, c_cap), dtype=torch.float32, device=self.device)
        self.counts_cpu = [[0] * c_cap for _ in range(h)]
        # Pinned Host RAM backing store for fast batched H2D DMA on cache misses
        if self.host_is_q8:
            self.host_k = torch.zeros((h, c_cap, bmax, self.q8_row_bytes), dtype=torch.uint8, pin_memory=True)
            self.host_v = torch.zeros((h, c_cap, bmax, self.q8_row_bytes), dtype=torch.uint8, pin_memory=True)
        else:
            self.host_k = torch.zeros((h, c_cap, bmax, d), dtype=torch.float16, pin_memory=True)
            self.host_v = torch.zeros((h, c_cap, bmax, d), dtype=torch.float16, pin_memory=True)
        self.c_active = [0] * h
        for head in range(h):
            self.cid_to_slot[head].clear()
            self.slot_to_cid[head] = [-1] * self.lru_slots
            self.slot_last_used[head] = [-1] * self.lru_slots
        if self._fast_layer is not None:
            self._fast_layer.reset()

    def _kmeans_batched(self, k_far: torch.Tensor, c_init: int) -> torch.Tensor:
        """Vectorized Euclidean K-means across all KV heads simultaneously. Returns assign [H, N]."""
        h, n, d = k_far.shape
        device = k_far.device
        seed_idx = torch.linspace(0, n - 1, steps=c_init, device=device).long()
        centroids = k_far[:, seed_idx, :].float().clone()  # [H, C, D]
        k_f32 = k_far.float()
        assign = torch.zeros((h, n), dtype=torch.long, device=device)

        # Bound [H, chunk, c_init] fp32 scratch to <= 32 MiB even at c_init=4096!
        chunk = max(256, min(4096, (8 * 1024 * 1024) // (h * max(1, c_init))))
        for _ in range(self.cfg.kmeans_iters):
            c_norm2 = (centroids * centroids).sum(dim=-1).unsqueeze(1)  # [H, 1, C]
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                dist2 = torch.bmm(k_f32[:, s:e, :], centroids.transpose(1, 2))
                dist2.mul_(-2.0).add_(c_norm2)
                assign[:, s:e] = dist2.argmin(dim=-1)
                del dist2

            new_c = torch.zeros_like(centroids)
            cnt = torch.zeros((h, c_init), dtype=torch.float32, device=device)
            ones = torch.ones((h, n), dtype=torch.float32, device=device)
            idx_exp = assign.unsqueeze(-1).expand(h, n, d)
            new_c.scatter_add_(1, idx_exp, k_f32)
            cnt.scatter_add_(1, assign, ones)
            empty = cnt < 0.5
            if empty.any():
                for head in range(h):
                    empties = torch.nonzero(empty[head], as_tuple=False).flatten()
                    if empties.numel() == 0:
                        continue
                    cur_c = new_c[head] / cnt[head].clamp(min=1.0).unsqueeze(-1)
                    err = ((k_f32[head] - cur_c[assign[head]]) ** 2).sum(dim=-1)
                    top_pts = torch.topk(err, k=min(empties.numel(), n)).indices
                    for j, cid in enumerate(empties.tolist()):
                        new_c[head, cid] = k_f32[head, top_pts[j % top_pts.numel()]]
                        cnt[head, cid] = 1.0
            centroids = new_c / cnt.clamp(min=1.0).unsqueeze(-1)
        return assign

    def _split_oversized_head(
        self, k_h: torch.Tensor, assign_h: torch.Tensor, c_cur: int
    ) -> tuple[torch.Tensor, int]:
        """Split any cluster with count > B_max via fast local 2-means until <= B_max or C_max."""
        bmax = self.cfg.max_cluster_size
        c_max = self.cfg.max_clusters
        k_f = k_h.float()
        assign = assign_h.clone()
        while c_cur < c_max:
            counts = torch.bincount(assign, minlength=c_cur)
            over = torch.nonzero(counts > bmax, as_tuple=False).flatten().tolist()
            if not over:
                break
            progressed = False
            for cid in over:
                if c_cur >= c_max:
                    break
                pts = torch.nonzero(assign == cid, as_tuple=False).flatten()
                m = pts.numel()
                if m <= bmax:
                    continue
                sub = k_f[pts]
                mean = sub.mean(dim=0, keepdim=True)
                p0_i = int(((sub - mean) ** 2).sum(dim=-1).argmax().item())
                c0 = sub[p0_i]
                p1_i = int(((sub - c0) ** 2).sum(dim=-1).argmax().item())
                c1 = sub[p1_i]
                for _ in range(3):
                    d0 = ((sub - c0) ** 2).sum(dim=-1)
                    d1 = ((sub - c1) ** 2).sum(dim=-1)
                    side = d1 < d0
                    n1 = int(side.sum().item())
                    if n1 == 0 or n1 == m:
                        side = torch.arange(m, device=sub.device) >= (m // 2)
                        break
                    c0 = sub[~side].mean(dim=0)
                    c1 = sub[side].mean(dim=0)
                if int(side.sum().item()) == 0 or int(side.sum().item()) == m:
                    side = torch.arange(m, device=sub.device) >= (m // 2)
                assign[pts[side]] = c_cur
                c_cur += 1
                self.stats["splits"] += 1
                progressed = True
            if not progressed:
                break
        return assign, c_cur

    def _build_initial_clusters(
        self,
        k_far: torch.Tensor,
        v_far: torch.Tensor,
        *,
        k_far_q8: torch.Tensor | None = None,
        v_far_q8: torch.Tensor | None = None,
    ) -> None:
        h, n, d = k_far.shape
        bmax = self.cfg.max_cluster_size
        c_init = max(
            1,
            min(
                self.cfg.max_clusters,
                (n + self.cfg.target_cluster_size - 1) // self.cfg.target_cluster_size,
            ),
        )
        assign = self._kmeans_batched(k_far, c_init)

        head_assigns: list[torch.Tensor] = []
        head_c: list[int] = []
        for head in range(h):
            a_h, c_h = self._split_oversized_head(k_far[head], assign[head], c_init)
            head_assigns.append(a_h)
            head_c.append(c_h)

        max_c = max(head_c)
        c_cap = min(self.cfg.max_clusters, max(max_c + 256, 512, self.cfg.lru_slots))
        c_cap = max(c_cap, max_c)
        self._alloc_cluster_storage(c_cap)

        # Copy exact host backing data (Q8_0 directly when available -> 2x faster D2H & 2x less RAM!)
        if self.host_is_q8:
            if k_far_q8 is not None and v_far_q8 is not None:
                k_src_cpu = k_far_q8.cpu()
                v_src_cpu = v_far_q8.cpu()
            else:
                k_src_cpu = torch.stack(
                    [self._quantize_fp_to_q8_cpu(k_far[head]) for head in range(h)], dim=0
                )
                v_src_cpu = torch.stack(
                    [self._quantize_fp_to_q8_cpu(v_far[head]) for head in range(h)], dim=0
                )
        else:
            k_src_cpu = k_far.cpu()
            v_src_cpu = v_far.cpu()

        for head in range(h):
            a_h = head_assigns[head]
            c_h = head_c[head]
            self.c_active[head] = c_h
            k_f = k_far[head].float()
            v_f = v_far[head].float()
            cnt = torch.bincount(a_h, minlength=c_h).to(torch.int32)
            k_sum = torch.zeros((c_h, d), dtype=torch.float32, device=self.device)
            v_sum = torch.zeros((c_h, d), dtype=torch.float32, device=self.device)
            k_sum.index_add_(0, a_h, k_f)
            v_sum.index_add_(0, a_h, v_f)
            denom = cnt.float().clamp(min=1.0).unsqueeze(-1)
            k_mean = k_sum / denom
            v_mean = v_sum / denom
            diff2 = ((k_f - k_mean[a_h]) ** 2).sum(dim=-1)
            rad_sum = torch.zeros((c_h,), dtype=torch.float32, device=self.device)
            rad_sum.index_add_(0, a_h, diff2)
            rms_rad = torch.sqrt(rad_sum / cnt.float().clamp(min=1.0))

            self.k_centroid[head, :c_h].copy_(k_mean.half())
            self.v_centroid[head, :c_h].copy_(v_mean.half())
            self.counts[head, :c_h].copy_(cnt)
            log_c = torch.where(
                cnt > 0,
                torch.log(cnt.float().clamp(min=1.0)),
                torch.full_like(cnt, float("-inf"), dtype=torch.float32),
            )
            self.log_counts[head, :c_h].copy_(log_c)
            self.radii[head, :c_h].copy_(rms_rad)

            order = torch.argsort(a_h).cpu()
            cnt_list = cnt.cpu().tolist()
            self.counts_cpu[head][:c_h] = cnt_list
            kh_sorted = k_src_cpu[head, order]
            vh_sorted = v_src_cpu[head, order]
            cursor = 0
            for cid, nc in enumerate(cnt_list):
                if nc == 0:
                    continue
                keep = min(nc, bmax)
                self.host_k[head, cid, :keep].copy_(kh_sorted[cursor : cursor + keep])
                self.host_v[head, cid, :keep].copy_(vh_sorted[cursor : cursor + keep])
                if nc > bmax:
                    self.counts_cpu[head][cid] = keep
                cursor += nc
        if self._fast_layer is not None:
            self._fast_layer.set_counts_2d(self.counts_cpu)

    def _merge_closest_cold_pair(self, head: int) -> int:
        """Merge the two closest cold clusters (not in VRAM LRU) to free a cluster ID."""
        c_h = self.c_active[head]
        fl = self._fast_layer
        if fl is not None:
            cold_ids = [
                c for c in range(c_h) if self.counts_cpu[head][c] > 0 and fl.get_slot(head, c) < 0
            ]
        else:
            hot_set = set(self.cid_to_slot[head].keys())
            cold_ids = [c for c in range(c_h) if c not in hot_set and self.counts_cpu[head][c] > 0]
        if len(cold_ids) < 2:
            cold_ids = [c for c in range(c_h) if self.counts_cpu[head][c] > 0]
        if len(cold_ids) < 2:
            return c_h - 1
        cid_t = torch.tensor(cold_ids, device=self.device, dtype=torch.long)
        mu = self.k_centroid[head, cid_t].float()
        mu_n = mu / mu.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = torch.nan_to_num(mu_n @ mu_n.T, nan=-2.0, posinf=-2.0, neginf=-2.0)
        sim.fill_diagonal_(-2.0)
        flat = int(sim.argmax().item())
        i_a, i_b = divmod(flat, len(cold_ids))
        if i_a == i_b:
            i_a, i_b = 0, 1
        ca, cb = cold_ids[i_a], cold_ids[i_b]
        na = int(self.counts[head, ca].item())
        nb = int(self.counts[head, cb].item())
        nab = max(1, na + nb)
        self.k_centroid[head, ca] = (
            (na * self.k_centroid[head, ca].float() + nb * self.k_centroid[head, cb].float()) / nab
        ).half()
        self.v_centroid[head, ca] = (
            (na * self.v_centroid[head, ca].float() + nb * self.v_centroid[head, cb].float()) / nab
        ).half()
        self.counts[head, ca] = nab
        self.log_counts[head, ca] = math.log(float(nab))
        sa = self.counts_cpu[head][ca]
        sb = self.counts_cpu[head][cb]
        room = self.cfg.max_cluster_size - sa
        if room > 0 and sb > 0:
            take = min(room, sb)
            self.host_k[head, ca, sa : sa + take].copy_(self.host_k[head, cb, :take])
            self.host_v[head, ca, sa : sa + take].copy_(self.host_v[head, cb, :take])
            self.counts_cpu[head][ca] = sa + take
            if fl is not None:
                fl.set_count(head, ca, sa + take)
                fl.invalidate_cid(head, ca)
        self.counts[head, cb] = 0
        self.log_counts[head, cb] = float("-inf")
        self.radii[head, cb] = 0.0
        self.counts_cpu[head][cb] = 0
        if fl is not None:
            fl.set_count(head, cb, 0)
            fl.invalidate_cid(head, cb)
        if cb in self.cid_to_slot[head]:
            slot = self.cid_to_slot[head].pop(cb)
            self.slot_to_cid[head][slot] = -1
            self.slot_last_used[head][slot] = -1
        self.stats["merges"] += 1
        return cb

    def _evict_local_batch(self, start_abs: int, count: int) -> None:
        """Vectorized eviction of `count` committed tokens from Local ring into far clusters.

        Does ONE batched GPU matmul + ONE batched Q8 quantize across all 8 heads and `count` tokens
        (eliminating thousands of per-token GPU->CPU .item() syncs).
        """
        if count <= 0:
            return
        h = self.kv_heads
        d = self.head_dim
        bmax = self.cfg.max_cluster_size

        # 1. Gather [H, count, D] FP16 slice from Local ring
        ring_s = start_abs % self.local_cap
        if ring_s + count <= self.local_cap:
            k_blk = self.local_k[:, ring_s : ring_s + count, :].contiguous()
            v_blk = self.local_v[:, ring_s : ring_s + count, :].contiguous()
        else:
            first = self.local_cap - ring_s
            tail = count - first
            k_blk = torch.cat([self.local_k[:, ring_s:, :], self.local_k[:, :tail, :]], dim=1).contiguous()
            v_blk = torch.cat([self.local_v[:, ring_s:, :], self.local_v[:, :tail, :]], dim=1).contiguous()

        # 2. Quantize all [H, count] K/V in 2 single kernel launches + 2 D2H copies
        if self.host_is_q8:
            k_host = self._quantize_fp_to_q8_cpu(k_blk.view(h * count, d)).view(h, count, self.q8_row_bytes)
            v_host = self._quantize_fp_to_q8_cpu(v_blk.view(h * count, d)).view(h, count, self.q8_row_bytes)
        else:
            k_host = k_blk.cpu()
            v_host = v_blk.cpu()

        # 3. Vectorized nearest-centroid + cosine similarity across all [H, count] in ONE bmm!
        c_max_active = max(self.c_active)
        if c_max_active == 0:
            for t in range(count):
                for head in range(h):
                    if self.c_active[head] == 0:
                        self.c_active[head] = 1
                        self._place_single_token_cluster(
                            head, 0, k_blk[head, t], v_blk[head, t], k_host[head, t], v_host[head, t]
                        )
                        self.stats["online_inserts"] += 1
            return

        kf = k_blk.float()  # [H, count, D]
        kc = self.k_centroid[:, :c_max_active, :].float()  # [H, C, D]
        dots = torch.bmm(kf, kc.transpose(1, 2))  # [H, count, C]
        k_n2 = (kf * kf).sum(dim=-1, keepdim=True)  # [H, count, 1]
        c_n2 = (kc * kc).sum(dim=-1).unsqueeze(1)  # [H, 1, C]
        dist2 = k_n2 + c_n2 - 2.0 * dots
        empty_m = (self.counts[:, :c_max_active] == 0).unsqueeze(1)
        dist2 = dist2.masked_fill(empty_m, float("inf"))
        best_cid = dist2.argmin(dim=-1)  # [H, count]
        best_dot = dots.gather(-1, best_cid.unsqueeze(-1)).squeeze(-1)
        best_cn2 = c_n2.squeeze(1).gather(-1, best_cid)
        best_cos = best_dot / (k_n2.squeeze(-1).clamp(min=1e-12) * best_cn2.clamp(min=1e-12)).sqrt()

        # Single D2H sync for all H * count assignments & cosines!
        cids_cpu = best_cid.tolist()
        coss_cpu = best_cos.tolist()
        counts_all = self.counts[:, :c_max_active].tolist()

        # Track batched normal-append updates per (head, cid) so GPU centroid updates run once per touched cluster
        vf = v_blk.float()
        touched_heads: list[dict[int, list[int]]] = [{} for _ in range(h)]
        vram_sync: list[tuple[int, int, int, int, int]] = []  # (head, cid, slot, slab_pos, tok_t)
        split_set: set[tuple[int, int]] = set()
        fl = self._fast_layer
        hk_np = self.host_k.numpy()
        hv_np = self.host_v.numpy()
        kh_np = k_host.numpy()
        vh_np = v_host.numpy()

        for head in range(h):
            cnts_slab = self.counts_cpu[head]
            cnts_tot = counts_all[head]
            c2s = self.cid_to_slot[head]
            for t in range(count):
                cid = cids_cpu[head][t]
                cos = coss_cpu[head][t]
                cur_slab = cnts_slab[cid]
                need_new = (cos < self.cfg.novelty_cos_threshold) or (cur_slab >= bmax)
                if not need_new:
                    hk_np[head, cid, cur_slab] = kh_np[head, t]
                    hv_np[head, cid, cur_slab] = vh_np[head, t]
                    new_cnt = cur_slab + 1
                    cnts_slab[cid] = new_cnt
                    if fl is not None:
                        fl.set_count(head, cid, new_cnt)
                        slot = fl.get_slot(head, cid)
                        if slot >= 0:
                            vram_sync.append((head, cid, slot, cur_slab, t))
                    else:
                        slot = c2s.get(cid)
                        if slot is not None:
                            vram_sync.append((head, cid, slot, cur_slab, t))
                    touched_heads[head].setdefault(cid, []).append(t)
                    self.stats["online_inserts"] += 1
                else:
                    # Flush any pending centroid updates for this cid before splitting it
                    if cid in touched_heads[head]:
                        self._flush_head_centroid_updates(
                            head, {cid: touched_heads[head].pop(cid)}, kf[head], vf[head], cnts_tot
                        )
                    c_h = self.c_active[head]
                    new_cid = -1
                    if c_h < self.c_cap:
                        new_cid = c_h
                        self.c_active[head] = c_h + 1
                        if len(cnts_tot) <= new_cid:
                            cnts_tot.extend([0] * (new_cid + 1 - len(cnts_tot)))
                    else:
                        empties = [c for c in range(c_h) if cnts_slab[c] == 0]
                        if empties:
                            new_cid = empties[0]
                        elif c_h < self.cfg.max_clusters:
                            grow_by = max(256, self.c_cap // 2)
                            self._grow_storage(min(self.cfg.max_clusters, self.c_cap + grow_by))
                            hk_np = self.host_k.numpy()
                            hv_np = self.host_v.numpy()
                            new_cid = c_h
                            self.c_active[head] = c_h + 1
                            if len(cnts_tot) <= new_cid:
                                cnts_tot.extend([0] * (new_cid + 1 - len(cnts_tot)))
                        else:
                            new_cid = self._merge_closest_cold_pair(head)
                    if cur_slab >= bmax and cos >= self.cfg.novelty_cos_threshold:
                        self._split_online_cluster(
                            head, cid, new_cid, k_blk[head, t], v_blk[head, t], k_host[head, t], v_host[head, t]
                        )
                        cnts_tot[cid] = cnts_slab[cid]
                        cnts_tot[new_cid] = cnts_slab[new_cid]
                        split_set.add((head, cid))
                    else:
                        self._place_single_token_cluster(
                            head, new_cid, k_blk[head, t], v_blk[head, t], k_host[head, t], v_host[head, t]
                        )
                        cnts_tot[new_cid] = 1
                    self.stats["online_inserts"] += 1

        # 4. Flush all remaining normal centroid updates in bulk (zero .item() syncs!)
        for head in range(h):
            if touched_heads[head]:
                self._flush_head_centroid_updates(
                    head, touched_heads[head], kf[head], vf[head], counts_all[head]
                )
        for head, cid, slot, slab_pos, tok_t in vram_sync:
            if (head, cid) in split_set:
                continue
            still_hot = (
                fl.get_slot(head, cid) == slot
                if fl is not None
                else self.cid_to_slot[head].get(cid) == slot
            )
            if still_hot:
                self.vram_k[head, slot, slab_pos].copy_(k_blk[head, tok_t])
                self.vram_v[head, slot, slab_pos].copy_(v_blk[head, tok_t])

    def _flush_head_centroid_updates(
        self,
        head: int,
        cid_to_ts: dict[int, list[int]],
        kf_h: torch.Tensor,
        vf_h: torch.Tensor,
        cnts_tot: list[int],
    ) -> None:
        """Vectorized GPU centroid/count/log_count update for all touched clusters in one head."""
        cids = list(cid_to_ts.keys())
        cid_t = torch.tensor(cids, dtype=torch.long, device=self.device)
        n_old_list = [cnts_tot[c] for c in cids]
        n_add_list = [len(cid_to_ts[c]) for c in cids]
        n_new_list = [o + a for o, a in zip(n_old_list, n_add_list, strict=True)]
        for c, nn in zip(cids, n_new_list, strict=True):
            cnts_tot[c] = nn

        # Sum incoming k/v per touched cluster on GPU
        flat_ts = []
        flat_grp = []
        for g_i, c in enumerate(cids):
            for t in cid_to_ts[c]:
                flat_ts.append(t)
                flat_grp.append(g_i)
        ts_t = torch.tensor(flat_ts, dtype=torch.long, device=self.device)
        grp_t = torch.tensor(flat_grp, dtype=torch.long, device=self.device)
        k_add = torch.zeros((len(cids), self.head_dim), dtype=torch.float32, device=self.device)
        v_add = torch.zeros_like(k_add)
        k_add.index_add_(0, grp_t, kf_h[ts_t])
        v_add.index_add_(0, grp_t, vf_h[ts_t])

        n_old_t = torch.tensor(n_old_list, dtype=torch.float32, device=self.device).unsqueeze(-1)
        n_new_t = torch.tensor(n_new_list, dtype=torch.float32, device=self.device)
        new_kc = (self.k_centroid[head, cid_t].float() * n_old_t + k_add) / n_new_t.unsqueeze(-1)
        new_vc = (self.v_centroid[head, cid_t].float() * n_old_t + v_add) / n_new_t.unsqueeze(-1)
        self.k_centroid[head, cid_t] = new_kc.half()
        self.v_centroid[head, cid_t] = new_vc.half()
        self.counts[head, cid_t] = n_new_t.to(torch.int32)
        self.log_counts[head, cid_t] = torch.log(n_new_t)

    def _place_single_token_cluster(
        self, head: int, cid: int, k_gpu: torch.Tensor, v_gpu: torch.Tensor, k_host: torch.Tensor, v_host: torch.Tensor
    ) -> None:
        self.k_centroid[head, cid].copy_(k_gpu)
        self.v_centroid[head, cid].copy_(v_gpu)
        self.counts[head, cid] = 1
        self.log_counts[head, cid] = 0.0
        self.radii[head, cid] = 0.0
        self.host_k[head, cid, 0].copy_(k_host)
        self.host_v[head, cid, 0].copy_(v_host)
        self.counts_cpu[head][cid] = 1
        if self._fast_layer is not None:
            self._fast_layer.set_count(head, cid, 1)
            self._fast_layer.invalidate_cid(head, cid)
        if cid in self.cid_to_slot[head]:
            slot = self.cid_to_slot[head].pop(cid)
            self.slot_to_cid[head][slot] = -1
            self.slot_last_used[head][slot] = -1

    def _split_online_cluster(
        self,
        head: int,
        cid: int,
        new_cid: int,
        k_new_gpu: torch.Tensor,
        v_new_gpu: torch.Tensor,
        k_new_host: torch.Tensor,
        v_new_host: torch.Tensor,
    ) -> None:
        n_slab = self.counts_cpu[head][cid]
        if self.host_is_q8:
            old_k_fp16 = self._dequant_q8_rows_gpu(self.host_k[head, cid, :n_slab].to(self.device))
            old_v_fp16 = self._dequant_q8_rows_gpu(self.host_v[head, cid, :n_slab].to(self.device))
            ks = torch.cat([old_k_fp16, k_new_gpu.unsqueeze(0)], dim=0).float()
            vs = torch.cat([old_v_fp16, v_new_gpu.unsqueeze(0)], dim=0).float()
            raw_k = torch.cat([self.host_k[head, cid, :n_slab], k_new_host.unsqueeze(0)], dim=0)
            raw_v = torch.cat([self.host_v[head, cid, :n_slab], v_new_host.unsqueeze(0)], dim=0)
        else:
            raw_k = torch.cat([self.host_k[head, cid, :n_slab], k_new_host.unsqueeze(0)], dim=0)
            raw_v = torch.cat([self.host_v[head, cid, :n_slab], v_new_host.unsqueeze(0)], dim=0)
            ks = raw_k.float().to(self.device)
            vs = raw_v.float().to(self.device)
        m = ks.shape[0]
        mean = ks.mean(dim=0, keepdim=True)
        c0 = ks[int(((ks - mean) ** 2).sum(dim=-1).argmax().item())]
        c1 = ks[int(((ks - c0) ** 2).sum(dim=-1).argmax().item())]
        for _ in range(3):
            side = ((ks - c1) ** 2).sum(dim=-1) < ((ks - c0) ** 2).sum(dim=-1)
            n1 = int(side.sum().item())
            if n1 == 0 or n1 == m:
                side = torch.arange(m, device=self.device) >= (m // 2)
                break
            c0 = ks[~side].mean(dim=0)
            c1 = ks[side].mean(dim=0)
        if int(side.sum().item()) == 0 or int(side.sum().item()) == m:
            side = torch.arange(m, device=self.device) >= (m // 2)
        side_cpu = side.cpu()
        fl = self._fast_layer
        for target_cid, mask_gpu, mask_cpu in ((cid, ~side, ~side_cpu), (new_cid, side, side_cpu)):
            sub_k = ks[mask_gpu]
            sub_v = vs[mask_gpu]
            nt = sub_k.shape[0]
            km = sub_k.mean(dim=0)
            vm = sub_v.mean(dim=0)
            rad = float(torch.sqrt(((sub_k - km) ** 2).sum(dim=-1).mean()).item())
            self.k_centroid[head, target_cid].copy_(km.half())
            self.v_centroid[head, target_cid].copy_(vm.half())
            self.counts[head, target_cid] = nt
            self.log_counts[head, target_cid] = math.log(float(nt))
            self.radii[head, target_cid] = rad
            self.host_k[head, target_cid, :nt].copy_(raw_k[mask_cpu])
            self.host_v[head, target_cid, :nt].copy_(raw_v[mask_cpu])
            self.counts_cpu[head][target_cid] = nt
            # Invalidate split clusters in the VRAM LRU so any post-split appends in the
            # same eviction batch reload the complete slab cleanly from host_k/v on next use.
            if fl is not None:
                fl.set_count(head, target_cid, nt)
                fl.invalidate_cid(head, target_cid)
            if target_cid in self.cid_to_slot[head]:
                slot = self.cid_to_slot[head].pop(target_cid)
                self.slot_to_cid[head][slot] = -1
                self.slot_last_used[head][slot] = -1
        self.stats["splits"] += 1

    def _grow_storage(self, new_cap: int) -> None:
        old = self.c_cap
        h, d, bmax = self.kv_heads, self.head_dim, self.cfg.max_cluster_size
        new_kc = torch.zeros((h, new_cap, d), dtype=torch.float16, device=self.device)
        new_vc = torch.zeros((h, new_cap, d), dtype=torch.float16, device=self.device)
        new_cnt = torch.zeros((h, new_cap), dtype=torch.int32, device=self.device)
        new_logc = torch.full((h, new_cap), float("-inf"), dtype=torch.float32, device=self.device)
        new_rad = torch.zeros((h, new_cap), dtype=torch.float32, device=self.device)
        new_kc[:, :old].copy_(self.k_centroid)
        new_vc[:, :old].copy_(self.v_centroid)
        new_cnt[:, :old].copy_(self.counts)
        new_logc[:, :old].copy_(self.log_counts)
        new_rad[:, :old].copy_(self.radii)
        self.k_centroid, self.v_centroid = new_kc, new_vc
        self.counts, self.log_counts, self.radii = new_cnt, new_logc, new_rad
        if self.host_is_q8:
            new_hk = torch.zeros((h, new_cap, bmax, self.q8_row_bytes), dtype=torch.uint8, pin_memory=True)
            new_hv = torch.zeros((h, new_cap, bmax, self.q8_row_bytes), dtype=torch.uint8, pin_memory=True)
        else:
            new_hk = torch.zeros((h, new_cap, bmax, d), dtype=torch.float16, pin_memory=True)
            new_hv = torch.zeros((h, new_cap, bmax, d), dtype=torch.float16, pin_memory=True)
        new_hk[:, :old].copy_(self.host_k)
        new_hv[:, :old].copy_(self.host_v)
        self.host_k, self.host_v = new_hk, new_hv
        for head in range(h):
            self.counts_cpu[head].extend([0] * (new_cap - old))
        self.c_cap = new_cap

    def append_local(self, k_new: torch.Tensor, v_new: torch.Tensor, pos0: int) -> None:
        """Write k_new/v_new into Local ring; batch-evict oldest tokens every evict_batch steps."""
        tokens = k_new.shape[2]
        # Ensure we never wrap past local_start_abs when appending multi-token follow-up chunks.
        need_room = (pos0 + tokens - self.local_start_abs) - self.local_cap
        overflow = (pos0 - self.local_start_abs) - self.cfg.local_window
        if need_room > 0 or overflow >= self.cfg.evict_batch:
            evict_n = max(need_room, overflow)
            if evict_n > 0:
                self._evict_local_batch(self.local_start_abs, evict_n)
                self.local_start_abs += evict_n

        kh = k_new[0].half()
        vh = v_new[0].half()
        start_idx = pos0 % self.local_cap
        if start_idx + tokens <= self.local_cap:
            self.local_k[:, start_idx : start_idx + tokens, :].copy_(kh)
            self.local_v[:, start_idx : start_idx + tokens, :].copy_(vh)
        else:
            first = self.local_cap - start_idx
            self.local_k[:, start_idx:, :].copy_(kh[:, :first, :])
            self.local_v[:, start_idx:, :].copy_(vh[:, :first, :])
            self.local_k[:, : tokens - first, :].copy_(kh[:, first:, :])
            self.local_v[:, : tokens - first, :].copy_(vh[:, first:, :])
        self.seen = pos0 + tokens

    def rollback_to(self, new_seen: int) -> None:
        self.seen = new_seen

    def _gather_local(self, end_abs: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return chronological Local [H, L_loc, D] FP16 tensors for [local_start_abs .. end_abs)."""
        length = end_abs - self.local_start_abs
        start_idx = self.local_start_abs % self.local_cap
        if start_idx + length <= self.local_cap:
            return (
                self.local_k[:, start_idx : start_idx + length, :],
                self.local_v[:, start_idx : start_idx + length, :],
            )
        first = self.local_cap - start_idx
        tail = length - first
        return (
            torch.cat([self.local_k[:, start_idx:, :], self.local_k[:, :tail, :]], dim=1),
            torch.cat([self.local_v[:, start_idx:, :], self.local_v[:, :tail, :]], dim=1),
        )

    def _lru_fetch(self, selected_cids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Ensure all selected clusters are in VRAM LRU using a single batched async H2D transfer."""
        self.step_counter += 1
        step = self.step_counter
        h = self.kv_heads
        if self._fast_layer is not None:
            # C++ ClusterFastLayer owns vram_k/v during T<=8 decode; never trust stale Python
            # cid_to_slot entries from earlier multi-turn prefills.
            for head in range(h):
                self.cid_to_slot[head].clear()
                self.slot_to_cid[head] = [-1] * self.lru_slots
                self.slot_last_used[head] = [-1] * self.lru_slots
        m = len(selected_cids[0])
        slot_np = self._slot_cpu[: h * m].view(h, m).numpy()
        len_np = self._len_cpu[: h * m].view(h, m).numpy()

        miss_src: list[int] = []
        miss_dst: list[int] = []
        c_cap = self.c_cap
        s_lru = self.lru_slots
        for head in range(h):
            cids = selected_cids[head]
            cset = set(cids)
            c2s = self.cid_to_slot[head]
            s2c = self.slot_to_cid[head]
            used = self.slot_last_used[head]
            cnts = self.counts_cpu[head]
            base_src = head * c_cap
            base_dst = head * s_lru
            for j, cid in enumerate(cids):
                if cid < 0 or cnts[cid] == 0:
                    slot_np[head, j] = 0
                    len_np[head, j] = 0
                    continue
                self.stats["lookups"] += 1
                slot = c2s.get(cid)
                if slot is not None:
                    self.stats["hits"] += 1
                    used[slot] = step
                    slot_np[head, j] = slot
                    len_np[head, j] = cnts[cid]
                else:
                    self.stats["misses"] += 1
                    victim = -1
                    best_age = step + 1
                    for s_i in range(s_lru):
                        cur_c = s2c[s_i]
                        if cur_c == -1:
                            victim = s_i
                            break
                        if cur_c not in cset and used[s_i] < best_age:
                            best_age = used[s_i]
                            victim = s_i
                    assert victim >= 0, "LRU slots smaller than active top-M clusters!"
                    old_c = s2c[victim]
                    if old_c != -1:
                        c2s.pop(old_c, None)
                    c2s[cid] = victim
                    s2c[victim] = cid
                    used[victim] = step
                    slot_np[head, j] = victim
                    len_np[head, j] = cnts[cid]
                    miss_src.append(base_src + cid)
                    miss_dst.append(base_dst + victim)

        if miss_src:
            t_f = perf_counter()
            n_miss = len(miss_src)
            bmax = self.cfg.max_cluster_size
            src_idx = torch.tensor(miss_src, dtype=torch.long)
            dst_idx = torch.tensor(miss_dst, dtype=torch.long, device=self.device)
            vram_k_flat = self.vram_k.view(h * s_lru, bmax, self.head_dim)
            vram_v_flat = self.vram_v.view(h * s_lru, bmax, self.head_dim)
            if self.host_is_q8:
                hk_flat = self.host_k.view(h * c_cap, bmax, self.q8_row_bytes)
                hv_flat = self.host_v.view(h * c_cap, bmax, self.q8_row_bytes)
                bk_gpu = hk_flat.index_select(0, src_idx).to(self.device, non_blocking=True)
                bv_gpu = hv_flat.index_select(0, src_idx).to(self.device, non_blocking=True)
                n_rows = n_miss * bmax
                deq_k = self._dequant_q8_rows_gpu(bk_gpu.view(n_rows, self.q8_row_bytes)).view(
                    n_miss, bmax, self.head_dim
                )
                deq_v = self._dequant_q8_rows_gpu(bv_gpu.view(n_rows, self.q8_row_bytes)).view(
                    n_miss, bmax, self.head_dim
                )
                vram_k_flat.index_copy_(0, dst_idx, deq_k)
                vram_v_flat.index_copy_(0, dst_idx, deq_v)
                slab_bytes = bmax * self.q8_row_bytes * 2
            else:
                hk_flat = self.host_k.view(h * c_cap, bmax, self.head_dim)
                hv_flat = self.host_v.view(h * c_cap, bmax, self.head_dim)
                bk_gpu = hk_flat.index_select(0, src_idx).to(self.device, non_blocking=True)
                bv_gpu = hv_flat.index_select(0, src_idx).to(self.device, non_blocking=True)
                vram_k_flat.index_copy_(0, dst_idx, bk_gpu)
                vram_v_flat.index_copy_(0, dst_idx, bv_gpu)
                slab_bytes = bmax * self.head_dim * 2 * 2
            self.stats["bytes_fetched"] += n_miss * slab_bytes
            self.stats["fetch_ms"] += (perf_counter() - t_f) * 1000.0
            if self._fast_layer is not None:
                # Non-fast attend (e.g. tokens > 8 multi-turn continuation) wrote vram_k/v directly;
                # reset fast_layer slot map so subsequent T<=8 decode steps reload cleanly.
                self._fast_layer.reset()
                self._fast_layer.set_counts_2d(self.counts_cpu)

        slot_g = self._slot_gpu[: h * m]
        len_g = self._len_gpu[: h * m]
        slot_g.copy_(self._slot_cpu[: h * m], non_blocking=True)
        len_g.copy_(self._len_cpu[: h * m], non_blocking=True)
        return slot_g.view(h, m), len_g.view(h, m)

    def attend_into(
        self,
        q: torch.Tensor,
        logits: torch.Tensor,
        sinks: torch.Tensor,
        out_buf: torch.Tensor,
        pos0: int,
        scale: float,
        rel_extent: int,
    ) -> None:
        """Zero-copy fast path writing attention directly into `out_buf` ([1, T, H_q, 128] FP32)."""
        fl = self._fast_layer
        fp = self._fast_pool
        tokens = q.shape[2]
        h_q = q.shape[1]
        c_max_active = max(self.c_active)
        if (
            fl is not None
            and fp is not None
            and self.cfg.radius_alpha == 0.0
            and c_max_active <= 4096
            and tokens <= 8
            and q.is_cuda
            and out_buf.is_cuda
            and out_buf.is_contiguous()
            and out_buf.dtype == torch.float32
        ):
            q_c = q if (q.dtype == torch.float32 and q.is_contiguous()) else q.float().contiguous()
            logits_c = (
                logits
                if (logits.dtype == torch.float32 and logits.is_contiguous())
                else logits.float().contiguous()
            )
            sinks_c = (
                sinks
                if (sinks.dtype == torch.float32 and sinks.is_contiguous())
                else sinks.float().contiguous()
            )
            target_m = max(
                1,
                (self.cfg.top_k_tokens + self.cfg.target_cluster_size - 1)
                // self.cfg.target_cluster_size,
            )
            m_sel = min(c_max_active, target_m, self.lru_slots) if c_max_active > 0 else 0
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            fl.step(
                fp,
                q_c.data_ptr(),
                logits_c.data_ptr(),
                sinks_c.data_ptr(),
                self.local_k.data_ptr(),
                self.local_v.data_ptr(),
                self.vram_k.data_ptr(),
                self.vram_v.data_ptr(),
                self.k_centroid.data_ptr() if self.k_centroid is not None else 0,
                self.v_centroid.data_ptr() if self.v_centroid is not None else 0,
                self.log_counts.data_ptr() if self.log_counts is not None else 0,
                self.counts.data_ptr() if self.counts is not None else 0,
                self.host_k.data_ptr() if self.host_k is not None else 0,
                self.host_v.data_ptr() if self.host_v is not None else 0,
                out_buf.data_ptr(),
                h_q,
                tokens,
                self.local_cap,
                self.local_start_abs,
                pos0,
                rel_extent,
                m_sel,
                c_max_active,
                self.c_cap,
                1 if self.cfg.use_cold_summary else 0,
                1 if self.cfg.route_mode == "mass" else 0,
                float(scale),
                stream_ptr,
            )
            return
        out_buf.copy_(self.attend(q, logits, sinks, pos0, scale, rel_extent))

    def attend(
        self,
        q: torch.Tensor,
        logits: torch.Tensor,
        sinks: torch.Tensor,
        pos0: int,
        scale: float,
        rel_extent: int,
    ) -> torch.Tensor:
        """Exact FP32 4-way LSE-merged attention (C++ LRU + fused CUDA for D=128, PyTorch fallback)."""
        tokens = q.shape[2]
        h_kv = self.kv_heads
        h_q = q.shape[1]
        c_max_active = max(self.c_active)

        # Fastest path: single-call C++ L1 LRU + direct miss DMA + fused routing & attention
        if (
            self._fast_layer is not None
            and self._fast_pool is not None
            and self.cfg.radius_alpha == 0.0
            and c_max_active <= 4096
            and tokens <= 8
            and q.is_cuda
        ):
            if self._out_gpu is None or self._out_gpu.shape != (tokens, h_q, 128):
                self._out_gpu = torch.empty(
                    (tokens, h_q, 128), dtype=torch.float32, device=self.device
                )
            self.attend_into(q, logits, sinks, self._out_gpu, pos0, scale, rel_extent)
            return self._out_gpu.view(1, tokens, h_q, 128)

        gqa = h_q // h_kv
        gt = gqa * tokens
        q_h = q.half().reshape(h_kv, gt, self.head_dim).contiguous()  # [8, 3*T, 128]

        # Fused single-kernel CUDA fast path: Local ring + indirect Far-Hot LRU slabs + Far-Cold + Sink
        if self.cluster_attend_f16 is not None and self.head_dim == 128 and q.is_cuda:
            logits_c = logits.float().contiguous()
            sinks_c = sinks.float().contiguous()
            if self._out_gpu is None or self._out_gpu.shape != (tokens, h_q, 128):
                self._out_gpu = torch.empty((tokens, h_q, 128), dtype=torch.float32, device=self.device)
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream

            if c_max_active == 0:
                self.cluster_attend_f16(
                    q_h.data_ptr(),
                    logits_c.data_ptr(),
                    sinks_c.data_ptr(),
                    self.local_k.data_ptr(),
                    self.local_v.data_ptr(),
                    self.vram_k.data_ptr(),
                    self.vram_v.data_ptr(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    self._out_gpu.data_ptr(),
                    h_q,
                    h_kv,
                    tokens,
                    self.local_cap,
                    self.local_start_abs,
                    pos0,
                    rel_extent,
                    self.lru_slots,
                    self.cfg.max_cluster_size,
                    0,
                    0,
                    self.c_cap,
                    0,
                    float(scale),
                    stream_ptr,
                )
                return self._out_gpu.view(1, tokens, h_q, 128)

            kc = self.k_centroid[:, :c_max_active, :]
            log_c = self.log_counts[:, :c_max_active]
            valid_c = self.counts[:, :c_max_active] > 0
            q_dot_c = (
                torch.bmm(q_h, kc.transpose(1, 2)).float().view(h_kv, gqa, tokens, c_max_active)
                * scale
            ).contiguous()
            route_s = q_dot_c.masked_fill(~valid_c[:, None, None, :], float("-inf"))
            if self.cfg.route_mode == "mass":
                route_s = route_s + log_c[:, None, None, :]
            if self.cfg.radius_alpha > 0.0:
                q_norm = q.float().reshape(h_kv, gqa, tokens, self.head_dim).norm(dim=-1, keepdim=True)
                route_s = route_s + (self.cfg.radius_alpha * scale) * q_norm * self.radii[:, None, None, :c_max_active]
            head_route = route_s.amax(dim=(1, 2))

            target_m = max(
                1,
                (self.cfg.top_k_tokens + self.cfg.target_cluster_size - 1)
                // self.cfg.target_cluster_size,
            )
            m_sel = min(c_max_active, target_m, self.lru_slots)
            _, top_idx = torch.topk(head_route, k=m_sel, dim=-1)
            sel_list = top_idx.tolist()
            slot_ids, slab_lens = self._lru_fetch(sel_list)

            use_cold = 1 if (self.cfg.use_cold_summary and m_sel < c_max_active) else 0
            if use_cold:
                hot_mask = self._hot_mask_gpu[: h_kv * c_max_active].view(h_kv, c_max_active)
                hot_mask.zero_()
                hot_mask.scatter_(1, top_idx, 1)
                hmask_ptr = hot_mask.data_ptr()
            else:
                hmask_ptr = 0

            self.cluster_attend_f16(
                q_h.data_ptr(),
                logits_c.data_ptr(),
                sinks_c.data_ptr(),
                self.local_k.data_ptr(),
                self.local_v.data_ptr(),
                self.vram_k.data_ptr(),
                self.vram_v.data_ptr(),
                slot_ids.data_ptr(),
                slab_lens.data_ptr(),
                q_dot_c.data_ptr(),
                self.v_centroid.data_ptr(),
                self.log_counts.data_ptr(),
                self.counts.data_ptr(),
                hmask_ptr,
                self._out_gpu.data_ptr(),
                h_q,
                h_kv,
                tokens,
                self.local_cap,
                self.local_start_abs,
                pos0,
                rel_extent,
                self.lru_slots,
                self.cfg.max_cluster_size,
                m_sel,
                c_max_active,
                self.c_cap,
                use_cold,
                float(scale),
                stream_ptr,
            )
            return self._out_gpu.view(1, tokens, h_q, 128)

        sink_lse = sinks.float().reshape(h_kv, gqa, tokens)

        # 1. Local 1K exact attention with relative position bias (PyTorch fallback)
        loc_k, loc_v = self._gather_local(pos0 + tokens)  # [8, L_loc, 128] fp16
        l_loc = loc_k.shape[1]
        s_loc = torch.bmm(q_h, loc_k.transpose(1, 2)).float().view(h_kv, gqa, tokens, l_loc) * scale
        logits_v = logits.float().reshape(h_kv, gqa, tokens, rel_extent)
        if tokens == 1:
            # Fast path for Q=1: distances are strictly [l_loc-1 .. 0]; last min(l_loc, extent) get logits[::-1].
            n_bias = min(l_loc, rel_extent)
            s_loc[..., l_loc - n_bias :] += logits_v[..., :n_bias].flip(-1)
        else:
            q_pos = torch.arange(pos0, pos0 + tokens, device=self.device)[:, None]
            k_pos = torch.arange(self.local_start_abs, pos0 + tokens, device=self.device)[None, :]
            rel = q_pos - k_pos  # [T, L_loc]
            valid_rel = (rel >= 0) & (rel < rel_extent)
            idx = rel.clamp(0, rel_extent - 1).view(1, 1, tokens, l_loc).expand(h_kv, gqa, tokens, l_loc)
            bias = torch.where(
                valid_rel.view(1, 1, tokens, l_loc),
                logits_v.gather(-1, idx),
                torch.zeros((), dtype=torch.float32, device=self.device),
            )
            s_loc = (s_loc + bias).masked_fill(rel.view(1, 1, tokens, l_loc) < 0, float("-inf"))
        lse_loc = torch.logsumexp(s_loc, dim=-1)  # [8, 3, T]
        p_loc = torch.softmax(s_loc, dim=-1).half().view(h_kv, gt, l_loc)
        o_loc = torch.bmm(p_loc, loc_v).float().view(h_kv, gqa, tokens, self.head_dim)

        if c_max_active == 0:
            m = torch.maximum(lse_loc, sink_lse)
            wl = torch.exp(lse_loc - m).unsqueeze(-1)
            ws = torch.exp(sink_lse - m).unsqueeze(-1)
            out = (wl * o_loc) / (wl + ws)
            return out.reshape(1, h_kv * gqa, tokens, self.head_dim).transpose(1, 2)

        # 2. Score all far cluster centroids in VRAM (FP16 GEMM -> FP32 scores)
        kc = self.k_centroid[:, :c_max_active, :]  # [8, C, 128] fp16
        vc = self.v_centroid[:, :c_max_active, :]  # [8, C, 128] fp16
        log_c = self.log_counts[:, :c_max_active]  # [8, C] fp32
        valid_c = self.counts[:, :c_max_active] > 0  # [8, C]
        q_dot_c = torch.bmm(q_h, kc.transpose(1, 2)).float().view(h_kv, gqa, tokens, c_max_active) * scale
        q_dot_c = q_dot_c.masked_fill(~valid_c[:, None, None, :], float("-inf"))

        route_s = q_dot_c
        if self.cfg.route_mode == "mass":
            route_s = route_s + log_c[:, None, None, :]
        if self.cfg.radius_alpha > 0.0:
            q_norm = q.float().reshape(h_kv, gqa, tokens, self.head_dim).norm(dim=-1, keepdim=True)
            route_s = route_s + (self.cfg.radius_alpha * scale) * q_norm * self.radii[:, None, None, :c_max_active]
        head_route = route_s.amax(dim=(1, 2))  # [8, C]

        target_m = max(1, (self.cfg.top_k_tokens + self.cfg.target_cluster_size - 1) // self.cfg.target_cluster_size)
        m_sel = min(c_max_active, target_m, self.lru_slots)
        top_vals, top_idx = torch.topk(head_route, k=m_sel, dim=-1)  # [8, M]
        # Single D2H sync (instead of two); _lru_fetch skips any cid with counts_cpu == 0.
        sel_list = top_idx.tolist()

        # 3. Far-Hot: batched H2D fetch on miss -> exact attention over M pulled clusters
        slot_ids, slab_lens = self._lru_fetch(sel_list)
        bmax = self.cfg.max_cluster_size
        n_hot = m_sel * bmax
        hot_k = self.vram_k[self._h_arange, slot_ids.long()].reshape(h_kv, n_hot, self.head_dim)
        hot_v = self.vram_v[self._h_arange, slot_ids.long()].reshape(h_kv, n_hot, self.head_dim)
        hot_valid = (self._pos_in_slab < slab_lens.unsqueeze(-1)).reshape(h_kv, n_hot)

        s_hot = torch.bmm(q_h, hot_k.transpose(1, 2)).float().view(h_kv, gqa, tokens, n_hot) * scale
        s_hot = s_hot.masked_fill(~hot_valid[:, None, None, :], float("-inf"))
        lse_hot = torch.logsumexp(s_hot, dim=-1)
        has_hot = torch.isfinite(lse_hot)
        p_hot = torch.where(
            has_hot.unsqueeze(-1),
            torch.softmax(torch.where(has_hot.unsqueeze(-1), s_hot, torch.zeros_like(s_hot)), dim=-1),
            torch.zeros_like(s_hot),
        ).half().view(h_kv, gt, n_hot)
        o_hot = torch.bmm(p_hot, hot_v).float().view(h_kv, gqa, tokens, self.head_dim)

        # 4. Far-Cold: attend to un-pulled cluster centroids with exact +log(n_c) weight
        if self.cfg.use_cold_summary and m_sel < c_max_active:
            hot_mask = torch.zeros((h_kv, c_max_active), dtype=torch.bool, device=self.device)
            hot_mask.scatter_(1, top_idx, torch.isfinite(top_vals))
            cold_mask = valid_c & (~hot_mask)
            s_cold = (q_dot_c + log_c[:, None, None, :]).masked_fill(
                ~cold_mask[:, None, None, :], float("-inf")
            )
            lse_cold = torch.logsumexp(s_cold, dim=-1)
            has_cold = torch.isfinite(lse_cold)
            p_cold = torch.where(
                has_cold.unsqueeze(-1),
                torch.softmax(torch.where(has_cold.unsqueeze(-1), s_cold, torch.zeros_like(s_cold)), dim=-1),
                torch.zeros_like(s_cold),
            ).half().view(h_kv, gt, c_max_active)
            o_cold = torch.bmm(p_cold, vc).float().view(h_kv, gqa, tokens, self.head_dim)
        else:
            lse_cold = torch.full_like(lse_loc, float("-inf"))
            o_cold = torch.zeros_like(o_loc)

        # 5. Exact FP32 4-way LSE merge: Local + Far-Hot + Far-Cold + Virtual Sink
        m = torch.maximum(
            torch.maximum(lse_loc, lse_hot),
            torch.maximum(lse_cold, sink_lse),
        )
        wl = torch.exp(lse_loc - m).unsqueeze(-1)
        wh = torch.exp(lse_hot - m).unsqueeze(-1)
        wc = torch.exp(lse_cold - m).unsqueeze(-1)
        ws = torch.exp(sink_lse - m).unsqueeze(-1)
        out = (wl * o_loc + wh * o_hot + wc * o_cold) / (wl + wh + wc + ws)
        return out.reshape(1, h_kv * gqa, tokens, self.head_dim).transpose(1, 2)

    def export_compact_state(self) -> dict:
        """Export exact compact CPU state (only active clusters & valid slab rows) for disk offload."""
        h = self.kv_heads
        c_max = max(self.c_active) if self.c_active else 0
        loc_k, loc_v = self._gather_local(self.seen)
        state = {
            "layer_idx": self.layer_idx,
            "kv_heads": h,
            "head_dim": self.head_dim,
            "host_is_q8": self.host_is_q8,
            "seen": self.seen,
            "local_start_abs": self.local_start_abs,
            "c_active": list(self.c_active),
            "local_k": loc_k.contiguous().cpu(),
            "local_v": loc_v.contiguous().cpu(),
        }
        if c_max > 0:
            counts_compact = [list(self.counts_cpu[head][: self.c_active[head]]) for head in range(h)]
            total_rows = sum(sum(r) for r in counts_compact)
            row_w = self.q8_row_bytes if self.host_is_q8 else self.head_dim
            row_dtype = torch.uint8 if self.host_is_q8 else torch.float16
            packed_k = torch.empty((total_rows, row_w), dtype=row_dtype)
            packed_v = torch.empty((total_rows, row_w), dtype=row_dtype)
            off = 0
            for head in range(h):
                for cid, cnt in enumerate(counts_compact[head]):
                    if cnt > 0:
                        packed_k[off : off + cnt].copy_(self.host_k[head, cid, :cnt])
                        packed_v[off : off + cnt].copy_(self.host_v[head, cid, :cnt])
                        off += cnt
            state.update(
                {
                    "counts_cpu": counts_compact,
                    "k_centroid": self.k_centroid[:, :c_max, :].contiguous().cpu(),
                    "v_centroid": self.v_centroid[:, :c_max, :].contiguous().cpu(),
                    "counts": self.counts[:, :c_max].contiguous().cpu(),
                    "log_counts": self.log_counts[:, :c_max].contiguous().cpu(),
                    "radii": self.radii[:, :c_max].contiguous().cpu(),
                    "packed_host_k": packed_k,
                    "packed_host_v": packed_v,
                }
            )
        return state

    def load_compact_state(self, state: dict) -> None:
        """Restore exact LayerClusterKV state from export_compact_state()."""
        h = self.kv_heads
        self.seen = int(state["seen"])
        self.local_start_abs = int(state["local_start_abs"])
        loc_k = state["local_k"].to(self.device, non_blocking=True)
        loc_v = state["local_v"].to(self.device, non_blocking=True)
        length = loc_k.shape[1]
        start_idx = self.local_start_abs % self.local_cap
        if start_idx + length <= self.local_cap:
            self.local_k[:, start_idx : start_idx + length, :].copy_(loc_k)
            self.local_v[:, start_idx : start_idx + length, :].copy_(loc_v)
        else:
            first = self.local_cap - start_idx
            self.local_k[:, start_idx:, :].copy_(loc_k[:, :first, :])
            self.local_v[:, start_idx:, :].copy_(loc_v[:, :first, :])
            self.local_k[:, : length - first, :].copy_(loc_k[:, first:, :])
            self.local_v[:, : length - first, :].copy_(loc_v[:, first:, :])

        c_active = [int(x) for x in state["c_active"]]
        c_max = max(c_active) if c_active else 0
        if c_max > 0:
            c_cap = min(self.cfg.max_clusters, max(c_max + 256, 512, self.cfg.lru_slots))
            c_cap = max(c_cap, c_max)
            self._alloc_cluster_storage(c_cap)
            self.c_active = c_active
            self.k_centroid[:, :c_max, :].copy_(state["k_centroid"].to(self.device, non_blocking=True))
            self.v_centroid[:, :c_max, :].copy_(state["v_centroid"].to(self.device, non_blocking=True))
            self.counts[:, :c_max].copy_(state["counts"].to(self.device, non_blocking=True))
            self.log_counts[:, :c_max].copy_(state["log_counts"].to(self.device, non_blocking=True))
            self.radii[:, :c_max].copy_(state["radii"].to(self.device, non_blocking=True))
            counts_compact = state["counts_cpu"]
            packed_k = state["packed_host_k"]
            packed_v = state["packed_host_v"]
            off = 0
            for head in range(h):
                for cid, cnt in enumerate(counts_compact[head]):
                    self.counts_cpu[head][cid] = int(cnt)
                    if cnt > 0:
                        self.host_k[head, cid, :cnt].copy_(packed_k[off : off + cnt])
                        self.host_v[head, cid, :cnt].copy_(packed_v[off : off + cnt])
                        off += cnt
            if self._fast_layer is not None:
                self._fast_layer.set_counts_2d(self.counts_cpu)
        else:
            self._alloc_cluster_storage(max(64, self.cfg.lru_slots))
            self.c_active = [0] * h


class ClusterKVManager:
    """Manages LayerClusterKV instances for all full-attention layers in DecodeKV."""

    def __init__(
        self,
        cfg: ClusterKVConfig,
        *,
        quantize_q8=None,
        dequantize_q8_f16=None,
        cluster_attend_f16=None,
        fast_pool_cls=None,
        fast_layer_cls=None,
    ):
        self.cfg = cfg
        self.quantize_q8 = quantize_q8
        self.dequantize_q8_f16 = dequantize_q8_f16
        self.cluster_attend_f16 = cluster_attend_f16
        self.fast_pool_cls = fast_pool_cls
        self.fast_layer_cls = fast_layer_cls
        self._fast_pool = None
        self.layers: dict[int, LayerClusterKV] = {}
        self.active = False

    def _get_fast_pool(self, kv_heads: int, head_dim: int):
        if (
            self._fast_pool is None
            and self.fast_pool_cls is not None
            and self.fast_layer_cls is not None
            and head_dim == 128
            and self.quantize_q8 is not None
            and self.dequantize_q8_f16 is not None
        ):
            self._fast_pool = self.fast_pool_cls(
                24,
                kv_heads,
                8,
                self.cfg.max_clusters,
                self.cfg.lru_slots,
                self.cfg.max_cluster_size,
                (head_dim // 32) * 34,
            )
        return self._fast_pool

    def reset(self) -> None:
        self.layers.clear()
        self.active = False

    def build_from_cache(self, cache) -> None:
        """Build cluster indexes for every full-attention layer whose prefill exceeds local_window."""
        self.layers.clear()
        self.active = False
        # Free prefill scratch buffers before building ClusterKV tables so peak VRAM stays minimal
        if hasattr(cache, "_prefill_mask_buf"):
            cache._prefill_mask_buf = None
        if hasattr(cache, "_far_kv_buf"):
            cache._far_kv_buf = None
        host_pf = getattr(cache, "host_prefill", None)
        if host_pf is not None:
            host_pf.stage_k = None
            host_pf.stage_v = None
        torch.cuda.empty_cache()
        for idx, layer in enumerate(cache.layers):
            if layer.is_sliding or not getattr(layer, "is_initialized", False):
                continue
            hl = host_pf.layers.get(idx) if host_pf is not None else None
            if hl is not None and hl.near_k is not None:
                if hl.seen <= self.cfg.local_window:
                    # Short prompt (<= 1K): materialize dense near window for normal DecodeKV slots
                    layer.keys = hl.near_k[:, :, : hl.near_len, :].contiguous()
                    layer.values = hl.near_v[:, :, : hl.near_len, :].contiguous()
                    if "get_seq_length" in layer.__dict__:
                        del layer.__dict__["get_seq_length"]
                    hl.release_all()
                    continue
                lckv = LayerClusterKV(
                    idx,
                    hl.kv_heads,
                    hl.head_dim,
                    self.cfg,
                    hl.device,
                    quantize_q8=self.quantize_q8,
                    dequantize_q8_f16=self.dequantize_q8_f16,
                    cluster_attend_f16=self.cluster_attend_f16,
                    fast_pool=self._get_fast_pool(hl.kv_heads, hl.head_dim),
                    fast_layer_cls=self.fast_layer_cls,
                )
                lckv.build_from_host_prefill(hl)
                self.layers[idx] = lckv
                layer.keys = None
                layer.values = None
                layer.get_seq_length = lambda _lckv=lckv: _lckv.seen
                continue
            if layer.keys is None:
                continue
            seen = layer.keys.shape[2]
            if seen <= self.cfg.local_window:
                continue
            kv_heads = layer.keys.shape[1]
            head_dim = (layer.keys.shape[-1] // 34) * 32 if layer.keys.dtype == torch.uint8 else layer.keys.shape[-1]
            lckv = LayerClusterKV(
                idx,
                kv_heads,
                head_dim,
                self.cfg,
                layer.keys.device,
                quantize_q8=self.quantize_q8,
                dequantize_q8_f16=self.dequantize_q8_f16,
                cluster_attend_f16=self.cluster_attend_f16,
                fast_pool=self._get_fast_pool(kv_heads, head_dim),
                fast_layer_cls=self.fast_layer_cls,
            )
            lckv.build_from_prefill(layer.keys, layer.values)
            self.layers[idx] = lckv
            # Free dense full-attention prefill KV tensors on GPU!
            layer.keys = None
            layer.values = None
            layer.get_seq_length = lambda _lckv=lckv: _lckv.seen
        if host_pf is not None:
            host_pf.reset()
        self.active = bool(self.layers)

    def build_from_slots(self, cache, seen: int) -> bool:
        """Promote dense full-attention DecodeKV slots into ClusterKV mid-decode (O(1) VRAM to 256K)."""
        if self.active or seen <= self.cfg.local_window:
            return False
        self.layers.clear()
        full_indices = [
            idx
            for idx in list(cache.slots.keys())
            if not cache.layers[idx].is_sliding
        ]
        if not full_indices:
            return False
        for idx in full_indices:
            slot = cache.slots.pop(idx)
            layer = cache.layers[idx]
            k_slice = slot.keys[:, :, :seen, :].contiguous()
            v_slice = slot.values[:, :, :seen, :].contiguous()
            kv_heads = k_slice.shape[1]
            head_dim = (
                (k_slice.shape[-1] // 34) * 32
                if k_slice.dtype == torch.uint8
                else k_slice.shape[-1]
            )
            lckv = LayerClusterKV(
                idx,
                kv_heads,
                head_dim,
                self.cfg,
                k_slice.device,
                quantize_q8=self.quantize_q8,
                dequantize_q8_f16=self.dequantize_q8_f16,
                cluster_attend_f16=self.cluster_attend_f16,
                fast_pool=self._get_fast_pool(kv_heads, head_dim),
                fast_layer_cls=self.fast_layer_cls,
            )
            lckv.build_from_prefill(k_slice, v_slice)
            self.layers[idx] = lckv
            layer.keys = None
            layer.values = None
            layer.get_seq_length = lambda _lckv=lckv: _lckv.seen
            del slot, k_slice, v_slice
        self.active = bool(self.layers)
        return self.active

    def restore_from_states(self, cache, layer_states: list[dict], device: torch.device) -> bool:
        """Restore ClusterKV layers directly from exported compact disk/RAM states."""
        self.layers.clear()
        self.active = False
        for st in layer_states:
            idx = int(st["layer_idx"])
            kv_heads = int(st["kv_heads"])
            head_dim = int(st["head_dim"])
            lckv = LayerClusterKV(
                idx,
                kv_heads,
                head_dim,
                self.cfg,
                device,
                quantize_q8=self.quantize_q8,
                dequantize_q8_f16=self.dequantize_q8_f16,
                cluster_attend_f16=self.cluster_attend_f16,
                fast_pool=self._get_fast_pool(kv_heads, head_dim),
                fast_layer_cls=self.fast_layer_cls,
            )
            lckv.load_compact_state(st)
            self.layers[idx] = lckv
            layer = cache.layers[idx]
            layer.is_initialized = True
            layer.keys = None
            layer.values = None
            layer.get_seq_length = lambda _lckv=lckv: _lckv.seen
        self.active = bool(self.layers)
        return self.active

    def rollback_to(self, new_seen: int) -> None:
        for lckv in self.layers.values():
            lckv.rollback_to(new_seen)

    def summary_stats(self) -> dict[str, float]:
        if not self.layers:
            return {}
        lookups = sum(
            l.stats["lookups"] + (l._fast_layer.lookups if l._fast_layer is not None else 0)
            for l in self.layers.values()
        )
        hits = sum(
            l.stats["hits"] + (l._fast_layer.hits if l._fast_layer is not None else 0)
            for l in self.layers.values()
        )
        misses = sum(
            l.stats["misses"] + (l._fast_layer.misses if l._fast_layer is not None else 0)
            for l in self.layers.values()
        )
        bytes_fetched = sum(
            l.stats["bytes_fetched"]
            + (l._fast_layer.bytes_fetched if l._fast_layer is not None else 0)
            for l in self.layers.values()
        )
        fetch_ms = sum(
            l.stats["fetch_ms"] + (l._fast_layer.fetch_ms if l._fast_layer is not None else 0.0)
            for l in self.layers.values()
        )
        build_ms = sum(l.stats["build_ms"] for l in self.layers.values())
        splits = sum(l.stats["splits"] for l in self.layers.values())
        merges = sum(l.stats["merges"] for l in self.layers.values())
        inserts = sum(l.stats["online_inserts"] for l in self.layers.values())
        total_clusters = sum(sum(l.c_active) for l in self.layers.values())
        return {
            "layers": len(self.layers),
            "avg_clusters_per_head": total_clusters / (len(self.layers) * 8),
            "lookups": lookups,
            "hits": hits,
            "misses": misses,
            "hit_rate": (hits / lookups) if lookups else 1.0,
            "fetched_mib": bytes_fetched / (1024 * 1024),
            "fetch_ms": fetch_ms,
            "build_ms": build_ms,
            "splits": splits,
            "merges": merges,
            "online_inserts": inserts,
        }
