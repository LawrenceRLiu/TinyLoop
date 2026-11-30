"""Cluster-based sparse KV cache for full-attention layers (Local 1K + VRAM LRU + Cold Summaries).

Exploits Inkling-2-Mini's architecture:
- No RoPE (rope_dim = 0) and zero relative bias beyond distance 1024 -> far keys are strictly
  position-invariant, so semantically similar tokens anywhere in the context cluster cleanly.
- Keeps the last `local_window` (1024) tokens dense in VRAM with exact relative position bias.
- Clusters all far tokens per KV head on GPU (Euclidean K-means + 2-means split to B_max=64),
  packs exact KV into pinned Host RAM, maintains a fixed-size VRAM LRU cache of hot clusters,
  and attends to un-pulled cold clusters via (k_centroid, v_centroid, +log(n_c)) summaries.
- Combines Local + Far-Hot + Far-Cold + learned virtual sink via an exact 4-way LSE merge.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass
class ClusterKVConfig:
    local_window: int = 1024
    target_cluster_size: int = 32
    max_cluster_size: int = 64
    max_clusters: int = 2048
    lru_slots: int = 64  # per KV head (64 * 64 = 4096 token slots/head)
    top_k_tokens: int = 1024  # target active far tokens -> M = ceil(top_k_tokens / target_cluster_size)
    radius_alpha: float = 0.0  # Cauchy-Schwarz radius bonus weight in routing
    use_cold_summary: bool = True
    route_mode: str = "dot"  # "dot" (peak key match) or "mass" (dot + log(n_c))
    kmeans_iters: int = 8
    novelty_cos_threshold: float = 0.35
    spec_ring_pad: int = 16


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
        dequantize_q8_f16=None,
    ):
        self.layer_idx = layer_idx
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.cfg = cfg
        self.device = device
        self.dequantize_q8_f16 = dequantize_q8_f16

        self.local_cap = cfg.local_window + cfg.spec_ring_pad + 16
        self.local_k = torch.empty(
            (kv_heads, self.local_cap, head_dim), dtype=torch.float16, device=device
        )
        self.local_v = torch.empty(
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

        # Pinned Host RAM exact KV store packed by cluster: [H, C_cap, B_max, D] fp16
        self.host_k: torch.Tensor | None = None
        self.host_v: torch.Tensor | None = None

        # Fixed-size VRAM LRU cache of hot clusters: [H, S_lru, B_max, D] fp16
        self.lru_slots = cfg.lru_slots
        self.vram_k = torch.empty(
            (kv_heads, self.lru_slots, cfg.max_cluster_size, head_dim),
            dtype=torch.float16,
            device=device,
        )
        self.vram_v = torch.empty(
            (kv_heads, self.lru_slots, cfg.max_cluster_size, head_dim),
            dtype=torch.float16,
            device=device,
        )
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
        self._build_initial_clusters(k_far, v_far)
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
        # Pinned Host RAM backing store for fast H2D DMA on cache misses
        self.host_k = torch.zeros((h, c_cap, bmax, d), dtype=torch.float16, pin_memory=True)
        self.host_v = torch.zeros((h, c_cap, bmax, d), dtype=torch.float16, pin_memory=True)
        self.c_active = [0] * h
        for head in range(h):
            self.cid_to_slot[head].clear()
            self.slot_to_cid[head] = [-1] * self.lru_slots
            self.slot_last_used[head] = [-1] * self.lru_slots

    def _kmeans_batched(self, k_far: torch.Tensor, c_init: int) -> torch.Tensor:
        """Vectorized Euclidean K-means across all KV heads simultaneously. Returns assign [H, N]."""
        h, n, d = k_far.shape
        device = k_far.device
        # Stratified positional seeding guarantees coverage of the entire prompt
        seed_idx = torch.linspace(0, n - 1, steps=c_init, device=device).long()
        centroids = k_far[:, seed_idx, :].float().clone()  # [H, C, D]
        k_f32 = k_far.float()
        k_norm2 = (k_f32 * k_f32).sum(dim=-1, keepdim=True)  # [H, N, 1]
        assign = torch.zeros((h, n), dtype=torch.long, device=device)

        chunk = 4096
        for _ in range(self.cfg.kmeans_iters):
            c_norm2 = (centroids * centroids).sum(dim=-1).unsqueeze(1)  # [H, 1, C]
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                # dist^2 = ||k||^2 + ||c||^2 - 2 k @ c^T
                dots = torch.bmm(k_f32[:, s:e, :], centroids.transpose(1, 2))
                dist2 = k_norm2[:, s:e, :] + c_norm2 - 2.0 * dots
                assign[:, s:e] = dist2.argmin(dim=-1)

            # Recompute centroids
            new_c = torch.zeros_like(centroids)
            cnt = torch.zeros((h, c_init), dtype=torch.float32, device=device)
            ones = torch.ones((h, n), dtype=torch.float32, device=device)
            idx_exp = assign.unsqueeze(-1).expand(h, n, d)
            new_c.scatter_add_(1, idx_exp, k_f32)
            cnt.scatter_add_(1, assign, ones)
            empty = cnt < 0.5
            if empty.any():
                # Re-seed empty clusters with high-error points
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
                sub = k_f[pts]  # [m, D]
                # 2-means seeded by farthest pair from mean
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
                        # Degenerate identical keys: split evenly in half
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

    def _build_initial_clusters(self, k_far: torch.Tensor, v_far: torch.Tensor) -> None:
        h, n, d = k_far.shape
        bmax = self.cfg.max_cluster_size
        c_init = max(1, min(self.cfg.max_clusters, (n + self.cfg.target_cluster_size - 1) // self.cfg.target_cluster_size))
        assign = self._kmeans_batched(k_far, c_init)

        # Split oversized clusters per head so every cluster fits cleanly in a B_max=64 slab
        head_assigns: list[torch.Tensor] = []
        head_c: list[int] = []
        for head in range(h):
            a_h, c_h = self._split_oversized_head(k_far[head], assign[head], c_init)
            head_assigns.append(a_h)
            head_c.append(c_h)

        # Allocate storage with headroom for online decode splits
        max_c = max(head_c)
        c_cap = min(self.cfg.max_clusters, max(max_c + 64, self.cfg.lru_slots))
        c_cap = max(c_cap, max_c)
        self._alloc_cluster_storage(c_cap)

        k_far_cpu = k_far.cpu()
        v_far_cpu = v_far.cpu()

        for head in range(h):
            a_h = head_assigns[head]
            c_h = head_c[head]
            self.c_active[head] = c_h
            # Compute centroids, counts, RMS radii on GPU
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

            # Pack exact K/V tokens sorted by cluster_id into pinned Host RAM
            order = torch.argsort(a_h).cpu()
            sorted_c = a_h.cpu()[order]
            cnt_list = cnt.cpu().tolist()
            self.counts_cpu[head][:c_h] = cnt_list
            kh_sorted = k_far_cpu[head, order]
            vh_sorted = v_far_cpu[head, order]
            cursor = 0
            for cid, nc in enumerate(cnt_list):
                if nc == 0:
                    continue
                keep = min(nc, bmax)
                self.host_k[head, cid, :keep].copy_(kh_sorted[cursor : cursor + keep])
                self.host_v[head, cid, :keep].copy_(vh_sorted[cursor : cursor + keep])
                if nc > bmax:
                    # If C_max prevented full splitting, store first bmax in slab; keep full nc in summary
                    self.counts_cpu[head][cid] = keep
                cursor += nc
            del sorted_c

    def _merge_closest_cold_pair(self, head: int) -> int:
        """Merge the two closest cold clusters (not in VRAM LRU) to free a cluster ID."""
        c_h = self.c_active[head]
        hot_set = set(self.cid_to_slot[head].keys())
        cold_ids = [c for c in range(c_h) if c not in hot_set and self.counts_cpu[head][c] > 0]
        if len(cold_ids) < 2:
            cold_ids = [c for c in range(c_h) if self.counts_cpu[head][c] > 0]
        if len(cold_ids) < 2:
            return c_h - 1
        cid_t = torch.tensor(cold_ids, device=self.device, dtype=torch.long)
        mu = self.k_centroid[head, cid_t].float()
        mu_n = mu / mu.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = mu_n @ mu_n.T
        sim.fill_diagonal_(-2.0)
        flat = int(sim.argmax().item())
        i_a, i_b = divmod(flat, len(cold_ids))
        ca, cb = cold_ids[i_a], cold_ids[i_b]
        na = int(self.counts[head, ca].item())
        nb = int(self.counts[head, cb].item())
        nab = na + nb
        self.k_centroid[head, ca] = (
            (na * self.k_centroid[head, ca].float() + nb * self.k_centroid[head, cb].float()) / nab
        ).half()
        self.v_centroid[head, ca] = (
            (na * self.v_centroid[head, ca].float() + nb * self.v_centroid[head, cb].float()) / nab
        ).half()
        self.counts[head, ca] = nab
        self.log_counts[head, ca] = float(torch.log(torch.tensor(float(nab))).item())
        # Keep slab of ca up to B_max (background merged cluster is primarily summary-attended)
        sa = self.counts_cpu[head][ca]
        sb = self.counts_cpu[head][cb]
        room = self.cfg.max_cluster_size - sa
        if room > 0 and sb > 0:
            take = min(room, sb)
            self.host_k[head, ca, sa : sa + take].copy_(self.host_k[head, cb, :take])
            self.host_v[head, ca, sa : sa + take].copy_(self.host_v[head, cb, :take])
            self.counts_cpu[head][ca] = sa + take
        # Clear cb so caller can reuse cb
        self.counts[head, cb] = 0
        self.log_counts[head, cb] = float("-inf")
        self.radii[head, cb] = 0.0
        self.counts_cpu[head][cb] = 0
        if cb in self.cid_to_slot[head]:
            slot = self.cid_to_slot[head].pop(cb)
            self.slot_to_cid[head][slot] = -1
            self.slot_last_used[head][slot] = -1
        self.stats["merges"] += 1
        return cb

    def _evict_local_token(self, abs_pos: int) -> None:
        """Evict one committed token from Local 1K ring into per-head far clusters (online insert)."""
        ring_i = abs_pos % self.local_cap
        k_tok = self.local_k[:, ring_i, :]  # [H, D] fp16 GPU
        v_tok = self.local_v[:, ring_i, :]  # [H, D] fp16 GPU
        k_tok_cpu = k_tok.cpu()
        v_tok_cpu = v_tok.cpu()
        bmax = self.cfg.max_cluster_size

        for head in range(self.kv_heads):
            c_h = self.c_active[head]
            if c_h == 0:
                cid = 0
                self.c_active[head] = 1
                self._place_single_token_cluster(head, cid, k_tok[head], v_tok[head], k_tok_cpu[head], v_tok_cpu[head])
                continue
            mu = self.k_centroid[head, :c_h].float()
            kf = k_tok[head].float()
            dist2 = ((mu - kf) ** 2).sum(dim=-1)
            empty_mask = self.counts[head, :c_h] == 0
            dist2 = dist2.masked_fill(empty_mask, float("inf"))
            cid = int(dist2.argmin().item())
            # Check cosine similarity for novelty spawn
            cos = float(
                (kf @ mu[cid]) / (kf.norm().clamp(min=1e-6) * mu[cid].norm().clamp(min=1e-6))
            )
            cur_slab = self.counts_cpu[head][cid]
            need_new = (cos < self.cfg.novelty_cos_threshold) or (cur_slab >= bmax)
            if need_new:
                # Find an empty slot or allocate new cluster ID (or merge cold pair at C_max)
                new_cid = -1
                if c_h < self.c_cap:
                    new_cid = c_h
                    self.c_active[head] = c_h + 1
                else:
                    empties = [c for c in range(c_h) if self.counts_cpu[head][c] == 0]
                    if empties:
                        new_cid = empties[0]
                    elif c_h < self.cfg.max_clusters:
                        # Grow storage if below hard cap
                        self._grow_storage(min(self.cfg.max_clusters, self.c_cap + 128))
                        new_cid = c_h
                        self.c_active[head] = c_h + 1
                    else:
                        new_cid = self._merge_closest_cold_pair(head)
                if cur_slab >= bmax and cos >= self.cfg.novelty_cos_threshold:
                    # Local 2-means split of full cluster `cid` + incoming token
                    self._split_online_cluster(
                        head, cid, new_cid, k_tok_cpu[head], v_tok_cpu[head]
                    )
                else:
                    self._place_single_token_cluster(
                        head, new_cid, k_tok[head], v_tok[head], k_tok_cpu[head], v_tok_cpu[head]
                    )
            else:
                # Append to existing cluster `cid`
                n_old = int(self.counts[head, cid].item())
                n_new = n_old + 1
                old_mu = self.k_centroid[head, cid].float()
                new_mu = (n_old * old_mu + kf) / n_new
                self.k_centroid[head, cid] = new_mu.half()
                self.v_centroid[head, cid] = (
                    (n_old * self.v_centroid[head, cid].float() + v_tok[head].float()) / n_new
                ).half()
                # Running RMS radius update
                old_r2 = float(self.radii[head, cid].item()) ** 2
                d2_new = float(((kf - new_mu) ** 2).sum().item())
                self.radii[head, cid] = float(((n_old * old_r2 + d2_new) / n_new) ** 0.5)
                self.counts[head, cid] = n_new
                self.log_counts[head, cid] = float(torch.log(torch.tensor(float(n_new))).item())
                self.host_k[head, cid, cur_slab].copy_(k_tok_cpu[head])
                self.host_v[head, cid, cur_slab].copy_(v_tok_cpu[head])
                self.counts_cpu[head][cid] = cur_slab + 1
                # Keep VRAM LRU copy in sync if cached!
                if cid in self.cid_to_slot[head]:
                    slot = self.cid_to_slot[head][cid]
                    self.vram_k[head, slot, cur_slab].copy_(k_tok[head])
                    self.vram_v[head, slot, cur_slab].copy_(v_tok[head])
            self.stats["online_inserts"] += 1

    def _place_single_token_cluster(
        self, head: int, cid: int, k_gpu: torch.Tensor, v_gpu: torch.Tensor, k_cpu: torch.Tensor, v_cpu: torch.Tensor
    ) -> None:
        self.k_centroid[head, cid].copy_(k_gpu)
        self.v_centroid[head, cid].copy_(v_gpu)
        self.counts[head, cid] = 1
        self.log_counts[head, cid] = 0.0
        self.radii[head, cid] = 0.0
        self.host_k[head, cid, 0].copy_(k_cpu)
        self.host_v[head, cid, 0].copy_(v_cpu)
        self.counts_cpu[head][cid] = 1

    def _split_online_cluster(
        self, head: int, cid: int, new_cid: int, k_new_cpu: torch.Tensor, v_new_cpu: torch.Tensor
    ) -> None:
        n_slab = self.counts_cpu[head][cid]
        ks = torch.cat([self.host_k[head, cid, :n_slab], k_new_cpu.unsqueeze(0)], dim=0).float()
        vs = torch.cat([self.host_v[head, cid, :n_slab], v_new_cpu.unsqueeze(0)], dim=0).float()
        m = ks.shape[0]
        mean = ks.mean(dim=0, keepdim=True)
        c0 = ks[int(((ks - mean) ** 2).sum(dim=-1).argmax().item())]
        c1 = ks[int(((ks - c0) ** 2).sum(dim=-1).argmax().item())]
        for _ in range(3):
            side = ((ks - c1) ** 2).sum(dim=-1) < ((ks - c0) ** 2).sum(dim=-1)
            n1 = int(side.sum().item())
            if n1 == 0 or n1 == m:
                side = torch.arange(m) >= (m // 2)
                break
            c0 = ks[~side].mean(dim=0)
            c1 = ks[side].mean(dim=0)
        if int(side.sum().item()) == 0 or int(side.sum().item()) == m:
            side = torch.arange(m) >= (m // 2)
        for target_cid, mask in ((cid, ~side), (new_cid, side)):
            sub_k = ks[mask]
            sub_v = vs[mask]
            nt = sub_k.shape[0]
            km = sub_k.mean(dim=0)
            vm = sub_v.mean(dim=0)
            rad = float(torch.sqrt(((sub_k - km) ** 2).sum(dim=-1).mean()).item())
            self.k_centroid[head, target_cid].copy_(km.half().to(self.device))
            self.v_centroid[head, target_cid].copy_(vm.half().to(self.device))
            self.counts[head, target_cid] = nt
            self.log_counts[head, target_cid] = float(torch.log(torch.tensor(float(nt))).item())
            self.radii[head, target_cid] = rad
            self.host_k[head, target_cid, :nt].copy_(sub_k.half())
            self.host_v[head, target_cid, :nt].copy_(sub_v.half())
            self.counts_cpu[head][target_cid] = nt
            if target_cid in self.cid_to_slot[head]:
                slot = self.cid_to_slot[head][target_cid]
                self.vram_k[head, slot, :nt].copy_(self.host_k[head, target_cid, :nt].to(self.device))
                self.vram_v[head, slot, :nt].copy_(self.host_v[head, target_cid, :nt].to(self.device))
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
        new_hk = torch.zeros((h, new_cap, bmax, d), dtype=torch.float16, pin_memory=True)
        new_hv = torch.zeros((h, new_cap, bmax, d), dtype=torch.float16, pin_memory=True)
        new_hk[:, :old].copy_(self.host_k)
        new_hv[:, :old].copy_(self.host_v)
        self.host_k, self.host_v = new_hk, new_hv
        for head in range(h):
            self.counts_cpu[head].extend([0] * (new_cap - old))
        self.c_cap = new_cap

    def append_local(self, k_new: torch.Tensor, v_new: torch.Tensor, pos0: int) -> None:
        """Commit any tokens that fell past Local 1K, then write k_new/v_new into Local ring."""
        # Evict committed tokens strictly older than pos0 - local_window
        target_start = max(0, pos0 - self.cfg.local_window)
        while self.local_start_abs < target_start:
            self._evict_local_token(self.local_start_abs)
            self.local_start_abs += 1

        tokens = k_new.shape[2]
        kh = k_new[0].half()
        vh = v_new[0].half()
        for t in range(tokens):
            idx = (pos0 + t) % self.local_cap
            self.local_k[:, idx, :].copy_(kh[:, t, :])
            self.local_v[:, idx, :].copy_(vh[:, t, :])
        self.seen = pos0 + tokens

    def rollback_to(self, new_seen: int) -> None:
        # Since evictions only occur for committed positions < pos0 - local_window,
        # rolling back a speculative verify block is exact and lossless.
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
        """Ensure all selected cluster IDs are resident in VRAM LRU; return (slot_ids [H, M], counts [H, M])."""
        self.step_counter += 1
        step = self.step_counter
        h = self.kv_heads
        m = len(selected_cids[0])
        slot_ids = [[0] * m for _ in range(h)]
        slab_lens = [[0] * m for _ in range(h)]

        # Collect misses first so we can batch H2D transfer timing accurately
        misses: list[tuple[int, int, int]] = []  # (head, cid, slot)
        for head in range(h):
            cids = selected_cids[head]
            cset = set(cids)
            c2s = self.cid_to_slot[head]
            s2c = self.slot_to_cid[head]
            used = self.slot_last_used[head]
            for j, cid in enumerate(cids):
                if cid < 0 or self.counts_cpu[head][cid] == 0:
                    slot_ids[head][j] = 0
                    slab_lens[head][j] = 0
                    continue
                self.stats["lookups"] += 1
                slot = c2s.get(cid)
                if slot is not None:
                    self.stats["hits"] += 1
                    used[slot] = step
                    slot_ids[head][j] = slot
                    slab_lens[head][j] = self.counts_cpu[head][cid]
                else:
                    self.stats["misses"] += 1
                    # Find free slot or LRU slot not in current active set
                    victim = -1
                    best_age = step + 1
                    for s_i in range(self.lru_slots):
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
                    slot_ids[head][j] = victim
                    slab_lens[head][j] = self.counts_cpu[head][cid]
                    misses.append((head, cid, victim))

        if misses:
            t_f = perf_counter()
            row_bytes = self.cfg.max_cluster_size * self.head_dim * 2 * 2  # K+V FP16
            for head, cid, slot in misses:
                self.vram_k[head, slot].copy_(self.host_k[head, cid], non_blocking=True)
                self.vram_v[head, slot].copy_(self.host_v[head, cid], non_blocking=True)
            self.stats["bytes_fetched"] += len(misses) * row_bytes
            self.stats["fetch_ms"] += (perf_counter() - t_f) * 1000.0

        return (
            torch.tensor(slot_ids, dtype=torch.long, device=self.device),
            torch.tensor(slab_lens, dtype=torch.int32, device=self.device),
        )

    def attend(
        self,
        q: torch.Tensor,
        logits: torch.Tensor,
        sinks: torch.Tensor,
        pos0: int,
        scale: float,
        rel_extent: int,
    ) -> torch.Tensor:
        """Exact 4-way LSE-merged attention: Local 1K + Far-Hot (LRU) + Far-Cold (Summaries) + Sink."""
        tokens = q.shape[2]
        h_kv = self.kv_heads
        gqa = q.shape[1] // h_kv
        q_f = q.float().view(h_kv, gqa, tokens, self.head_dim)  # [8, 3, T, 128]
        sink_lse = sinks.float().view(h_kv, gqa, tokens)

        # 1. Local 1K exact attention with relative position bias
        loc_k, loc_v = self._gather_local(pos0 + tokens)  # [8, L_loc, 128]
        l_loc = loc_k.shape[1]
        s_loc = torch.einsum("hgtd,hnd->hgtn", q_f, loc_k.float()) * scale
        q_pos = torch.arange(pos0, pos0 + tokens, device=self.device)[:, None]
        k_pos = torch.arange(self.local_start_abs, pos0 + tokens, device=self.device)[None, :]
        rel = q_pos - k_pos  # [T, L_loc]
        valid_rel = (rel >= 0) & (rel < rel_extent)
        idx = rel.clamp(0, rel_extent - 1).view(1, 1, tokens, l_loc).expand(h_kv, gqa, tokens, l_loc)
        logits_v = logits.float().view(h_kv, gqa, tokens, rel_extent)
        bias = torch.where(
            valid_rel.view(1, 1, tokens, l_loc),
            logits_v.gather(-1, idx),
            torch.zeros((), dtype=torch.float32, device=self.device),
        )
        s_loc = (s_loc + bias).masked_fill(rel.view(1, 1, tokens, l_loc) < 0, float("-inf"))
        lse_loc = torch.logsumexp(s_loc, dim=-1)  # [8, 3, T]
        o_loc = torch.einsum("hgtn,hnd->hgtd", torch.softmax(s_loc, dim=-1), loc_v.float())

        # Fast exit if no far tokens exist yet
        c_max_active = max(self.c_active)
        if c_max_active == 0:
            m = torch.maximum(lse_loc, sink_lse)
            wl = torch.exp(lse_loc - m).unsqueeze(-1)
            ws = torch.exp(sink_lse - m).unsqueeze(-1)
            out = (wl * o_loc) / (wl + ws)
            return out.reshape(1, h_kv * gqa, tokens, self.head_dim).transpose(1, 2)

        # 2. Score all far cluster centroids in VRAM
        kc = self.k_centroid[:, :c_max_active, :].float()  # [8, C, 128]
        vc = self.v_centroid[:, :c_max_active, :].float()  # [8, C, 128]
        log_c = self.log_counts[:, :c_max_active]  # [8, C]
        valid_c = self.counts[:, :c_max_active] > 0  # [8, C]
        q_dot_c = torch.einsum("hgtd,hcd->hgtc", q_f, kc) * scale  # [8, 3, T, C]
        q_dot_c = q_dot_c.masked_fill(~valid_c[:, None, None, :], float("-inf"))

        # Routing score per (KV head, cluster)
        route_s = q_dot_c
        if self.cfg.route_mode == "mass":
            route_s = route_s + log_c[:, None, None, :]
        if self.cfg.radius_alpha > 0.0:
            q_norm = q_f.norm(dim=-1, keepdim=True)  # [8, 3, T, 1]
            route_s = route_s + (self.cfg.radius_alpha * scale) * q_norm * self.radii[:, None, None, :c_max_active]
        head_route = route_s.amax(dim=(1, 2))  # [8, C]

        target_m = max(1, (self.cfg.top_k_tokens + self.cfg.target_cluster_size - 1) // self.cfg.target_cluster_size)
        m_sel = min(c_max_active, target_m, self.lru_slots)
        top_vals, top_idx = torch.topk(head_route, k=m_sel, dim=-1)  # [8, M]
        # Mask out any -inf entries (inactive clusters)
        sel_list: list[list[int]] = []
        top_idx_cpu = top_idx.tolist()
        top_valid_cpu = torch.isfinite(top_vals).tolist()
        for head in range(h_kv):
            sel_list.append(
                [cid if ok else -1 for cid, ok in zip(top_idx_cpu[head], top_valid_cpu[head], strict=True)]
            )

        # 3. Far-Hot: pull misses into VRAM LRU & compute exact attention over M pulled clusters
        slot_ids, slab_lens = self._lru_fetch(sel_list)  # [8, M], [8, M]
        h_arange = torch.arange(h_kv, device=self.device).unsqueeze(1)
        bmax = self.cfg.max_cluster_size
        hot_k = self.vram_k[h_arange, slot_ids].reshape(h_kv, m_sel * bmax, self.head_dim)
        hot_v = self.vram_v[h_arange, slot_ids].reshape(h_kv, m_sel * bmax, self.head_dim)
        pos_in_slab = torch.arange(bmax, device=self.device).view(1, 1, bmax)
        hot_valid = (pos_in_slab < slab_lens.unsqueeze(-1)).reshape(h_kv, m_sel * bmax)

        s_hot = torch.einsum("hgtd,hnd->hgtn", q_f, hot_k.float()) * scale
        s_hot = s_hot.masked_fill(~hot_valid[:, None, None, :], float("-inf"))
        lse_hot = torch.logsumexp(s_hot, dim=-1)  # [8, 3, T]
        has_hot = torch.isfinite(lse_hot)
        p_hot = torch.where(
            has_hot.unsqueeze(-1),
            torch.softmax(torch.where(has_hot.unsqueeze(-1), s_hot, torch.zeros_like(s_hot)), dim=-1),
            torch.zeros_like(s_hot),
        )
        o_hot = torch.einsum("hgtn,hnd->hgtd", p_hot, hot_v.float())

        # 4. Far-Cold: attend to un-pulled cluster centroids with exact +log(n_c) weight
        if self.cfg.use_cold_summary and m_sel < c_max_active:
            hot_mask = torch.zeros((h_kv, c_max_active), dtype=torch.bool, device=self.device)
            hot_mask.scatter_(1, top_idx, torch.isfinite(top_vals))
            cold_mask = valid_c & (~hot_mask)
            s_cold = (q_dot_c + log_c[:, None, None, :]).masked_fill(
                ~cold_mask[:, None, None, :], float("-inf")
            )
            lse_cold = torch.logsumexp(s_cold, dim=-1)  # [8, 3, T]
            has_cold = torch.isfinite(lse_cold)
            p_cold = torch.where(
                has_cold.unsqueeze(-1),
                torch.softmax(torch.where(has_cold.unsqueeze(-1), s_cold, torch.zeros_like(s_cold)), dim=-1),
                torch.zeros_like(s_cold),
            )
            o_cold = torch.einsum("hgtc,hcd->hgtd", p_cold, vc)
        else:
            lse_cold = torch.full_like(lse_loc, float("-inf"))
            o_cold = torch.zeros_like(o_loc)

        # 5. Exact 4-way LSE merge: Local + Far-Hot + Far-Cold + Virtual Sink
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


class ClusterKVManager:
    """Manages LayerClusterKV instances for all full-attention layers in DecodeKV."""

    def __init__(self, cfg: ClusterKVConfig, dequantize_q8_f16=None):
        self.cfg = cfg
        self.dequantize_q8_f16 = dequantize_q8_f16
        self.layers: dict[int, LayerClusterKV] = {}
        self.active = False

    def reset(self) -> None:
        self.layers.clear()
        self.active = False

    def build_from_cache(self, cache) -> None:
        """Build cluster indexes for every full-attention layer whose prefill exceeds local_window."""
        self.layers.clear()
        self.active = False
        for idx, layer in enumerate(cache.layers):
            if layer.is_sliding or not getattr(layer, "is_initialized", False):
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
                dequantize_q8_f16=self.dequantize_q8_f16,
            )
            lckv.build_from_prefill(layer.keys, layer.values)
            self.layers[idx] = lckv
            # Free dense full-attention prefill KV tensors on GPU!
            layer.keys = None
            layer.values = None
            layer.get_seq_length = lambda _lckv=lckv: _lckv.seen
        self.active = bool(self.layers)

    def rollback_to(self, new_seen: int) -> None:
        for lckv in self.layers.values():
            lckv.rollback_to(new_seen)

    def summary_stats(self) -> dict[str, float]:
        if not self.layers:
            return {}
        lookups = sum(l.stats["lookups"] for l in self.layers.values())
        hits = sum(l.stats["hits"] for l in self.layers.values())
        misses = sum(l.stats["misses"] for l in self.layers.values())
        bytes_fetched = sum(l.stats["bytes_fetched"] for l in self.layers.values())
        fetch_ms = sum(l.stats["fetch_ms"] for l in self.layers.values())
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
