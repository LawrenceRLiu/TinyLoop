#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

cudaError_t inkling_cluster_route_topk(
    uintptr_t q_f32, uintptr_t k_centroid,
    uintptr_t counts, uintptr_t log_counts,
    uintptr_t q_dot_c, uintptr_t head_route,
    uintptr_t top_idx, uintptr_t hot_mask,
    int H_q, int H_kv, int tokens,
    int c_active, int c_cap, int m_sel, int route_mass,
    float scale, uintptr_t stream);

cudaError_t inkling_dequant_scatter_q8_slabs_f16(
    uintptr_t src_k, uintptr_t src_v,
    uintptr_t dst_k, uintptr_t dst_v,
    uintptr_t miss_dst, uintptr_t miss_lens,
    int n_miss, int bmax, uintptr_t stream);

cudaError_t inkling_cluster_attend_f32q_f16kv(
    uintptr_t q_f32, uintptr_t logits, uintptr_t sinks,
    uintptr_t local_k, uintptr_t local_v,
    uintptr_t vram_k, uintptr_t vram_v,
    uintptr_t slot_ids, uintptr_t slab_lens,
    uintptr_t q_dot_c, uintptr_t v_centroid,
    uintptr_t log_counts, uintptr_t counts, uintptr_t hot_mask,
    uintptr_t out,
    int H_q, int H_kv, int tokens,
    int local_cap, int local_start_abs, int pos0, int rel_extent,
    int lru_slots, int bmax, int m_sel,
    int c_active, int c_cap, int use_cold,
    float scale, uintptr_t stream);

inline void cluster_cuda_check(cudaError_t err, const char * msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

// Shared reusable pinned-host + GPU staging pool across all full-attention layers.
// Race-free because each layer synchronizes on `ev_route` on the same CUDA stream before
// writing host staging buffers for the next layer.
struct ClusterFastPool {
    int H_q = 24;
    int H_kv = 8;
    int max_tokens = 8;
    int max_clusters = 4096;
    int max_m = 64;
    int bmax = 64;
    int row_bytes = 136;

    // Pinned host buffers
    int32_t * top_idx_h = nullptr;    // [H_kv * max_m]
    int32_t * slot_ids_h = nullptr;   // [H_kv * max_m]
    int32_t * slab_lens_h = nullptr;  // [H_kv * max_m]
    int32_t * miss_dst_h = nullptr;   // [H_kv * max_m]
    int32_t * miss_len_h = nullptr;   // [H_kv * max_m]
    uint8_t * miss_k_h = nullptr;     // [H_kv * max_m * bmax * row_bytes]
    uint8_t * miss_v_h = nullptr;     // [H_kv * max_m * bmax * row_bytes]

    // GPU buffers
    float * q_dot_c_d = nullptr;      // [H_q * max_tokens * max_clusters]
    float * head_route_d = nullptr;   // [H_kv * max_clusters]
    uint8_t * hot_mask_d = nullptr;   // [H_kv * max_clusters]
    int32_t * top_idx_d = nullptr;    // [H_kv * max_m]
    int32_t * slot_ids_d = nullptr;   // [H_kv * max_m]
    int32_t * slab_lens_d = nullptr;  // [H_kv * max_m]
    int32_t * miss_dst_d = nullptr;   // [H_kv * max_m]
    int32_t * miss_len_d = nullptr;   // [H_kv * max_m]
    uint8_t * miss_k_d = nullptr;     // [H_kv * max_m * bmax * row_bytes]
    uint8_t * miss_v_d = nullptr;     // [H_kv * max_m * bmax * row_bytes]

    cudaEvent_t ev_route = nullptr;

    ClusterFastPool(int h_q, int h_kv, int max_tok, int max_c, int max_sel, int b_max, int r_bytes)
        : H_q(h_q),
          H_kv(h_kv),
          max_tokens(max_tok),
          max_clusters(max_c),
          max_m(max_sel),
          bmax(b_max),
          row_bytes(r_bytes) {
        const size_t hm = static_cast<size_t>(H_kv) * max_m;
        const size_t miss_bytes = hm * bmax * row_bytes;
        cluster_cuda_check(cudaHostAlloc(&top_idx_h, hm * sizeof(int32_t), cudaHostAllocDefault), "alloc top_idx_h");
        cluster_cuda_check(cudaHostAlloc(&slot_ids_h, hm * sizeof(int32_t), cudaHostAllocDefault), "alloc slot_ids_h");
        cluster_cuda_check(cudaHostAlloc(&slab_lens_h, hm * sizeof(int32_t), cudaHostAllocDefault), "alloc slab_lens_h");
        cluster_cuda_check(cudaHostAlloc(&miss_dst_h, hm * sizeof(int32_t), cudaHostAllocDefault), "alloc miss_dst_h");
        cluster_cuda_check(cudaHostAlloc(&miss_len_h, hm * sizeof(int32_t), cudaHostAllocDefault), "alloc miss_len_h");
        cluster_cuda_check(cudaHostAlloc(&miss_k_h, miss_bytes, cudaHostAllocDefault), "alloc miss_k_h");
        cluster_cuda_check(cudaHostAlloc(&miss_v_h, miss_bytes, cudaHostAllocDefault), "alloc miss_v_h");

        cluster_cuda_check(cudaMalloc(&q_dot_c_d, static_cast<size_t>(H_q) * max_tokens * max_clusters * sizeof(float)), "alloc q_dot_c_d");
        cluster_cuda_check(cudaMalloc(&head_route_d, static_cast<size_t>(H_kv) * max_clusters * sizeof(float)), "alloc head_route_d");
        cluster_cuda_check(cudaMalloc(&hot_mask_d, static_cast<size_t>(H_kv) * max_clusters * sizeof(uint8_t)), "alloc hot_mask_d");
        cluster_cuda_check(cudaMalloc(&top_idx_d, hm * sizeof(int32_t)), "alloc top_idx_d");
        cluster_cuda_check(cudaMalloc(&slot_ids_d, hm * sizeof(int32_t)), "alloc slot_ids_d");
        cluster_cuda_check(cudaMalloc(&slab_lens_d, hm * sizeof(int32_t)), "alloc slab_lens_d");
        cluster_cuda_check(cudaMalloc(&miss_dst_d, hm * sizeof(int32_t)), "alloc miss_dst_d");
        cluster_cuda_check(cudaMalloc(&miss_len_d, hm * sizeof(int32_t)), "alloc miss_len_d");
        cluster_cuda_check(cudaMalloc(&miss_k_d, miss_bytes), "alloc miss_k_d");
        cluster_cuda_check(cudaMalloc(&miss_v_d, miss_bytes), "alloc miss_v_d");
        cluster_cuda_check(cudaEventCreateWithFlags(&ev_route, cudaEventDisableTiming), "create ev_route");
    }

    ~ClusterFastPool() {
        if (ev_route) cudaEventDestroy(ev_route);
        if (top_idx_h) cudaFreeHost(top_idx_h);
        if (slot_ids_h) cudaFreeHost(slot_ids_h);
        if (slab_lens_h) cudaFreeHost(slab_lens_h);
        if (miss_dst_h) cudaFreeHost(miss_dst_h);
        if (miss_len_h) cudaFreeHost(miss_len_h);
        if (miss_k_h) cudaFreeHost(miss_k_h);
        if (miss_v_h) cudaFreeHost(miss_v_h);
        if (q_dot_c_d) cudaFree(q_dot_c_d);
        if (head_route_d) cudaFree(head_route_d);
        if (hot_mask_d) cudaFree(hot_mask_d);
        if (top_idx_d) cudaFree(top_idx_d);
        if (slot_ids_d) cudaFree(slot_ids_d);
        if (slab_lens_d) cudaFree(slab_lens_d);
        if (miss_dst_d) cudaFree(miss_dst_d);
        if (miss_len_d) cudaFree(miss_len_d);
        if (miss_k_d) cudaFree(miss_k_d);
        if (miss_v_d) cudaFree(miss_v_d);
    }

    ClusterFastPool(const ClusterFastPool &) = delete;
    ClusterFastPool & operator=(const ClusterFastPool &) = delete;
};

// Per-layer L1-cache C++ LRU + single-call route/LRU/miss-DMA/attend orchestrator.
struct ClusterFastLayer {
    int H_kv = 8;
    int lru_slots = 64;
    int max_clusters = 4096;
    int bmax = 64;
    int row_bytes = 136;

    std::vector<int32_t> cid_to_slot;   // [H_kv * max_clusters], -1 = not cached
    std::vector<int32_t> slot_to_cid;   // [H_kv * lru_slots], -1 = free
    std::vector<uint32_t> slot_age;     // [H_kv * lru_slots]
    std::vector<int32_t> slab_counts;   // [H_kv * max_clusters]
    std::vector<uint8_t> in_req;        // [max_clusters] scratch per head
    uint32_t step_counter = 0;

    // Telemetry
    int64_t lookups = 0;
    int64_t hits = 0;
    int64_t misses = 0;
    int64_t bytes_fetched = 0;
    double fetch_ms = 0.0;

    ClusterFastLayer(int h_kv, int s_lru, int max_c, int b_max, int r_bytes)
        : H_kv(h_kv),
          lru_slots(s_lru),
          max_clusters(max_c),
          bmax(b_max),
          row_bytes(r_bytes),
          cid_to_slot(static_cast<size_t>(h_kv) * max_c, -1),
          slot_to_cid(static_cast<size_t>(h_kv) * s_lru, -1),
          slot_age(static_cast<size_t>(h_kv) * s_lru, 0),
          slab_counts(static_cast<size_t>(h_kv) * max_c, 0),
          in_req(static_cast<size_t>(max_c), 0) {}

    void reset() {
        std::fill(cid_to_slot.begin(), cid_to_slot.end(), -1);
        std::fill(slot_to_cid.begin(), slot_to_cid.end(), -1);
        std::fill(slot_age.begin(), slot_age.end(), 0);
        std::fill(slab_counts.begin(), slab_counts.end(), 0);
        step_counter = 0;
    }

    void set_counts_2d(const std::vector<std::vector<int>> & counts_cpu) {
        std::fill(slab_counts.begin(), slab_counts.end(), 0);
        for (int h = 0; h < H_kv && h < static_cast<int>(counts_cpu.size()); ++h) {
            const auto & row = counts_cpu[h];
            int * dst = slab_counts.data() + static_cast<size_t>(h) * max_clusters;
            const int n = std::min(max_clusters, static_cast<int>(row.size()));
            for (int c = 0; c < n; ++c) dst[c] = row[c];
        }
    }

    void set_count(int head, int cid, int count) {
        if (head >= 0 && head < H_kv && cid >= 0 && cid < max_clusters) {
            slab_counts[static_cast<size_t>(head) * max_clusters + cid] = count;
        }
    }

    int get_slot(int head, int cid) const {
        if (head >= 0 && head < H_kv && cid >= 0 && cid < max_clusters) {
            return cid_to_slot[static_cast<size_t>(head) * max_clusters + cid];
        }
        return -1;
    }

    void invalidate_cid(int head, int cid) {
        if (head < 0 || head >= H_kv || cid < 0 || cid >= max_clusters) return;
        int & slot = cid_to_slot[static_cast<size_t>(head) * max_clusters + cid];
        if (slot >= 0) {
            slot_to_cid[static_cast<size_t>(head) * lru_slots + slot] = -1;
            slot_age[static_cast<size_t>(head) * lru_slots + slot] = 0;
            slot = -1;
        }
    }

    // Complete single-call fast path:
    //   route_topk (GPU) -> 1KB D2H + sync -> C++ L1 LRU + pinned memcpy misses
    //   -> async H2D + fused dequant_scatter -> cluster_attend_f32q_f16kv directly into `out`.
    void step(
        ClusterFastPool & pool,
        uintptr_t q_f32, uintptr_t logits, uintptr_t sinks,
        uintptr_t local_k, uintptr_t local_v,
        uintptr_t vram_k, uintptr_t vram_v,
        uintptr_t k_centroid, uintptr_t v_centroid,
        uintptr_t log_counts, uintptr_t counts_d,
        uintptr_t host_k_ptr, uintptr_t host_v_ptr,
        uintptr_t out_ptr,
        int H_q, int tokens,
        int local_cap, int local_start_abs, int pos0, int rel_extent,
        int m_sel, int c_active, int c_cap,
        int use_cold, int route_mass,
        float scale, uintptr_t stream) {
        auto s = reinterpret_cast<cudaStream_t>(stream);

        if (c_active <= 0 || m_sel <= 0) {
            cluster_cuda_check(
                inkling_cluster_attend_f32q_f16kv(
                    q_f32, logits, sinks, local_k, local_v, vram_k, vram_v,
                    0, 0, 0, 0, 0, 0, 0, out_ptr,
                    H_q, H_kv, tokens, local_cap, local_start_abs, pos0, rel_extent,
                    lru_slots, bmax, 0, 0, c_cap, 0, scale, stream),
                "cluster_attend_local_only");
            return;
        }

        const int cold_flag = (use_cold && m_sel < c_active) ? 1 : 0;

        // 1. Score all centroids + head-max + top-M + hot_mask on GPU (2 tiny kernels, 0 Python ops!)
        cluster_cuda_check(
            inkling_cluster_route_topk(
                q_f32, k_centroid, counts_d, log_counts,
                reinterpret_cast<uintptr_t>(pool.q_dot_c_d),
                reinterpret_cast<uintptr_t>(pool.head_route_d),
                reinterpret_cast<uintptr_t>(pool.top_idx_d),
                cold_flag ? reinterpret_cast<uintptr_t>(pool.hot_mask_d) : 0,
                H_q, H_kv, tokens, c_active, c_cap, m_sel, route_mass, scale, stream),
            "cluster_route_topk");

        // 2. Copy tiny [H_kv, m_sel] int32 top_idx (<= 1 KiB) to pinned host & wait for routing only
        const size_t hm_bytes = static_cast<size_t>(H_kv) * m_sel * sizeof(int32_t);
        cluster_cuda_check(
            cudaMemcpyAsync(pool.top_idx_h, pool.top_idx_d, hm_bytes, cudaMemcpyDeviceToHost, s),
            "d2h top_idx");
        cluster_cuda_check(cudaEventRecord(pool.ev_route, s), "record ev_route");
        cluster_cuda_check(cudaEventSynchronize(pool.ev_route), "sync ev_route");

        // 3. Ultra-fast L1-cache C++ LRU + direct pinned-slab memcpy for misses only
        ++step_counter;
        const uint32_t cur_step = step_counter;
        int n_miss = 0;
        const size_t slab_stride_bytes = static_cast<size_t>(bmax) * row_bytes;
        const uint8_t * hk_base = reinterpret_cast<const uint8_t *>(host_k_ptr);
        const uint8_t * hv_base = reinterpret_cast<const uint8_t *>(host_v_ptr);

        auto t_fetch0 = std::chrono::steady_clock::now();
        for (int h = 0; h < H_kv; ++h) {
            const int32_t * req = pool.top_idx_h + static_cast<size_t>(h) * m_sel;
            int32_t * out_slots = pool.slot_ids_h + static_cast<size_t>(h) * m_sel;
            int32_t * out_lens = pool.slab_lens_h + static_cast<size_t>(h) * m_sel;
            int32_t * c2s = cid_to_slot.data() + static_cast<size_t>(h) * max_clusters;
            int32_t * s2c = slot_to_cid.data() + static_cast<size_t>(h) * lru_slots;
            uint32_t * ages = slot_age.data() + static_cast<size_t>(h) * lru_slots;
            const int32_t * cnts = slab_counts.data() + static_cast<size_t>(h) * max_clusters;

            // Mark requested cluster IDs so we never evict an active cluster in this step
            for (int j = 0; j < m_sel; ++j) {
                const int cid = req[j];
                if (cid >= 0 && cid < max_clusters) in_req[cid] = 1;
            }

            for (int j = 0; j < m_sel; ++j) {
                const int cid = req[j];
                if (cid < 0 || cid >= max_clusters || cnts[cid] <= 0) {
                    out_slots[j] = 0;
                    out_lens[j] = 0;
                    continue;
                }
                ++lookups;
                int slot = c2s[cid];
                if (slot >= 0) {
                    ++hits;
                    ages[slot] = cur_step;
                    out_slots[j] = slot;
                    out_lens[j] = cnts[cid];
                } else {
                    ++misses;
                    int victim = -1;
                    uint32_t best_age = cur_step + 1;
                    for (int si = 0; si < lru_slots; ++si) {
                        const int cur_c = s2c[si];
                        if (cur_c < 0) {
                            victim = si;
                            break;
                        }
                        if (!in_req[cur_c] && ages[si] < best_age) {
                            best_age = ages[si];
                            victim = si;
                        }
                    }
                    if (victim < 0) {
                        throw std::runtime_error("ClusterFastLayer: LRU slots smaller than active top-M!");
                    }
                    const int old_c = s2c[victim];
                    if (old_c >= 0) c2s[old_c] = -1;
                    c2s[cid] = victim;
                    s2c[victim] = cid;
                    ages[victim] = cur_step;
                    const int slen = cnts[cid];
                    out_slots[j] = victim;
                    out_lens[j] = slen;

                    // Copy ONLY valid `slen` rows into contiguous pinned miss buffer
                    const size_t src_off = (static_cast<size_t>(h) * c_cap + cid) * slab_stride_bytes;
                    const size_t dst_off = static_cast<size_t>(n_miss) * slab_stride_bytes;
                    const size_t copy_bytes = static_cast<size_t>(slen) * row_bytes;
                    std::memcpy(pool.miss_k_h + dst_off, hk_base + src_off, copy_bytes);
                    std::memcpy(pool.miss_v_h + dst_off, hv_base + src_off, copy_bytes);
                    pool.miss_dst_h[n_miss] = h * lru_slots + victim;
                    pool.miss_len_h[n_miss] = slen;
                    ++n_miss;
                }
            }

            // Clear in_req flags for only the M touched IDs (O(M), zero memset!)
            for (int j = 0; j < m_sel; ++j) {
                const int cid = req[j];
                if (cid >= 0 && cid < max_clusters) in_req[cid] = 0;
            }
        }

        // 4. Async H2D of slot_ids, slab_lens, and (if misses) missed Q8_0 slabs + fused dequant_scatter!
        cluster_cuda_check(
            cudaMemcpyAsync(pool.slot_ids_d, pool.slot_ids_h, hm_bytes, cudaMemcpyHostToDevice, s),
            "h2d slot_ids");
        cluster_cuda_check(
            cudaMemcpyAsync(pool.slab_lens_d, pool.slab_lens_h, hm_bytes, cudaMemcpyHostToDevice, s),
            "h2d slab_lens");

        if (n_miss > 0) {
            const size_t m_idx_bytes = static_cast<size_t>(n_miss) * sizeof(int32_t);
            const size_t m_slab_bytes = static_cast<size_t>(n_miss) * slab_stride_bytes;
            cluster_cuda_check(
                cudaMemcpyAsync(pool.miss_dst_d, pool.miss_dst_h, m_idx_bytes, cudaMemcpyHostToDevice, s),
                "h2d miss_dst");
            cluster_cuda_check(
                cudaMemcpyAsync(pool.miss_len_d, pool.miss_len_h, m_idx_bytes, cudaMemcpyHostToDevice, s),
                "h2d miss_len");
            cluster_cuda_check(
                cudaMemcpyAsync(pool.miss_k_d, pool.miss_k_h, m_slab_bytes, cudaMemcpyHostToDevice, s),
                "h2d miss_k");
            cluster_cuda_check(
                cudaMemcpyAsync(pool.miss_v_d, pool.miss_v_h, m_slab_bytes, cudaMemcpyHostToDevice, s),
                "h2d miss_v");
            cluster_cuda_check(
                inkling_dequant_scatter_q8_slabs_f16(
                    reinterpret_cast<uintptr_t>(pool.miss_k_d),
                    reinterpret_cast<uintptr_t>(pool.miss_v_d),
                    vram_k, vram_v,
                    reinterpret_cast<uintptr_t>(pool.miss_dst_d),
                    reinterpret_cast<uintptr_t>(pool.miss_len_d),
                    n_miss, bmax, stream),
                "dequant_scatter_q8_slabs");
            bytes_fetched += static_cast<int64_t>(n_miss) * static_cast<int64_t>(slab_stride_bytes) * 2;
            auto t_fetch1 = std::chrono::steady_clock::now();
            fetch_ms += std::chrono::duration<double, std::milli>(t_fetch1 - t_fetch0).count();
        }

        // 5. Fused online-softmax ClusterKV attention writing directly into `out_ptr`!
        cluster_cuda_check(
            inkling_cluster_attend_f32q_f16kv(
                q_f32, logits, sinks, local_k, local_v, vram_k, vram_v,
                reinterpret_cast<uintptr_t>(pool.slot_ids_d),
                reinterpret_cast<uintptr_t>(pool.slab_lens_d),
                reinterpret_cast<uintptr_t>(pool.q_dot_c_d),
                v_centroid, log_counts, counts_d,
                cold_flag ? reinterpret_cast<uintptr_t>(pool.hot_mask_d) : 0,
                out_ptr,
                H_q, H_kv, tokens, local_cap, local_start_abs, pos0, rel_extent,
                lru_slots, bmax, m_sel, c_active, c_cap, cold_flag, scale, stream),
            "cluster_attend_f32q_f16kv");
    }
};
