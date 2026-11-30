#pragma once

#include <cuda_runtime.h>
#include "moe_grouped.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &, const ggml_tensor *,
                             const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
                             const ggml_cuda_mm_fusion_args_host *);
cudaError_t inkling_activate_experts(const float * gate_up, const int * ids, const float * scales,
                                     float * activated, int width, int tokens,
                                     float gate_cap, float up_cap, cudaStream_t stream);
cudaError_t inkling_combine_experts(const float * down, const int * ids, const float * scales,
                                    const float * weights, float * output, int width,
                                    int tokens, cudaStream_t stream);
cudaError_t inkling_add_f32(float * dst, const float * src, int count, cudaStream_t stream);

void fast_parallel_memcpy_pair(void * dst,
                               const void * src1, size_t n1,
                               const void * src2, size_t n2);

void cpu_moe_nvfp4_grouped(
    const void * w1_base, size_t w1_stride,
    const void * w2_base, size_t w2_stride,
    const float * up_scale, const float * down_scale,
    const float * h_x,
    const int32_t * cpu_ids_local,
    const float * h_routing,
    float * h_miss_out,
    int tokens,
    float gate_cap, float up_cap,
    int n_threads,
    int * out_active_tokens,
    int * out_unique_misses,
    int * out_lo_tok,
    int * out_span_tok);

class ExpertCache {
public:
    static constexpr int NUM_LAYERS = 24;
    static constexpr int NUM_EXPERTS = 128;
    static constexpr int TOP_K = 8;
    static constexpr int MAX_TOKENS = 8;
    static constexpr int WIDTH = 2304;
    static constexpr int INTER = 1152;
    static constexpr int STAGE_BANKS = 3;
    static constexpr int STAGE_BANK_SLOTS = 4;   // 3 * 4 = 12 NVFP4 ping-pong slots (51 MiB)
    static constexpr int TAIL0_SLOTS_PER_BLK = 4; // blk.18, blk.19 -> 8 NVFP4 tail slots (34 MiB)
    static constexpr int TAIL1_SLOTS_PER_BLK = 3; // blk.20..23 -> 12 Q5_K/Q8_0 tail slots (74 MiB)
    static constexpr int MAX_PRED_CANDS = 16;

    struct Stats {
        uint64_t total_assignments = 0;
        uint64_t gpu_hits = 0;
        uint64_t unique_gpu_groups = 0;
        uint64_t stage_hits = 0;
        uint64_t cpu_misses = 0;
        uint64_t total_layers = 0;
        uint64_t zero_miss_layers = 0;
        uint64_t cpu_active_tokens = 0;
        uint64_t cpu_unique_misses = 0;
        uint64_t promotions_enqueued = 0;
        uint64_t d2d_promotions = 0;
        uint64_t prefetches_enqueued = 0;
        uint64_t stage_wait_events = 0;
        uint64_t promotions_skipped_hysteresis = 0;
        uint64_t promotions_skipped_queue = 0;
        double cpu_miss_ms = 0.0;
        double router_sync_ms = 0.0;
        double gpu_launch_ms = 0.0;
        double promote_ms = 0.0;
        int slab0_slots = 0;
        int slab1_slots = 0;
        int slab0_stage_slots = 0;
        int slab1_stage_slots = 0;
        double vram_mib = 0.0;
    };

private:
    struct Slot {
        int layer = -1;
        int expert = -1;
        uint64_t last_step = 0;
        uint64_t last_use_seq = 0;
        cudaEvent_t use_done = nullptr;
        cudaEvent_t copy_done = nullptr;
        bool copy_pending = false;
    };

    struct Slab {
        ggml_type w1_type = GGML_TYPE_COUNT;
        ggml_type w2_type = GGML_TYPE_COUNT;
        size_t w1_stride = 0;
        size_t w2_stride = 0;
        int num_slots = 0;
        int hot_slots = 0;
        int stage_slots = 0;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{
            nullptr, ggml_backend_buffer_free};
        ggml_tensor * w1 = nullptr;
        ggml_tensor * w2 = nullptr;
        std::vector<Slot> slots;
        std::unique_ptr<std::atomic<bool>[]> promoting;

        uint8_t * w1_ptr(int slot) const {
            return static_cast<uint8_t *>(w1->data) + static_cast<size_t>(slot) * w1_stride;
        }
        uint8_t * w2_ptr(int slot) const {
            return static_cast<uint8_t *>(w2->data) + static_cast<size_t>(slot) * w2_stride;
        }
    };

    struct LayerInfo {
        int slab_idx = 0;
        ggml_tensor * w1_cpu = nullptr;
        ggml_tensor * w2_cpu = nullptr;
        size_t w1_stride = 0;
        size_t w2_stride = 0;
        float weight_per_hit = 1.0f;
        std::array<float, NUM_EXPERTS> up_scale_host{};
        std::array<float, NUM_EXPERTS> down_scale_host{};
        float * up_scale_gpu = nullptr;
        float * down_scale_gpu = nullptr;
        std::array<int, NUM_EXPERTS> slot_of{};
        std::array<float, NUM_EXPERTS> score{};
    };

    struct CpuWork {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{
            nullptr, ggml_backend_buffer_free};
        ggml_tensor * x = nullptr;
        ggml_tensor * ids = nullptr;
        ggml_tensor * y = nullptr;
        ggml_cgraph * graph = nullptr;
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{
            nullptr, ggml_gallocr_free};

        CpuWork(ggml_tensor * w, int tokens, int slots, int n_ids, ggml_backend_t cpu_backend) {
            ctx.reset(ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true}));
            if (!ctx) throw std::runtime_error("Cannot allocate CPU miss descriptor context");
            x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, w->ne[0], slots, tokens);
            ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_ids, tokens);
            y = ggml_mul_mat_id(ctx.get(), w, x, ids);
            if (w->type == GGML_TYPE_NVFP4) ggml_prec_set_acc(y, GGML_PREC_BF16);
            buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu_backend));
            if (!buf) throw std::runtime_error("Cannot allocate CPU miss workspace");
            graph = ggml_new_graph_custom(ctx.get(), 16, false);
            ggml_build_forward_expand(graph, y);
            alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_backend)));
            if (!alloc || !ggml_gallocr_reserve(alloc.get(), graph) ||
                !ggml_gallocr_alloc_graph(alloc.get(), graph))
                throw std::runtime_error("Cannot allocate CPU miss graph");
        }
    };

    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    bool enable_staging = false;
    std::array<Slab, 2> slabs;
    std::array<LayerInfo, NUM_LAYERS> layers;
    std::array<std::array<std::array<std::unique_ptr<CpuWork>, TOP_K + 1>, MAX_TOKENS + 1>, NUM_LAYERS> cpu_w1_work;
    std::array<std::array<std::array<std::unique_ptr<CpuWork>, TOP_K + 1>, MAX_TOKENS + 1>, NUM_LAYERS> cpu_w2_work;

    // Zero-copy registered host memory spans (GGUF mmap expert tensors).
    std::vector<void *> pinned_host_spans;

    // GPU scratch and scale storage.
    float * d_scales = nullptr;
    float * d_gate_up = nullptr;
    float * d_activated = nullptr;
    float * d_down = nullptr;
    float * d_miss_out = nullptr;
    float * d_gpu_routing = nullptr;
    int32_t * d_gpu_ids = nullptr;
    GroupedMoePlan * d_plan = nullptr;
    void * d_q8_x = nullptr;
    void * d_q8_act = nullptr;

    // Pinned host scratch for low-latency D2H/H2D.
    int32_t * h_ids = nullptr;
    float * h_routing = nullptr;
    int32_t * h_gpu_ids = nullptr;
    float * h_gpu_routing = nullptr;
    float * h_x = nullptr;
    float * h_miss_out = nullptr;
    int32_t * h_pred_ids = nullptr;
    int32_t * h_tail_pred_ids = nullptr;
    GroupedMoePlan * h_plan = nullptr;

    static constexpr int LAYER_EVENT_RING = 64;
    std::array<cudaEvent_t, LAYER_EVENT_RING> layer_done_events{};
    std::atomic<uint64_t> layer_done_seq{0};

    cudaStream_t d2h_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t router_ready = nullptr;
    std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)> ggml_ready{
        nullptr, ggml_backend_event_free};
    std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)> ggml_done{
        nullptr, ggml_backend_event_free};

    // Background promoter for mmap mode (non-blocking main thread + DDR4-idle gated).
    struct PromoJob {
        int slab_idx;
        int slot_idx;
        int layer_idx;
        int expert_idx;
    };
    static constexpr int MAX_PROMO_QUEUE = 12;
    uint8_t * h_promo_buf = nullptr;
    size_t h_promo_buf_bytes = 0;
    std::mutex promo_mu;
    std::condition_variable promo_cv;
    std::deque<PromoJob> promo_queue;
    std::atomic<bool> promo_stop{false};
    std::atomic<bool> cpu_miss_active{false};
    std::thread promo_thread;

    // Lazy-allocated batched prefill MoE buffers (~24 MiB VRAM, ~12.5 MiB pinned host RAM).
    static constexpr int MAX_PF_TOKENS = 512;
    static constexpr int MAX_PF_ITEMS = 1024;
    static constexpr int MAX_PF_MISS_ITEMS = MAX_PF_TOKENS * TOP_K;
    static constexpr int MAX_PF_MISS_TILES = (MAX_PF_MISS_ITEMS / 8) + NUM_EXPERTS;
    bool pf_inited = false;
    size_t pf_stage_bytes = 0;
    void * d_pf_q8_x = nullptr;
    float * d_pf_gu = nullptr;
    void * d_pf_q8_act = nullptr;
    float * d_pf_miss_gu = nullptr;
    void * d_pf_miss_q8_act = nullptr;
    float * d_pf_down = nullptr;
    float * d_pf_hit_scales = nullptr;
    PrefillTile * d_pf_hit_tiles = nullptr;
    float * d_pf_miss_scales = nullptr;
    PrefillTile * d_pf_miss_tiles = nullptr;
    uint8_t * d_pf_stage[2] = {nullptr, nullptr};
    int32_t * h_pf_ids = nullptr;
    float * h_pf_routing = nullptr;
    float * h_pf_hit_scales = nullptr;
    PrefillTile * h_pf_hit_tiles = nullptr;
    float * h_pf_miss_scales = nullptr;
    PrefillTile * h_pf_miss_tiles = nullptr;
    uint8_t * h_pf_stage[2] = {nullptr, nullptr};
    cudaStream_t pf_copy_stream = nullptr;
    cudaStream_t pf_miss_stream = nullptr;
    cudaEvent_t pf_x_ready = nullptr;
    cudaEvent_t pf_hit_h2d_done = nullptr;
    cudaEvent_t pf_miss_done = nullptr;
    cudaEvent_t pf_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t pf_compute_done[2] = {nullptr, nullptr};

    void ensure_prefill_buffers() {
        if (pf_inited) return;
        pf_stage_bytes = std::max(slabs[0].w1_stride + slabs[0].w2_stride,
                                  slabs[1].w1_stride + slabs[1].w2_stride);
        check(cudaMalloc(&d_pf_q8_x, MAX_PF_TOKENS * (WIDTH / 32) * 36));
        check(cudaMalloc(&d_pf_gu, MAX_PF_ITEMS * 2 * INTER * sizeof(float)));
        check(cudaMalloc(&d_pf_q8_act, MAX_PF_ITEMS * (INTER / 32) * 36));
        check(cudaMalloc(&d_pf_miss_gu, MAX_PF_TOKENS * 2 * INTER * sizeof(float)));
        check(cudaMalloc(&d_pf_miss_q8_act, MAX_PF_TOKENS * (INTER / 32) * 36));
        check(cudaMalloc(&d_pf_down, MAX_PF_TOKENS * TOP_K * WIDTH * sizeof(float)));
        check(cudaMalloc(&d_pf_hit_scales, MAX_PF_MISS_ITEMS * sizeof(float)));
        check(cudaMalloc(&d_pf_hit_tiles, MAX_PF_MISS_TILES * sizeof(PrefillTile)));
        check(cudaMalloc(&d_pf_miss_scales, MAX_PF_MISS_ITEMS * sizeof(float)));
        check(cudaMalloc(&d_pf_miss_tiles, MAX_PF_MISS_TILES * sizeof(PrefillTile)));
        check(cudaMallocHost(&h_pf_ids, MAX_PF_TOKENS * TOP_K * sizeof(int32_t)));
        check(cudaMallocHost(&h_pf_routing, MAX_PF_TOKENS * TOP_K * sizeof(float)));
        check(cudaMallocHost(&h_pf_hit_scales, MAX_PF_MISS_ITEMS * sizeof(float)));
        check(cudaMallocHost(&h_pf_hit_tiles, MAX_PF_MISS_TILES * sizeof(PrefillTile)));
        check(cudaMallocHost(&h_pf_miss_scales, MAX_PF_MISS_ITEMS * sizeof(float)));
        check(cudaMallocHost(&h_pf_miss_tiles, MAX_PF_MISS_TILES * sizeof(PrefillTile)));
        check(cudaStreamCreateWithFlags(&pf_copy_stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&pf_miss_stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&pf_x_ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&pf_hit_h2d_done, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&pf_miss_done, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            check(cudaMalloc(&d_pf_stage[b], pf_stage_bytes));
            check(cudaMallocHost(&h_pf_stage[b], pf_stage_bytes));
            check(cudaEventCreateWithFlags(&pf_h2d_done[b], cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&pf_compute_done[b], cudaEventDisableTiming));
        }
        pf_inited = true;
    }

    uint64_t step_id = 1;
    Stats stats;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    // Pin all 48 host expert weight tensors directly via merged page-aligned spans
    // so cudaMemcpyAsync streams straight from RAM at ~25 GB/s with zero CPU memcpy.
    void register_host_experts() {
        constexpr uintptr_t PAGE = 4096;
        std::vector<std::pair<uintptr_t, uintptr_t>> spans;
        spans.reserve(NUM_LAYERS * 2);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto add = [&](const ggml_tensor * t) {
                uintptr_t beg = reinterpret_cast<uintptr_t>(t->data) & ~(PAGE - 1);
                uintptr_t end = (reinterpret_cast<uintptr_t>(t->data) + ggml_nbytes(t) + PAGE - 1) & ~(PAGE - 1);
                spans.emplace_back(beg, end);
            };
            add(layers[l].w1_cpu);
            add(layers[l].w2_cpu);
        }
        std::sort(spans.begin(), spans.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged;
        for (const auto & sp : spans) {
            if (merged.empty() || sp.first > merged.back().second) {
                merged.push_back(sp);
            } else if (sp.second > merged.back().second) {
                merged.back().second = sp.second;
            }
        }
        for (const auto & sp : merged) {
            void * ptr = reinterpret_cast<void *>(sp.first);
            size_t len = static_cast<size_t>(sp.second - sp.first);
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess &&
                attr.type == cudaMemoryTypeHost) {
                // Already allocated in pinned CUDA_Host memory by llama.cpp.
                continue;
            }
            cudaGetLastError();
            cudaError_t err = cudaHostRegister(ptr, len, 0);
            if (err == cudaErrorHostMemoryAlreadyRegistered) {
                cudaGetLastError();
                continue;
            }
            check(err);
            pinned_host_spans.push_back(ptr);
        }
    }

    void wait_slot_unused(cudaStream_t dst_stream, const Slot & slot) const {
        const uint64_t seq = slot.last_use_seq;
        const uint64_t cur = layer_done_seq.load(std::memory_order_acquire);
        if (seq > 0 && cur >= seq && (cur - seq) < static_cast<uint64_t>(LAYER_EVENT_RING - 4)) {
            check(cudaStreamWaitEvent(dst_stream, layer_done_events[seq & (LAYER_EVENT_RING - 1)], 0));
        }
        if (enable_staging && slot.use_done) {
            check(cudaStreamWaitEvent(dst_stream, slot.use_done, 0));
        }
    }

    void issue_zero_copy_dma(int slab_idx, int slot_idx, int layer_idx, int expert_idx) {
        auto & slab = slabs[slab_idx];
        auto & slot = slab.slots[slot_idx];
        const auto & layer = layers[layer_idx];
        const uint8_t * src_w1 = static_cast<const uint8_t *>(layer.w1_cpu->data) +
                                 static_cast<size_t>(expert_idx) * layer.w1_stride;
        const uint8_t * src_w2 = static_cast<const uint8_t *>(layer.w2_cpu->data) +
                                 static_cast<size_t>(expert_idx) * layer.w2_stride;

        // Hardware-order after any prior GPU compute reading this slot; zero CPU stall.
        wait_slot_unused(copy_stream, slot);
        check(cudaMemcpyAsync(slab.w1_ptr(slot_idx), src_w1, slab.w1_stride,
                              cudaMemcpyHostToDevice, copy_stream));
        check(cudaMemcpyAsync(slab.w2_ptr(slot_idx), src_w2, slab.w2_stride,
                              cudaMemcpyHostToDevice, copy_stream));
        check(cudaEventRecord(slot.copy_done, copy_stream));
        slot.copy_pending = true;
    }

    void allocate_slab(int idx, ggml_type w1_type, ggml_type w2_type,
                       size_t w1_stride, size_t w2_stride, int hot_slots, int stage_slots) {
        auto & slab = slabs[idx];
        slab.w1_type = w1_type;
        slab.w2_type = w2_type;
        slab.w1_stride = w1_stride;
        slab.w2_stride = w2_stride;
        slab.hot_slots = hot_slots;
        slab.stage_slots = stage_slots;
        slab.num_slots = hot_slots + stage_slots;
        slab.ctx.reset(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
        if (!slab.ctx) throw std::runtime_error("Cannot allocate ExpertCache slab descriptors");
        slab.w1 = ggml_new_tensor_3d(slab.ctx.get(), w1_type, WIDTH, 2 * INTER, slab.num_slots);
        slab.w2 = ggml_new_tensor_3d(slab.ctx.get(), w2_type, INTER, WIDTH, slab.num_slots);
        if (slab.w1->nb[2] != w1_stride || slab.w2->nb[2] != w2_stride)
            throw std::runtime_error("ExpertCache slab stride mismatch");
        slab.buf.reset(ggml_backend_alloc_ctx_tensors(slab.ctx.get(), gpu));
        if (!slab.buf) throw std::runtime_error("Cannot allocate ExpertCache GPU slab");
        ggml_backend_buffer_set_usage(slab.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        slab.slots.resize(slab.num_slots);
        slab.promoting = std::make_unique<std::atomic<bool>[]>(slab.num_slots);
        for (int i = 0; i < slab.num_slots; ++i) {
            slab.promoting[i].store(false, std::memory_order_relaxed);
            check(cudaEventCreateWithFlags(&slab.slots[i].use_done, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&slab.slots[i].copy_done, cudaEventDisableTiming));
        }
    }

    std::pair<int, int> stage_range(int slab_idx, int visit_idx, int layer_idx) const {
        const auto & slab = slabs[slab_idx];
        if (!enable_staging || slab.stage_slots <= 0) return {0, 0};
        if (slab_idx == 1) {
            int off = (layer_idx - 20) * TAIL1_SLOTS_PER_BLK;
            int beg = slab.hot_slots + off;
            return {beg, beg + TAIL1_SLOTS_PER_BLK};
        }
        if (layer_idx == 18 || layer_idx == 19) {
            int off = STAGE_BANKS * STAGE_BANK_SLOTS + (layer_idx - 18) * TAIL0_SLOTS_PER_BLK;
            int beg = slab.hot_slots + off;
            return {beg, beg + TAIL0_SLOTS_PER_BLK};
        }
        int bank = (visit_idx >= 0 ? visit_idx : layer_idx) % STAGE_BANKS;
        int beg = slab.hot_slots + bank * STAGE_BANK_SLOTS;
        return {beg, beg + STAGE_BANK_SLOTS};
    }

    void enqueue_stage_prefetch(int dst_visit, int dst_layer,
                                const int32_t * cand_ids, int num_cands, int max_k) {
        if (!enable_staging || dst_layer < 0 || dst_layer >= NUM_LAYERS || max_k <= 0) return;
        const auto & layer = layers[dst_layer];
        auto & slab = slabs[layer.slab_idx];
        auto [beg, end] = stage_range(layer.slab_idx, dst_visit, dst_layer);
        if (beg >= end) return;
        const int cap = std::min(max_k, end - beg);

        std::array<int, 8> want{};
        int n_want = 0;
        for (int i = 0; i < num_cands && n_want < cap; ++i) {
            int e = cand_ids[i];
            if (e < 0 || e >= NUM_EXPERTS) continue; // -1 = below confidence threshold
            if (layer.slot_of[e] >= 0) continue;     // Already in hot cache
            bool dup = false;
            for (int j = 0; j < n_want; ++j) {
                if (want[j] == e) { dup = true; break; }
            }
            if (dup) continue;
            bool already_staged = false;
            for (int s = beg; s < end; ++s) {
                if (slab.slots[s].layer == dst_layer && slab.slots[s].expert == e) {
                    slab.slots[s].last_step = step_id;
                    already_staged = true;
                    break;
                }
            }
            if (already_staged) continue;
            want[n_want++] = e;
        }
        if (n_want == 0) return;

        int w_idx = 0;
        for (int s = beg; s < end && w_idx < n_want; ++s) {
            auto & sl = slab.slots[s];
            if (sl.layer == dst_layer && sl.last_step == step_id) continue;
            int e = want[w_idx++];
            sl.layer = dst_layer;
            sl.expert = e;
            sl.last_step = step_id;
            issue_zero_copy_dma(layer.slab_idx, s, dst_layer, e);
            stats.prefetches_enqueued++;
        }
    }

    void try_promote(int layer_idx, int expert_idx, bool force_seed = false,
                     int src_stage_slot = -1, cudaStream_t d2d_stream = nullptr) {
        auto & layer = layers[layer_idx];
        if (layer.slot_of[expert_idx] >= 0) return;
        auto & slab = slabs[layer.slab_idx];
        if (slab.hot_slots <= 0) return;

        int victim = -1;
        float victim_score = std::numeric_limits<float>::infinity();
        for (int s = 0; s < slab.hot_slots; ++s) {
            if (slab.promoting[s].load(std::memory_order_acquire)) continue;
            const auto & sl = slab.slots[s];
            if (!force_seed && sl.last_step >= step_id) continue;
            float sc = (sl.layer < 0) ? -1.0f : layers[sl.layer].score[sl.expert];
            if (sc < victim_score) {
                victim_score = sc;
                victim = s;
                if (sc < 0.0f) break;
            }
        }
        if (victim < 0) return;

        const float cand_score = layer.score[expert_idx];
        if (!force_seed && victim_score >= 0.0f && cand_score <= 1.15f * victim_score) {
            stats.promotions_skipped_hysteresis++;
            return;
        }

        if (!enable_staging && src_stage_slot < 0) {
            // Non-blocking background promotion for mmap mode.
            {
                std::lock_guard<std::mutex> lk(promo_mu);
                if (static_cast<int>(promo_queue.size()) >= MAX_PROMO_QUEUE) {
                    stats.promotions_skipped_queue++;
                    return;
                }
                auto & vslot = slab.slots[victim];
                if (vslot.layer >= 0) {
                    layers[vslot.layer].slot_of[vslot.expert] = -1;
                }
                vslot.layer = layer_idx;
                vslot.expert = expert_idx;
                vslot.last_step = step_id;
                vslot.copy_pending = false;
                slab.promoting[victim].store(true, std::memory_order_release);
                layer.slot_of[expert_idx] = victim;
                promo_queue.push_back({layer.slab_idx, victim, layer_idx, expert_idx});
            }
            promo_cv.notify_one();
            stats.promotions_enqueued++;
            return;
        }

        auto & vslot = slab.slots[victim];
        if (vslot.layer >= 0) {
            layers[vslot.layer].slot_of[vslot.expert] = -1;
        }
        vslot.layer = layer_idx;
        vslot.expert = expert_idx;
        vslot.last_step = step_id;
        layer.slot_of[expert_idx] = victim;
        if (src_stage_slot >= 0 && d2d_stream != nullptr) {
            // Zero-PCIe, zero-DDR4 GPU-internal copy (~5.6 us at 760 GB/s).
            // Ordered on d2d_stream after stage slot copy_done and prior step's victim use_done.
            check(cudaMemcpyAsync(slab.w1_ptr(victim), slab.w1_ptr(src_stage_slot), slab.w1_stride,
                                  cudaMemcpyDeviceToDevice, d2d_stream));
            check(cudaMemcpyAsync(slab.w2_ptr(victim), slab.w2_ptr(src_stage_slot), slab.w2_stride,
                                  cudaMemcpyDeviceToDevice, d2d_stream));
            check(cudaEventRecord(slab.slots[src_stage_slot].use_done, d2d_stream));
            check(cudaEventRecord(vslot.copy_done, d2d_stream));
            vslot.copy_pending = false;
            stats.d2d_promotions++;
        } else {
            issue_zero_copy_dma(layer.slab_idx, victim, layer_idx, expert_idx);
            stats.promotions_enqueued++;
        }
    }

    void prefill_initial_slots() {
        auto seed_slot = [&](int slab_idx, int slot, int layer_idx, int expert_idx) {
            auto & slab = slabs[slab_idx];
            auto & layer = layers[layer_idx];
            const uint8_t * src_w1 = static_cast<const uint8_t *>(layer.w1_cpu->data) +
                                     static_cast<size_t>(expert_idx) * layer.w1_stride;
            const uint8_t * src_w2 = static_cast<const uint8_t *>(layer.w2_cpu->data) +
                                     static_cast<size_t>(expert_idx) * layer.w2_stride;
            check(cudaMemcpyAsync(slab.w1_ptr(slot), src_w1, slab.w1_stride,
                                  cudaMemcpyHostToDevice, copy_stream));
            check(cudaMemcpyAsync(slab.w2_ptr(slot), src_w2, slab.w2_stride,
                                  cudaMemcpyHostToDevice, copy_stream));
            slab.slots[slot].layer = layer_idx;
            slab.slots[slot].expert = expert_idx;
            slab.slots[slot].last_step = 0;
            slab.slots[slot].copy_pending = false;
            layer.slot_of[expert_idx] = slot;
        };

        int s0 = 0;
        for (int e = 0; e < NUM_EXPERTS && s0 < slabs[0].hot_slots; ++e) {
            for (int l = 6; l < 18 && s0 < slabs[0].hot_slots; ++l) {
                seed_slot(0, s0++, l, e);
            }
        }
        int s1 = 0;
        for (int e = 0; e < NUM_EXPERTS && s1 < slabs[1].hot_slots; ++e) {
            for (int l = 20; l < 24 && s1 < slabs[1].hot_slots; ++l) {
                seed_slot(1, s1++, l, e);
            }
        }
        check(cudaStreamSynchronize(copy_stream));
    }

public:
    ExpertCache(const std::unordered_map<std::string, ggml_tensor *> & tensors,
                ggml_backend_t gpu_backend, ggml_backend_t cpu_backend,
                int budget_mib, int reserve_mib = 1536, bool staging = false)
        : gpu(gpu_backend), cpu(cpu_backend), enable_staging(staging) {
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        int free_mib = static_cast<int>(free_bytes / (1024 * 1024));
        int avail_mib = std::max(512, free_mib - reserve_mib);
        int target_mib = budget_mib > 0 ? std::min(budget_mib, avail_mib) : avail_mib;

        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto & info = layers[l];
            std::string prefix = "blk." + std::to_string(l) + ".ffn_";
            info.w1_cpu = tensors.at(prefix + "gate_up_exps.weight");
            info.w2_cpu = tensors.at(prefix + "down_exps.weight");
            if (!ggml_backend_buffer_is_host(info.w1_cpu->buffer) ||
                !ggml_backend_buffer_is_host(info.w2_cpu->buffer)) {
                throw std::runtime_error("ExpertCache expects all expert weights on CPU: " + prefix);
            }
            info.w1_stride = info.w1_cpu->nb[2];
            info.w2_stride = info.w2_cpu->nb[2];
            info.slab_idx = (info.w1_cpu->type == GGML_TYPE_NVFP4) ? 0 : 1;
            double expert_mib = static_cast<double>(info.w1_stride + info.w2_stride) / (1024.0 * 1024.0);
            info.weight_per_hit = static_cast<float>((l >= 6 && l < 18 ? 3.0 : 1.0) / expert_mib);
            info.slot_of.fill(-1);
            info.score.fill(0.0f);

            auto load_scale = [&](const std::string & suffix, std::array<float, NUM_EXPERTS> & dst) {
                auto it = tensors.find(prefix + suffix);
                if (it != tensors.end() && it->second != nullptr) {
                    ggml_backend_tensor_get(it->second, dst.data(), 0, NUM_EXPERTS * sizeof(float));
                } else {
                    dst.fill(1.0f);
                }
            };
            load_scale("gate_up_exps.scale", info.up_scale_host);
            load_scale("down_exps.scale", info.down_scale_host);
        }

        // Pin host expert spans when staging is enabled for ~25 GB/s zero-copy async DMA.
        // Without staging, keep fast mmap loading (4s vs 45s); rare LFU promotions still use copy_stream.
        if (enable_staging) {
            register_host_experts();
        }

        check(cudaMalloc(&d_scales, NUM_LAYERS * 2 * NUM_EXPERTS * sizeof(float)));
        for (int l = 0; l < NUM_LAYERS; ++l) {
            layers[l].up_scale_gpu = d_scales + (2 * l) * NUM_EXPERTS;
            layers[l].down_scale_gpu = d_scales + (2 * l + 1) * NUM_EXPERTS;
            check(cudaMemcpy(layers[l].up_scale_gpu, layers[l].up_scale_host.data(),
                             NUM_EXPERTS * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(layers[l].down_scale_gpu, layers[l].down_scale_host.data(),
                             NUM_EXPERTS * sizeof(float), cudaMemcpyHostToDevice));
        }

        const size_t s0_exp_bytes = layers[0].w1_stride + layers[0].w2_stride;
        const size_t s1_exp_bytes = layers[20].w1_stride + layers[20].w2_stride;
        const size_t total_budget = static_cast<size_t>(target_mib) * 1024ULL * 1024ULL;
        const int s0_stage = enable_staging ? (STAGE_BANKS * STAGE_BANK_SLOTS + 2 * TAIL0_SLOTS_PER_BLK) : 0;
        const int s1_stage = enable_staging ? (4 * TAIL1_SLOTS_PER_BLK) : 0;
        const size_t s1_budget = static_cast<size_t>(total_budget * 0.185);
        int s1_total = std::clamp(static_cast<int>(s1_budget / s1_exp_bytes), 32 + s1_stage, 4 * NUM_EXPERTS);
        int s1_hot = std::max(32, s1_total - s1_stage);
        s1_total = s1_hot + s1_stage;
        size_t s0_budget = total_budget > static_cast<size_t>(s1_total) * s1_exp_bytes
                               ? total_budget - static_cast<size_t>(s1_total) * s1_exp_bytes
                               : (64 + s0_stage) * s0_exp_bytes;
        int s0_total = std::clamp(static_cast<int>(s0_budget / s0_exp_bytes), 64 + s0_stage, 20 * NUM_EXPERTS);
        int s0_hot = std::max(64, s0_total - s0_stage);
        s0_total = s0_hot + s0_stage;

        allocate_slab(0, layers[0].w1_cpu->type, layers[0].w2_cpu->type,
                      layers[0].w1_stride, layers[0].w2_stride, s0_hot, s0_stage);
        allocate_slab(1, layers[20].w1_cpu->type, layers[20].w2_cpu->type,
                      layers[20].w1_stride, layers[20].w2_stride, s1_hot, s1_stage);
        stats.slab0_slots = s0_hot;
        stats.slab1_slots = s1_hot;
        stats.slab0_stage_slots = s0_stage;
        stats.slab1_stage_slots = s1_stage;
        stats.vram_mib = static_cast<double>(s0_total * s0_exp_bytes + s1_total * s1_exp_bytes) /
                         (1024.0 * 1024.0);

        check(cudaMalloc(&d_gate_up, MAX_TOKENS * TOP_K * 2 * INTER * sizeof(float)));
        check(cudaMalloc(&d_activated, MAX_TOKENS * TOP_K * INTER * sizeof(float)));
        check(cudaMalloc(&d_down, MAX_TOKENS * TOP_K * WIDTH * sizeof(float)));
        check(cudaMalloc(&d_miss_out, MAX_TOKENS * WIDTH * sizeof(float)));
        check(cudaMalloc(&d_gpu_routing, MAX_TOKENS * TOP_K * sizeof(float)));
        check(cudaMalloc(&d_gpu_ids, MAX_TOKENS * TOP_K * sizeof(int32_t)));
        check(cudaMalloc(&d_plan, sizeof(GroupedMoePlan)));
        check(cudaMalloc(&d_q8_x, MAX_TOKENS * (WIDTH / 32) * 36));
        check(cudaMalloc(&d_q8_act, MAX_TOKENS * TOP_K * (INTER / 32) * 36));

        check(cudaMallocHost(&h_ids, MAX_TOKENS * TOP_K * sizeof(int32_t)));
        check(cudaMallocHost(&h_routing, MAX_TOKENS * TOP_K * sizeof(float)));
        check(cudaMallocHost(&h_gpu_ids, MAX_TOKENS * TOP_K * sizeof(int32_t)));
        check(cudaMallocHost(&h_gpu_routing, MAX_TOKENS * TOP_K * sizeof(float)));
        check(cudaMallocHost(&h_x, MAX_TOKENS * WIDTH * sizeof(float)));
        check(cudaMallocHost(&h_miss_out, MAX_TOKENS * WIDTH * sizeof(float)));
        check(cudaMallocHost(&h_pred_ids, MAX_PRED_CANDS * sizeof(int32_t)));
        check(cudaMallocHost(&h_tail_pred_ids, 6 * MAX_PRED_CANDS * sizeof(int32_t)));
        check(cudaMallocHost(&h_plan, sizeof(GroupedMoePlan)));

        check(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&router_ready, cudaEventDisableTiming));
        for (auto & ev : layer_done_events) {
            check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        }
        auto dev = ggml_backend_get_device(gpu);
        ggml_ready.reset(ggml_backend_event_new(dev));
        ggml_done.reset(ggml_backend_event_new(dev));
        if (!ggml_ready || !ggml_done) throw std::runtime_error("ExpertCache CUDA event interop unavailable");

        prefill_initial_slots();

        if (!enable_staging) {
            h_promo_buf_bytes = std::max(slabs[0].w1_stride + slabs[0].w2_stride,
                                         slabs[1].w1_stride + slabs[1].w2_stride);
            check(cudaMallocHost(&h_promo_buf, h_promo_buf_bytes));
            promo_thread = std::thread([this]() {
                cudaSetDevice(0);
                while (true) {
                    PromoJob job{};
                    {
                        std::unique_lock<std::mutex> lk(promo_mu);
                        promo_cv.wait(lk, [this]() {
                            return promo_stop.load(std::memory_order_acquire) || !promo_queue.empty();
                        });
                        if (promo_stop.load(std::memory_order_acquire) && promo_queue.empty()) break;
                        job = promo_queue.front();
                        promo_queue.pop_front();
                    }
                    // Yield briefly while main CPU threads are running DDR4-bound misses.
                    while (cpu_miss_active.load(std::memory_order_relaxed) &&
                           !promo_stop.load(std::memory_order_relaxed)) {
                        std::this_thread::yield();
                    }
                    auto & slab = slabs[job.slab_idx];
                    auto & slot = slab.slots[job.slot_idx];
                    const auto & layer = layers[job.layer_idx];
                    const uint8_t * src_w1 = static_cast<const uint8_t *>(layer.w1_cpu->data) +
                                             static_cast<size_t>(job.expert_idx) * layer.w1_stride;
                    const uint8_t * src_w2 = static_cast<const uint8_t *>(layer.w2_cpu->data) +
                                             static_cast<size_t>(job.expert_idx) * layer.w2_stride;
                    std::memcpy(h_promo_buf, src_w1, slab.w1_stride);
                    std::memcpy(h_promo_buf + slab.w1_stride, src_w2, slab.w2_stride);
                    wait_slot_unused(copy_stream, slot);
                    cudaMemcpyAsync(slab.w1_ptr(job.slot_idx), h_promo_buf, slab.w1_stride,
                                    cudaMemcpyHostToDevice, copy_stream);
                    cudaMemcpyAsync(slab.w2_ptr(job.slot_idx), h_promo_buf + slab.w1_stride,
                                    slab.w2_stride, cudaMemcpyHostToDevice, copy_stream);
                    cudaEventRecord(slot.copy_done, copy_stream);
                    cudaEventSynchronize(slot.copy_done);
                    slab.promoting[job.slot_idx].store(false, std::memory_order_release);
                }
            });
        }
    }

    ~ExpertCache() {
        if (promo_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(promo_mu);
                promo_stop.store(true, std::memory_order_release);
            }
            promo_cv.notify_all();
            promo_thread.join();
        }
        if (h_promo_buf) cudaFreeHost(h_promo_buf);
        if (pf_inited) {
            cudaStreamSynchronize(pf_copy_stream);
            cudaStreamSynchronize(pf_miss_stream);
            for (int b = 0; b < 2; ++b) {
                if (pf_h2d_done[b]) cudaEventDestroy(pf_h2d_done[b]);
                if (pf_compute_done[b]) cudaEventDestroy(pf_compute_done[b]);
                if (d_pf_stage[b]) cudaFree(d_pf_stage[b]);
                if (h_pf_stage[b]) cudaFreeHost(h_pf_stage[b]);
            }
            if (pf_x_ready) cudaEventDestroy(pf_x_ready);
            if (pf_hit_h2d_done) cudaEventDestroy(pf_hit_h2d_done);
            if (pf_miss_done) cudaEventDestroy(pf_miss_done);
            if (pf_copy_stream) cudaStreamDestroy(pf_copy_stream);
            if (pf_miss_stream) cudaStreamDestroy(pf_miss_stream);
            if (d_pf_q8_x) cudaFree(d_pf_q8_x);
            if (d_pf_gu) cudaFree(d_pf_gu);
            if (d_pf_q8_act) cudaFree(d_pf_q8_act);
            if (d_pf_miss_gu) cudaFree(d_pf_miss_gu);
            if (d_pf_miss_q8_act) cudaFree(d_pf_miss_q8_act);
            if (d_pf_down) cudaFree(d_pf_down);
            if (d_pf_hit_scales) cudaFree(d_pf_hit_scales);
            if (d_pf_hit_tiles) cudaFree(d_pf_hit_tiles);
            if (d_pf_miss_scales) cudaFree(d_pf_miss_scales);
            if (d_pf_miss_tiles) cudaFree(d_pf_miss_tiles);
            if (h_pf_ids) cudaFreeHost(h_pf_ids);
            if (h_pf_routing) cudaFreeHost(h_pf_routing);
            if (h_pf_hit_scales) cudaFreeHost(h_pf_hit_scales);
            if (h_pf_hit_tiles) cudaFreeHost(h_pf_hit_tiles);
            if (h_pf_miss_scales) cudaFreeHost(h_pf_miss_scales);
            if (h_pf_miss_tiles) cudaFreeHost(h_pf_miss_tiles);
        }
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (d2h_stream) cudaStreamSynchronize(d2h_stream);
        for (void * ptr : pinned_host_spans) {
            cudaHostUnregister(ptr);
        }
        for (auto & slab : slabs) {
            for (auto & s : slab.slots) {
                if (s.use_done) cudaEventDestroy(s.use_done);
                if (s.copy_done) cudaEventDestroy(s.copy_done);
            }
        }
        for (auto & ev : layer_done_events) {
            if (ev) cudaEventDestroy(ev);
        }
        if (router_ready) cudaEventDestroy(router_ready);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (d2h_stream) cudaStreamDestroy(d2h_stream);
        if (h_ids) cudaFreeHost(h_ids);
        if (h_routing) cudaFreeHost(h_routing);
        if (h_gpu_ids) cudaFreeHost(h_gpu_ids);
        if (h_gpu_routing) cudaFreeHost(h_gpu_routing);
        if (h_x) cudaFreeHost(h_x);
        if (h_miss_out) cudaFreeHost(h_miss_out);
        if (h_pred_ids) cudaFreeHost(h_pred_ids);
        if (h_tail_pred_ids) cudaFreeHost(h_tail_pred_ids);
        if (h_plan) cudaFreeHost(h_plan);
        if (d_scales) cudaFree(d_scales);
        if (d_gate_up) cudaFree(d_gate_up);
        if (d_activated) cudaFree(d_activated);
        if (d_down) cudaFree(d_down);
        if (d_miss_out) cudaFree(d_miss_out);
        if (d_gpu_routing) cudaFree(d_gpu_routing);
        if (d_gpu_ids) cudaFree(d_gpu_ids);
        if (d_plan) cudaFree(d_plan);
        if (d_q8_x) cudaFree(d_q8_x);
        if (d_q8_act) cudaFree(d_q8_act);
    }

    void begin_step() {
        ++step_id;
        for (auto & l : layers) {
            for (float & s : l.score) s *= 0.92f;
        }
    }

    void touch_experts(int layer_idx, const int32_t * host_ids, int count) {
        if (layer_idx < 0 || layer_idx >= NUM_LAYERS || count <= 0) return;
        std::array<int, NUM_EXPERTS> counts{};
        for (int i = 0; i < count; ++i) {
            int e = host_ids[i];
            if (e >= 0 && e < NUM_EXPERTS) counts[e]++;
        }
        auto & layer = layers[layer_idx];
        auto & slab = slabs[layer.slab_idx];
        int promoted = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            if (counts[e] == 0) continue;
            layer.score[e] += static_cast<float>(counts[e]) * layer.weight_per_hit;
            int sl = layer.slot_of[e];
            if (sl >= 0) {
                slab.slots[sl].last_step = step_id;
            } else if (promoted < 4) {
                try_promote(layer_idx, e);
                ++promoted;
            }
        }
    }

    void reset_stats() {
        int s0 = stats.slab0_slots;
        int s1 = stats.slab1_slots;
        int st0 = stats.slab0_stage_slots;
        int st1 = stats.slab1_stage_slots;
        double vm = stats.vram_mib;
        stats = Stats{};
        stats.slab0_slots = s0;
        stats.slab1_slots = s1;
        stats.slab0_stage_slots = st0;
        stats.slab1_stage_slots = st1;
        stats.vram_mib = vm;
    }

    Stats get_stats() const {
        return stats;
    }

    void forward_prefill(int layer_idx, int tokens,
                         const float * d_x, const int32_t * d_orig_ids, const float * d_orig_routing,
                         float * d_output, float gate_cap, float up_cap,
                         cudaStream_t stream) {
        if (layer_idx < 0 || layer_idx >= NUM_LAYERS || tokens < 1 || tokens > MAX_PF_TOKENS)
            throw std::invalid_argument("Invalid ExpertCache::forward_prefill arguments");
        ensure_prefill_buffers();
        cpu_miss_active.store(true, std::memory_order_relaxed);

        auto & layer = layers[layer_idx];
        auto & slab = slabs[layer.slab_idx];
        const int total_slots = tokens * TOP_K;

        check(inkling_quantize_q8_1_rows(d_x, d_pf_q8_x, WIDTH, tokens, stream));
        check(cudaMemcpyAsync(h_pf_ids, d_orig_ids, total_slots * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(h_pf_routing, d_orig_routing, total_slots * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaEventRecord(router_ready, stream));
        const auto t_sync0 = std::chrono::steady_clock::now();
        check(cudaEventSynchronize(router_ready));
        stats.router_sync_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_sync0).count();

        // Bucket all (tokens * 8) assignments by expert id 0..127.
        uint16_t exp_tok_pool[MAX_PF_TOKENS * TOP_K];
        uint8_t exp_k_pool[MAX_PF_TOKENS * TOP_K];
        float exp_rt_pool[MAX_PF_TOKENS * TOP_K];
        int exp_count[NUM_EXPERTS] = {};
        for (int i = 0; i < total_slots; ++i) {
            exp_count[h_pf_ids[i]]++;
        }
        int exp_off[NUM_EXPERTS];
        int cursor = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            exp_off[e] = cursor;
            cursor += exp_count[e];
            exp_count[e] = 0;
        }
        for (int t = 0; t < tokens; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                const int idx = t * TOP_K + k;
                const int e = h_pf_ids[idx];
                const int pos = exp_off[e] + exp_count[e]++;
                exp_tok_pool[pos] = static_cast<uint16_t>(t);
                exp_k_pool[pos] = static_cast<uint8_t>(k);
                exp_rt_pool[pos] = h_pf_routing[idx];
            }
        }

        int gpu_exps[NUM_EXPERTS];
        int gpu_slots[NUM_EXPERTS];
        int n_gpu_exps = 0;
        int miss_exps[NUM_EXPERTS];
        int n_miss_exps = 0;
        int hit_assign = 0, miss_assign = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            const int cnt = exp_count[e];
            if (cnt == 0) continue;
            layer.score[e] += static_cast<float>(cnt) * layer.weight_per_hit;
            int sl = layer.slot_of[e];
            if (sl >= 0 && slab.promoting[sl].load(std::memory_order_acquire)) sl = -1;
            if (sl >= 0) {
                auto & slot = slab.slots[sl];
                slot.last_step = step_id;
                if (slot.copy_pending) {
                    if (cudaEventQuery(slot.copy_done) == cudaSuccess) {
                        slot.copy_pending = false;
                    } else {
                        check(cudaStreamWaitEvent(stream, slot.copy_done, 0));
                    }
                }
                gpu_exps[n_gpu_exps] = e;
                gpu_slots[n_gpu_exps] = sl;
                ++n_gpu_exps;
                hit_assign += cnt;
            } else {
                miss_exps[n_miss_exps++] = e;
                miss_assign += cnt;
            }
        }

        stats.total_assignments += total_slots;
        stats.gpu_hits += hit_assign;
        stats.unique_gpu_groups += n_gpu_exps;
        stats.cpu_misses += miss_assign;
        stats.cpu_unique_misses += n_miss_exps;
        stats.total_layers += 1;
        if (n_miss_exps == 0) stats.zero_miss_layers += 1;

        auto launch_pf = [&](ggml_type wtype, const void * w_data, const void * y_q8,
                             float * dst, const PrefillTile * tiles, int n_tiles,
                             int nrows, int ncols, size_t stride_bytes, bool is_w1,
                             cudaStream_t run_stream) {
            if (wtype == GGML_TYPE_NVFP4) {
                check(inkling_prefill_moe_nvfp4(
                    w_data, y_q8, dst, tiles, n_tiles, nrows, ncols, stride_bytes, is_w1, run_stream));
            } else if (wtype == GGML_TYPE_Q5_K) {
                check(inkling_prefill_moe_q5_k(
                    w_data, y_q8, dst, tiles, n_tiles, nrows, ncols, stride_bytes, is_w1, run_stream));
            } else if (wtype == GGML_TYPE_Q8_0) {
                check(inkling_prefill_moe_q8_0(
                    w_data, y_q8, dst, tiles, n_tiles, nrows, ncols, stride_bytes, is_w1, run_stream));
            } else {
                throw std::runtime_error("Unsupported slab weight type for prefill MoE");
            }
        };

        bool h2d_in_flight[2] = {false, false};
        bool hit_h2d_in_flight = false;

        // Phase A: Launch ALL cached GPU experts asynchronously on `stream` with ZERO CPU sync!
        // Phase B executes concurrently on `pf_copy_stream` + `pf_miss_stream` (atomicAdd into d_output).
        if (n_gpu_exps > 0) {
            const auto t_gl0 = std::chrono::steady_clock::now();
            int batch_tile_off[16];
            int batch_n_tiles[16];
            int batch_item_off[16];
            int batch_n_items[16];
            int n_batches = 0;
            int total_h_tiles = 0;
            int total_h_items = 0;
            int gi = 0;
            while (gi < n_gpu_exps) {
                batch_tile_off[n_batches] = total_h_tiles;
                batch_item_off[n_batches] = total_h_items;
                int local_items = 0;
                while (gi < n_gpu_exps) {
                    const int e = gpu_exps[gi];
                    const int sl = gpu_slots[gi];
                    const int cnt = exp_count[e];
                    if (local_items > 0 && local_items + cnt > MAX_PF_ITEMS) {
                        break;
                    }
                    const float up_sc = layer.up_scale_host[e];
                    const float dn_sc = layer.down_scale_host[e];
                    const int base = exp_off[e];
                    for (int off = 0; off < cnt; off += 8) {
                        const int c = std::min(8, cnt - off);
                        PrefillTile & tile = h_pf_hit_tiles[total_h_tiles++];
                        tile.slot = sl;
                        tile.count = c;
                        tile.dst_off = local_items;
                        for (int j = 0; j < c; ++j) {
                            tile.tok_idx[j] = exp_tok_pool[base + off + j];
                            tile.slot_k[j] = exp_k_pool[base + off + j];
                            tile.routing[j] = dn_sc * exp_rt_pool[base + off + j];
                            h_pf_hit_scales[total_h_items + local_items + j] = up_sc;
                        }
                        local_items += c;
                    }
                    ++gi;
                }
                batch_n_tiles[n_batches] = total_h_tiles - batch_tile_off[n_batches];
                batch_n_items[n_batches] = local_items;
                total_h_items += local_items;
                ++n_batches;
            }
            check(cudaMemcpyAsync(d_pf_hit_tiles, h_pf_hit_tiles,
                                  total_h_tiles * sizeof(PrefillTile),
                                  cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(d_pf_hit_scales, h_pf_hit_scales,
                                  total_h_items * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
            check(cudaEventRecord(pf_hit_h2d_done, stream));
            hit_h2d_in_flight = true;
            for (int k = 0; k < n_batches; ++k) {
                launch_pf(slab.w1_type, slab.w1->data, d_pf_q8_x, d_pf_gu,
                          d_pf_hit_tiles + batch_tile_off[k], batch_n_tiles[k],
                          2 * INTER, WIDTH, slab.w1_stride, true, stream);
                check(inkling_prefill_act_q8_1(d_pf_gu, d_pf_hit_scales + batch_item_off[k],
                                               d_pf_q8_act, batch_n_items[k],
                                               INTER, gate_cap, up_cap, stream));
                launch_pf(slab.w2_type, slab.w2->data, d_pf_q8_act, d_pf_down,
                          d_pf_hit_tiles + batch_tile_off[k], batch_n_tiles[k],
                          WIDTH, INTER, slab.w2_stride, false, stream);
            }
            const uint64_t seq = layer_done_seq.fetch_add(1, std::memory_order_relaxed) + 1;
            check(cudaEventRecord(layer_done_events[seq & (LAYER_EVENT_RING - 1)], stream));
            for (int i = 0; i < n_gpu_exps; ++i) {
                slab.slots[gpu_slots[i]].last_use_seq = seq;
            }
            stats.gpu_launch_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_gl0).count();
        }

        // Phase B: Double-buffered PCIe 4.0 GPU streaming on `pf_copy_stream` + `pf_miss_stream`,
        // running CONCURRENTLY with Phase A on `stream`! Uses AVX2 non-temporal streaming stores.
        if (n_miss_exps > 0) {
            const auto t_m0 = std::chrono::steady_clock::now();
            const size_t exp_bytes = slab.w1_stride + slab.w2_stride;
            const bool zero_copy = !pinned_host_spans.empty();

            int miss_tile_off[NUM_EXPERTS];
            int miss_n_tiles[NUM_EXPERTS];
            int miss_item_off[NUM_EXPERTS];
            int miss_n_items[NUM_EXPERTS];
            int total_m_tiles = 0;
            int total_m_items = 0;
            for (int i = 0; i < n_miss_exps; ++i) {
                const int e = miss_exps[i];
                const int cnt = exp_count[e];
                const float up_sc = layer.up_scale_host[e];
                const float dn_sc = layer.down_scale_host[e];
                const int base = exp_off[e];
                miss_tile_off[i] = total_m_tiles;
                miss_item_off[i] = total_m_items;
                int local_items = 0;
                for (int off = 0; off < cnt; off += 8) {
                    const int c = std::min(8, cnt - off);
                    PrefillTile & tile = h_pf_miss_tiles[total_m_tiles++];
                    tile.slot = 0;
                    tile.count = c;
                    tile.dst_off = local_items;
                    for (int j = 0; j < c; ++j) {
                        tile.tok_idx[j] = exp_tok_pool[base + off + j];
                        tile.slot_k[j] = exp_k_pool[base + off + j];
                        tile.routing[j] = dn_sc * exp_rt_pool[base + off + j];
                        h_pf_miss_scales[total_m_items + local_items + j] = up_sc;
                    }
                    local_items += c;
                }
                miss_n_tiles[i] = total_m_tiles - miss_tile_off[i];
                miss_n_items[i] = local_items;
                total_m_items += local_items;
            }
            check(cudaMemcpyAsync(d_pf_miss_tiles, h_pf_miss_tiles,
                                  total_m_tiles * sizeof(PrefillTile),
                                  cudaMemcpyHostToDevice, pf_miss_stream));
            check(cudaMemcpyAsync(d_pf_miss_scales, h_pf_miss_scales,
                                  total_m_items * sizeof(float),
                                  cudaMemcpyHostToDevice, pf_miss_stream));

            bool stage_compute_busy[2] = {false, false};
            for (int i = 0; i < n_miss_exps; ++i) {
                const int e = miss_exps[i];
                const int b = i & 1;
                const uint8_t * src_w1 = static_cast<const uint8_t *>(layer.w1_cpu->data) +
                                         static_cast<size_t>(e) * layer.w1_stride;
                const uint8_t * src_w2 = static_cast<const uint8_t *>(layer.w2_cpu->data) +
                                         static_cast<size_t>(e) * layer.w2_stride;

                if (zero_copy) {
                    if (stage_compute_busy[b]) {
                        check(cudaStreamWaitEvent(pf_copy_stream, pf_compute_done[b], 0));
                    }
                    check(cudaMemcpyAsync(d_pf_stage[b], src_w1, slab.w1_stride,
                                          cudaMemcpyHostToDevice, pf_copy_stream));
                    check(cudaMemcpyAsync(d_pf_stage[b] + slab.w1_stride, src_w2, slab.w2_stride,
                                          cudaMemcpyHostToDevice, pf_copy_stream));
                } else {
                    if (h2d_in_flight[b]) {
                        check(cudaEventSynchronize(pf_h2d_done[b]));
                        h2d_in_flight[b] = false;
                    }
                    fast_parallel_memcpy_pair(h_pf_stage[b], src_w1, slab.w1_stride,
                                              src_w2, slab.w2_stride);
                    if (stage_compute_busy[b]) {
                        check(cudaStreamWaitEvent(pf_copy_stream, pf_compute_done[b], 0));
                    }
                    check(cudaMemcpyAsync(d_pf_stage[b], h_pf_stage[b], exp_bytes,
                                          cudaMemcpyHostToDevice, pf_copy_stream));
                }
                check(cudaEventRecord(pf_h2d_done[b], pf_copy_stream));
                h2d_in_flight[b] = true;

                check(cudaStreamWaitEvent(pf_miss_stream, pf_h2d_done[b], 0));
                launch_pf(slab.w1_type, d_pf_stage[b], d_pf_q8_x, d_pf_miss_gu,
                          d_pf_miss_tiles + miss_tile_off[i], miss_n_tiles[i],
                          2 * INTER, WIDTH, slab.w1_stride, true, pf_miss_stream);
                check(inkling_prefill_act_q8_1(d_pf_miss_gu, d_pf_miss_scales + miss_item_off[i],
                                               d_pf_miss_q8_act, miss_n_items[i],
                                               INTER, gate_cap, up_cap, pf_miss_stream));
                launch_pf(slab.w2_type, d_pf_stage[b] + slab.w1_stride, d_pf_miss_q8_act, d_pf_down,
                          d_pf_miss_tiles + miss_tile_off[i], miss_n_tiles[i],
                          WIDTH, INTER, slab.w2_stride, false, pf_miss_stream);
                check(cudaEventRecord(pf_compute_done[b], pf_miss_stream));
                stage_compute_busy[b] = true;
            }
            check(cudaEventRecord(pf_miss_done, pf_miss_stream));
            check(cudaStreamWaitEvent(stream, pf_miss_done, 0));
            for (int b = 0; b < 2; ++b) {
                if (h2d_in_flight[b]) check(cudaEventSynchronize(pf_h2d_done[b]));
            }
            check(cudaEventSynchronize(pf_miss_done));
            stats.cpu_miss_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_m0).count();

            // Promote up to 4 hottest missed experts from this chunk to pre-warm decode cache.
            std::array<int, 4> top_e{-1, -1, -1, -1};
            std::array<int, 4> top_c{0, 0, 0, 0};
            for (int i = 0; i < n_miss_exps; ++i) {
                const int e = miss_exps[i];
                const int c = exp_count[e];
                for (int k = 0; k < 4; ++k) {
                    if (c > top_c[k]) {
                        for (int j = 3; j > k; --j) { top_c[j] = top_c[j - 1]; top_e[j] = top_e[j - 1]; }
                        top_c[k] = c; top_e[k] = e;
                        break;
                    }
                }
            }
            for (int k = 0; k < 4 && top_e[k] >= 0; ++k) {
                try_promote(layer_idx, top_e[k]);
            }
        }
        check(inkling_prefill_reduce_slots(d_pf_down, d_output, tokens, WIDTH, stream));
        if (hit_h2d_in_flight) {
            check(cudaEventSynchronize(pf_hit_h2d_done));
        }

        cpu_miss_active.store(false, std::memory_order_relaxed);
    }

    void forward(int layer_idx, int tokens,
                 const float * d_x, const int32_t * d_orig_ids, const float * d_orig_routing,
                 float * d_output, float gate_cap, float up_cap,
                 cudaStream_t stream,
                 int visit_idx = -1,
                 int pred_dst_visit = -1, int pred_dst_layer = -1,
                 const int32_t * d_pred_ids = nullptr, int num_pred_cands = 0, int prefetch_k = 0,
                 const int32_t * d_tail_pred_ids = nullptr, int tail_cands_per_blk = 0) {
        if (layer_idx < 0 || layer_idx >= NUM_LAYERS || tokens < 1 || tokens > MAX_TOKENS)
            throw std::invalid_argument("Invalid ExpertCache::forward arguments");
        const int total_slots = tokens * TOP_K;
        auto & layer = layers[layer_idx];
        auto & slab = slabs[layer.slab_idx];

        const bool have_la2 = enable_staging && d_pred_ids != nullptr && num_pred_cands > 0 &&
                              prefetch_k > 0 && pred_dst_layer >= 0;
        const bool have_tail = enable_staging && d_tail_pred_ids != nullptr && tail_cands_per_blk > 0;
        const int la2_cands = std::min(num_pred_cands, MAX_PRED_CANDS);
        const int tail_cands = std::min(tail_cands_per_blk, MAX_PRED_CANDS);

        // 1. Copy ids + routing + x (36 KB @ N=4, <1.5 us on PCIe 4.0) in ONE sync.
        check(cudaMemcpyAsync(h_ids, d_orig_ids, total_slots * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(h_routing, d_orig_routing, total_slots * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(h_x, d_x, tokens * WIDTH * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        if (have_la2) {
            check(cudaMemcpyAsync(h_pred_ids, d_pred_ids, la2_cands * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream));
        }
        if (have_tail) {
            check(cudaMemcpyAsync(h_tail_pred_ids, d_tail_pred_ids,
                                  6 * tail_cands * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream));
        }
        check(cudaEventRecord(router_ready, stream));
        const auto t_sync0 = std::chrono::steady_clock::now();
        check(cudaEventSynchronize(router_ready));
        stats.router_sync_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_sync0).count();

        // 2. Fire zero-copy DMA prefetches FIRST so copy_stream starts immediately!
        if (have_la2) {
            enqueue_stage_prefetch(pred_dst_visit, pred_dst_layer, h_pred_ids, la2_cands, prefetch_k);
        }
        if (have_tail) {
            for (int b = 0; b < 6; ++b) {
                int dst_blk = 18 + b;
                int dst_k = (dst_blk < 20) ? TAIL0_SLOTS_PER_BLK : TAIL1_SLOTS_PER_BLK;
                enqueue_stage_prefetch(42 + b, dst_blk,
                                       h_tail_pred_ids + b * tail_cands, tail_cands, dst_k);
            }
        }

        // 3. Lookup hot cache + staging bank, group GPU hits by unique slab slot vs CPU misses.
        int hit_count = 0;
        int stage_hit_count = 0;
        int miss_count = 0;
        int32_t cpu_ids_local[MAX_TOKENS * TOP_K];
        std::array<cudaEvent_t, MAX_TOKENS * TOP_K> pending_copy_events{};
        int num_pending_events = 0;
        std::array<std::pair<int, int>, MAX_TOKENS * TOP_K> miss_experts{};
        int num_miss_experts = 0;
        auto [st_beg, st_end] = stage_range(layer.slab_idx, visit_idx, layer_idx);

        int num_groups = 0;
        int max_group_count = 0;
        for (int t = 0; t < tokens; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                const int idx = t * TOP_K + k;
                const int e = h_ids[idx];
                layer.score[e] += layer.weight_per_hit;
                int sl = layer.slot_of[e];
                if (sl >= 0 && slab.promoting[sl].load(std::memory_order_acquire)) {
                    sl = -1;
                }
                bool is_stage = false;
                if (sl < 0 && st_beg < st_end) {
                    for (int s = st_beg; s < st_end; ++s) {
                        const auto & cand = slab.slots[s];
                        if (cand.layer == layer_idx && cand.expert == e) {
                            sl = s;
                            is_stage = true;
                            break;
                        }
                    }
                }
                if (sl >= 0) {
                    auto & slot = slab.slots[sl];
                    slot.last_step = step_id;
                    if (slot.copy_pending) {
                        if (cudaEventQuery(slot.copy_done) == cudaSuccess) {
                            slot.copy_pending = false;
                        } else {
                            pending_copy_events[num_pending_events++] = slot.copy_done;
                            if (is_stage) stats.stage_wait_events++;
                        }
                    }
                    // Coalesce all tokens sharing this slab slot into one unique expert group.
                    int g = -1;
                    for (int gi = 0; gi < num_groups; ++gi) {
                        if (h_plan->slot[gi] == sl) { g = gi; break; }
                    }
                    if (g < 0) {
                        g = num_groups++;
                        h_plan->slot[g] = sl;
                        h_plan->count[g] = 0;
                    }
                    const int pos = h_plan->count[g]++;
                    h_plan->tok_idx[g][pos] = static_cast<uint8_t>(t);
                    h_plan->dst_slot[g][pos] = static_cast<uint8_t>(idx);
                    if (pos + 1 > max_group_count) max_group_count = pos + 1;
                    h_plan->active_slots[hit_count] = static_cast<uint8_t>(idx);

                    h_gpu_routing[idx] = h_routing[idx];
                    cpu_ids_local[idx] = -1;
                    ++hit_count;
                    if (is_stage) {
                        ++stage_hit_count;
                        miss_experts[num_miss_experts++] = {e, sl};
                    }
                } else {
                    h_gpu_routing[idx] = 0.0f;
                    cpu_ids_local[idx] = e;
                    miss_experts[num_miss_experts++] = {e, -1};
                    ++miss_count;
                }
            }
        }
        h_plan->num_groups = num_groups;
        h_plan->num_active = hit_count;

        stats.total_assignments += total_slots;
        stats.gpu_hits += hit_count;
        stats.unique_gpu_groups += num_groups;
        stats.stage_hits += stage_hit_count;
        stats.cpu_misses += miss_count;
        stats.total_layers += 1;
        if (miss_count == 0) stats.zero_miss_layers += 1;

        // 4. Launch expert-grouped GPU hits directly on `stream` (zero ggml interop, 1 weight load/expert).
        if (hit_count > 0) {
            const auto t_gl0 = std::chrono::steady_clock::now();
            for (int i = 0; i < num_pending_events; ++i) {
                check(cudaStreamWaitEvent(stream, pending_copy_events[i], 0));
            }
            check(cudaMemcpyAsync(d_plan, h_plan, sizeof(GroupedMoePlan),
                                  cudaMemcpyHostToDevice, stream));
            const float * routing_ptr = d_orig_routing;
            if (miss_count > 0) {
                check(cudaMemcpyAsync(d_gpu_routing, h_gpu_routing, total_slots * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                routing_ptr = d_gpu_routing;
            }

            auto launch_grouped = [&](ggml_type wtype, const void * w_data, const void * y_q8,
                                      float * dst, int nrows, int ncols, size_t stride_bytes,
                                      bool broadcast_tok) {
                if (wtype == GGML_TYPE_NVFP4) {
                    check(inkling_grouped_moe_nvfp4(
                        w_data, y_q8, dst, d_plan, num_groups, max_group_count,
                        nrows, ncols, stride_bytes, broadcast_tok, stream));
                } else if (wtype == GGML_TYPE_Q5_K) {
                    check(inkling_grouped_moe_q5_k(
                        w_data, y_q8, dst, d_plan, num_groups, max_group_count,
                        nrows, ncols, stride_bytes, broadcast_tok, stream));
                } else if (wtype == GGML_TYPE_Q8_0) {
                    check(inkling_grouped_moe_q8_0(
                        w_data, y_q8, dst, d_plan, num_groups, max_group_count,
                        nrows, ncols, stride_bytes, broadcast_tok, stream));
                } else {
                    throw std::runtime_error("Unsupported slab weight type for grouped MoE");
                }
            };

            check(inkling_quantize_q8_1_rows(d_x, d_q8_x, WIDTH, tokens, stream));
            launch_grouped(slab.w1_type, slab.w1->data, d_q8_x, d_gate_up,
                           2 * INTER, WIDTH, slab.w1_stride, true);
            check(inkling_activate_experts_active(
                d_gate_up, d_orig_ids, layer.up_scale_gpu, d_plan, hit_count,
                d_activated, INTER, gate_cap, up_cap, stream));
            check(inkling_quantize_q8_1_active(d_activated, d_plan, hit_count, d_q8_act, INTER, stream));
            launch_grouped(slab.w2_type, slab.w2->data, d_q8_act, d_down,
                           WIDTH, INTER, slab.w2_stride, false);
            check(inkling_combine_experts(
                d_down, d_orig_ids, layer.down_scale_gpu,
                routing_ptr, d_output, WIDTH, tokens, stream));

            // One cudaEventRecord per layer instead of num_groups per layer (~950 fewer API calls/step).
            const uint64_t seq = layer_done_seq.fetch_add(1, std::memory_order_relaxed) + 1;
            check(cudaEventRecord(layer_done_events[seq & (LAYER_EVENT_RING - 1)], stream));
            for (int g = 0; g < num_groups; ++g) {
                slab.slots[h_plan->slot[g]].last_use_seq = seq;
            }
            stats.gpu_launch_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_gl0).count();
        }

        // 5. Enqueue hot-cache LFU promotions (D2D for stage hits, zero-copy DMA for misses).
        const auto t_pr0 = std::chrono::steady_clock::now();
        int promoted = 0;
        for (int i = 0; i < num_miss_experts && promoted < 4; ++i) {
            const int e = miss_experts[i].first;
            const int st_sl = miss_experts[i].second;
            bool seen = false;
            for (int j = 0; j < i; ++j) {
                if (miss_experts[j].first == e) { seen = true; break; }
            }
            if (seen) continue;
            try_promote(layer_idx, e, false, st_sl, st_sl >= 0 ? stream : nullptr);
            ++promoted;
        }
        stats.promote_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pr0).count();

        // 6. Compute ONLY the remaining uncached & unstaged misses on CPU while GPU runs!
        //    For NVFP4 layers (0..19), use our fused 1-OpenMP grouped AVX2+FMA engine
        //    (1 weight read per unique expert + parallel activation + direct combine).
        if (miss_count > 0) {
            cpu_miss_active.store(true, std::memory_order_relaxed);
            const auto t_cpu0 = std::chrono::steady_clock::now();

            int lo = 0, span = tokens;
            if (slab.w1_type == GGML_TYPE_NVFP4 && slab.w2_type == GGML_TYPE_NVFP4) {
                int act_tok = 0, n_uniq = 0;
                cpu_moe_nvfp4_grouped(
                    layer.w1_cpu->data, layer.w1_stride,
                    layer.w2_cpu->data, layer.w2_stride,
                    layer.up_scale_host.data(), layer.down_scale_host.data(),
                    h_x, cpu_ids_local, h_routing, h_miss_out,
                    tokens, gate_cap, up_cap, 8,
                    &act_tok, &n_uniq, &lo, &span);
                stats.cpu_active_tokens += act_tok;
                stats.cpu_unique_misses += n_uniq;
                if (hit_count == 0 && (lo > 0 || span < tokens)) {
                    if (lo > 0) std::memset(h_miss_out, 0, lo * WIDTH * sizeof(float));
                    if (lo + span < tokens) {
                        std::memset(h_miss_out + (lo + span) * WIDTH, 0,
                                    (tokens - lo - span) * WIDTH * sizeof(float));
                    }
                }
            } else {
                int max_k_miss = 0;
                int active_tokens = 0;
                int active_tok_map[MAX_TOKENS];
                int tok_miss_counts[MAX_TOKENS] = {};
                int uniq_exps[MAX_TOKENS * TOP_K];
                int n_uniq = 0;
                for (int t = 0; t < tokens; ++t) {
                    int c = 0;
                    for (int k = 0; k < TOP_K; ++k) {
                        const int e = cpu_ids_local[t * TOP_K + k];
                        if (e >= 0) {
                            ++c;
                            bool found = false;
                            for (int u = 0; u < n_uniq; ++u) {
                                if (uniq_exps[u] == e) { found = true; break; }
                            }
                            if (!found) uniq_exps[n_uniq++] = e;
                        }
                    }
                    tok_miss_counts[t] = c;
                    if (c > 0) {
                        active_tok_map[active_tokens++] = t;
                        if (c > max_k_miss) max_k_miss = c;
                    }
                }
                stats.cpu_active_tokens += active_tokens;
                stats.cpu_unique_misses += n_uniq;
                lo = active_tok_map[0];
                span = active_tok_map[active_tokens - 1] - lo + 1;

                const int compact_slots = active_tokens * max_k_miss;
                int32_t compact_ids[MAX_TOKENS * TOP_K];
                float compact_routing[MAX_TOKENS * TOP_K];
                for (int a = 0; a < active_tokens; ++a) {
                    const int t = active_tok_map[a];
                    int j = 0;
                    for (int k = 0; k < TOP_K; ++k) {
                        const int e = cpu_ids_local[t * TOP_K + k];
                        if (e >= 0) {
                            compact_ids[a * max_k_miss + j] = e;
                            compact_routing[a * max_k_miss + j] = h_routing[t * TOP_K + k];
                            ++j;
                        }
                    }
                    while (j < max_k_miss) {
                        compact_ids[a * max_k_miss + j] = -1;
                        compact_routing[a * max_k_miss + j] = 0.0f;
                        ++j;
                    }
                }

                auto & w1_entry = cpu_w1_work[layer_idx][active_tokens][max_k_miss];
                if (!w1_entry) w1_entry = std::make_unique<CpuWork>(layer.w1_cpu, active_tokens, 1, max_k_miss, cpu);
                auto & w2_entry = cpu_w2_work[layer_idx][active_tokens][max_k_miss];
                if (!w2_entry) w2_entry = std::make_unique<CpuWork>(layer.w2_cpu, active_tokens, max_k_miss, max_k_miss, cpu);

                float * w1_x = static_cast<float *>(w1_entry->x->data);
                for (int a = 0; a < active_tokens; ++a) {
                    std::memcpy(w1_x + a * WIDTH, h_x + active_tok_map[a] * WIDTH, WIDTH * sizeof(float));
                }
                std::memcpy(w1_entry->ids->data, compact_ids, compact_slots * sizeof(int32_t));
                if (ggml_backend_graph_compute(cpu, w1_entry->graph) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("CPU miss gate_up failed");

                const float * gu_ptr = static_cast<const float *>(w1_entry->y->data);
                float * act_ptr = static_cast<float *>(w2_entry->x->data);
                const float inv_gcap = 1.0f / gate_cap;
                const float inv_ucap = 1.0f / up_cap;
                for (int slot = 0; slot < compact_slots; ++slot) {
                    const int e = compact_ids[slot];
                    if (e < 0) continue;
                    const float sc = layer.up_scale_host[e];
                    const float * gu = gu_ptr + slot * 2 * INTER;
                    float * dst = act_ptr + slot * INTER;
                    for (int c = 0; c < INTER; ++c) {
                        const float g = gu[c] * sc;
                        const float u = gu[INTER + c] * sc;
                        const float sg = std::tanh(g * inv_gcap) * gate_cap;
                        const float su = std::tanh(u * inv_ucap) * up_cap;
                        const float sig = 1.0f / (1.0f + std::exp(-g));
                        dst[c] = sg * sig * su;
                    }
                }

                std::memcpy(w2_entry->ids->data, compact_ids, compact_slots * sizeof(int32_t));
                if (ggml_backend_graph_compute(cpu, w2_entry->graph) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("CPU miss down failed");

                const float * dn_ptr = static_cast<const float *>(w2_entry->y->data);
                std::memset(h_miss_out, 0, tokens * WIDTH * sizeof(float));
                for (int a = 0; a < active_tokens; ++a) {
                    const int t = active_tok_map[a];
                    float * out_row = h_miss_out + t * WIDTH;
                    for (int j = 0; j < tok_miss_counts[t]; ++j) {
                        const int slot = a * max_k_miss + j;
                        const int e = compact_ids[slot];
                        const float fac = layer.down_scale_host[e] * compact_routing[slot];
                        const float * dn = dn_ptr + slot * WIDTH;
                        for (int c = 0; c < WIDTH; ++c) {
                            out_row[c] += dn[c] * fac;
                        }
                    }
                }
            }

            if (hit_count > 0) {
                check(cudaMemcpyAsync(d_miss_out + lo * WIDTH, h_miss_out + lo * WIDTH,
                                      span * WIDTH * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                check(inkling_add_f32(d_output + lo * WIDTH, d_miss_out + lo * WIDTH,
                                      span * WIDTH, stream));
            } else {
                check(cudaMemcpyAsync(d_output, h_miss_out, tokens * WIDTH * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
            }
            stats.cpu_miss_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_cpu0).count();
            cpu_miss_active.store(false, std::memory_order_relaxed);
        }
    }
};
