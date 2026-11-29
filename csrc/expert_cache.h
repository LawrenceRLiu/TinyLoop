#pragma once

#include <cuda_runtime.h>
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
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

class ExpertCache {
public:
    static constexpr int NUM_LAYERS = 24;
    static constexpr int NUM_EXPERTS = 128;
    static constexpr int TOP_K = 8;
    static constexpr int MAX_TOKENS = 8;
    static constexpr int WIDTH = 2304;
    static constexpr int INTER = 1152;
    static constexpr int BOUNCE_SLOTS = 8;
    static constexpr size_t MAX_PROMOTE_QUEUE = 24;

    struct Stats {
        uint64_t total_assignments = 0;
        uint64_t gpu_hits = 0;
        uint64_t cpu_misses = 0;
        uint64_t total_layers = 0;
        uint64_t zero_miss_layers = 0;
        uint64_t promotions_enqueued = 0;
        uint64_t promotions_skipped_hysteresis = 0;
        uint64_t promotions_skipped_queue = 0;
        int slab0_slots = 0;
        int slab1_slots = 0;
        double vram_mib = 0.0;
    };

private:
    struct Slot {
        int layer = -1;
        int expert = -1;
        uint64_t last_step = 0;
        cudaEvent_t use_done = nullptr;
        cudaEvent_t copy_done = nullptr;
        bool copy_pending = false;
        bool promoting = false;
    };

    struct Slab {
        ggml_type w1_type = GGML_TYPE_COUNT;
        ggml_type w2_type = GGML_TYPE_COUNT;
        size_t w1_stride = 0;
        size_t w2_stride = 0;
        int num_slots = 0;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{
            nullptr, ggml_backend_buffer_free};
        ggml_tensor * w1 = nullptr;
        ggml_tensor * w2 = nullptr;
        std::vector<Slot> slots;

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

    struct PromoteJob {
        int slab_idx = 0;
        int slot = 0;
        int layer = 0;
        int expert = 0;
        cudaEvent_t wait_use = nullptr;
    };

    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    std::array<Slab, 2> slabs;
    std::array<LayerInfo, NUM_LAYERS> layers;
    // Keyed by [layer][tokens][n_ids] where n_ids in 1..TOP_K is max misses per token.
    std::array<std::array<std::array<std::unique_ptr<CpuWork>, TOP_K + 1>, MAX_TOKENS + 1>, NUM_LAYERS> cpu_w1_work;
    std::array<std::array<std::array<std::unique_ptr<CpuWork>, TOP_K + 1>, MAX_TOKENS + 1>, NUM_LAYERS> cpu_w2_work;

    // GPU scratch and scale storage.
    float * d_scales = nullptr;
    float * d_gate_up = nullptr;
    float * d_activated = nullptr;
    float * d_down = nullptr;
    float * d_miss_out = nullptr;
    float * d_gpu_routing = nullptr;
    int32_t * d_gpu_ids = nullptr;

    // Pinned host scratch for low-latency D2H/H2D.
    int32_t * h_ids = nullptr;
    float * h_routing = nullptr;
    int32_t * h_gpu_ids = nullptr;
    float * h_gpu_routing = nullptr;
    float * h_x = nullptr;
    float * h_miss_out = nullptr;

    cudaStream_t d2h_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t router_ready = nullptr;
    std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)> ggml_ready{
        nullptr, ggml_backend_event_free};
    std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)> ggml_done{
        nullptr, ggml_backend_event_free};

    // Background async promotion worker with pinned bounce ring.
    std::array<uint8_t *, BOUNCE_SLOTS> bounce_buf{};
    std::array<cudaEvent_t, BOUNCE_SLOTS> bounce_done{};
    size_t bounce_slot_bytes = 0;
    std::mutex cache_mu;
    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::deque<PromoteJob> promote_queue;
    bool stop_worker = false;
    std::thread worker;

    uint64_t step_id = 1;
    Stats stats;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    void worker_loop() {
        check(cudaSetDevice(0));
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        check(cudaThreadExchangeStreamCaptureMode(&mode));
        int bounce_idx = 0;
        while (true) {
            PromoteJob job;
            {
                std::unique_lock<std::mutex> lk(queue_mu);
                queue_cv.wait(lk, [&] { return stop_worker || !promote_queue.empty(); });
                if (stop_worker && promote_queue.empty()) break;
                job = promote_queue.front();
                promote_queue.pop_front();
            }
            auto & slab = slabs[job.slab_idx];
            const auto & layer = layers[job.layer];
            const uint8_t * src_w1 = static_cast<const uint8_t *>(layer.w1_cpu->data) +
                                     static_cast<size_t>(job.expert) * layer.w1_stride;
            const uint8_t * src_w2 = static_cast<const uint8_t *>(layer.w2_cpu->data) +
                                     static_cast<size_t>(job.expert) * layer.w2_stride;

            check(cudaEventSynchronize(bounce_done[bounce_idx]));
            uint8_t * b_w1 = bounce_buf[bounce_idx];
            uint8_t * b_w2 = b_w1 + slab.w1_stride;
            std::memcpy(b_w1, src_w1, slab.w1_stride);
            std::memcpy(b_w2, src_w2, slab.w2_stride);

            if (job.wait_use) {
                check(cudaStreamWaitEvent(copy_stream, job.wait_use, 0));
            }
            check(cudaMemcpyAsync(slab.w1_ptr(job.slot), b_w1, slab.w1_stride,
                                  cudaMemcpyHostToDevice, copy_stream));
            check(cudaMemcpyAsync(slab.w2_ptr(job.slot), b_w2, slab.w2_stride,
                                  cudaMemcpyHostToDevice, copy_stream));
            check(cudaEventRecord(slab.slots[job.slot].copy_done, copy_stream));
            check(cudaEventRecord(bounce_done[bounce_idx], copy_stream));
            bounce_idx = (bounce_idx + 1) % BOUNCE_SLOTS;

            {
                std::lock_guard<std::mutex> lk(cache_mu);
                auto & s = slab.slots[job.slot];
                s.promoting = false;
                s.copy_pending = true;
                layers[job.layer].slot_of[job.expert] = job.slot;
            }
        }
    }

    void allocate_slab(int idx, ggml_type w1_type, ggml_type w2_type,
                       size_t w1_stride, size_t w2_stride, int num_slots) {
        auto & slab = slabs[idx];
        slab.w1_type = w1_type;
        slab.w2_type = w2_type;
        slab.w1_stride = w1_stride;
        slab.w2_stride = w2_stride;
        slab.num_slots = num_slots;
        slab.ctx.reset(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
        if (!slab.ctx) throw std::runtime_error("Cannot allocate ExpertCache slab descriptors");
        slab.w1 = ggml_new_tensor_3d(slab.ctx.get(), w1_type, WIDTH, 2 * INTER, num_slots);
        slab.w2 = ggml_new_tensor_3d(slab.ctx.get(), w2_type, INTER, WIDTH, num_slots);
        if (slab.w1->nb[2] != w1_stride || slab.w2->nb[2] != w2_stride)
            throw std::runtime_error("ExpertCache slab stride mismatch");
        slab.buf.reset(ggml_backend_alloc_ctx_tensors(slab.ctx.get(), gpu));
        if (!slab.buf) throw std::runtime_error("Cannot allocate ExpertCache GPU slab");
        ggml_backend_buffer_set_usage(slab.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        slab.slots.resize(num_slots);
        for (auto & s : slab.slots) {
            check(cudaEventCreateWithFlags(&s.use_done, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&s.copy_done, cudaEventDisableTiming));
        }
    }

    // Caller must hold cache_mu.
    void try_promote_locked(int layer_idx, int expert_idx, bool force_seed = false) {
        auto & layer = layers[layer_idx];
        if (layer.slot_of[expert_idx] >= 0) return;
        auto & slab = slabs[layer.slab_idx];
        if (slab.num_slots <= 0) return;

        size_t q_len = 0;
        {
            std::lock_guard<std::mutex> qlk(queue_mu);
            q_len = promote_queue.size();
        }
        if (q_len >= MAX_PROMOTE_QUEUE) {
            stats.promotions_skipped_queue++;
            return;
        }

        // Check if this (layer, expert) is already in flight.
        for (const auto & s : slab.slots) {
            if (s.promoting && s.layer == layer_idx && s.expert == expert_idx) return;
        }

        int victim = -1;
        float victim_score = std::numeric_limits<float>::infinity();
        for (int s = 0; s < slab.num_slots; ++s) {
            const auto & sl = slab.slots[s];
            if (sl.promoting) continue;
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

        auto & vslot = slab.slots[victim];
        if (vslot.layer >= 0) {
            layers[vslot.layer].slot_of[vslot.expert] = -1;
        }
        vslot.layer = layer_idx;
        vslot.expert = expert_idx;
        vslot.promoting = true;
        vslot.copy_pending = false;
        vslot.last_step = step_id;
        stats.promotions_enqueued++;

        {
            std::lock_guard<std::mutex> qlk(queue_mu);
            promote_queue.push_back(PromoteJob{
                layer.slab_idx, victim, layer_idx, expert_idx, vslot.use_done
            });
        }
        queue_cv.notify_one();
    }

    void prefill_initial_slots() {
        // Warm-populate Slab 0 across blk.6..17 first (looped layers get 3x visits),
        // then Slab 1 across blk.20..23, synchronously at startup so token 1 is fast.
        // Initial scores stay 0.0 so real prompt experts immediately replace unused ones.
        auto seed_slot = [&](int slab_idx, int slot, int layer_idx, int expert_idx) {
            auto & slab = slabs[slab_idx];
            auto & layer = layers[layer_idx];
            const uint8_t * src_w1 = static_cast<const uint8_t *>(layer.w1_cpu->data) +
                                     static_cast<size_t>(expert_idx) * layer.w1_stride;
            const uint8_t * src_w2 = static_cast<const uint8_t *>(layer.w2_cpu->data) +
                                     static_cast<size_t>(expert_idx) * layer.w2_stride;
            check(cudaMemcpy(slab.w1_ptr(slot), src_w1, slab.w1_stride, cudaMemcpyHostToDevice));
            check(cudaMemcpy(slab.w2_ptr(slot), src_w2, slab.w2_stride, cudaMemcpyHostToDevice));
            slab.slots[slot].layer = layer_idx;
            slab.slots[slot].expert = expert_idx;
            slab.slots[slot].last_step = 0;
            slab.slots[slot].copy_pending = false;
            slab.slots[slot].promoting = false;
            layer.slot_of[expert_idx] = slot;
        };

        int s0 = 0;
        for (int e = 0; e < NUM_EXPERTS && s0 < slabs[0].num_slots; ++e) {
            for (int l = 6; l < 18 && s0 < slabs[0].num_slots; ++l) {
                seed_slot(0, s0++, l, e);
            }
        }
        int s1 = 0;
        for (int e = 0; e < NUM_EXPERTS && s1 < slabs[1].num_slots; ++e) {
            for (int l = 20; l < 24 && s1 < slabs[1].num_slots; ++l) {
                seed_slot(1, s1++, l, e);
            }
        }
    }

public:
    ExpertCache(const std::unordered_map<std::string, ggml_tensor *> & tensors,
                ggml_backend_t gpu_backend, ggml_backend_t cpu_backend,
                int budget_mib, int reserve_mib = 1536)
        : gpu(gpu_backend), cpu(cpu_backend) {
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

        // Upload all 24 layers' up/down scales to GPU in one tiny 24 KiB buffer.
        check(cudaMalloc(&d_scales, NUM_LAYERS * 2 * NUM_EXPERTS * sizeof(float)));
        for (int l = 0; l < NUM_LAYERS; ++l) {
            layers[l].up_scale_gpu = d_scales + (2 * l) * NUM_EXPERTS;
            layers[l].down_scale_gpu = d_scales + (2 * l + 1) * NUM_EXPERTS;
            check(cudaMemcpy(layers[l].up_scale_gpu, layers[l].up_scale_host.data(),
                             NUM_EXPERTS * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(layers[l].down_scale_gpu, layers[l].down_scale_host.data(),
                             NUM_EXPERTS * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Split budget between Slab 0 (blk.0..19 NVFP4) and Slab 1 (blk.20..23 Q5_K/Q8_0).
        const size_t s0_exp_bytes = layers[0].w1_stride + layers[0].w2_stride;
        const size_t s1_exp_bytes = layers[20].w1_stride + layers[20].w2_stride;
        const size_t total_budget = static_cast<size_t>(target_mib) * 1024ULL * 1024ULL;
        const size_t s1_budget = static_cast<size_t>(total_budget * 0.185);
        int s1_slots = std::clamp(static_cast<int>(s1_budget / s1_exp_bytes), 32, 4 * NUM_EXPERTS);
        size_t s0_budget = total_budget > static_cast<size_t>(s1_slots) * s1_exp_bytes
                               ? total_budget - static_cast<size_t>(s1_slots) * s1_exp_bytes
                               : 64 * s0_exp_bytes;
        int s0_slots = std::clamp(static_cast<int>(s0_budget / s0_exp_bytes), 64, 20 * NUM_EXPERTS);

        allocate_slab(0, layers[0].w1_cpu->type, layers[0].w2_cpu->type,
                      layers[0].w1_stride, layers[0].w2_stride, s0_slots);
        allocate_slab(1, layers[20].w1_cpu->type, layers[20].w2_cpu->type,
                      layers[20].w1_stride, layers[20].w2_stride, s1_slots);
        stats.slab0_slots = s0_slots;
        stats.slab1_slots = s1_slots;
        stats.vram_mib = static_cast<double>(s0_slots * s0_exp_bytes + s1_slots * s1_exp_bytes) /
                         (1024.0 * 1024.0);

        // Pre-allocate GPU scratch for up to MAX_TOKENS=8.
        check(cudaMalloc(&d_gate_up, MAX_TOKENS * TOP_K * 2 * INTER * sizeof(float)));
        check(cudaMalloc(&d_activated, MAX_TOKENS * TOP_K * INTER * sizeof(float)));
        check(cudaMalloc(&d_down, MAX_TOKENS * TOP_K * WIDTH * sizeof(float)));
        check(cudaMalloc(&d_miss_out, MAX_TOKENS * WIDTH * sizeof(float)));
        check(cudaMalloc(&d_gpu_routing, MAX_TOKENS * TOP_K * sizeof(float)));
        check(cudaMalloc(&d_gpu_ids, MAX_TOKENS * TOP_K * sizeof(int32_t)));

        // Pinned host scratch.
        check(cudaMallocHost(&h_ids, MAX_TOKENS * TOP_K * sizeof(int32_t)));
        check(cudaMallocHost(&h_routing, MAX_TOKENS * TOP_K * sizeof(float)));
        check(cudaMallocHost(&h_gpu_ids, MAX_TOKENS * TOP_K * sizeof(int32_t)));
        check(cudaMallocHost(&h_gpu_routing, MAX_TOKENS * TOP_K * sizeof(float)));
        check(cudaMallocHost(&h_x, MAX_TOKENS * WIDTH * sizeof(float)));
        check(cudaMallocHost(&h_miss_out, MAX_TOKENS * WIDTH * sizeof(float)));

        check(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&router_ready, cudaEventDisableTiming));
        auto dev = ggml_backend_get_device(gpu);
        ggml_ready.reset(ggml_backend_event_new(dev));
        ggml_done.reset(ggml_backend_event_new(dev));
        if (!ggml_ready || !ggml_done) throw std::runtime_error("ExpertCache CUDA event interop unavailable");

        bounce_slot_bytes = std::max(s0_exp_bytes, s1_exp_bytes);
        for (int b = 0; b < BOUNCE_SLOTS; ++b) {
            check(cudaMallocHost(&bounce_buf[b], bounce_slot_bytes));
            check(cudaEventCreateWithFlags(&bounce_done[b], cudaEventDisableTiming));
        }

        prefill_initial_slots();
        worker = std::thread(&ExpertCache::worker_loop, this);
    }

    ~ExpertCache() {
        {
            std::lock_guard<std::mutex> lk(queue_mu);
            stop_worker = true;
        }
        queue_cv.notify_all();
        if (worker.joinable()) worker.join();
        cudaStreamSynchronize(copy_stream);
        cudaStreamSynchronize(d2h_stream);

        for (int b = 0; b < BOUNCE_SLOTS; ++b) {
            if (bounce_buf[b]) cudaFreeHost(bounce_buf[b]);
            if (bounce_done[b]) cudaEventDestroy(bounce_done[b]);
        }
        for (auto & slab : slabs) {
            for (auto & s : slab.slots) {
                if (s.use_done) cudaEventDestroy(s.use_done);
                if (s.copy_done) cudaEventDestroy(s.copy_done);
            }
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
        if (d_scales) cudaFree(d_scales);
        if (d_gate_up) cudaFree(d_gate_up);
        if (d_activated) cudaFree(d_activated);
        if (d_down) cudaFree(d_down);
        if (d_miss_out) cudaFree(d_miss_out);
        if (d_gpu_routing) cudaFree(d_gpu_routing);
        if (d_gpu_ids) cudaFree(d_gpu_ids);
    }

    void begin_step() {
        std::lock_guard<std::mutex> lk(cache_mu);
        ++step_id;
        for (auto & l : layers) {
            for (float & s : l.score) s *= 0.92f;
        }
    }

    // Touch expert IDs during prefill so LFU scores and background promotions warm up.
    void touch_experts(int layer_idx, const int32_t * host_ids, int count) {
        if (layer_idx < 0 || layer_idx >= NUM_LAYERS || count <= 0) return;
        std::array<int, NUM_EXPERTS> counts{};
        for (int i = 0; i < count; ++i) {
            int e = host_ids[i];
            if (e >= 0 && e < NUM_EXPERTS) counts[e]++;
        }
        std::lock_guard<std::mutex> lk(cache_mu);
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
                try_promote_locked(layer_idx, e);
                ++promoted;
            }
        }
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(cache_mu);
        int s0 = stats.slab0_slots;
        int s1 = stats.slab1_slots;
        double vm = stats.vram_mib;
        stats = Stats{};
        stats.slab0_slots = s0;
        stats.slab1_slots = s1;
        stats.vram_mib = vm;
    }

    Stats get_stats() {
        std::lock_guard<std::mutex> lk(cache_mu);
        return stats;
    }

    // Execute one MoE layer for 1 <= tokens <= 8 using GPU slab hits + CPU misses.
    void forward(int layer_idx, int tokens,
                 const float * d_x, const int32_t * d_orig_ids, const float * d_orig_routing,
                 float * d_output, float gate_cap, float up_cap,
                 cudaStream_t stream) {
        if (layer_idx < 0 || layer_idx >= NUM_LAYERS || tokens < 1 || tokens > MAX_TOKENS)
            throw std::invalid_argument("Invalid ExpertCache::forward arguments");
        const int total_slots = tokens * TOP_K;
        auto & layer = layers[layer_idx];
        auto & slab = slabs[layer.slab_idx];

        // 1. Copy ids + routing (<= 512 bytes) to pinned host and wait for router completion.
        check(cudaMemcpyAsync(h_ids, d_orig_ids, total_slots * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(h_routing, d_orig_routing, total_slots * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaEventRecord(router_ready, stream));
        check(cudaEventSynchronize(router_ready));

        // 2. Host lookup, partition hits vs misses, update Decaying-LFU, enqueue promotions.
        int hit_count = 0;
        int miss_count = 0;
        int32_t cpu_ids_local[MAX_TOKENS * TOP_K];
        std::array<int, MAX_TOKENS * TOP_K> hit_slots_used{};
        int num_hit_slots_used = 0;
        std::array<cudaEvent_t, MAX_TOKENS * TOP_K> pending_copy_events{};
        int num_pending_events = 0;

        {
            std::lock_guard<std::mutex> lk(cache_mu);
            std::array<int, MAX_TOKENS * TOP_K> miss_experts{};
            int num_miss_experts = 0;

            int any_hit_slot = -1;
            for (int t = 0; t < tokens; ++t) {
                for (int k = 0; k < TOP_K; ++k) {
                    const int idx = t * TOP_K + k;
                    const int e = h_ids[idx];
                    layer.score[e] += layer.weight_per_hit;
                    const int sl = layer.slot_of[e];
                    if (sl >= 0) {
                        auto & slot = slab.slots[sl];
                        slot.last_step = step_id;
                        if (slot.copy_pending) {
                            if (cudaEventQuery(slot.copy_done) == cudaSuccess) {
                                slot.copy_pending = false;
                            } else {
                                pending_copy_events[num_pending_events++] = slot.copy_done;
                            }
                        }
                        h_gpu_ids[idx] = sl;
                        h_gpu_routing[idx] = h_routing[idx];
                        cpu_ids_local[idx] = -1;
                        hit_slots_used[num_hit_slots_used++] = sl;
                        if (any_hit_slot < 0) any_hit_slot = sl;
                        ++hit_count;
                    } else {
                        h_gpu_ids[idx] = -1;
                        h_gpu_routing[idx] = 0.0f;
                        cpu_ids_local[idx] = e;
                        miss_experts[num_miss_experts++] = e;
                        ++miss_count;
                    }
                }
            }
            if (hit_count > 0 && miss_count > 0) {
                for (int idx = 0; idx < total_slots; ++idx) {
                    if (h_gpu_ids[idx] < 0) h_gpu_ids[idx] = any_hit_slot;
                }
            }

            stats.total_assignments += total_slots;
            stats.gpu_hits += hit_count;
            stats.cpu_misses += miss_count;
            stats.total_layers += 1;
            if (miss_count == 0) stats.zero_miss_layers += 1;

            // Enqueue async promotions for unique missed experts (up to 4 per layer).
            int promoted = 0;
            for (int i = 0; i < num_miss_experts && promoted < 4; ++i) {
                int e = miss_experts[i];
                bool seen = false;
                for (int j = 0; j < i; ++j) {
                    if (miss_experts[j] == e) { seen = true; break; }
                }
                if (seen) continue;
                try_promote_locked(layer_idx, e);
                ++promoted;
            }
        }

        // 3. Launch GPU hits asynchronously on `stream` (overlapped with CPU misses!).
        if (hit_count > 0) {
            for (int i = 0; i < num_pending_events; ++i) {
                check(cudaStreamWaitEvent(stream, pending_copy_events[i], 0));
            }
            check(cudaMemcpyAsync(d_gpu_ids, h_gpu_ids, total_slots * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
            const float * routing_ptr = d_orig_routing;
            if (miss_count > 0) {
                check(cudaMemcpyAsync(d_gpu_routing, h_gpu_routing, total_slots * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                routing_ptr = d_gpu_routing;
            }

            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx{
                ggml_init({6 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
            auto * input = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, WIDTH, 1, tokens);
            auto * selected = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_I32, TOP_K, tokens);
            auto * first = ggml_mul_mat_id(gctx.get(), slab.w1, input, selected);
            auto * hidden = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, INTER, TOP_K, tokens);
            auto * second = ggml_mul_mat_id(gctx.get(), slab.w2, hidden, selected);
            input->data = const_cast<float *>(d_x);
            selected->data = d_gpu_ids;
            first->data = d_gate_up;
            hidden->data = d_activated;
            second->data = d_down;

            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(gpu->context);
            auto run_matvec = [&](ggml_tensor * w, ggml_tensor * src, ggml_tensor * sel, ggml_tensor * dst) {
                check(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ggml_ready->context), stream));
                ggml_backend_event_wait(gpu, ggml_ready.get());
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, w, src, sel, dst, nullptr);
                ggml_backend_event_record(ggml_done.get(), gpu);
                check(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(ggml_done->context), 0));
            };

            run_matvec(slab.w1, input, selected, first);
            check(inkling_activate_experts(
                d_gate_up, d_orig_ids, layer.up_scale_gpu,
                d_activated, INTER, tokens, gate_cap, up_cap, stream));
            run_matvec(slab.w2, hidden, selected, second);
            check(inkling_combine_experts(
                d_down, d_orig_ids, layer.down_scale_gpu,
                routing_ptr, d_output, WIDTH, tokens, stream));

            // Record use_done events so background worker never overwrites active slots.
            for (int i = 0; i < num_hit_slots_used; ++i) {
                int sl = hit_slots_used[i];
                bool dup = false;
                for (int j = 0; j < i; ++j) {
                    if (hit_slots_used[j] == sl) { dup = true; break; }
                }
                if (!dup) {
                    check(cudaEventRecord(slab.slots[sl].use_done, stream));
                }
            }
        }

        // 4. If there were misses, compute ONLY the missed slots on CPU while GPU runs!
        if (miss_count > 0) {
            check(cudaMemcpyAsync(h_x, d_x, tokens * WIDTH * sizeof(float),
                                  cudaMemcpyDeviceToHost, d2h_stream));
            check(cudaStreamSynchronize(d2h_stream));

            // Compact per-token misses from TOP_K=8 down to max_k_miss (usually 1..2),
            // slashing ggml CPU from_float quantization and zero-fill overhead by 4-8x.
            int max_k_miss = 0;
            int tok_miss_counts[MAX_TOKENS] = {};
            for (int t = 0; t < tokens; ++t) {
                int c = 0;
                for (int k = 0; k < TOP_K; ++k) {
                    if (cpu_ids_local[t * TOP_K + k] >= 0) ++c;
                }
                tok_miss_counts[t] = c;
                if (c > max_k_miss) max_k_miss = c;
            }
            const int compact_slots = tokens * max_k_miss;
            int32_t compact_ids[MAX_TOKENS * TOP_K];
            float compact_routing[MAX_TOKENS * TOP_K];
            for (int t = 0; t < tokens; ++t) {
                int j = 0;
                for (int k = 0; k < TOP_K; ++k) {
                    const int e = cpu_ids_local[t * TOP_K + k];
                    if (e >= 0) {
                        compact_ids[t * max_k_miss + j] = e;
                        compact_routing[t * max_k_miss + j] = h_routing[t * TOP_K + k];
                        ++j;
                    }
                }
                while (j < max_k_miss) {
                    compact_ids[t * max_k_miss + j] = -1;
                    compact_routing[t * max_k_miss + j] = 0.0f;
                    ++j;
                }
            }

            auto & w1_entry = cpu_w1_work[layer_idx][tokens][max_k_miss];
            if (!w1_entry) w1_entry = std::make_unique<CpuWork>(layer.w1_cpu, tokens, 1, max_k_miss, cpu);
            auto & w2_entry = cpu_w2_work[layer_idx][tokens][max_k_miss];
            if (!w2_entry) w2_entry = std::make_unique<CpuWork>(layer.w2_cpu, tokens, max_k_miss, max_k_miss, cpu);

            std::memcpy(w1_entry->x->data, h_x, tokens * WIDTH * sizeof(float));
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
            for (int t = 0; t < tokens; ++t) {
                float * out_row = h_miss_out + t * WIDTH;
                for (int j = 0; j < tok_miss_counts[t]; ++j) {
                    const int slot = t * max_k_miss + j;
                    const int e = compact_ids[slot];
                    const float fac = layer.down_scale_host[e] * compact_routing[slot];
                    const float * dn = dn_ptr + slot * WIDTH;
                    for (int c = 0; c < WIDTH; ++c) {
                        out_row[c] += dn[c] * fac;
                    }
                }
            }

            if (hit_count > 0) {
                check(cudaMemcpyAsync(d_miss_out, h_miss_out, tokens * WIDTH * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                check(inkling_add_f32(d_output, d_miss_out, tokens * WIDTH, stream));
            } else {
                check(cudaMemcpyAsync(d_output, h_miss_out, tokens * WIDTH * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
            }
        }
    }
};
