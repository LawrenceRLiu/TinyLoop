#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "llama.h"
#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "expert_cache.h"

// Internal accessor in the pinned llama.cpp revision, also used by its quantization tests.
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);
struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
// Kernel entry points exported by the pinned ggml-cuda library.
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &, const ggml_tensor *,
                            const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
                            const ggml_cuda_mm_fusion_args_host *);
void ggml_cuda_mul_mat_q(ggml_backend_cuda_context &, const ggml_tensor *,
                        const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
                        const ggml_cuda_mm_fusion_args_host *);
void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context &, const ggml_tensor *,
                            const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
                            const ggml_cuda_mm_fusion_args_host *);
bool ggml_cuda_should_use_mmvf(const ggml_tensor *, int, int, int64_t);
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &, ggml_tensor *);
bool ggml_cuda_flash_attn_ext_supported(int, const ggml_tensor *);
size_t ggml_cuda_flash_attn_ext_get_alloc_size(int, const ggml_tensor *);
cudaError_t inkling_activate_experts(const float *, const int *, const float *, float *, int, int, float, float, cudaStream_t);
cudaError_t inkling_combine_experts(const float *, const int *, const float *, const float *, float *, int, int, cudaStream_t);

class PackedOps {
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    Backend cpu{ggml_backend_cpu_init(), ggml_backend_free};
    Backend gpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr), ggml_backend_free};
    std::unordered_map<std::string, ggml_tensor *> tensors;
    struct PackedWeights {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    };
    std::vector<PackedWeights> attention_weights;
    std::unique_ptr<ExpertCache> expert_cache;
    bool shared_q8 = false;

    struct Workspace {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
        struct { ggml_tensor *input, *selected, *output; ggml_cgraph *graph; } nodes;

        Workspace(ggml_tensor *w, const std::string &name, const std::vector<int64_t> &shape,
                  bool routed, ggml_backend_t backend) {
            context.reset(ggml_init({ggml_graph_overhead_custom(16, false) + 8 * ggml_tensor_overhead(), nullptr, true}));
            if (!context) throw std::runtime_error("Cannot allocate packed graph");
            auto g = context.get();
            nodes.input = routed ? ggml_new_tensor_3d(g, GGML_TYPE_F32, shape[2], shape[1], shape[0])
                                 : ggml_new_tensor_2d(g, GGML_TYPE_F32, shape[2], shape[0]);
            nodes.selected = routed ? ggml_new_tensor_2d(g, GGML_TYPE_I32, 8, shape[0]) : nullptr;
            nodes.output = routed ? ggml_mul_mat_id(g, w, nodes.input, nodes.selected) : ggml_mul_mat(g, w, nodes.input);
            if (w->type == GGML_TYPE_NVFP4) ggml_prec_set_acc(nodes.output, GGML_PREC_BF16);
            if (name == "output.weight") ggml_prec_set_acc(nodes.output, GGML_PREC_F32);
            nodes.graph = ggml_new_graph_custom(g, 16, false);
            ggml_build_forward_expand(nodes.graph, nodes.output);
            buffer.reset(ggml_backend_alloc_ctx_tensors(g, backend));
            if (!buffer) throw std::runtime_error("Packed projection workspace allocation failed");
        }
    };

    using Event = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>;
    std::map<std::tuple<std::string, int64_t, int64_t>, std::unique_ptr<Workspace>> decode_plans;
    Event ready{nullptr, ggml_backend_event_free}, done{nullptr, ggml_backend_event_free};
    cudaEvent_t copied = nullptr;
    pybind11::object current_stream;
    bool async_decode = false;
    bool recording_loop = false;
    int compute_capability = 0, warp_size = 0;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    static void transfer(void * dst, const void * src, size_t bytes, bool device) {
        if (device) {
            auto status = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        } else {
            std::memcpy(dst, src, bytes);
        }
    }

    static void * data(const pybind11::object & tensor, bool gpu, const char * dtype) {
        if (!tensor.attr("is_contiguous")().cast<bool>() ||
            tensor.attr("is_cuda").cast<bool>() != gpu ||
            pybind11::str(tensor.attr("dtype")).cast<std::string>() != dtype)
            throw std::invalid_argument("Unexpected PyTorch tensor device, dtype, or strides");
        return reinterpret_cast<void *>(tensor.attr("data_ptr")().cast<uintptr_t>());
    }

    void prepare_events() {
        if (current_stream) return;
        auto device = ggml_backend_get_device(gpu.get());
        ready.reset(ggml_backend_event_new(device));
        done.reset(ggml_backend_event_new(device));
        if (!ready || !done) throw std::runtime_error("CUDA event interop unavailable");
        current_stream = pybind11::module_::import("torch.cuda").attr("current_stream");
    }

    cudaStream_t torch_stream() {
        prepare_events();
        return reinterpret_cast<cudaStream_t>(current_stream().attr("cuda_stream").cast<uintptr_t>());
    }

    void begin_native(cudaStream_t stream) {
        check(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ready->context), stream));
        ggml_backend_event_wait(gpu.get(), ready.get());
    }

    void end_native(cudaStream_t stream) {
        ggml_backend_event_record(done.get(), gpu.get());
        check(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(done->context), 0));
    }

    void matvec(ggml_tensor * weight, ggml_tensor * input, ggml_tensor * ids,
                ggml_tensor * result, cudaStream_t stream) {
        begin_native(stream);
        ggml_cuda_mul_mat_vec_q(*static_cast<ggml_backend_cuda_context *>(gpu->context),
                               weight, input, ids, result, nullptr);
        end_native(stream);
    }

public:
    void init_expert_cache(int budget_mib, int reserve_mib = 1536, bool staging = false) {
        expert_cache = std::make_unique<ExpertCache>(tensors, gpu.get(), cpu.get(), budget_mib, reserve_mib, staging);
    }
    bool has_expert_cache() const { return expert_cache != nullptr; }
    void expert_cache_step() {
        if (expert_cache) expert_cache->begin_step();
    }
    void expert_cache_reset_stats() {
        if (expert_cache) expert_cache->reset_stats();
    }
    void expert_cache_touch(int layer_idx, pybind11::object ids_cpu) {
        if (!expert_cache) return;
        auto count = ids_cpu.attr("numel")().cast<int>();
        const auto * ptr = static_cast<const int32_t *>(data(ids_cpu, false, "torch.int32"));
        expert_cache->touch_experts(layer_idx, ptr, count);
    }
    pybind11::dict expert_cache_stats() {
        pybind11::dict d;
        if (!expert_cache) return d;
        auto s = expert_cache->get_stats();
        d["total_assignments"] = s.total_assignments;
        d["gpu_hits"] = s.gpu_hits;
        d["unique_gpu_groups"] = s.unique_gpu_groups;
        d["stage_hits"] = s.stage_hits;
        d["cpu_misses"] = s.cpu_misses;
        d["hit_rate"] = s.total_assignments ? static_cast<double>(s.gpu_hits) / s.total_assignments : 0.0;
        d["stage_hit_rate"] = s.total_assignments ? static_cast<double>(s.stage_hits) / s.total_assignments : 0.0;
        d["total_layers"] = s.total_layers;
        d["zero_miss_layers"] = s.zero_miss_layers;
        d["cpu_active_tokens"] = s.cpu_active_tokens;
        d["cpu_unique_misses"] = s.cpu_unique_misses;
        d["promotions_enqueued"] = s.promotions_enqueued;
        d["d2d_promotions"] = s.d2d_promotions;
        d["prefetches_enqueued"] = s.prefetches_enqueued;
        d["stage_wait_events"] = s.stage_wait_events;
        d["promotions_skipped_hysteresis"] = s.promotions_skipped_hysteresis;
        d["promotions_skipped_queue"] = s.promotions_skipped_queue;
        d["cpu_miss_ms"] = s.cpu_miss_ms;
        d["router_sync_ms"] = s.router_sync_ms;
        d["gpu_launch_ms"] = s.gpu_launch_ms;
        d["promote_ms"] = s.promote_ms;
        d["slab0_slots"] = s.slab0_slots;
        d["slab1_slots"] = s.slab1_slots;
        d["slab0_stage_slots"] = s.slab0_stage_slots;
        d["slab1_stage_slots"] = s.slab1_stage_slots;
        d["vram_mib"] = s.vram_mib;
        return d;
    }
    pybind11::object cached_experts(int layer_idx, pybind11::object x, pybind11::object ids,
                                    pybind11::object routing, float gate_cap, float up_cap,
                                    int visit_idx = -1,
                                    int pred_dst_visit = -1, int pred_dst_layer = -1,
                                    pybind11::object pred_ids = pybind11::none(), int prefetch_k = 0,
                                    pybind11::object tail_pred_ids = pybind11::none()) {
        namespace py = pybind11;
        if (!expert_cache) throw std::runtime_error("Dynamic expert cache not initialized");
        auto x_shape = x.attr("shape").cast<std::vector<int64_t>>();
        const int tokens = x_shape.size() == 2 ? static_cast<int>(x_shape[0]) : 0;
        if (tokens < 1 || tokens > 512 || x_shape[1] != ExpertCache::WIDTH ||
            ids.attr("numel")().cast<int64_t>() != 8 * tokens ||
            routing.attr("numel")().cast<int64_t>() != 8 * tokens)
            throw std::invalid_argument("Incompatible cached_experts shapes");
        auto output = x.attr("new_empty")(py::make_tuple(tokens, ExpertCache::WIDTH));
        auto stream = torch_stream();
        const auto * x_ptr = static_cast<const float *>(data(x, true, "torch.float32"));
        const auto * id_ptr = static_cast<const int32_t *>(data(ids, true, "torch.int32"));
        const auto * rt_ptr = static_cast<const float *>(data(routing, true, "torch.float32"));
        auto * out_ptr = static_cast<float *>(data(output, true, "torch.float32"));
        const int32_t * pred_ptr = nullptr;
        int num_pred = 0;
        if (!pred_ids.is_none() && tokens <= ExpertCache::MAX_TOKENS) {
            pred_ptr = static_cast<const int32_t *>(data(pred_ids, true, "torch.int32"));
            num_pred = pred_ids.attr("numel")().cast<int>();
        }
        const int32_t * tail_ptr = nullptr;
        int tail_cands = 0;
        if (!tail_pred_ids.is_none() && tokens <= ExpertCache::MAX_TOKENS) {
            tail_ptr = static_cast<const int32_t *>(data(tail_pred_ids, true, "torch.int32"));
            tail_cands = tail_pred_ids.attr("numel")().cast<int>() / 6;
        }
        if (tokens > ExpertCache::MAX_TOKENS) {
            expert_cache->forward_prefill(
                layer_idx, tokens, x_ptr, id_ptr, rt_ptr, out_ptr, gate_cap, up_cap, stream);
            return output;
        }
        for (int off = 0; off < tokens; off += ExpertCache::MAX_TOKENS) {
            const int chunk = std::min(ExpertCache::MAX_TOKENS, tokens - off);
            expert_cache->forward(
                layer_idx, chunk,
                x_ptr + static_cast<size_t>(off) * ExpertCache::WIDTH,
                id_ptr + static_cast<size_t>(off) * ExpertCache::TOP_K,
                rt_ptr + static_cast<size_t>(off) * ExpertCache::TOP_K,
                out_ptr + static_cast<size_t>(off) * ExpertCache::WIDTH,
                gate_cap, up_cap, stream,
                visit_idx,
                off == 0 ? pred_dst_visit : -1,
                off == 0 ? pred_dst_layer : -1,
                off == 0 ? pred_ptr : nullptr,
                off == 0 ? num_pred : 0,
                off == 0 ? prefetch_k : 0,
                off == 0 ? tail_ptr : nullptr,
                off == 0 ? tail_cands : 0);
        }
        return output;
    }

    void cached_experts_raw(int layer_idx, int tokens,
                            uintptr_t x_ptr, uintptr_t ids_ptr, uintptr_t routing_ptr,
                            uintptr_t out_ptr, float gate_cap, float up_cap,
                            uintptr_t stream_ptr,
                            int visit_idx = -1,
                            int pred_dst_visit = -1, int pred_dst_layer = -1,
                            uintptr_t pred_ids_ptr = 0, int num_pred = 0, int prefetch_k = 0,
                            uintptr_t tail_pred_ids_ptr = 0, int tail_cands = 0) {
        if (!expert_cache) throw std::runtime_error("Dynamic expert cache not initialized");
        expert_cache->forward(
            layer_idx, tokens,
            reinterpret_cast<const float *>(x_ptr),
            reinterpret_cast<const int32_t *>(ids_ptr),
            reinterpret_cast<const float *>(routing_ptr),
            reinterpret_cast<float *>(out_ptr),
            gate_cap, up_cap,
            reinterpret_cast<cudaStream_t>(stream_ptr),
            visit_idx, pred_dst_visit, pred_dst_layer,
            reinterpret_cast<const int32_t *>(pred_ids_ptr), num_pred, prefetch_k,
            reinterpret_cast<const int32_t *>(tail_pred_ids_ptr), tail_cands);
    }

    void add_q8_weight(const std::string & name, const std::string & raw, int64_t ne0, int64_t ne1) {
        PackedWeights packed;
        packed.context.reset(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
        if (!packed.context) throw std::runtime_error("Cannot allocate Q8_0 weight descriptor");
        auto * ctx = packed.context.get();
        auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne0, ne1);
        if (ggml_nbytes(tensor) != raw.size())
            throw std::invalid_argument("Q8_0 byte size mismatch for " + name);
        packed.buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, gpu.get()));
        if (!packed.buffer) throw std::runtime_error("Cannot allocate Q8_0 weight buffer for " + name);
        ggml_backend_buffer_set_usage(packed.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tensor, raw.data(), 0, raw.size());
        tensors[name] = tensor;
        attention_weights.push_back(std::move(packed));
    }

    pybind11::object experts(const std::string & prefix, pybind11::object x,
                            pybind11::object ids, pybind11::object routing,
                            pybind11::object up_scale, pybind11::object down_scale,
                            float gate_cap, float up_cap) {
        namespace py = pybind11;
        auto * w1 = tensors.at(prefix + "gate_up_exps.weight");
        auto * w2 = tensors.at(prefix + "down_exps.weight");
        const auto width = w1->ne[0];
        const auto inter = w2->ne[0];
        auto x_shape = x.attr("shape").cast<std::vector<int64_t>>();
        const int64_t tokens = x_shape.size() == 2 ? x_shape[0] : 0;
        if (w1->type != GGML_TYPE_NVFP4 || w2->type != GGML_TYPE_NVFP4 ||
            ggml_backend_buffer_is_host(w1->buffer) || ggml_backend_buffer_is_host(w2->buffer) ||
            w1->ne[1] != 2 * inter || w2->ne[1] != width || w1->ne[2] != w2->ne[2] ||
            tokens < 1 || tokens > 8 || x_shape[1] != width ||
            ids.attr("numel")().cast<int64_t>() != 8 * tokens ||
            routing.attr("numel")().cast<int64_t>() != 8 * tokens ||
            up_scale.attr("numel")().cast<int64_t>() != w1->ne[2] ||
            down_scale.attr("numel")().cast<int64_t>() != w2->ne[2])
            throw std::invalid_argument("Incompatible native decode experts");
        auto scratch = x.attr("new_empty")(py::make_tuple(tokens * 8 * (3 * inter + width)));
        auto output = x.attr("new_empty")(py::make_tuple(tokens, width));
        auto * gate_up = static_cast<float *>(data(scratch, true, "torch.float32"));
        auto * activated = gate_up + tokens * 16 * inter;
        auto * down = activated + tokens * 8 * inter;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
            ggml_init({6 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
        if (!ctx) throw std::runtime_error("Cannot allocate native expert descriptors");
        auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, tokens);
        auto * selected = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, tokens);
        auto * first = ggml_mul_mat_id(ctx.get(), w1, input, selected);
        auto * hidden = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, inter, 8, tokens);
        auto * second = ggml_mul_mat_id(ctx.get(), w2, hidden, selected);
        input->data = data(x, true, "torch.float32");
        selected->data = data(ids, true, "torch.int32");
        first->data = gate_up;
        hidden->data = activated;
        second->data = down;
        auto stream = torch_stream();
        matvec(w1, input, selected, first, stream);
        check(inkling_activate_experts(
            gate_up, static_cast<int *>(selected->data), static_cast<float *>(data(up_scale, true, "torch.float32")),
            activated, inter, static_cast<int>(tokens), gate_cap, up_cap, stream));
        matvec(w2, hidden, selected, second, stream);
        check(inkling_combine_experts(
            down, static_cast<int *>(selected->data), static_cast<float *>(data(down_scale, true, "torch.float32")),
            static_cast<float *>(data(routing, true, "torch.float32")),
            static_cast<float *>(data(output, true, "torch.float32")), width, static_cast<int>(tokens), stream));
        return output;
    }
    void pack_attention(bool shared) {
        shared_q8 = shared;
        for (int layer = 0; layer < 24; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".attn_";
            const char *parts[] = {"q", "rel", "gate", "k", "v"};
            std::vector<std::pair<std::string, ggml_tensor *>> sources;
            int64_t width = 0, total = 0, query = 0;
            for (const char * part : parts) {
                const std::string name = prefix + part + ".weight";
                auto * src = tensors.at(name);
                if (width == 0) width = src->ne[0];
                if (src->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(src) ||
                    src->ne[0] != width || !ggml_is_contiguous(src) ||
                    !ggml_backend_buffer_is_host(src->buffer))
                    throw std::runtime_error("Unexpected packed attention source: " + name);
                sources.emplace_back(name, src);
                total += src->ne[1];
                if (sources.size() == 3) query = total;
            }
            PackedWeights packed;
            packed.context.reset(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
            if (!packed.context) throw std::runtime_error("Cannot allocate attention weight descriptors");
            auto * ctx = packed.context.get();
            auto * all = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, width, total);
            auto * qrg = ggml_view_2d(ctx, all, width, query, all->nb[1], 0);
            size_t offset = 0;
            for (const auto & [name, src] : sources) {
                tensors[name] = ggml_view_2d(ctx, all, width, src->ne[1], all->nb[1], offset);
                offset += ggml_nbytes(src);
            }
            packed.buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, gpu.get()));
            if (!packed.buffer) throw std::runtime_error("Cannot allocate packed attention weights");
            ggml_backend_buffer_set_usage(packed.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            offset = 0;
            for (const auto & [name, src] : sources) {
                ggml_backend_tensor_set(all, src->data, offset, ggml_nbytes(src));
                offset += ggml_nbytes(src);
            }
            tensors.emplace(prefix + "qrgkv", all);
            tensors.emplace(prefix + "qrg", qrg);
            attention_weights.push_back(std::move(packed));
        }
    }

    pybind11::object attention(pybind11::object q, pybind11::object k, pybind11::object v,
                               pybind11::object mask, pybind11::object sinks, float scale) {
        namespace py = pybind11;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
            ggml_init({8 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
        if (!ctx) throw std::runtime_error("Cannot allocate attention descriptors");
        auto from_torch = [&](py::object x, bool fp32) {
            auto shape = x.attr("shape").cast<std::vector<int64_t>>();
            if (shape.size() != 4 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0)
                throw std::invalid_argument("Expected BS=1 attention");
            auto t = ggml_new_tensor_4d(ctx.get(), fp32 ? GGML_TYPE_F32 : GGML_TYPE_F16,
                                        shape[3], shape[2], shape[1], shape[0]);
            t->data = data(x, true, fp32 ? "torch.float32" : "torch.float16");
            return t;
        };
        auto qt = from_torch(q, true);
        const int64_t head_dim = qt->ne[0];
        auto from_kv = [&](py::object x) {
            auto shape = x.attr("shape").cast<std::vector<int64_t>>();
            if (shape.size() != 4 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0)
                throw std::invalid_argument("Expected BS=1 attention");
            auto strides = x.attr("stride")().cast<std::vector<int64_t>>();
            const bool is_cuda = x.attr("is_cuda").cast<bool>();
            const std::string dtype_str = py::str(x.attr("dtype")).cast<std::string>();
            if (!is_cuda || strides[3] != 1 || strides[2] != shape[3] ||
                strides[1] < shape[3] * shape[2])
                throw std::invalid_argument("Expected head-major FP16 or Q8_0 attention cache");
            ggml_tensor * t = nullptr;
            if (dtype_str == "torch.float16") {
                t = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16,
                                       shape[3], shape[2], shape[1], shape[0]);
                for (int d = 1; d < 4; ++d) t->nb[d] = strides[3 - d] * sizeof(uint16_t);
            } else if (dtype_str == "torch.uint8") {
                if (head_dim % 32 != 0 || shape[3] != (head_dim / 32) * 34 ||
                    strides[1] % 34 != 0 || strides[0] % 34 != 0)
                    throw std::invalid_argument("Incompatible Q8_0 attention cache shape or strides");
                t = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q8_0,
                                       head_dim, shape[2], shape[1], shape[0]);
                t->nb[0] = 34;
                t->nb[1] = strides[2];
                t->nb[2] = strides[1];
                t->nb[3] = strides[0];
            } else {
                throw std::invalid_argument("Expected head-major FP16 or Q8_0 attention cache");
            }
            t->data = reinterpret_cast<void *>(x.attr("data_ptr")().cast<uintptr_t>());
            return t;
        };
        auto kt = from_kv(k), vt = from_kv(v);
        auto mt = from_torch(mask, false);
        if (kt->ne[0] != qt->ne[0] || !ggml_are_same_shape(kt, vt) || qt->ne[2] % kt->ne[2] ||
            kt->ne[1] % 256 || mt->ne[0] != kt->ne[1] || mt->ne[1] != qt->ne[1] ||
            mt->ne[2] != qt->ne[2] || sinks.attr("numel")().cast<int64_t>() != qt->ne[2] ||
            (qt->ne[0] != 128 && qt->ne[0] != 64))
            throw std::invalid_argument("Incompatible Inkling attention shapes");
        auto st = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, qt->ne[2]);
        st->data = data(sinks, true, "torch.float32");
        auto out = ggml_flash_attn_ext(ctx.get(), qt, kt, vt, mt, scale, 0.f, 0.f);
        ggml_flash_attn_ext_add_sinks(out, st);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        if (!ggml_cuda_flash_attn_ext_supported(0, out))
            throw std::invalid_argument("Unsupported Flash Attention shape on this GPU");
        const size_t y_nbytes = ggml_nbytes(out);
        out->data = nullptr;
        const size_t alloc_bytes = ggml_cuda_flash_attn_ext_get_alloc_size(0, out);
        prepare_events();
        auto stream = reinterpret_cast<cudaStream_t>(current_stream().attr("cuda_stream").cast<uintptr_t>());
        if (alloc_bytes <= y_nbytes) {
            auto y = q.attr("new_empty")(py::make_tuple(1, qt->ne[1], qt->ne[2], qt->ne[0]));
            out->data = data(y, true, "torch.float32");
            check(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ready->context), stream));
            ggml_backend_event_wait(gpu.get(), ready.get());
            ggml_cuda_flash_attn_ext(*static_cast<ggml_backend_cuda_context *>(gpu->context), out);
            ggml_backend_event_record(done.get(), gpu.get());
            check(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(done->context), 0));
            return y;
        }
        // Quantized K/V with Q > 1 (e.g. MMA F16 kernel) requires trailing scratch right after
        // out->data + y_nbytes for on-the-fly F16 K/V dequantization. Allocate temporary uint8
        // scratch, run FA, copy only y_nbytes into `y`, and let scratch free immediately.
        auto torch_u8 = py::module_::import("torch").attr("uint8");
        auto scratch = q.attr("new_empty")(
            py::make_tuple(static_cast<int64_t>(alloc_bytes + 128)), py::arg("dtype") = torch_u8);
        void * scratch_ptr = reinterpret_cast<void *>(scratch.attr("data_ptr")().cast<uintptr_t>());
        out->data = scratch_ptr;
        check(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ready->context), stream));
        ggml_backend_event_wait(gpu.get(), ready.get());
        ggml_cuda_flash_attn_ext(*static_cast<ggml_backend_cuda_context *>(gpu->context), out);
        ggml_backend_event_record(done.get(), gpu.get());
        check(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(done->context), 0));
        auto y = q.attr("new_empty")(py::make_tuple(1, qt->ne[1], qt->ne[2], qt->ne[0]));
        check(cudaMemcpyAsync(data(y, true, "torch.float32"), scratch_ptr, y_nbytes,
                              cudaMemcpyDeviceToDevice, stream));
        return y;
    }

    explicit PackedOps(llama_model * model) {
        if (!gpu || !cpu) throw std::runtime_error("Packed backend unavailable");
        ggml_backend_cpu_set_n_threads(cpu.get(), 8);
        for (auto & [name, tensor] : llama_internal_get_tensor_map(model)) tensors[name] = tensor;
    }

    ~PackedOps() {
        if (copied) {
            cudaEventSynchronize(copied);
            cudaEventDestroy(copied);
        }
    }

    void enable_async() {
        if (async_decode) return;
        prepare_events();
        check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        async_decode = true;
    }

    void record_loop(bool active) {
        if (active && !compute_capability) {
            int device, major, minor;
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
            check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
            check(cudaDeviceGetAttribute(&warp_size, cudaDevAttrWarpSize, device));
            compute_capability = 100 * major + 10 * minor;
        }
        recording_loop = active;
    }

    // x is [tokens, slots, width]. Dense layers have one slot. Routed layers
    // broadcast one input per token or consume one input per selected expert.
    pybind11::object matmul(const std::string & name, pybind11::object x, pybind11::object ids) {
        namespace py = pybind11;
        auto * w = tensors.at(name);
        bool device = !ggml_backend_buffer_is_host(w->buffer);
        auto backend = device ? gpu.get() : cpu.get();
        auto shape = x.attr("shape").cast<std::vector<int64_t>>();
        bool routed = !ids.is_none();
        if (shape.size() != 3 || shape[0] < 1 || shape[0] > 512 || shape[2] != w->ne[0] ||
            (shape[1] != 1 && !(routed && shape[1] == 8)) || routed != (w->ne[2] > 1))
            throw std::invalid_argument("Incompatible packed matrix input: " + name);
        void * input_data = data(x, device, "torch.float32");
        void * id_data = nullptr;
        if (routed) {
            if (ids.attr("shape").cast<std::vector<int64_t>>() != std::vector<int64_t>{shape[0], 8})
                throw std::invalid_argument("Expected eight selected experts per token");
            id_data = data(ids, device, "torch.int32");
        }

        const bool is_dspark = name.rfind("dspark.", 0) == 0;
        const bool direct_q8_vec = shared_q8 && device && !routed &&
                               (shape[0] == 1 || ((recording_loop || is_dspark) && shape[0] <= 8)) &&
                               w->type == GGML_TYPE_Q8_0 && name != "output.weight";
        const bool direct_q8_mmq = shared_q8 && expert_cache != nullptr && device && !routed &&
                               !recording_loop && shape[0] > 8 && w->type == GGML_TYPE_Q8_0 &&
                               name != "output.weight";
        const bool direct_bf16_pf = shared_q8 && expert_cache != nullptr && device && !routed &&
                               !recording_loop && shape[0] > 8 && w->type == GGML_TYPE_BF16 &&
                               w->ne[1] <= 64 && name != "output.weight";
        if (direct_q8_vec || direct_q8_mmq || direct_bf16_pf || recording_loop) {
            // The small BF16 sink projection uses the same MMVF kernel as ggml's
            // normal path. Call it directly to avoid a nested graph launch.
            if (!direct_q8_vec && !direct_q8_mmq && !direct_bf16_pf && (!device || routed || shape[0] > 8 ||
                !ggml_cuda_should_use_mmvf(w, compute_capability, warp_size, 1)))
                throw std::runtime_error("No capture-safe projection for " + name);
            // The native kernels read and write the Torch allocations directly. The
            // completion wait on the caller stream protects allocator lifetime.
            auto output = x.attr("new_empty")(py::make_tuple(shape[0], 1, w->ne[1]));
            auto stream = torch_stream();
            if (direct_bf16_pf) {
                auto * out_base = static_cast<float *>(data(output, true, "torch.float32"));
                auto * in_base = static_cast<float *>(input_data);
                begin_native(stream);
                for (int64_t off = 0; off < shape[0]; off += 8) {
                    const int64_t chunk = std::min<int64_t>(8, shape[0] - off);
                    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
                        ggml_init({3 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
                    if (!ctx) throw std::runtime_error("Cannot allocate BF16 projection descriptors");
                    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, shape[2], chunk);
                    auto * result = ggml_mul_mat(ctx.get(), w, input);
                    input->data = in_base + off * shape[2];
                    result->data = out_base + off * w->ne[1];
                    ggml_cuda_mul_mat_vec_f(*static_cast<ggml_backend_cuda_context *>(gpu->context),
                                           w, input, nullptr, result, nullptr);
                }
                end_native(stream);
                return output;
            }
            std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
                ggml_init({3 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
            if (!ctx) throw std::runtime_error("Cannot allocate shared projection descriptors");
            auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, shape[2], shape[0]);
            auto * result = ggml_mul_mat(ctx.get(), w, input);
            input->data = input_data;
            result->data = data(output, true, "torch.float32");
            if (direct_q8_vec) {
                matvec(w, input, nullptr, result, stream);
            } else if (direct_q8_mmq) {
                begin_native(stream);
                ggml_cuda_mul_mat_q(*static_cast<ggml_backend_cuda_context *>(gpu->context),
                                    w, input, nullptr, result, nullptr);
                end_native(stream);
            } else {
                begin_native(stream);
                ggml_cuda_mul_mat_vec_f(*static_cast<ggml_backend_cuda_context *>(gpu->context),
                                       w, input, nullptr, result, nullptr);
                end_native(stream);
            }
            return output;
        }

        bool queued = device && async_decode && shape[0] <= 8;
        bool cache_plan = queued || (!device && shape[0] <= 8);
        std::unique_ptr<Workspace> temporary;
        Workspace * work;
        if (cache_plan) {
            auto & entry = decode_plans[{name, shape[0], shape[1]}];
            if (!entry) entry = std::make_unique<Workspace>(w, name, shape, routed, backend);
            work = entry.get();
        } else {
            temporary = std::make_unique<Workspace>(w, name, shape, routed, backend);
            work = temporary.get();
        }
        auto [input, selected, y, graph] = work->nodes;
        auto output = x.attr("new_empty")(py::make_tuple(shape[0], routed ? 8 : 1, w->ne[1]));
        if (queued) {
            // Copies use the caller's Torch stream so its caching allocator
            // owns the source/destination lifetime under ordinary stream rules.
            auto stream = reinterpret_cast<cudaStream_t>(current_stream().attr("cuda_stream").cast<uintptr_t>());
            auto ready_event = reinterpret_cast<cudaEvent_t>(ready->context);
            auto done_event = reinterpret_cast<cudaEvent_t>(done->context);
            // Protect reusable scratch even if the caller changed Torch streams.
            check(cudaStreamWaitEvent(stream, copied, 0));
            check(cudaMemcpyAsync(input->data, input_data, ggml_nbytes(input), cudaMemcpyDeviceToDevice, stream));
            if (selected) check(cudaMemcpyAsync(selected->data, id_data, ggml_nbytes(selected), cudaMemcpyDeviceToDevice, stream));
            check(cudaEventRecord(ready_event, stream));
            ggml_backend_event_wait(backend, ready.get());
            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("Asynchronous packed projection failed: " + name);
            ggml_backend_event_record(done.get(), backend);
            check(cudaStreamWaitEvent(stream, done_event, 0));
            check(cudaMemcpyAsync(data(output, true, "torch.float32"), y->data, ggml_nbytes(y), cudaMemcpyDeviceToDevice, stream));
            check(cudaEventRecord(copied, stream));
            return output;
        }
        // The eager baseline explicitly synchronizes the PyTorch and ggml streams.
        if (device && cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA synchronization failed");
        transfer(input->data, input_data, ggml_nbytes(input), device);
        if (selected) transfer(selected->data, id_data, ggml_nbytes(selected), device);
        if (device && cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA copy failed");
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Packed projection failed: " + name);
        transfer(data(output, device, "torch.float32"), y->data, ggml_nbytes(y), device);
        if (device && cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA output copy failed");
        return output;
    }
};
