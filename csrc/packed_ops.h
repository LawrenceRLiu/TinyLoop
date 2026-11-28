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
#include <unordered_map>
#include <vector>

// Internal accessor in the pinned llama.cpp revision, also used by its quantization tests.
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);
cudaError_t launch_rms(const float *, const float *, float *, int, int, float, cudaStream_t);
struct ggml_backend_cuda_context;
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &, ggml_tensor *);

class PackedOps {
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    Backend cpu{ggml_backend_cpu_init(), ggml_backend_free};
    Backend gpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr), ggml_backend_free};
    std::unordered_map<std::string, ggml_tensor *> tensors;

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
    std::map<std::pair<std::string, int64_t>, std::unique_ptr<Workspace>> decode_plans;
    Event ready{nullptr, ggml_backend_event_free}, done{nullptr, ggml_backend_event_free};
    cudaEvent_t copied = nullptr;
    pybind11::object current_stream;
    bool async_decode = false;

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

public:
    pybind11::object depth_mix(pybind11::object states, pybind11::object queries) {
        // The callers pass [tokens, blocks, width] and [queries, width].
        auto s = states.attr("shape").cast<std::vector<int64_t>>();
        auto q = queries.attr("shape").cast<std::vector<int64_t>>();
        if (s.size() != 3 || q.size() != 2 || q[1] != s[2] || s[0] < 1 || s[1] < 1 || q[0] < 1)
            throw std::invalid_argument("Incompatible depth mix shapes");
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{ggml_init({
            ggml_graph_overhead_custom(32, false) + 20 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
        auto c = ctx.get();
        if (!c) throw std::runtime_error("Cannot allocate depth mixer");
        auto x = ggml_new_tensor_3d(c, GGML_TYPE_F32, s[2], s[1], s[0]);
        auto query = ggml_new_tensor_2d(c, GGML_TYPE_F32, q[1], q[0]);
        auto normalized = ggml_rms_norm(c, x, 1e-6f);
        auto repeated = ggml_repeat_4d(c, query, q[1], q[0], s[0], 1);
        auto scores = ggml_mul_mat(c, normalized, repeated);
        auto probs = ggml_soft_max_ext(c, scores, nullptr, 1.0f/sqrtf(s[2]), 0.0f);
        auto out = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, normalized)), probs);
        auto graph = ggml_new_graph_custom(c, 32, false);
        ggml_build_forward_expand(graph, out);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{
            ggml_backend_alloc_ctx_tensors(c, gpu.get()), ggml_backend_buffer_free};
        if (!buffer) throw std::runtime_error("Depth mixer allocation failed");
        auto output = states.attr("new_empty")(pybind11::make_tuple(s[0], q[0], s[2]));
        check(cudaDeviceSynchronize());
        transfer(x->data, data(states, true, "torch.float32"), ggml_nbytes(x), true);
        transfer(query->data, data(queries, true, "torch.float32"), ggml_nbytes(query), true);
        check(cudaDeviceSynchronize());
        if (ggml_backend_graph_compute(gpu.get(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Depth mixer computation failed");
        transfer(data(output, true, "torch.float32"), out->data, ggml_nbytes(out), true);
        check(cudaDeviceSynchronize());
        return output;
    }

    pybind11::object attention(pybind11::object q, pybind11::object k, pybind11::object v,
                               pybind11::object mask, pybind11::object sinks, float scale) {
        namespace py = pybind11;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
            ggml_init({8 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
        if (!ctx) throw std::runtime_error("Cannot allocate attention descriptors");
        auto from_torch = [&](py::object x, bool fp32) {
            auto shape = x.attr("shape").cast<std::vector<int64_t>>();
            if (shape.size() != 4 || shape[0] != 1) throw std::invalid_argument("Expected BS=1 attention");
            auto t = ggml_new_tensor_4d(ctx.get(), fp32 ? GGML_TYPE_F32 : GGML_TYPE_F16,
                                        shape[3], shape[2], shape[1], shape[0]);
            t->data = data(x, true, fp32 ? "torch.float32" : "torch.float16");
            return t;
        };
        auto qt = from_torch(q, true), kt = from_torch(k, false), vt = from_torch(v, false);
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
        auto y = q.attr("new_empty")(py::make_tuple(1, qt->ne[1], qt->ne[2], qt->ne[0]));
        out->data = data(y, true, "torch.float32");
        check(cudaDeviceSynchronize());
        ggml_cuda_flash_attn_ext(*static_cast<ggml_backend_cuda_context *>(gpu->context), out);
        ggml_backend_synchronize(gpu.get());
        return y;
    }

    static pybind11::object rms_norm(pybind11::object x, pybind11::object weight, float eps, uintptr_t stream) {
        const auto shape = x.attr("shape").cast<std::vector<int64_t>>();
        if (shape.empty() || shape.back() <= 0 || shape.back() > 4096 || shape.back() % 4)
            throw std::invalid_argument("Unsupported RMSNorm width");
        const auto width = shape.back();
        auto output = x.attr("new_empty")(shape);
        const auto rows = x.attr("numel")().cast<int64_t>() / width;
        if (!rows) return output;
        if (rows > INT32_MAX || (!weight.is_none() && weight.attr("numel")().cast<int64_t>() != width))
            throw std::invalid_argument("Incompatible RMSNorm shape");
        auto * input = static_cast<const float *>(data(x, true, "torch.float32"));
        auto * weights = weight.is_none() ? nullptr : static_cast<const float *>(data(weight, true, "torch.float32"));
        if ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weights)) % 16)
            throw std::invalid_argument("Expected aligned RMSNorm inputs");
        check(launch_rms(input, weights, static_cast<float *>(data(output, true, "torch.float32")), rows, width, eps,
                         reinterpret_cast<cudaStream_t>(stream)));
        return output;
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
        auto device = ggml_backend_get_device(gpu.get());
        ready.reset(ggml_backend_event_new(device));
        done.reset(ggml_backend_event_new(device));
        if (!ready || !done) throw std::runtime_error("CUDA event interop unavailable");
        current_stream = pybind11::module_::import("torch.cuda").attr("current_stream");
        check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        async_decode = true;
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

        bool queued = device && async_decode && shape[0] == 1;
        std::unique_ptr<Workspace> temporary;
        Workspace * work;
        if (queued) {
            auto & entry = decode_plans[{name, shape[1]}];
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
