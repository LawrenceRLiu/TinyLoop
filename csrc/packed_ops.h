#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// Internal accessor in the pinned llama.cpp revision, also used by its quantization tests.
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);

class PackedOps {
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    Backend cpu{ggml_backend_cpu_init(), ggml_backend_free};
    Backend gpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr), ggml_backend_free};
    std::unordered_map<std::string, ggml_tensor *> tensors;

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
    explicit PackedOps(llama_model * model) {
        if (!gpu || !cpu) throw std::runtime_error("Packed backend unavailable");
        ggml_backend_cpu_set_n_threads(cpu.get(), 8);
        for (auto & [name, tensor] : llama_internal_get_tensor_map(model)) tensors[name] = tensor;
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

        std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
            ggml_init({ggml_graph_overhead_custom(16, false) + 8 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
        auto g = context.get();
        auto * input = routed ? ggml_new_tensor_3d(g, GGML_TYPE_F32, shape[2], shape[1], shape[0])
                              : ggml_new_tensor_2d(g, GGML_TYPE_F32, shape[2], shape[0]);
        auto * selected = routed ? ggml_new_tensor_2d(g, GGML_TYPE_I32, 8, shape[0]) : nullptr;
        auto * y = routed ? ggml_mul_mat_id(g, w, input, selected) : ggml_mul_mat(g, w, input);
        if (w->type == GGML_TYPE_NVFP4) ggml_prec_set_acc(y, GGML_PREC_BF16);
        if (name == "output.weight") ggml_prec_set_acc(y, GGML_PREC_F32);
        auto * graph = ggml_new_graph_custom(g, 16, false);
        ggml_build_forward_expand(graph, y);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(g, backend), ggml_backend_buffer_free);
        if (!buffer) throw std::runtime_error("Packed projection workspace allocation failed");
        auto output = x.attr("new_empty")(py::make_tuple(shape[0], routed ? 8 : 1, w->ne[1]));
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
