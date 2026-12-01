#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <unordered_set>
#include "cluster_lru.h"
#include "packed_ops.h"

namespace py = pybind11;
using Tokens = std::vector<llama_token>;
void short_conv4(uintptr_t input, uintptr_t state, uintptr_t weight, uintptr_t output,
                 int channels, uintptr_t stream);
void short_conv4_batch(uintptr_t input, uintptr_t state, uintptr_t weight, uintptr_t output,
                       uintptr_t snapshots, int channels, int tokens, uintptr_t stream);
void rollback_conv_batch(uintptr_t dst_ptrs, uintptr_t src_bases, uintptr_t lengths_f4,
                         int num_convs, int keep_index, uintptr_t stream);
void rms_norm_2304(uintptr_t input, uintptr_t weight, uintptr_t output, float eps, uintptr_t stream);
void rms_norm_2304_batch(uintptr_t input, uintptr_t weight, uintptr_t output,
                         int tokens, float eps, uintptr_t stream);
void fused_attn_res_f32(uintptr_t block_states, uintptr_t partial, uintptr_t query, uintptr_t out,
                        int tokens, int k_blk, int num_queries, float eps, uintptr_t stream);
void fused_message_gate_1_f32(uintptr_t h, uintptr_t msg,
                              uintptr_t w_down, uintptr_t w_forget, uintptr_t w_gain,
                              uintptr_t out, uintptr_t scratch_inv_rms, uintptr_t scratch_gate_h,
                              int tokens, float eps, uintptr_t stream);
void fused_message_gate_3_f32(uintptr_t h,
                              uintptr_t msg0, uintptr_t msg1, uintptr_t msg2,
                              uintptr_t wd0, uintptr_t wf0, uintptr_t wg0,
                              uintptr_t wd1, uintptr_t wf1, uintptr_t wg1,
                              uintptr_t wd2, uintptr_t wf2, uintptr_t wg2,
                              uintptr_t out0, uintptr_t out1, uintptr_t out2,
                              uintptr_t scratch_inv_rms, uintptr_t scratch_gate_h,
                              int tokens, float eps, uintptr_t stream);
void fused_router_topk8_f32(uintptr_t x, uintptr_t w, uintptr_t bias,
                            uintptr_t out_ids, uintptr_t out_weights, uintptr_t scratch_logits,
                            int tokens, float scale, uintptr_t stream);
cudaError_t inkling_write_kv(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_prepare_mask(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, int, uintptr_t, uintptr_t, int);
cudaError_t inkling_gather_kv(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_write_kv_batch(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_gather_kv_batch(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, int, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_prepare_mask_batch(uintptr_t, uintptr_t, uintptr_t, int, int, int, int, int, uintptr_t, uintptr_t, int);
cudaError_t inkling_quantize_kv_q8(uintptr_t, uintptr_t, int, int, int, uintptr_t);
cudaError_t inkling_write_kv_q8(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_write_kv_batch_q8(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_gather_kv_q8(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_gather_kv_batch_q8(uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int, int, int, int, int, int, uintptr_t, uintptr_t);
cudaError_t inkling_dequantize_kv_q8_f16(uintptr_t, uintptr_t, int, int, int, int, int, uintptr_t);
cudaError_t inkling_prepare_near_bias_batch(uintptr_t, uintptr_t, int, int, int, int, int, int, int, uintptr_t);
cudaError_t inkling_cluster_attend_f16(
    uintptr_t, uintptr_t, uintptr_t,
    uintptr_t, uintptr_t,
    uintptr_t, uintptr_t,
    uintptr_t, uintptr_t,
    uintptr_t, uintptr_t,
    uintptr_t, uintptr_t, uintptr_t,
    uintptr_t,
    int, int, int,
    int, int, int, int,
    int, int, int,
    int, int, int,
    float, uintptr_t);
template <typename T, void (*Free)(T *)>
using Handle = std::unique_ptr<T, decltype(Free)>;

// Diagnostic mode retains copies of one decode token's block-0 intermediates.
// The two expert weight descriptors refer to immutable, model-owned CPU storage.
struct BlockTrace {
    py::dict values;
    std::unordered_set<std::string> requested;
    ggml_tensor * gate_up = nullptr;
    ggml_tensor * down = nullptr;

    static py::array read(ggml_tensor * t) {
        auto dtype = t->type == GGML_TYPE_I32 ? py::dtype::of<int>() :
                     t->type == GGML_TYPE_F16 ? py::dtype("float16") : py::dtype::of<float>();
        if (t->type != GGML_TYPE_I32 && t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)
            throw std::runtime_error("Unexpected trace dtype");
        std::vector<py::ssize_t> shape, strides;
        for (int d = 3; d >= 0; --d) {
            shape.push_back(t->ne[d]);
            strides.push_back(t->nb[d]);
        }
        std::vector<uint8_t> storage(ggml_nbytes(t));
        ggml_backend_tensor_get(t, storage.data(), 0, storage.size());
        // With no base object pybind11 copies the strided view into owned memory.
        return py::array(dtype, shape, strides, storage.data());
    }

    static bool observe(ggml_tensor * t, bool ask, void * user) {
        auto & trace = *static_cast<BlockTrace *>(user);
        std::string name = t->name;
        const bool routed = t->op == GGML_OP_MUL_MAT_ID && t->ne[2] == 1;
        std::string weight = routed ? t->src[0]->name : "";
        const bool gate = weight == "blk.0.ffn_gate_up_exps.weight";
        const bool down = weight == "blk.0.ffn_down_exps.weight";
        const bool result = name == "ffn_moe_out-0" && t->ne[1] == 1;
        const bool named = trace.requested.count(name) &&
                           (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32);
        const bool q = trace.requested.count("q_linear") && t->op == GGML_OP_MUL_MAT &&
                       std::string(t->src[0]->name) == "blk.0.attn_q.weight";
        const bool flash = trace.requested.count("flash") && t->op == GGML_OP_FLASH_ATTN_EXT &&
                           !trace.values.contains("flash");
        if (ask) return gate || down || result || named || q || flash;
        if (flash) {
            for (int i = 0; i < 4; ++i)
                trace.values[py::str("flash_input_" + std::to_string(i))] = read(t->src[i]);
            trace.values["flash"] = read(t);
        }
        if (named) trace.values[py::str(name)] = read(t);
        if (q) {
            trace.values["q_input"] = read(t->src[1]);
            trace.values["q_linear"] = read(t);
        }
        if (gate) {
            trace.gate_up = t->src[0];
            trace.values["input"] = read(t->src[1]);
            trace.values["ids"] = read(t->src[2]);
        }
        if (down) trace.down = t->src[0];
        if (result) trace.values["output"] = read(t);
        return true;
    }
};

class Forward {
    Handle<llama_model, llama_model_free> model{nullptr, llama_model_free};
    BlockTrace trace;
    std::unique_ptr<PackedOps> ops;
    Handle<llama_context, llama_free> ctx{nullptr, llama_free};
    Handle<llama_sampler, llama_sampler_free> sampler{nullptr, llama_sampler_free};
    Handle<llama_batch_ext, llama_batch_ext_free> batch{nullptr, llama_batch_ext_free};
    const llama_vocab * vocab;
    size_t used = 0;
    bool have_logits = false;

public:
    Forward(const std::string & path, bool diagnostic, bool weights_only,
            bool pack_attention, bool shared_q8, int expert_cache_mib = 0,
            int expert_cache_reserve_mib = 1536, bool expert_cache_staging = false) {
        llama_log_set([](ggml_log_level level, const char * msg, void *) {
            if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(msg, stderr);
        }, nullptr);
        ggml_backend_load_all();
        if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))
            throw std::runtime_error("The tuned baseline requires a visible CUDA device");
        llama_backend_init();
        static const llama_model_tensor_buft_override placement[] = {
            {R"(^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr}
        };
        static const llama_model_tensor_buft_override packed_placement[] = {
            {R"(^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()},
            {R"(^blk\.[0-9]+\.attn_(q|k|v|rel|gate)\.weight$)", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr}
        };
        static const llama_model_tensor_buft_override dynamic_packed_placement[] = {
            {R"(^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()},
            {R"(^blk\.[0-9]+\.attn_(q|k|v|rel|gate)\.weight$)", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr}
        };
        if (pack_attention && !weights_only)
            throw std::invalid_argument("Packed attention requires the custom forward");
        if (expert_cache_mib > 0 && (!weights_only || !pack_attention))
            throw std::invalid_argument("Dynamic expert cache requires packed custom forward");
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        if (expert_cache_mib > 0 && expert_cache_staging) {
            // Load experts into pinned CUDA_Host RAM when prefetch staging is active for
            // ~25 GB/s zero-copy PCIe DMA; keep fast mmap loading when staging is disabled.
            mp.load_mode = LLAMA_LOAD_MODE_NONE;
        }
        mp.tensor_buft_overrides = expert_cache_mib > 0 ? dynamic_packed_placement
                                 : pack_attention ? packed_placement : placement;
        model.reset(llama_model_load_from_file(path.c_str(), mp));
        if (!model) throw std::runtime_error("Failed to load the pinned GGUF");
        vocab = llama_model_get_vocab(model.get());
        if (weights_only) {
            ops = std::make_unique<PackedOps>(model.get());
            if (pack_attention) ops->pack_attention(shared_q8);
            if (expert_cache_mib > 0) ops->init_expert_cache(expert_cache_mib, expert_cache_reserve_mib, expert_cache_staging);
            return;
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = 12288;
        cp.n_batch = 512;
        cp.n_ubatch = 64;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = 8;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.op_offload = cp.kv_unified = cp.swa_full = false;
        if (diagnostic) {
            cp.cb_eval = BlockTrace::observe;
            cp.cb_eval_user_data = &trace;
        }
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) throw std::runtime_error("Failed to allocate the tuned context");
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch) throw std::runtime_error("Failed to allocate token batch");
        reset();
    }

    void enable_async() {
        if (!ops) throw std::runtime_error("Async projections require a weights-only model");
        ops->enable_async();
    }
    void add_q8_weight(const std::string & name, py::bytes raw, int64_t ne0, int64_t ne1) {
        if (!ops) throw std::runtime_error("Extra weights require a weights-only model");
        ops->add_q8_weight(name, std::string(raw), ne0, ne1);
    }
    void record_loop(bool active) { ops->record_loop(active); }
    py::object attention(py::object q, py::object k, py::object v, py::object mask, py::object sinks, float scale) {
        if (!ops) throw std::runtime_error("Packed attention requires a weights-only model");
        return ops->attention(q, k, v, mask, sinks, scale);
    }
    py::object matmul(const std::string & name, py::object x, py::object ids) {
        if (!ops) throw std::runtime_error("Packed operation requires a weights-only model");
        return ops->matmul(name, x, ids);
    }
    py::object experts(const std::string & prefix, py::object x, py::object ids, py::object routing,
                       py::object up_scale, py::object down_scale, float gate_cap, float up_cap) {
        if (!ops) throw std::runtime_error("Native experts require a weights-only model");
        return ops->experts(prefix, x, ids, routing, up_scale, down_scale, gate_cap, up_cap);
    }
    py::object cached_experts(int layer_idx, py::object x, py::object ids, py::object routing,
                              float gate_cap, float up_cap,
                              int visit_idx = -1,
                              int pred_dst_visit = -1, int pred_dst_layer = -1,
                              py::object pred_ids = py::none(), int prefetch_k = 0,
                              py::object tail_pred_ids = py::none()) {
        if (!ops) throw std::runtime_error("Cached experts require a weights-only model");
        return ops->cached_experts(layer_idx, x, ids, routing, gate_cap, up_cap,
                                   visit_idx, pred_dst_visit, pred_dst_layer,
                                   pred_ids, prefetch_k, tail_pred_ids);
    }
    void cached_experts_raw(int layer_idx, int tokens,
                            uintptr_t x_ptr, uintptr_t ids_ptr, uintptr_t routing_ptr,
                            uintptr_t out_ptr, float gate_cap, float up_cap,
                            uintptr_t stream_ptr,
                            int visit_idx = -1,
                            int pred_dst_visit = -1, int pred_dst_layer = -1,
                            uintptr_t pred_ids_ptr = 0, int num_pred = 0, int prefetch_k = 0,
                            uintptr_t tail_pred_ids_ptr = 0, int tail_cands = 0) {
        if (!ops) throw std::runtime_error("Cached experts require a weights-only model");
        ops->cached_experts_raw(layer_idx, tokens, x_ptr, ids_ptr, routing_ptr, out_ptr,
                                gate_cap, up_cap, stream_ptr, visit_idx, pred_dst_visit,
                                pred_dst_layer, pred_ids_ptr, num_pred, prefetch_k,
                                tail_pred_ids_ptr, tail_cands);
    }
    bool has_expert_cache() const { return ops && ops->has_expert_cache(); }
    void expert_cache_step() { if (ops) ops->expert_cache_step(); }
    void expert_cache_touch(int layer_idx, py::object ids_cpu) { if (ops) ops->expert_cache_touch(layer_idx, ids_cpu); }
    py::dict expert_cache_stats() { return ops ? ops->expert_cache_stats() : py::dict(); }
    void expert_cache_reset_stats() { if (ops) ops->expert_cache_reset_stats(); }
    void reset() {
        if (!ctx) throw std::runtime_error("No libllama context in weights-only mode");
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        sampler.reset(llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        used = 0;
        have_logits = false;
    }
    std::string chat_template() const { return llama_model_chat_template(model.get(), nullptr); }
    Tokens tokenize(const std::string & s, bool special) const {
        if (s.size() > INT32_MAX - 4) throw std::invalid_argument("Text too long");
        Tokens out(s.size() + 4);
        int n = llama_tokenize(vocab, s.data(), s.size(), out.data(), out.size(), false, special);
        if (n < 0) throw std::runtime_error("Tokenization failed");
        out.resize(n);
        return out;
    }
    void decode(const Tokens & tokens, bool want_logits) {
        if (!ctx || tokens.empty() || tokens.size() > 512 || used + tokens.size() > llama_n_ctx(ctx.get()))
            throw std::invalid_argument("Invalid decode batch or context overflow");
        for (auto token : tokens)
            if (token < 0 || token >= llama_vocab_n_tokens(vocab)) throw std::invalid_argument("Invalid token");
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < tokens.size(); ++i) {
            int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            llama_pos pos = used + i;
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, want_logits && i + 1 == tokens.size()))
                throw std::runtime_error("Failed to assemble decode batch");
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
            throw std::runtime_error("Packed forward pass failed");
        llama_synchronize(ctx.get());
        used += tokens.size();
        have_logits = want_logits;
    }
    llama_token sample() const {
        if (!have_logits) throw std::runtime_error("Prefill before sampling");
        return llama_sampler_sample(sampler.get(), ctx.get(), -1);
    }
    py::array_t<float> logits() const {
        if (!have_logits) throw std::runtime_error("Prefill before requesting logits");
        py::array_t<float> out(llama_vocab_n_tokens(vocab));
        std::memcpy(out.mutable_data(), llama_get_logits_ith(ctx.get(), -1), out.nbytes());
        return out;
    }
    py::bytes piece(llama_token token) const {
        char buf[256];
        int n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);
        if (n >= 0) return py::bytes(buf, n);
        std::string s(-n, '\0');
        n = llama_token_to_piece(vocab, token, s.data(), s.size(), 0, true);
        if (n < 0) throw std::runtime_error("Detokenization failed");
        return py::bytes(s);
    }
    bool is_end(llama_token token) const { return llama_vocab_is_eog(vocab, token); }
    void capture(const std::vector<std::string> & names) {
        trace.requested = {names.begin(), names.end()};
        trace.values.clear();
    }
    py::dict block_trace() const { return trace.values; }

    // Run one block-0 projection on the captured, still-packed CPU tensor.
    py::array_t<float> project(bool gate, py::array_t<float, py::array::c_style> x,
                               py::array_t<int32_t, py::array::c_style> ids) {
        auto * w = gate ? trace.gate_up : trace.down;
        if (!w || !ggml_backend_buffer_is_host(w->buffer) || ids.size() != 8 ||
            x.size() != w->ne[0] * (gate ? 1 : 8)) throw std::invalid_argument("Invalid replay input");
        for (int i = 0; i < 8; ++i)
            if (ids.data()[i] < 0 || ids.data()[i] >= w->ne[2]) throw std::invalid_argument("Invalid expert ID");
        Handle<ggml_context, ggml_free> g(ggml_init({2*1024*1024, nullptr, false}), ggml_free);
        auto * input = ggml_new_tensor_3d(g.get(), GGML_TYPE_F32, w->ne[0], gate ? 1 : 8, 1);
        auto * selected = ggml_new_tensor_2d(g.get(), GGML_TYPE_I32, 8, 1);
        std::memcpy(input->data, x.data(), x.nbytes());
        std::memcpy(selected->data, ids.data(), ids.nbytes());
        auto * y = ggml_mul_mat_id(g.get(), w, input, selected);
        ggml_prec_set_acc(y, GGML_PREC_BF16);
        auto * graph = ggml_new_graph_custom(g.get(), 16, false);
        ggml_build_forward_expand(graph, y);
        if (ggml_graph_compute_with_ctx(g.get(), graph, 8) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("CPU expert projection failed");
        py::array_t<float> result({py::ssize_t(8), py::ssize_t(w->ne[1])});
        std::memcpy(result.mutable_data(), y->data, result.nbytes());
        return result;
    }
};

PYBIND11_MODULE(_inkling, m) {
    m.def("_short_conv4", &short_conv4);
    m.def("_short_conv4_batch", &short_conv4_batch);
    m.def("_rms_norm_2304", &rms_norm_2304);
    m.def("_rms_norm_2304_batch", &rms_norm_2304_batch);
    m.def("_write_kv", [](uintptr_t k, uintptr_t v, uintptr_t keys, uintptr_t values,
                           int width, int heads, int pitch, int index, int mirror,
                           uintptr_t stream, uintptr_t position) {
        auto status = inkling_write_kv(k, v, keys, values, width, heads, pitch, index, mirror, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_write_kv_batch", [](uintptr_t k, uintptr_t v, uintptr_t keys, uintptr_t values,
                                 int width, int heads, int pitch, int base_pos, int mirror,
                                 int tokens, uintptr_t stream, uintptr_t position) {
        auto status = inkling_write_kv_batch(k, v, keys, values, width, heads, pitch, base_pos, mirror, tokens, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_gather_kv", [](uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                          int width, int heads, int window, uintptr_t stream, uintptr_t position) {
        auto status = inkling_gather_kv(keys, values, dst_keys, dst_values, width, heads, window, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_gather_kv_batch", [](uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                                 int width, int heads, int src_pitch, int dst_pitch,
                                 int window, int mirror, int count, uintptr_t stream, uintptr_t position) {
        auto status = inkling_gather_kv_batch(keys, values, dst_keys, dst_values, width, heads, src_pitch, dst_pitch, window, mirror, count, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_quantize_kv_q8", [](uintptr_t src, uintptr_t dst, int head_width, int heads,
                                int tokens, uintptr_t stream) {
        auto status = inkling_quantize_kv_q8(src, dst, head_width, heads, tokens, stream);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_write_kv_q8", [](uintptr_t k, uintptr_t v, uintptr_t keys, uintptr_t values,
                             int width, int heads, int pitch, int index, int mirror,
                             uintptr_t stream, uintptr_t position) {
        auto status = inkling_write_kv_q8(k, v, keys, values, width, heads, pitch, index, mirror, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_write_kv_batch_q8", [](uintptr_t k, uintptr_t v, uintptr_t keys, uintptr_t values,
                                   int width, int heads, int pitch, int base_pos, int mirror,
                                   int tokens, uintptr_t stream, uintptr_t position) {
        auto status = inkling_write_kv_batch_q8(k, v, keys, values, width, heads, pitch, base_pos, mirror, tokens, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_gather_kv_q8", [](uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                              int width, int heads, int window, uintptr_t stream, uintptr_t position) {
        auto status = inkling_gather_kv_q8(keys, values, dst_keys, dst_values, width, heads, window, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_gather_kv_batch_q8", [](uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                                    int width, int heads, int src_pitch, int dst_pitch,
                                    int window, int mirror, int count, uintptr_t stream, uintptr_t position) {
        auto status = inkling_gather_kv_batch_q8(keys, values, dst_keys, dst_values, width, heads, src_pitch, dst_pitch, window, mirror, count, stream, position);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_prepare_attention_mask", [](uintptr_t logits, uintptr_t sinks, uintptr_t distance,
                           uintptr_t causal, uintptr_t output, int extent, int visible, int padded,
                           int heads, uintptr_t stream, uintptr_t position, int window) {
        auto status = inkling_prepare_mask(logits, sinks, distance, causal, output,
                                            extent, visible, padded, heads, stream, position, window);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_prepare_attention_mask_batch", [](uintptr_t logits, uintptr_t sinks, uintptr_t output,
                                              int extent, int padded, int heads, int tokens,
                                              int base_pos, uintptr_t stream, uintptr_t position, int window) {
        auto status = inkling_prepare_mask_batch(logits, sinks, output, extent, padded, heads, tokens, base_pos, stream, position, window);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_dequantize_kv_q8_f16", [](uintptr_t src, uintptr_t dst, int width, int heads,
                                      int src_pitch, int tok_start, int count, uintptr_t stream) {
        auto status = inkling_dequantize_kv_q8_f16(src, dst, width, heads, src_pitch, tok_start, count, stream);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_prepare_near_bias_batch", [](uintptr_t logits, uintptr_t output, int extent,
                                         int near_valid, int near_pad, int heads, int tokens,
                                         int pos0, int split, uintptr_t stream) {
        auto status = inkling_prepare_near_bias_batch(logits, output, extent, near_valid, near_pad, heads, tokens, pos0, split, stream);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    m.def("_cluster_attend_f16", [](
        uintptr_t q_h, uintptr_t logits, uintptr_t sinks,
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
        float scale, uintptr_t stream) {
        auto status = inkling_cluster_attend_f16(
            q_h, logits, sinks, local_k, local_v, vram_k, vram_v, slot_ids, slab_lens,
            q_dot_c, v_centroid, log_counts, counts, hot_mask, out,
            H_q, H_kv, tokens, local_cap, local_start_abs, pos0, rel_extent,
            lru_slots, bmax, m_sel, c_active, c_cap, use_cold, scale, stream);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    });
    py::class_<ClusterFastPool>(m, "ClusterFastPool")
        .def(py::init<int, int, int, int, int, int, int>());
    py::class_<ClusterFastLayer>(m, "ClusterFastLayer")
        .def(py::init<int, int, int, int, int>())
        .def("reset", &ClusterFastLayer::reset)
        .def("set_counts_2d", &ClusterFastLayer::set_counts_2d)
        .def("set_count", &ClusterFastLayer::set_count)
        .def("get_slot", &ClusterFastLayer::get_slot)
        .def("invalidate_cid", &ClusterFastLayer::invalidate_cid)
        .def("step", &ClusterFastLayer::step)
        .def_readonly("lookups", &ClusterFastLayer::lookups)
        .def_readonly("hits", &ClusterFastLayer::hits)
        .def_readonly("misses", &ClusterFastLayer::misses)
        .def_readonly("bytes_fetched", &ClusterFastLayer::bytes_fetched)
        .def_readonly("fetch_ms", &ClusterFastLayer::fetch_ms);
    m.def("_rollback_conv_batch", &rollback_conv_batch);
    m.def("_fused_attn_res_f32", &fused_attn_res_f32);
    m.def("_fused_message_gate_1_f32", &fused_message_gate_1_f32);
    m.def("_fused_message_gate_3_f32", &fused_message_gate_3_f32);
    m.def("_fused_router_topk8_f32", &fused_router_topk8_f32);
    py::class_<Forward>(m, "Forward")
        .def(py::init<const std::string &, bool, bool, bool, bool, int, int, bool>(),
             py::arg("path"), py::arg("diagnostic"), py::arg("weights_only") = false,
             py::arg("pack_attention") = false, py::arg("shared_q8") = false,
             py::arg("expert_cache_mib") = 0, py::arg("expert_cache_reserve_mib") = 1536,
             py::arg("expert_cache_staging") = false)
        .def("add_q8_weight", &Forward::add_q8_weight)
        .def("experts", &Forward::experts)
        .def("cached_experts", &Forward::cached_experts,
             py::arg("layer_idx"), py::arg("x"), py::arg("ids"), py::arg("routing"),
             py::arg("gate_cap"), py::arg("up_cap"),
             py::arg("visit_idx") = -1,
             py::arg("pred_dst_visit") = -1, py::arg("pred_dst_layer") = -1,
             py::arg("pred_ids") = py::none(), py::arg("prefetch_k") = 0,
             py::arg("tail_pred_ids") = py::none())
        .def("cached_experts_raw", &Forward::cached_experts_raw,
             py::arg("layer_idx"), py::arg("tokens"),
             py::arg("x_ptr"), py::arg("ids_ptr"), py::arg("routing_ptr"),
             py::arg("out_ptr"), py::arg("gate_cap"), py::arg("up_cap"),
             py::arg("stream_ptr"),
             py::arg("visit_idx") = -1,
             py::arg("pred_dst_visit") = -1, py::arg("pred_dst_layer") = -1,
             py::arg("pred_ids_ptr") = 0, py::arg("num_pred") = 0, py::arg("prefetch_k") = 0,
             py::arg("tail_pred_ids_ptr") = 0, py::arg("tail_cands") = 0)
        .def("has_expert_cache", &Forward::has_expert_cache)
        .def("expert_cache_step", &Forward::expert_cache_step)
        .def("expert_cache_touch", &Forward::expert_cache_touch)
        .def("expert_cache_stats", &Forward::expert_cache_stats)
        .def("expert_cache_reset_stats", &Forward::expert_cache_reset_stats)
        .def("attention", &Forward::attention)
        .def("record_loop", &Forward::record_loop)
        .def("enable_async", &Forward::enable_async).def("matmul", &Forward::matmul).def("tokenize", &Forward::tokenize).def("chat_template", &Forward::chat_template)
        .def("reset", &Forward::reset).def("decode", &Forward::decode, py::arg("tokens"), py::arg("want_logits") = true)
        .def("sample", &Forward::sample).def("logits", &Forward::logits)
        .def("piece", &Forward::piece).def("is_end", &Forward::is_end)
        .def("capture", &Forward::capture).def("block_trace", &Forward::block_trace).def("project", &Forward::project);
}
