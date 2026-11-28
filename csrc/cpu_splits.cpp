// Optional LD_PRELOAD probe for synchronous ggml CPU graph executions.
#include "ggml-cpu.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <dlfcn.h>
#include <nvtx3/nvToolsExt.h>

namespace {
std::atomic<uint64_t> nanos[2]{};
}

extern "C" uint64_t inkling_cpu_split_ns(bool routed) {
    return nanos[routed].load(std::memory_order_relaxed);
}

extern "C" enum ggml_status ggml_graph_compute(struct ggml_cgraph * graph, struct ggml_cplan * plan) {
    static auto compute = reinterpret_cast<decltype(&ggml_graph_compute)>(
        dlsym(RTLD_NEXT, "ggml_graph_compute"));
    if (!compute) std::abort();
    bool routed = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i)->op == GGML_OP_MUL_MAT_ID) {
            routed = true;
            break;
        }
    }
    using clock = std::chrono::steady_clock;
    static const bool trace = std::getenv("INKLING_TRACE_CPU_SPLITS") != nullptr;
    if (trace) nvtxRangePushA(routed ? "ggml-cpu:expert" : "ggml-cpu:other");
    const auto start = clock::now();
    auto status = compute(graph, plan);
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - start);
    if (trace) nvtxRangePop();
    nanos[routed].fetch_add(elapsed.count(), std::memory_order_relaxed);
    return status;
}
