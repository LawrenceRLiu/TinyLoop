#include <cuda_runtime.h>

namespace {
__global__ void activate_experts(const float * gate_up, const int * ids, const float * scales,
                                 float * activated, int width, float gate_cap, float up_cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8 * width) return;
    const int expert = i / width;
    const int column = i % width;
    const float scale = scales[ids[expert]];
    const float gate = __fmul_rn(gate_up[expert * 2 * width + column], scale);
    const float up = __fmul_rn(gate_up[expert * 2 * width + width + column], scale);
    const float soft_gate = __fmul_rn(tanhf(__fmul_rn(gate, 1.0f / gate_cap)), gate_cap);
    const float soft_up = __fmul_rn(tanhf(__fmul_rn(up, 1.0f / up_cap)), up_cap);
    const float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
    activated[i] = __fmul_rn(__fmul_rn(soft_gate, sigmoid), soft_up);
}

__global__ void combine_experts(const float * down, const int * ids, const float * scales,
                                const float * weights, float * output, int width) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width) return;
    float result = __fmul_rn(__fmul_rn(down[column], scales[ids[0]]), weights[0]);
    for (int expert = 1; expert < 8; ++expert) {
        const float value = __fmul_rn(down[expert * width + column], scales[ids[expert]]);
        result = __fadd_rn(result, __fmul_rn(value, weights[expert]));
    }
    output[column] = result;
}
}

cudaError_t inkling_activate_experts(const float * gate_up, const int * ids, const float * scales,
                                     float * activated, int width, float gate_cap, float up_cap,
                                     cudaStream_t stream) {
    constexpr int threads = 128;
    activate_experts<<<(8 * width + threads - 1) / threads, threads, 0, stream>>>(
        gate_up, ids, scales, activated, width, gate_cap, up_cap);
    return cudaGetLastError();
}

cudaError_t inkling_combine_experts(const float * down, const int * ids, const float * scales,
                                    const float * weights, float * output, int width, cudaStream_t stream) {
    constexpr int threads = 128;
    combine_experts<<<(width + threads - 1) / threads, threads, 0, stream>>>(
        down, ids, scales, weights, output, width);
    return cudaGetLastError();
}
