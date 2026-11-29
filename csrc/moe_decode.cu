#include <cuda_runtime.h>

namespace {
__global__ void activate_experts(const float * gate_up, const int * ids, const float * scales,
                                 float * activated, int width, int total_slots,
                                 float gate_cap, float up_cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_slots * width) return;
    const int slot = i / width;
    const int column = i % width;
    const float scale = scales[ids[slot]];
    const float gate = __fmul_rn(gate_up[slot * 2 * width + column], scale);
    const float up = __fmul_rn(gate_up[slot * 2 * width + width + column], scale);
    const float soft_gate = __fmul_rn(tanhf(__fmul_rn(gate, 1.0f / gate_cap)), gate_cap);
    const float soft_up = __fmul_rn(tanhf(__fmul_rn(up, 1.0f / up_cap)), up_cap);
    const float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
    activated[i] = __fmul_rn(__fmul_rn(soft_gate, sigmoid), soft_up);
}

__global__ void combine_experts(const float * down, const int * ids, const float * scales,
                                const float * weights, float * output, int width, int tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * width) return;
    const int tok = idx / width;
    const int column = idx % width;
    const int base = tok * 8;
    float result = __fmul_rn(__fmul_rn(down[base * width + column], scales[ids[base]]), weights[base]);
    for (int expert = 1; expert < 8; ++expert) {
        const int slot = base + expert;
        const float value = __fmul_rn(down[slot * width + column], scales[ids[slot]]);
        result = __fadd_rn(result, __fmul_rn(value, weights[slot]));
    }
    output[idx] = result;
}

__global__ void add_f32_kernel(float * dst, const float * src, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __fadd_rn(dst[i], src[i]);
}
}

cudaError_t inkling_activate_experts(const float * gate_up, const int * ids, const float * scales,
                                     float * activated, int width, int tokens,
                                     float gate_cap, float up_cap, cudaStream_t stream) {
    constexpr int threads = 128;
    const int total_slots = 8 * tokens;
    activate_experts<<<(total_slots * width + threads - 1) / threads, threads, 0, stream>>>(
        gate_up, ids, scales, activated, width, total_slots, gate_cap, up_cap);
    return cudaGetLastError();
}

cudaError_t inkling_combine_experts(const float * down, const int * ids, const float * scales,
                                    const float * weights, float * output, int width,
                                    int tokens, cudaStream_t stream) {
    constexpr int threads = 128;
    combine_experts<<<(tokens * width + threads - 1) / threads, threads, 0, stream>>>(
        down, ids, scales, weights, output, width, tokens);
    return cudaGetLastError();
}

cudaError_t inkling_add_f32(float * dst, const float * src, int count, cudaStream_t stream) {
    constexpr int threads = 256;
    add_f32_kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(dst, src, count);
    return cudaGetLastError();
}
