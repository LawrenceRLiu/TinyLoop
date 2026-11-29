#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace {
constexpr int width = 2304;
constexpr int threads = 512;

__global__ void rms_norm_kernel(const float * input, const float * weight, float * output, float eps) {
    __shared__ float sums[threads];
    const int lane = threadIdx.x;
    const float * row_in = input + blockIdx.x * width;
    float * row_out = output + blockIdx.x * width;
    const auto * vectors = reinterpret_cast<const float4 *>(row_in);

    // Match the locked ATen FP32 mean kernel on a single row of width 2304:
    // four accumulators per lane, then a descending-offset block reduction.
    float total[4] = {};
    for (int i = lane; i < width / 4; i += threads) {
        const float4 x = vectors[i];
        total[0] = __fadd_rn(total[0], __fmul_rn(x.x, x.x));
        total[1] = __fadd_rn(total[1], __fmul_rn(x.y, x.y));
        total[2] = __fadd_rn(total[2], __fmul_rn(x.z, x.z));
        total[3] = __fadd_rn(total[3], __fmul_rn(x.w, x.w));
    }
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(total[0], total[1]), total[2]), total[3]);
    sums[lane] = sum;
    for (int offset = threads / 2; offset >= warpSize; offset /= 2) {
        __syncthreads();
        if (lane < offset) {
            sum = __fadd_rn(sum, sums[lane + offset]);
            sums[lane] = sum;
        }
    }
    if (lane < warpSize) {
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
        }
        if (lane == 0) {
            const float mean = __fmul_rn(sum, 1.0f / width);
            sums[0] = rsqrtf(__fadd_rn(mean, eps));
        }
    }
    __syncthreads();
    const float scale = sums[0];
    for (int i = lane; i < width; i += threads) {
        row_out[i] = __fmul_rn(weight[i], __fmul_rn(row_in[i], scale));
    }
}
}

void rms_norm_2304(uintptr_t input, uintptr_t weight, uintptr_t output, float eps, uintptr_t stream) {
    rms_norm_kernel<<<1, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(input), reinterpret_cast<const float *>(weight),
        reinterpret_cast<float *>(output), eps);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void rms_norm_2304_batch(uintptr_t input, uintptr_t weight, uintptr_t output,
                         int tokens, float eps, uintptr_t stream) {
    rms_norm_kernel<<<tokens, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(input), reinterpret_cast<const float *>(weight),
        reinterpret_cast<float *>(output), eps);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
