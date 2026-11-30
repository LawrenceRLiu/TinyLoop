#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace {
__global__ void short_conv4_kernel(const float * input, float * state,
                                   const float * weight, float * output, int channels) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;

    float * history = state + 4 * channel;
    const float * taps = weight + 4 * channel;
    const float oldest = history[1];
    const float middle = history[2];
    const float latest = history[3];
    const float current = input[channel];

    float convolved = __fmaf_rn(oldest, taps[0], 0.0f);
    convolved = __fmaf_rn(middle, taps[1], convolved);
    convolved = __fmaf_rn(latest, taps[2], convolved);
    convolved = __fmaf_rn(current, taps[3], convolved);
    // Round the convolution before the residual and use the FP32
    // reciprocal of sqrt(5), matching Torch's scalar division.
    output[channel] = __fmul_rn(__fadd_rn(convolved, current), 0.4472135954999579f);

    history[0] = oldest;
    history[1] = middle;
    history[2] = latest;
    history[3] = current;
}

__global__ void short_conv4_batch_kernel(const float * input, float * state,
                                         const float * weight, float * output,
                                         float * snapshots, int channels, int tokens) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;

    float * history = state + 4 * channel;
    const float * taps = weight + 4 * channel;
    const float t0 = taps[0], t1 = taps[1], t2 = taps[2], t3 = taps[3];
    float h0 = history[0];
    float h1 = history[1];
    float h2 = history[2];
    float h3 = history[3];

    for (int t = 0; t < tokens; ++t) {
        const float current = input[t * channels + channel];
        float convolved = __fmaf_rn(h1, t0, 0.0f);
        convolved = __fmaf_rn(h2, t1, convolved);
        convolved = __fmaf_rn(h3, t2, convolved);
        convolved = __fmaf_rn(current, t3, convolved);
        output[t * channels + channel] = __fmul_rn(__fadd_rn(convolved, current), 0.4472135954999579f);

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = current;
        if (snapshots) {
            float * snap = snapshots + (t * channels + channel) * 4;
            snap[0] = h0;
            snap[1] = h1;
            snap[2] = h2;
            snap[3] = h3;
        }
    }

    history[0] = h0;
    history[1] = h1;
    history[2] = h2;
    history[3] = h3;
}

__global__ void rollback_conv_batch_kernel(const uint64_t * dst_ptrs,
                                           const uint64_t * src_bases,
                                           const int * lengths_f4,
                                           int keep_index) {
    const int b = blockIdx.x;
    const int n4 = lengths_f4[b];
    float4 * dst = reinterpret_cast<float4 *>(static_cast<uintptr_t>(dst_ptrs[b]));
    const float4 * src =
        reinterpret_cast<const float4 *>(static_cast<uintptr_t>(src_bases[b])) +
        static_cast<size_t>(keep_index) * n4;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        dst[i] = src[i];
    }
}
}

void rollback_conv_batch(uintptr_t dst_ptrs, uintptr_t src_bases, uintptr_t lengths_f4,
                         int num_convs, int keep_index, uintptr_t stream) {
    if (num_convs <= 0) return;
    rollback_conv_batch_kernel<<<num_convs, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint64_t *>(dst_ptrs),
        reinterpret_cast<const uint64_t *>(src_bases),
        reinterpret_cast<const int *>(lengths_f4),
        keep_index);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void short_conv4(uintptr_t input, uintptr_t state, uintptr_t weight, uintptr_t output,
                 int channels, uintptr_t stream) {
    constexpr int threads = 128;
    short_conv4_kernel<<<(channels + threads - 1) / threads, threads, 0,
                         reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(input), reinterpret_cast<float *>(state),
        reinterpret_cast<const float *>(weight), reinterpret_cast<float *>(output), channels);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void short_conv4_batch(uintptr_t input, uintptr_t state, uintptr_t weight, uintptr_t output,
                       uintptr_t snapshots, int channels, int tokens, uintptr_t stream) {
    constexpr int threads = 128;
    short_conv4_batch_kernel<<<(channels + threads - 1) / threads, threads, 0,
                               reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(input), reinterpret_cast<float *>(state),
        reinterpret_cast<const float *>(weight), reinterpret_cast<float *>(output),
        reinterpret_cast<float *>(snapshots), channels, tokens);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
