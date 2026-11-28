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
