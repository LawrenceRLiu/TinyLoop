#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace {
__global__ void write_kv(const float * key, const float * value, half * keys, half * values,
                         int head_width, int heads, int pitch, int index, int mirror,
                         const int64_t * position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * head_width) return;
    if (position) index = *position;
    const int offset = (i / head_width * pitch + index) * head_width + i % head_width;
    const half k = __float2half_rn(key[i]);
    const half v = __float2half_rn(value[i]);
    keys[offset] = k;
    values[offset] = v;
    if (mirror) {
        keys[offset + mirror * head_width] = k;
        values[offset + mirror * head_width] = v;
    }
}

__global__ void prepare_mask(const float * logits, const float * sinks,
                             const int64_t * distance, const float * causal, half * output,
                             int extent, int visible, int padded, int heads,
                             const int64_t * position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * padded) return;
    const int column = i % padded;
    if (position) visible = *position + 1;
    if (column >= visible) {
        output[i] = __float2half_rn(-CUDART_INF_F);
        return;
    }
    const int head = i / padded;
    const int64_t rel = position ? visible - 1 - column : distance[column];
    const float bias = rel >= 0 && rel < extent ? logits[head * extent + rel] : 0.0f;
    float value = __fsub_rn(bias, sinks[head]);
    if (causal) value = __fadd_rn(value, causal[column]);
    output[i] = __float2half_rn(value);
}
}

cudaError_t inkling_write_kv(uintptr_t key, uintptr_t value, uintptr_t keys, uintptr_t values,
                            int head_width, int heads, int pitch, int index, int mirror,
                            uintptr_t stream, uintptr_t position) {
    constexpr int threads = 128;
    write_kv<<<(heads * head_width + threads - 1) / threads, threads, 0,
                 reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(key), reinterpret_cast<const float *>(value),
        reinterpret_cast<half *>(keys), reinterpret_cast<half *>(values),
        head_width, heads, pitch, index, mirror, reinterpret_cast<const int64_t *>(position));
    return cudaGetLastError();
}

cudaError_t inkling_prepare_mask(uintptr_t logits, uintptr_t sinks, uintptr_t distance,
                                uintptr_t causal, uintptr_t output, int extent,
                                int visible, int padded, int heads, uintptr_t stream,
                                uintptr_t position) {
    constexpr int threads = 128;
    prepare_mask<<<(heads * padded + threads - 1) / threads, threads, 0,
                    reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(logits), reinterpret_cast<const float *>(sinks),
        reinterpret_cast<const int64_t *>(distance), reinterpret_cast<const float *>(causal),
        reinterpret_cast<half *>(output), extent, visible, padded, heads,
        reinterpret_cast<const int64_t *>(position));
    return cudaGetLastError();
}
