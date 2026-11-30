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
    if (position) index = mirror ? *position % mirror : *position;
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

// Keep the same key order as an ordinary view of the mirrored sliding ring.
__global__ void gather_kv(const uint4 * keys, const uint4 * values, uint4 * dst_keys, uint4 * dst_values,
                          int vectors_per_token, int vectors_per_head, int heads, int window,
                          const int64_t * position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * vectors_per_head) return;
    const int start = (*position + 1) % window;
    const int head = i / vectors_per_head;
    const int src = i + head * vectors_per_head + start * vectors_per_token;
    dst_keys[i] = keys[src];
    dst_values[i] = values[src];
}

__global__ void prepare_mask(const float * logits, const float * sinks,
                             const int64_t * distance, const float * causal, half * output,
                             int extent, int visible, int padded, int heads,
                             const int64_t * position, int window) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * padded) return;
    const int column = i % padded;
    if (position) {
        visible = *position + 1;
        if (window) visible = min(visible, window);
    }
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

// Batched versions for fixed-block speculative verification (1 <= tokens <= 8).
// key/value layout: [1, heads, tokens, head_width] contiguous.
// mirror > 0: mirrored ring of capacity 2*mirror; mirror < 0: single ring of capacity -mirror.
__global__ void write_kv_batch(const float * key, const float * value, half * keys, half * values,
                               int head_width, int heads, int pitch, int base_pos, int mirror,
                               int tokens, const int64_t * position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * tokens * head_width) return;
    if (position) base_pos = static_cast<int>(*position);
    const int d = i % head_width;
    const int ht = i / head_width;
    const int t = ht % tokens;
    const int h = ht / tokens;
    const int period = mirror < 0 ? -mirror : mirror;
    const int idx = period ? (base_pos + t) % period : (base_pos + t);
    const int offset = (h * pitch + idx) * head_width + d;
    const half k = __float2half_rn(key[i]);
    const half v = __float2half_rn(value[i]);
    keys[offset] = k;
    values[offset] = v;
    if (mirror > 0) {
        keys[offset + mirror * head_width] = k;
        values[offset + mirror * head_width] = v;
    }
}

// Gather `count` consecutive chronological KV entries from a ring of period |mirror|
// into a fixed-address buffer of stride `padded` (padded >= count), starting at
// abs_start = max(0, *position - window + 1).
__global__ void gather_kv_batch(const uint4 * keys, const uint4 * values,
                                uint4 * dst_keys, uint4 * dst_values,
                                int vectors_per_token, int src_pitch_vecs,
                                int dst_pitch_vecs, int heads, int window,
                                int mirror, int count, const int64_t * position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int copy_vecs = count * vectors_per_token;
    if (i >= heads * copy_vecs) return;
    const int head = i / copy_vecs;
    const int local = i % copy_vecs;
    const int period = mirror < 0 ? -mirror : mirror;
    const int abs_start = max(0, static_cast<int>(*position) - window + 1);
    const int ring_start = abs_start % period;
    int src;
    if (mirror > 0) {
        src = head * src_pitch_vecs + ring_start * vectors_per_token + local;
    } else {
        const int tok = local / vectors_per_token;
        const int vec = local % vectors_per_token;
        const int ring_tok = (ring_start + tok) % period;
        src = head * src_pitch_vecs + ring_tok * vectors_per_token + vec;
    }
    const int dst = head * dst_pitch_vecs + local;
    dst_keys[dst] = keys[src];
    dst_values[dst] = values[src];
}

// Prepare [1, heads, tokens, padded] FP16 Flash Attention mask for queries at [pos0 .. pos0 + tokens - 1].
// logits: [1, heads, tokens, extent], sinks: [1, heads, tokens, 1].
__global__ void prepare_mask_batch(const float * logits, const float * sinks, half * output,
                                   int extent, int padded, int heads, int tokens,
                                   int base_pos, const int64_t * position, int window) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * tokens * padded) return;
    const int column = i % padded;
    const int hq = i / padded;
    const int q = hq % tokens;
    const int head = hq / tokens;
    const int pos0 = position ? static_cast<int>(*position) : base_pos;
    const int start_abs = (window > 0 && pos0 >= window) ? (pos0 - window + 1) : 0;
    const int visible = pos0 + tokens - start_abs;
    const int rel = (pos0 + q) - (start_abs + column);
    if (column >= visible || rel < 0 || (window > 0 && rel >= window)) {
        output[i] = __float2half_rn(-CUDART_INF_F);
        return;
    }
    const float bias = rel < extent ? logits[(head * tokens + q) * extent + rel] : 0.0f;
    output[i] = __float2half_rn(__fsub_rn(bias, sinks[head * tokens + q]));
}

// Prepare [1, heads, tokens, near_pad] FP16 additive bias for keys [split .. split + near_valid - 1]
// without subtracting sinks (sinks are combined via exact 3-way LSE merge with Far attention).
__global__ void prepare_near_bias_batch(const float * __restrict__ logits,
                                        half * __restrict__ output,
                                        int extent, int near_valid, int near_pad,
                                        int heads, int tokens, int pos0, int split) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * tokens * near_pad) return;
    const int col = i % near_pad;
    const int hq = i / near_pad;
    const int q = hq % tokens;
    const int head = hq / tokens;
    const int rel = (pos0 + q) - (split + col);
    if (col >= near_valid || rel < 0) {
        output[i] = __float2half_rn(-CUDART_INF_F);
        return;
    }
    const float bias = rel < extent ? logits[(head * tokens + q) * extent + rel] : 0.0f;
    output[i] = __float2half_rn(bias);
}

constexpr int Q8_BLOCK_ELEMS = 32;
constexpr int Q8_BLOCK_BYTES = 34;

__device__ __forceinline__ void quantize_block_q8_0_warp(
    const float * __restrict__ src_blk, uint8_t * __restrict__ dst_blk, int lane) {
    const float val = src_blk[lane];
    float amax = fabsf(val);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float d = amax / 127.0f;
    const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
    int q = static_cast<int>(roundf(val * inv_d));
    q = max(-127, min(127, q));
    if (lane == 0) {
        reinterpret_cast<half *>(dst_blk)[0] = __float2half_rn(d);
    }
    reinterpret_cast<int8_t *>(dst_blk + 2)[lane] = static_cast<int8_t>(q);
}

// Dequantize [1, heads, tok_start:tok_start+count, (head_width/32)*34] Q8_0 (stride src_pitch) -> FP16 [1, heads, count, head_width].
__global__ void dequantize_kv_q8_f16(const uint8_t * __restrict__ src, half * __restrict__ dst,
                                     int blocks_per_head, int heads, int src_pitch,
                                     int tok_start, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = heads * count * blocks_per_head * Q8_BLOCK_ELEMS;
    if (i >= total) return;
    const int lane = i & 31;
    const int blk_global = i >> 5;
    const int b = blk_global % blocks_per_head;
    const int ht = blk_global / blocks_per_head;
    const int t = ht % count;
    const int h = ht / count;
    const size_t src_off = (static_cast<size_t>(h * src_pitch + (tok_start + t)) * blocks_per_head + b) *
                           Q8_BLOCK_BYTES;
    const uint8_t * blk = src + src_off;
    const float d = __half2float(reinterpret_cast<const half *>(blk)[0]);
    const int8_t q = reinterpret_cast<const int8_t *>(blk + 2)[lane];
    dst[i] = __float2half_rn(d * static_cast<float>(q));
}

// Quantize contiguous [1, heads, tokens, head_width] FP32 -> [1, heads, tokens, (head_width/32)*34] uint8 Q8_0.
__global__ void quantize_kv_q8(const float * __restrict__ src, uint8_t * __restrict__ dst,
                               int total_blocks) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int block_idx = global_thread >> 5;
    const int lane = global_thread & 31;
    if (block_idx >= total_blocks) return;
    quantize_block_q8_0_warp(src + static_cast<size_t>(block_idx) * Q8_BLOCK_ELEMS,
                             dst + static_cast<size_t>(block_idx) * Q8_BLOCK_BYTES, lane);
}

// Fused FP32 -> Q8_0 single-token KV cache write (supports mirror == 0, mirror > 0 mirrored, mirror < 0 single ring).
__global__ void write_kv_q8(const float * __restrict__ key, const float * __restrict__ value,
                            uint8_t * __restrict__ keys, uint8_t * __restrict__ values,
                            int blocks_per_head, int heads, int pitch, int index, int mirror,
                            const int64_t * __restrict__ position) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp_idx = global_thread >> 5;
    const int lane = global_thread & 31;
    const int total_warps = heads * blocks_per_head;
    if (warp_idx >= total_warps) return;
    const int b = warp_idx % blocks_per_head;
    const int h = warp_idx / blocks_per_head;
    const int period = mirror < 0 ? -mirror : mirror;
    if (position) {
        const int pos = static_cast<int>(*position);
        index = period ? pos % period : pos;
    }
    const size_t src_off = static_cast<size_t>(warp_idx) * Q8_BLOCK_ELEMS;
    const size_t row_bytes = static_cast<size_t>(blocks_per_head) * Q8_BLOCK_BYTES;
    const size_t dst_off = (static_cast<size_t>(h) * pitch + index) * row_bytes +
                           static_cast<size_t>(b) * Q8_BLOCK_BYTES;
    quantize_block_q8_0_warp(key + src_off, keys + dst_off, lane);
    quantize_block_q8_0_warp(value + src_off, values + dst_off, lane);
    if (mirror > 0) {
        const size_t mir_off = dst_off + static_cast<size_t>(mirror) * row_bytes;
        if (lane == 0) {
            reinterpret_cast<half *>(keys + mir_off)[0] = reinterpret_cast<half *>(keys + dst_off)[0];
            reinterpret_cast<half *>(values + mir_off)[0] = reinterpret_cast<half *>(values + dst_off)[0];
        }
        keys[mir_off + 2 + lane] = keys[dst_off + 2 + lane];
        values[mir_off + 2 + lane] = values[dst_off + 2 + lane];
    }
}

// Fused FP32 -> Q8_0 batched KV cache write for 1..8 tokens.
__global__ void write_kv_batch_q8(const float * __restrict__ key, const float * __restrict__ value,
                                  uint8_t * __restrict__ keys, uint8_t * __restrict__ values,
                                  int blocks_per_head, int heads, int pitch, int base_pos, int mirror,
                                  int tokens, const int64_t * __restrict__ position) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp_idx = global_thread >> 5;
    const int lane = global_thread & 31;
    const int total_warps = heads * tokens * blocks_per_head;
    if (warp_idx >= total_warps) return;
    if (position) base_pos = static_cast<int>(*position);
    const int b = warp_idx % blocks_per_head;
    const int ht = warp_idx / blocks_per_head;
    const int t = ht % tokens;
    const int h = ht / tokens;
    const int period = mirror < 0 ? -mirror : mirror;
    const int idx = period ? (base_pos + t) % period : (base_pos + t);
    const size_t src_off = static_cast<size_t>(warp_idx) * Q8_BLOCK_ELEMS;
    const size_t row_bytes = static_cast<size_t>(blocks_per_head) * Q8_BLOCK_BYTES;
    const size_t dst_off = (static_cast<size_t>(h) * pitch + idx) * row_bytes +
                           static_cast<size_t>(b) * Q8_BLOCK_BYTES;
    quantize_block_q8_0_warp(key + src_off, keys + dst_off, lane);
    quantize_block_q8_0_warp(value + src_off, values + dst_off, lane);
    if (mirror > 0) {
        const size_t mir_off = dst_off + static_cast<size_t>(mirror) * row_bytes;
        if (lane == 0) {
            reinterpret_cast<half *>(keys + mir_off)[0] = reinterpret_cast<half *>(keys + dst_off)[0];
            reinterpret_cast<half *>(values + mir_off)[0] = reinterpret_cast<half *>(values + dst_off)[0];
        }
        keys[mir_off + 2 + lane] = keys[dst_off + 2 + lane];
        values[mir_off + 2 + lane] = values[dst_off + 2 + lane];
    }
}

template <typename Word>
__global__ void gather_kv_q8_typed(const Word * __restrict__ keys, const Word * __restrict__ values,
                                   Word * __restrict__ dst_keys, Word * __restrict__ dst_values,
                                   int words_per_token, int words_per_head, int heads, int window,
                                   const int64_t * __restrict__ position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * words_per_head) return;
    const int start = (static_cast<int>(*position) + 1) % window;
    const int head = i / words_per_head;
    const int src = i + head * words_per_head + start * words_per_token;
    dst_keys[i] = keys[src];
    dst_values[i] = values[src];
}

template <typename Word>
__global__ void gather_kv_batch_q8_typed(const Word * __restrict__ keys, const Word * __restrict__ values,
                                         Word * __restrict__ dst_keys, Word * __restrict__ dst_values,
                                         int words_per_token, int src_pitch_words,
                                         int dst_pitch_words, int heads, int window,
                                         int mirror, int count, const int64_t * __restrict__ position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int copy_words = count * words_per_token;
    if (i >= heads * copy_words) return;
    const int head = i / copy_words;
    const int local = i % copy_words;
    const int period = mirror < 0 ? -mirror : mirror;
    const int abs_start = max(0, static_cast<int>(*position) - window + 1);
    const int ring_start = abs_start % period;
    int src;
    if (mirror > 0) {
        src = head * src_pitch_words + ring_start * words_per_token + local;
    } else {
        const int tok = local / words_per_token;
        const int word = local % words_per_token;
        const int ring_tok = (ring_start + tok) % period;
        src = head * src_pitch_words + ring_tok * words_per_token + word;
    }
    const int dst = head * dst_pitch_words + local;
    dst_keys[dst] = keys[src];
    dst_values[dst] = values[src];
}
}

cudaError_t inkling_gather_kv(uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                              int head_width, int heads, int window, uintptr_t stream, uintptr_t position) {
    constexpr int threads = 256;
    const int vectors_per_token = head_width / (sizeof(uint4) / sizeof(half));
    const int vectors_per_head = window * vectors_per_token;
    gather_kv<<<(heads * vectors_per_head + threads - 1) / threads, threads, 0,
                reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4 *>(keys), reinterpret_cast<const uint4 *>(values),
        reinterpret_cast<uint4 *>(dst_keys), reinterpret_cast<uint4 *>(dst_values),
        vectors_per_token, vectors_per_head, heads, window, reinterpret_cast<const int64_t *>(position));
    return cudaGetLastError();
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
                                uintptr_t position, int window) {
    constexpr int threads = 128;
    prepare_mask<<<(heads * padded + threads - 1) / threads, threads, 0,
                    reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(logits), reinterpret_cast<const float *>(sinks),
        reinterpret_cast<const int64_t *>(distance), reinterpret_cast<const float *>(causal),
        reinterpret_cast<half *>(output), extent, visible, padded, heads,
        reinterpret_cast<const int64_t *>(position), window);
    return cudaGetLastError();
}

cudaError_t inkling_write_kv_batch(uintptr_t key, uintptr_t value, uintptr_t keys, uintptr_t values,
                                   int head_width, int heads, int pitch, int base_pos, int mirror,
                                   int tokens, uintptr_t stream, uintptr_t position) {
    constexpr int threads = 128;
    const int total = heads * tokens * head_width;
    write_kv_batch<<<(total + threads - 1) / threads, threads, 0,
                     reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(key), reinterpret_cast<const float *>(value),
        reinterpret_cast<half *>(keys), reinterpret_cast<half *>(values),
        head_width, heads, pitch, base_pos, mirror, tokens, reinterpret_cast<const int64_t *>(position));
    return cudaGetLastError();
}

cudaError_t inkling_gather_kv_batch(uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                                    int head_width, int heads, int src_pitch, int dst_pitch,
                                    int window, int mirror, int count, uintptr_t stream, uintptr_t position) {
    constexpr int threads = 256;
    const int vectors_per_token = head_width / (sizeof(uint4) / sizeof(half));
    const int src_pitch_vecs = src_pitch * vectors_per_token;
    const int dst_pitch_vecs = dst_pitch * vectors_per_token;
    const int total = heads * count * vectors_per_token;
    gather_kv_batch<<<(total + threads - 1) / threads, threads, 0,
                      reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4 *>(keys), reinterpret_cast<const uint4 *>(values),
        reinterpret_cast<uint4 *>(dst_keys), reinterpret_cast<uint4 *>(dst_values),
        vectors_per_token, src_pitch_vecs, dst_pitch_vecs, heads, window, mirror, count,
        reinterpret_cast<const int64_t *>(position));
    return cudaGetLastError();
}

cudaError_t inkling_prepare_mask_batch(uintptr_t logits, uintptr_t sinks, uintptr_t output,
                                       int extent, int padded, int heads, int tokens,
                                       int base_pos, uintptr_t stream, uintptr_t position, int window) {
    constexpr int threads = 128;
    const int total = heads * tokens * padded;
    prepare_mask_batch<<<(total + threads - 1) / threads, threads, 0,
                         reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(logits), reinterpret_cast<const float *>(sinks),
        reinterpret_cast<half *>(output), extent, padded, heads, tokens, base_pos,
        reinterpret_cast<const int64_t *>(position), window);
    return cudaGetLastError();
}

cudaError_t inkling_quantize_kv_q8(uintptr_t src, uintptr_t dst, int head_width, int heads,
                                   int tokens, uintptr_t stream) {
    if (head_width <= 0 || head_width % Q8_BLOCK_ELEMS != 0 || heads <= 0 || tokens <= 0)
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    const int blocks_per_head = head_width / Q8_BLOCK_ELEMS;
    const int total_blocks = heads * tokens * blocks_per_head;
    const int total_threads = total_blocks * 32;
    quantize_kv_q8<<<(total_threads + threads - 1) / threads, threads, 0,
                     reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(src), reinterpret_cast<uint8_t *>(dst), total_blocks);
    return cudaGetLastError();
}

cudaError_t inkling_write_kv_q8(uintptr_t key, uintptr_t value, uintptr_t keys, uintptr_t values,
                                int head_width, int heads, int pitch, int index, int mirror,
                                uintptr_t stream, uintptr_t position) {
    if (head_width <= 0 || head_width % Q8_BLOCK_ELEMS != 0 || heads <= 0)
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    const int blocks_per_head = head_width / Q8_BLOCK_ELEMS;
    const int total_threads = heads * blocks_per_head * 32;
    write_kv_q8<<<(total_threads + threads - 1) / threads, threads, 0,
                  reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(key), reinterpret_cast<const float *>(value),
        reinterpret_cast<uint8_t *>(keys), reinterpret_cast<uint8_t *>(values),
        blocks_per_head, heads, pitch, index, mirror, reinterpret_cast<const int64_t *>(position));
    return cudaGetLastError();
}

cudaError_t inkling_write_kv_batch_q8(uintptr_t key, uintptr_t value, uintptr_t keys, uintptr_t values,
                                      int head_width, int heads, int pitch, int base_pos, int mirror,
                                      int tokens, uintptr_t stream, uintptr_t position) {
    if (head_width <= 0 || head_width % Q8_BLOCK_ELEMS != 0 || heads <= 0 || tokens <= 0)
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    const int blocks_per_head = head_width / Q8_BLOCK_ELEMS;
    const int total_threads = heads * tokens * blocks_per_head * 32;
    write_kv_batch_q8<<<(total_threads + threads - 1) / threads, threads, 0,
                        reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(key), reinterpret_cast<const float *>(value),
        reinterpret_cast<uint8_t *>(keys), reinterpret_cast<uint8_t *>(values),
        blocks_per_head, heads, pitch, base_pos, mirror, tokens,
        reinterpret_cast<const int64_t *>(position));
    return cudaGetLastError();
}

cudaError_t inkling_gather_kv_q8(uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                                 int head_width, int heads, int window, uintptr_t stream, uintptr_t position) {
    if (head_width <= 0 || head_width % Q8_BLOCK_ELEMS != 0 || heads <= 0 || window <= 0)
        return cudaErrorInvalidValue;
    constexpr int threads = 256;
    const int row_bytes = (head_width / Q8_BLOCK_ELEMS) * Q8_BLOCK_BYTES;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    auto pos = reinterpret_cast<const int64_t *>(position);
    if (row_bytes % sizeof(uint64_t) == 0) {
        const int wpt = row_bytes / sizeof(uint64_t);
        const int wph = window * wpt;
        gather_kv_q8_typed<uint64_t><<<(heads * wph + threads - 1) / threads, threads, 0, s>>>(
            reinterpret_cast<const uint64_t *>(keys), reinterpret_cast<const uint64_t *>(values),
            reinterpret_cast<uint64_t *>(dst_keys), reinterpret_cast<uint64_t *>(dst_values),
            wpt, wph, heads, window, pos);
    } else if (row_bytes % sizeof(uint32_t) == 0) {
        const int wpt = row_bytes / sizeof(uint32_t);
        const int wph = window * wpt;
        gather_kv_q8_typed<uint32_t><<<(heads * wph + threads - 1) / threads, threads, 0, s>>>(
            reinterpret_cast<const uint32_t *>(keys), reinterpret_cast<const uint32_t *>(values),
            reinterpret_cast<uint32_t *>(dst_keys), reinterpret_cast<uint32_t *>(dst_values),
            wpt, wph, heads, window, pos);
    } else {
        const int wpt = row_bytes / sizeof(uint16_t);
        const int wph = window * wpt;
        gather_kv_q8_typed<uint16_t><<<(heads * wph + threads - 1) / threads, threads, 0, s>>>(
            reinterpret_cast<const uint16_t *>(keys), reinterpret_cast<const uint16_t *>(values),
            reinterpret_cast<uint16_t *>(dst_keys), reinterpret_cast<uint16_t *>(dst_values),
            wpt, wph, heads, window, pos);
    }
    return cudaGetLastError();
}

cudaError_t inkling_gather_kv_batch_q8(uintptr_t keys, uintptr_t values, uintptr_t dst_keys, uintptr_t dst_values,
                                       int head_width, int heads, int src_pitch, int dst_pitch,
                                       int window, int mirror, int count, uintptr_t stream, uintptr_t position) {
    if (head_width <= 0 || head_width % Q8_BLOCK_ELEMS != 0 || heads <= 0 || count <= 0)
        return cudaErrorInvalidValue;
    constexpr int threads = 256;
    const int row_bytes = (head_width / Q8_BLOCK_ELEMS) * Q8_BLOCK_BYTES;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    auto pos = reinterpret_cast<const int64_t *>(position);
    if (row_bytes % sizeof(uint64_t) == 0) {
        const int wpt = row_bytes / sizeof(uint64_t);
        const int total = heads * count * wpt;
        gather_kv_batch_q8_typed<uint64_t><<<(total + threads - 1) / threads, threads, 0, s>>>(
            reinterpret_cast<const uint64_t *>(keys), reinterpret_cast<const uint64_t *>(values),
            reinterpret_cast<uint64_t *>(dst_keys), reinterpret_cast<uint64_t *>(dst_values),
            wpt, src_pitch * wpt, dst_pitch * wpt, heads, window, mirror, count, pos);
    } else if (row_bytes % sizeof(uint32_t) == 0) {
        const int wpt = row_bytes / sizeof(uint32_t);
        const int total = heads * count * wpt;
        gather_kv_batch_q8_typed<uint32_t><<<(total + threads - 1) / threads, threads, 0, s>>>(
            reinterpret_cast<const uint32_t *>(keys), reinterpret_cast<const uint32_t *>(values),
            reinterpret_cast<uint32_t *>(dst_keys), reinterpret_cast<uint32_t *>(dst_values),
            wpt, src_pitch * wpt, dst_pitch * wpt, heads, window, mirror, count, pos);
    } else {
        const int wpt = row_bytes / sizeof(uint16_t);
        const int total = heads * count * wpt;
        gather_kv_batch_q8_typed<uint16_t><<<(total + threads - 1) / threads, threads, 0, s>>>(
            reinterpret_cast<const uint16_t *>(keys), reinterpret_cast<const uint16_t *>(values),
            reinterpret_cast<uint16_t *>(dst_keys), reinterpret_cast<uint16_t *>(dst_values),
            wpt, src_pitch * wpt, dst_pitch * wpt, heads, window, mirror, count, pos);
    }
    return cudaGetLastError();
}

cudaError_t inkling_dequantize_kv_q8_f16(uintptr_t src, uintptr_t dst, int head_width, int heads,
                                         int src_pitch, int tok_start, int count, uintptr_t stream) {
    if (head_width <= 0 || head_width % Q8_BLOCK_ELEMS != 0 || heads <= 0 || count <= 0)
        return cudaErrorInvalidValue;
    constexpr int threads = 256;
    const int blocks_per_head = head_width / Q8_BLOCK_ELEMS;
    const int total = heads * count * head_width;
    dequantize_kv_q8_f16<<<(total + threads - 1) / threads, threads, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t *>(src), reinterpret_cast<half *>(dst),
        blocks_per_head, heads, src_pitch, tok_start, count);
    return cudaGetLastError();
}

cudaError_t inkling_prepare_near_bias_batch(uintptr_t logits, uintptr_t output,
                                            int extent, int near_valid, int near_pad,
                                            int heads, int tokens, int pos0, int split,
                                            uintptr_t stream) {
    constexpr int threads = 128;
    const int total = heads * tokens * near_pad;
    prepare_near_bias_batch<<<(total + threads - 1) / threads, threads, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(logits), reinterpret_cast<half *>(output),
        extent, near_valid, near_pad, heads, tokens, pos0, split);
    return cudaGetLastError();
}
