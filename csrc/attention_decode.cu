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

namespace {

// Fused single-pass online-softmax ClusterKV attention for D=128:
// Combines Local ring (with relative position bias) + Far-Hot VRAM LRU slabs (zero gather copy!)
// + Far-Cold cluster summaries (reusing q_dot_c + log_counts, skipping negligible weights) + virtual sink.
// Grid: dim3(H_q, tokens), Block: 256 threads (8 warps x 32 lanes, 4 dims/lane).
__global__ void cluster_attend_f16_kernel(
    const half * __restrict__ q_h,
    const float * __restrict__ logits,
    const float * __restrict__ sinks,
    const half * __restrict__ local_k,
    const half * __restrict__ local_v,
    const half * __restrict__ vram_k,
    const half * __restrict__ vram_v,
    const int32_t * __restrict__ slot_ids,
    const int32_t * __restrict__ slab_lens,
    const float * __restrict__ q_dot_c,
    const half * __restrict__ v_centroid,
    const float * __restrict__ log_counts,
    const int32_t * __restrict__ counts,
    const uint8_t * __restrict__ hot_mask,
    float * __restrict__ out,
    int H_q, int H_kv, int tokens,
    int local_cap, int local_start_abs, int pos0, int rel_extent,
    int lru_slots, int bmax, int m_sel,
    int c_active, int c_cap, int use_cold,
    float scale) {
    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    const int gqa = H_q / H_kv;
    const int h_kv = h_q / gqa;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d_base = lane * 4;

    // Load query vector [h_q, t, 128] into registers pre-scaled by `scale`
    const half2 * q2 = reinterpret_cast<const half2 *>(
        q_h + (static_cast<size_t>(h_q) * tokens + t) * 128 + d_base);
    const float2 qf0 = __half22float2(q2[0]);
    const float2 qf1 = __half22float2(q2[1]);
    const float q0 = qf0.x * scale;
    const float q1 = qf0.y * scale;
    const float q2v = qf1.x * scale;
    const float q3 = qf1.y * scale;

    float m_val = -CUDART_INF_F;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    auto warp_dot = [&](const half * k_ptr) -> float {
        const half2 * k2 = reinterpret_cast<const half2 *>(k_ptr + d_base);
        const float2 kf0 = __half22float2(k2[0]);
        const float2 kf1 = __half22float2(k2[1]);
        float s = q0 * kf0.x + q1 * kf0.y + q2v * kf1.x + q3 * kf1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        return s;
    };

    auto online_update = [&](float s, const half * v_ptr) {
        if (s > m_val) {
            const float alpha = (l_val == 0.0f) ? 0.0f : expf(m_val - s);
            l_val = l_val * alpha + 1.0f;
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            o3 *= alpha;
            m_val = s;
            const half2 * v2 = reinterpret_cast<const half2 *>(v_ptr + d_base);
            const float2 vf0 = __half22float2(v2[0]);
            const float2 vf1 = __half22float2(v2[1]);
            o0 += vf0.x;
            o1 += vf0.y;
            o2 += vf1.x;
            o3 += vf1.y;
        } else if (s > m_val - 25.0f) {
            const float w = expf(s - m_val);
            l_val += w;
            const half2 * v2 = reinterpret_cast<const half2 *>(v_ptr + d_base);
            const float2 vf0 = __half22float2(v2[0]);
            const float2 vf1 = __half22float2(v2[1]);
            o0 = fmaf(w, vf0.x, o0);
            o1 = fmaf(w, vf0.y, o1);
            o2 = fmaf(w, vf1.x, o2);
            o3 = fmaf(w, vf1.y, o3);
        }
    };

    // Pass 1: Local ring [local_start_abs .. pos0 + t] (strictly causal, zero torch.cat)
    const int loc_len = (pos0 + t) - local_start_abs + 1;
    const int base_ring = local_start_abs % local_cap;
    const float * logits_row = logits + (static_cast<size_t>(h_q) * tokens + t) * rel_extent;
    const half * lk_head = local_k + static_cast<size_t>(h_kv) * local_cap * 128;
    const half * lv_head = local_v + static_cast<size_t>(h_kv) * local_cap * 128;
    for (int j = warp_id; j < loc_len; j += 8) {
        int ring_j = base_ring + j;
        if (ring_j >= local_cap) ring_j -= local_cap;
        const size_t off = static_cast<size_t>(ring_j) * 128;
        float s = warp_dot(lk_head + off);
        const int rel = (loc_len - 1) - j;
        if (rel < rel_extent) {
            s += logits_row[rel];
        }
        online_update(s, lv_head + off);
    }

    // Pass 2: Far-Hot VRAM LRU slabs read directly by indirect slot_ids (eliminates VRAM gather copy!)
    if (m_sel > 0) {
        const int32_t * sids = slot_ids + static_cast<size_t>(h_kv) * m_sel;
        const int32_t * slens = slab_lens + static_cast<size_t>(h_kv) * m_sel;
        const half * vk_head = vram_k + static_cast<size_t>(h_kv) * lru_slots * bmax * 128;
        const half * vv_head = vram_v + static_cast<size_t>(h_kv) * lru_slots * bmax * 128;
        for (int m = 0; m < m_sel; ++m) {
            const int slen = slens[m];
            if (slen <= 0) continue;
            const size_t slab_base = static_cast<size_t>(sids[m]) * bmax * 128;
            for (int p = warp_id; p < slen; p += 8) {
                const size_t off = slab_base + static_cast<size_t>(p) * 128;
                const float s = warp_dot(vk_head + off);
                online_update(s, vv_head + off);
            }
        }
    }

    // Pass 3: Far-Cold summaries reusing precomputed q_dot_c + log_counts (skip negligible cold V reads!)
    if (use_cold && c_active > 0) {
        const float * qdc_row = q_dot_c + (static_cast<size_t>(h_q) * tokens + t) * c_active;
        const uint8_t * hmask = hot_mask + static_cast<size_t>(h_kv) * c_active;
        const int32_t * cnt_row = counts + static_cast<size_t>(h_kv) * c_cap;
        const float * logc_row = log_counts + static_cast<size_t>(h_kv) * c_cap;
        const half * vc_head = v_centroid + static_cast<size_t>(h_kv) * c_cap * 128;
        for (int c = warp_id; c < c_active; c += 8) {
            if (hmask[c] != 0 || cnt_row[c] <= 0) continue;
            const float s = qdc_row[c] + logc_row[c];
            if (s > -1e30f) {
                online_update(s, vc_head + static_cast<size_t>(c) * 128);
            }
        }
    }

    // Final 8-warp + learned virtual sink reduction in shared memory (4.06 KiB total)
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) {
        sm_m[warp_id] = m_val;
        sm_l[warp_id] = l_val;
    }
    sm_o[warp_id][d_base + 0] = o0;
    sm_o[warp_id][d_base + 1] = o1;
    sm_o[warp_id][d_base + 2] = o2;
    sm_o[warp_id][d_base + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        const float s_sink = sinks[h_q * tokens + t];
        float m_glob = s_sink;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                m_glob = fmaxf(m_glob, sm_m[w]);
            }
        }
        float denom = expf(s_sink - m_glob);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                const float scale_w = expf(sm_m[w] - m_glob);
                denom += sm_l[w] * scale_w;
                a0 = fmaf(scale_w, sm_o[w][d_base + 0], a0);
                a1 = fmaf(scale_w, sm_o[w][d_base + 1], a1);
                a2 = fmaf(scale_w, sm_o[w][d_base + 2], a2);
                a3 = fmaf(scale_w, sm_o[w][d_base + 3], a3);
            }
        }
        const float inv_d = 1.0f / denom;
        float * out_row = out + (static_cast<size_t>(t) * H_q + h_q) * 128 + d_base;
        out_row[0] = a0 * inv_d;
        out_row[1] = a1 * inv_d;
        out_row[2] = a2 * inv_d;
        out_row[3] = a3 * inv_d;
    }
}

}  // namespace

cudaError_t inkling_cluster_attend_f16(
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
    if (H_q <= 0 || H_kv <= 0 || H_q % H_kv != 0 || tokens <= 0) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(H_q, tokens);
    dim3 block(256);
    cluster_attend_f16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half *>(q_h),
        reinterpret_cast<const float *>(logits),
        reinterpret_cast<const float *>(sinks),
        reinterpret_cast<const half *>(local_k),
        reinterpret_cast<const half *>(local_v),
        reinterpret_cast<const half *>(vram_k),
        reinterpret_cast<const half *>(vram_v),
        reinterpret_cast<const int32_t *>(slot_ids),
        reinterpret_cast<const int32_t *>(slab_lens),
        reinterpret_cast<const float *>(q_dot_c),
        reinterpret_cast<const half *>(v_centroid),
        reinterpret_cast<const float *>(log_counts),
        reinterpret_cast<const int32_t *>(counts),
        reinterpret_cast<const uint8_t *>(hot_mask),
        reinterpret_cast<float *>(out),
        H_q, H_kv, tokens,
        local_cap, local_start_abs, pos0, rel_extent,
        lru_slots, bmax, m_sel,
        c_active, c_cap, use_cold,
        scale);
    return cudaGetLastError();
}

namespace {

// Kernel 1: Fused FP32-Q x FP16-K_centroid scoring + head-max reduction for ClusterKV routing.
// q_f32: [H_q, tokens, 128] contiguous FP32 (H_q = H_kv * gqa, gqa * tokens <= 24).
// k_centroid: [H_kv, c_cap, 128] FP16.
// counts: [H_kv, c_cap] int32, log_counts: [H_kv, c_cap] fp32.
// Outputs:
//   q_dot_c:    [H_q, tokens, c_active] fp32 (scaled dot product for Pass 3 Far-Cold)
//   head_route: [H_kv, c_active] fp32 (max over gqa*tokens; -INF if count <= 0)
// Grid: dim3(H_kv, (c_active + 7) / 8), Block: 256 (8 warps x 32 lanes, 1 cluster/warp).
__global__ void cluster_score_f32q_f16k_kernel(
    const float * __restrict__ q_f32,
    const half * __restrict__ k_centroid,
    const int32_t * __restrict__ counts,
    const float * __restrict__ log_counts,
    float * __restrict__ q_dot_c,
    float * __restrict__ head_route,
    int H_q, int H_kv, int tokens,
    int c_active, int c_cap, int route_mass, float scale) {
    const int h_kv = blockIdx.x;
    const int gqa = H_q / H_kv;
    const int gt = gqa * tokens;  // <= 24 (e.g. 3 * 4 = 12)
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d_base = lane * 4;

    // Load all gt query rows for this KV head into shared memory (pre-scaled by `scale`).
    __shared__ float sm_q[24][128];
    const float * q_base = q_f32 + static_cast<size_t>(h_kv) * gt * 128;
    const int total_q = gt * 128;
    for (int idx = tid; idx < total_q; idx += 256) {
        sm_q[idx >> 7][idx & 127] = q_base[idx] * scale;
    }
    __syncthreads();

    const int c = blockIdx.y * 8 + warp_id;
    if (c >= c_active) return;

    const int cnt = counts[static_cast<size_t>(h_kv) * c_cap + c];
    if (cnt <= 0) {
        if (lane == 0) {
            head_route[static_cast<size_t>(h_kv) * c_active + c] = -CUDART_INF_F;
        }
        return;
    }

    const half2 * k2 = reinterpret_cast<const half2 *>(
        k_centroid + (static_cast<size_t>(h_kv) * c_cap + c) * 128 + d_base);
    const float2 kf0 = __half22float2(k2[0]);
    const float2 kf1 = __half22float2(k2[1]);
    const float k0 = kf0.x, k1 = kf0.y, k2v = kf1.x, k3 = kf1.y;
    const float log_c = route_mass ? log_counts[static_cast<size_t>(h_kv) * c_cap + c] : 0.0f;

    float hmax = -CUDART_INF_F;
    const size_t qdc_head_base = static_cast<size_t>(h_kv) * gt * c_active;
    for (int qt = 0; qt < gt; ++qt) {
        const float * qr = sm_q[qt] + d_base;
        float s = qr[0] * k0 + qr[1] * k1 + qr[2] * k2v + qr[3] * k3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0) {
            q_dot_c[qdc_head_base + static_cast<size_t>(qt) * c_active + c] = s;
            const float rs = route_mass ? (s + log_c) : s;
            if (rs > hmax) hmax = rs;
        }
    }
    if (lane == 0) {
        head_route[static_cast<size_t>(h_kv) * c_active + c] = hmax;
    }
}

// Kernel 2: Exact per-head Top-M selection (C <= 4096, M <= 64) + hot_mask population in 1 kernel!
// Grid: dim3(H_kv), Block: 256 (8 warps).
__global__ void cluster_topk_select_kernel(
    const float * __restrict__ head_route,
    int32_t * __restrict__ top_idx,
    uint8_t * __restrict__ hot_mask,
    int c_active, int m_sel) {
    const int h_kv = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_s[4096];
    __shared__ float sm_bv[8];
    __shared__ int32_t sm_bi[8];

    const float * hr = head_route + static_cast<size_t>(h_kv) * c_active;
    uint8_t * hm = hot_mask ? (hot_mask + static_cast<size_t>(h_kv) * c_active) : nullptr;
    for (int c = tid; c < c_active; c += 256) {
        sm_s[c] = hr[c];
        if (hm) hm[c] = 0;
    }
    __syncthreads();

    int32_t * out_row = top_idx + static_cast<size_t>(h_kv) * m_sel;
    for (int k = 0; k < m_sel; ++k) {
        float bv = -CUDART_INF_F;
        int32_t bi = -1;
        for (int c = tid; c < c_active; c += 256) {
            const float v = sm_s[c];
            if (v > bv) {
                bv = v;
                bi = c;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_bv[warp_id] = bv;
            sm_bi[warp_id] = bi;
        }
        __syncthreads();
        if (warp_id == 0) {
            float gv = (lane < 8) ? sm_bv[lane] : -CUDART_INF_F;
            int32_t gi = (lane < 8) ? sm_bi[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
                if (ov > gv || (ov == gv && oi >= 0 && (gi < 0 || oi < gi))) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                if (gi >= 0 && gv > -1e30f) {
                    sm_s[gi] = -CUDART_INF_F;
                    out_row[k] = gi;
                    if (hm) hm[gi] = 1;
                } else {
                    out_row[k] = -1;
                }
            }
        }
        __syncthreads();
    }
}

// Kernel 3: Direct Q8_0 slab dequantization & scatter into VRAM LRU slots (both K & V in 1 kernel!).
// src_k, src_v: [n_miss, bmax, 136] uint8 Q8_0 (only valid up to miss_lens[mi] rows per slab).
// dst_k, dst_v: [H_kv * lru_slots, bmax, 128] FP16.
__global__ void dequant_scatter_q8_slabs_f16_kernel(
    const uint8_t * __restrict__ src_k,
    const uint8_t * __restrict__ src_v,
    half * __restrict__ dst_k,
    half * __restrict__ dst_v,
    const int32_t * __restrict__ miss_dst,
    const int32_t * __restrict__ miss_lens,
    int n_miss, int bmax) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_miss * bmax * 128;
    if (i >= total) return;
    const int lane = i & 31;
    const int blk_global = i >> 5;
    const int b = blk_global & 3;
    const int tok_global = blk_global >> 2;
    const int p = tok_global % bmax;
    const int mi = tok_global / bmax;
    if (p >= miss_lens[mi]) return;

    const size_t src_off = (static_cast<size_t>(mi) * bmax + p) * 136 + static_cast<size_t>(b) * 34;
    const uint8_t * bk = src_k + src_off;
    const uint8_t * bv = src_v + src_off;
    const float dk = __half2float(reinterpret_cast<const half *>(bk)[0]);
    const float dv = __half2float(reinterpret_cast<const half *>(bv)[0]);
    const int8_t qk = reinterpret_cast<const int8_t *>(bk + 2)[lane];
    const int8_t qv = reinterpret_cast<const int8_t *>(bv + 2)[lane];

    const int dst_slot = miss_dst[mi];
    const size_t dst_off = (static_cast<size_t>(dst_slot) * bmax + p) * 128 + b * 32 + lane;
    dst_k[dst_off] = __float2half_rn(dk * static_cast<float>(qk));
    dst_v[dst_off] = __float2half_rn(dv * static_cast<float>(qv));
}

// Kernel 4: FP32-Q variant of cluster_attend_f16_kernel (reads float4 directly from q_f32, zero q.half()!).
__global__ void cluster_attend_f32q_f16kv_kernel(
    const float * __restrict__ q_f32,
    const float * __restrict__ logits,
    const float * __restrict__ sinks,
    const half * __restrict__ local_k,
    const half * __restrict__ local_v,
    const half * __restrict__ vram_k,
    const half * __restrict__ vram_v,
    const int32_t * __restrict__ slot_ids,
    const int32_t * __restrict__ slab_lens,
    const float * __restrict__ q_dot_c,
    const half * __restrict__ v_centroid,
    const float * __restrict__ log_counts,
    const int32_t * __restrict__ counts,
    const uint8_t * __restrict__ hot_mask,
    float * __restrict__ out,
    int H_q, int H_kv, int tokens,
    int local_cap, int local_start_abs, int pos0, int rel_extent,
    int lru_slots, int bmax, int m_sel,
    int c_active, int c_cap, int use_cold,
    float scale) {
    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    const int gqa = H_q / H_kv;
    const int h_kv = h_q / gqa;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d_base = lane * 4;

    const float4 qv = *reinterpret_cast<const float4 *>(
        q_f32 + (static_cast<size_t>(h_q) * tokens + t) * 128 + d_base);
    const float q0 = qv.x * scale;
    const float q1 = qv.y * scale;
    const float q2v = qv.z * scale;
    const float q3 = qv.w * scale;

    float m_val = -CUDART_INF_F;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    auto warp_dot = [&](const half * k_ptr) -> float {
        const half2 * k2 = reinterpret_cast<const half2 *>(k_ptr + d_base);
        const float2 kf0 = __half22float2(k2[0]);
        const float2 kf1 = __half22float2(k2[1]);
        float s = q0 * kf0.x + q1 * kf0.y + q2v * kf1.x + q3 * kf1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        return s;
    };

    auto online_update = [&](float s, const half * v_ptr) {
        if (s > m_val) {
            const float alpha = (l_val == 0.0f) ? 0.0f : expf(m_val - s);
            l_val = l_val * alpha + 1.0f;
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            o3 *= alpha;
            m_val = s;
            const half2 * v2 = reinterpret_cast<const half2 *>(v_ptr + d_base);
            const float2 vf0 = __half22float2(v2[0]);
            const float2 vf1 = __half22float2(v2[1]);
            o0 += vf0.x;
            o1 += vf0.y;
            o2 += vf1.x;
            o3 += vf1.y;
        } else if (s > m_val - 25.0f) {
            const float w = expf(s - m_val);
            l_val += w;
            const half2 * v2 = reinterpret_cast<const half2 *>(v_ptr + d_base);
            const float2 vf0 = __half22float2(v2[0]);
            const float2 vf1 = __half22float2(v2[1]);
            o0 = fmaf(w, vf0.x, o0);
            o1 = fmaf(w, vf0.y, o1);
            o2 = fmaf(w, vf1.x, o2);
            o3 = fmaf(w, vf1.y, o3);
        }
    };

    // Pass 1: Local ring [local_start_abs .. pos0 + t]
    const int loc_len = (pos0 + t) - local_start_abs + 1;
    const int base_ring = local_start_abs % local_cap;
    const float * logits_row = logits + (static_cast<size_t>(h_q) * tokens + t) * rel_extent;
    const half * lk_head = local_k + static_cast<size_t>(h_kv) * local_cap * 128;
    const half * lv_head = local_v + static_cast<size_t>(h_kv) * local_cap * 128;
    for (int j = warp_id; j < loc_len; j += 8) {
        int ring_j = base_ring + j;
        if (ring_j >= local_cap) ring_j -= local_cap;
        const size_t off = static_cast<size_t>(ring_j) * 128;
        float s = warp_dot(lk_head + off);
        const int rel = (loc_len - 1) - j;
        if (rel < rel_extent) {
            s += logits_row[rel];
        }
        online_update(s, lv_head + off);
    }

    // Pass 2: Far-Hot VRAM LRU slabs
    if (m_sel > 0) {
        const int32_t * sids = slot_ids + static_cast<size_t>(h_kv) * m_sel;
        const int32_t * slens = slab_lens + static_cast<size_t>(h_kv) * m_sel;
        const half * vk_head = vram_k + static_cast<size_t>(h_kv) * lru_slots * bmax * 128;
        const half * vv_head = vram_v + static_cast<size_t>(h_kv) * lru_slots * bmax * 128;
        for (int m = 0; m < m_sel; ++m) {
            const int slen = slens[m];
            if (slen <= 0) continue;
            const size_t slab_base = static_cast<size_t>(sids[m]) * bmax * 128;
            for (int p = warp_id; p < slen; p += 8) {
                const size_t off = slab_base + static_cast<size_t>(p) * 128;
                const float s = warp_dot(vk_head + off);
                online_update(s, vv_head + off);
            }
        }
    }

    // Pass 3: Far-Cold summaries
    if (use_cold && c_active > 0) {
        const float * qdc_row = q_dot_c + (static_cast<size_t>(h_q) * tokens + t) * c_active;
        const uint8_t * hmask = hot_mask + static_cast<size_t>(h_kv) * c_active;
        const int32_t * cnt_row = counts + static_cast<size_t>(h_kv) * c_cap;
        const float * logc_row = log_counts + static_cast<size_t>(h_kv) * c_cap;
        const half * vc_head = v_centroid + static_cast<size_t>(h_kv) * c_cap * 128;
        for (int c = warp_id; c < c_active; c += 8) {
            if (hmask[c] != 0 || cnt_row[c] <= 0) continue;
            const float s = qdc_row[c] + logc_row[c];
            if (s > -1e30f) {
                online_update(s, vc_head + static_cast<size_t>(c) * 128);
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) {
        sm_m[warp_id] = m_val;
        sm_l[warp_id] = l_val;
    }
    sm_o[warp_id][d_base + 0] = o0;
    sm_o[warp_id][d_base + 1] = o1;
    sm_o[warp_id][d_base + 2] = o2;
    sm_o[warp_id][d_base + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        const float s_sink = sinks[h_q * tokens + t];
        float m_glob = s_sink;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                m_glob = fmaxf(m_glob, sm_m[w]);
            }
        }
        float denom = expf(s_sink - m_glob);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                const float scale_w = expf(sm_m[w] - m_glob);
                denom += sm_l[w] * scale_w;
                a0 = fmaf(scale_w, sm_o[w][d_base + 0], a0);
                a1 = fmaf(scale_w, sm_o[w][d_base + 1], a1);
                a2 = fmaf(scale_w, sm_o[w][d_base + 2], a2);
                a3 = fmaf(scale_w, sm_o[w][d_base + 3], a3);
            }
        }
        const float inv_d = 1.0f / denom;
        float * out_row = out + (static_cast<size_t>(t) * H_q + h_q) * 128 + d_base;
        out_row[0] = a0 * inv_d;
        out_row[1] = a1 * inv_d;
        out_row[2] = a2 * inv_d;
        out_row[3] = a3 * inv_d;
    }
}

}  // namespace

cudaError_t inkling_cluster_route_topk(
    uintptr_t q_f32, uintptr_t k_centroid,
    uintptr_t counts, uintptr_t log_counts,
    uintptr_t q_dot_c, uintptr_t head_route,
    uintptr_t top_idx, uintptr_t hot_mask,
    int H_q, int H_kv, int tokens,
    int c_active, int c_cap, int m_sel, int route_mass,
    float scale, uintptr_t stream) {
    if (H_q <= 0 || H_kv <= 0 || H_q % H_kv != 0 || tokens <= 0 || c_active <= 0 || c_active > 4096) {
        return cudaErrorInvalidValue;
    }
    const int gqa = H_q / H_kv;
    if (gqa * tokens > 24 || m_sel <= 0 || m_sel > c_active) {
        return cudaErrorInvalidValue;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    dim3 g1(H_kv, (c_active + 7) / 8);
    cluster_score_f32q_f16k_kernel<<<g1, 256, 0, s>>>(
        reinterpret_cast<const float *>(q_f32),
        reinterpret_cast<const half *>(k_centroid),
        reinterpret_cast<const int32_t *>(counts),
        reinterpret_cast<const float *>(log_counts),
        reinterpret_cast<float *>(q_dot_c),
        reinterpret_cast<float *>(head_route),
        H_q, H_kv, tokens, c_active, c_cap, route_mass, scale);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    cluster_topk_select_kernel<<<dim3(H_kv), 256, 0, s>>>(
        reinterpret_cast<const float *>(head_route),
        reinterpret_cast<int32_t *>(top_idx),
        reinterpret_cast<uint8_t *>(hot_mask),
        c_active, m_sel);
    return cudaGetLastError();
}

cudaError_t inkling_dequant_scatter_q8_slabs_f16(
    uintptr_t src_k, uintptr_t src_v,
    uintptr_t dst_k, uintptr_t dst_v,
    uintptr_t miss_dst, uintptr_t miss_lens,
    int n_miss, int bmax, uintptr_t stream) {
    if (n_miss <= 0) return cudaSuccess;
    const int total = n_miss * bmax * 128;
    constexpr int threads = 256;
    dequant_scatter_q8_slabs_f16_kernel<<<(total + threads - 1) / threads, threads, 0,
                                          reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t *>(src_k),
        reinterpret_cast<const uint8_t *>(src_v),
        reinterpret_cast<half *>(dst_k),
        reinterpret_cast<half *>(dst_v),
        reinterpret_cast<const int32_t *>(miss_dst),
        reinterpret_cast<const int32_t *>(miss_lens),
        n_miss, bmax);
    return cudaGetLastError();
}

cudaError_t inkling_cluster_attend_f32q_f16kv(
    uintptr_t q_f32, uintptr_t logits, uintptr_t sinks,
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
    if (H_q <= 0 || H_kv <= 0 || H_q % H_kv != 0 || tokens <= 0) {
        return cudaErrorInvalidValue;
    }
    cluster_attend_f32q_f16kv_kernel<<<dim3(H_q, tokens), 256, 0,
                                       reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float *>(q_f32),
        reinterpret_cast<const float *>(logits),
        reinterpret_cast<const float *>(sinks),
        reinterpret_cast<const half *>(local_k),
        reinterpret_cast<const half *>(local_v),
        reinterpret_cast<const half *>(vram_k),
        reinterpret_cast<const half *>(vram_v),
        reinterpret_cast<const int32_t *>(slot_ids),
        reinterpret_cast<const int32_t *>(slab_lens),
        reinterpret_cast<const float *>(q_dot_c),
        reinterpret_cast<const half *>(v_centroid),
        reinterpret_cast<const float *>(log_counts),
        reinterpret_cast<const int32_t *>(counts),
        reinterpret_cast<const uint8_t *>(hot_mask),
        reinterpret_cast<float *>(out),
        H_q, H_kv, tokens,
        local_cap, local_start_abs, pos0, rel_extent,
        lru_slots, bmax, m_sel,
        c_active, c_cap, use_cold,
        scale);
    return cudaGetLastError();
}
