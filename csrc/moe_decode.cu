#include "moe_grouped.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

struct BlockNVFP4 {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNVFP4) == 36, "BlockNVFP4 layout mismatch");

struct BlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 layout mismatch");

struct BlockQ8_1 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 layout mismatch");

struct BlockQ5_K {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K layout mismatch");

static __device__ __forceinline__ float warp_reduce_max32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

static __device__ __forceinline__ float warp_reduce_sum32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ int warp_reduce_sum32_i(int v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Matches ggml_cuda_ue4m3_to_fp32 (which includes the *0.5f factor for doubled FP4 LUT values).
static __device__ __forceinline__ float ue4m3_to_fp32_half(uint8_t x) {
    if (x == 0 || x == 0x7Fu || x == 0xFFu) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    if (exp == 0) {
        return float(man) * (1.0f / 1024.0f);
    }
    const uint32_t fbits = ((exp + 119u) << 23) | (man << 20);
    return __uint_as_float(fbits);
}

// Matches ggml get_int_from_table_16(..., kvalues_fp4) with compile-time LUT immediates.
// kvalues_fp4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}.
static __device__ __forceinline__ int2 unpack_fp4_table(uint32_t q4) {
    constexpr uint32_t t0 = 0x03020100u;
    constexpr uint32_t t1 = 0x0C080604u;
    constexpr uint32_t t2 = 0xFDFEFF00u;
    constexpr uint32_t t3 = 0xF4F8FAFCu;
    const uint32_t lh_sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t low0 = __byte_perm(t0, t1, q4);
    const uint32_t high0 = __byte_perm(t2, t3, q4);
    const uint32_t tmp0 = __byte_perm(low0, high0, lh_sel);
    const uint32_t low1 = __byte_perm(t0, t1, q4 >> 16);
    const uint32_t high1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t tmp1 = __byte_perm(low1, high1, lh_sel >> 16);
    return make_int2(
        static_cast<int>(__byte_perm(tmp0, tmp1, 0x6420u)),
        static_cast<int>(__byte_perm(tmp0, tmp1, 0x7531u)));
}

static __device__ __forceinline__ int get_int_b2(const void * ptr, int i32) {
    const uint16_t * p = reinterpret_cast<const uint16_t *>(ptr) + 2 * i32;
    return static_cast<int>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16));
}

// Quantize contiguous rows [nrows, ncols] FP32 -> BlockQ8_1 [nrows, ncols/32].
// 1 warp (32 lanes) per 32-element block; 4 warps per CTA.
__global__ void quantize_q8_1_rows_kernel(const float * __restrict__ x,
                                          BlockQ8_1 * __restrict__ y,
                                          int blocks_per_row, int total_blocks) {
    const int warp_in_block = threadIdx.y;
    const int lane = threadIdx.x;
    const int blk = blockIdx.x * 4 + warp_in_block;
    if (blk >= total_blocks) return;
    const float xi = x[blk * 32 + lane];
    const float amax = warp_reduce_max32(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(xi / d));
    const int sum = warp_reduce_sum32_i(static_cast<int>(q));
    y[blk].qs[lane] = q;
    if (lane == 0) {
        y[blk].ds = __floats2half2_rn(d, d * static_cast<float>(sum));
    }
}

// Quantize only the active hit slots listed in plan->active_slots[0..num_active-1].
__global__ void quantize_q8_1_active_kernel(const float * __restrict__ x,
                                            const GroupedMoePlan * __restrict__ plan,
                                            int num_active,
                                            BlockQ8_1 * __restrict__ y,
                                            int blocks_per_row) {
    const int warp_in_block = threadIdx.y;
    const int lane = threadIdx.x;
    const int b_in_row = blockIdx.x * 4 + warp_in_block;
    if (b_in_row >= blocks_per_row) return;
    const int a_idx = blockIdx.y;
    if (a_idx >= num_active) return;
    const int slot = plan->active_slots[a_idx];
    const int blk = slot * blocks_per_row + b_in_row;
    const float xi = x[blk * 32 + lane];
    const float amax = warp_reduce_max32(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(xi / d));
    const int sum = warp_reduce_sum32_i(static_cast<int>(q));
    y[blk].qs[lane] = q;
    if (lane == 0) {
        y[blk].ds = __floats2half2_rn(d, d * static_cast<float>(sum));
    }
}

// Expert-grouped NVFP4 matmul: loads each unique expert weight matrix ONCE across all c tokens!
// Grid: ((nrows + 3) / 4, num_groups), Block: (32, 4). 1 warp = 1 output row.
template <int MAX_C>
__global__ void grouped_moe_nvfp4_kernel(const uint8_t * __restrict__ w_base,
                                         const BlockQ8_1 * __restrict__ y_q8,
                                         float * __restrict__ dst,
                                         const GroupedMoePlan * __restrict__ plan,
                                         int nrows, int ncols,
                                         size_t expert_stride_bytes,
                                         bool broadcast_tok) {
    const int g = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) return;
    const int lane = threadIdx.x;

    const int sl = plan->slot[g];
    const int c = plan->count[g];
    const int blocks_per_row = ncols >> 6; // ncols / 64
    const int num_sb = ncols >> 4;         // ncols / 16 (4 sub-blocks per BlockNVFP4)
    const int q8_per_row = ncols >> 5;     // ncols / 32

    const BlockNVFP4 * row_w =
        reinterpret_cast<const BlockNVFP4 *>(w_base + static_cast<size_t>(sl) * expert_stride_bytes) +
        static_cast<size_t>(row) * blocks_per_row;

    if (c == 1) {
        const int y_row = broadcast_tok ? plan->tok_idx[g][0] : plan->dst_slot[g][0];
        const BlockQ8_1 * y0 = y_q8 + static_cast<size_t>(y_row) * q8_per_row;
        float acc = 0.0f;
        for (int sb = lane; sb < num_sb; sb += 32) {
            const BlockNVFP4 * bq4 = row_w + (sb >> 2);
            const int is = sb & 3;
            const uint32_t * qs32 = reinterpret_cast<const uint32_t *>(bq4->qs);
            const int2 v0 = unpack_fp4_table(qs32[2 * is + 0]);
            const int2 v1 = unpack_fp4_table(qs32[2 * is + 1]);
            const BlockQ8_1 * bq8 = y0 + (sb >> 1);
            const int * y32 = reinterpret_cast<const int *>(bq8->qs) + ((is & 1) << 2);
            int sumi = __dp4a(v0.x, y32[0], 0);
            sumi = __dp4a(v0.y, y32[2], sumi);
            sumi = __dp4a(v1.x, y32[1], sumi);
            sumi = __dp4a(v1.y, y32[3], sumi);
            const float d = ue4m3_to_fp32_half(bq4->d[is]) * __low2float(bq8->ds);
            acc += d * static_cast<float>(sumi);
        }
        acc = warp_reduce_sum32(acc);
        if (lane == 0) {
            dst[static_cast<size_t>(plan->dst_slot[g][0]) * nrows + row] = acc;
        }
        return;
    }

    const BlockQ8_1 * y_ptrs[MAX_C];
    float acc[MAX_C];
#pragma unroll
    for (int j = 0; j < MAX_C; ++j) {
        acc[j] = 0.0f;
        if (j < c) {
            const int y_row = broadcast_tok ? plan->tok_idx[g][j] : plan->dst_slot[g][j];
            y_ptrs[j] = y_q8 + static_cast<size_t>(y_row) * q8_per_row;
        } else {
            y_ptrs[j] = nullptr;
        }
    }

    for (int sb = lane; sb < num_sb; sb += 32) {
        const BlockNVFP4 * bq4 = row_w + (sb >> 2);
        const int is = sb & 3;
        const uint32_t * qs32 = reinterpret_cast<const uint32_t *>(bq4->qs);
        const int2 v0 = unpack_fp4_table(qs32[2 * is + 0]);
        const int2 v1 = unpack_fp4_table(qs32[2 * is + 1]);
        const float wd = ue4m3_to_fp32_half(bq4->d[is]);
        const int q8_blk = sb >> 1;
        const int i8 = (is & 1) << 2;

#pragma unroll
        for (int j = 0; j < MAX_C; ++j) {
            if (j >= c) break;
            const BlockQ8_1 * bq8 = y_ptrs[j] + q8_blk;
            const int * y32 = reinterpret_cast<const int *>(bq8->qs) + i8;
            int sumi = __dp4a(v0.x, y32[0], 0);
            sumi = __dp4a(v0.y, y32[2], sumi);
            sumi = __dp4a(v1.x, y32[1], sumi);
            sumi = __dp4a(v1.y, y32[3], sumi);
            acc[j] += (wd * __low2float(bq8->ds)) * static_cast<float>(sumi);
        }
    }

#pragma unroll
    for (int j = 0; j < MAX_C; ++j) {
        if (j >= c) break;
        acc[j] = warp_reduce_sum32(acc[j]);
        if (lane == 0) {
            dst[static_cast<size_t>(plan->dst_slot[g][j]) * nrows + row] = acc[j];
        }
    }
}

// Expert-grouped Q8_0 matmul (Slab 1 w2: blk.20..23).
// 1 lane = 16 elements (half of a 32-element BlockQ8_0).
template <int MAX_C>
__global__ void grouped_moe_q8_0_kernel(const uint8_t * __restrict__ w_base,
                                        const BlockQ8_1 * __restrict__ y_q8,
                                        float * __restrict__ dst,
                                        const GroupedMoePlan * __restrict__ plan,
                                        int nrows, int ncols,
                                        size_t expert_stride_bytes,
                                        bool broadcast_tok) {
    const int g = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) return;
    const int lane = threadIdx.x;

    const int sl = plan->slot[g];
    const int c = plan->count[g];
    const int blocks_per_row = ncols >> 5; // ncols / 32
    const int num_hb = ncols >> 4;         // ncols / 16

    const BlockQ8_0 * row_w =
        reinterpret_cast<const BlockQ8_0 *>(w_base + static_cast<size_t>(sl) * expert_stride_bytes) +
        static_cast<size_t>(row) * blocks_per_row;

    const BlockQ8_1 * y_ptrs[MAX_C];
    float acc[MAX_C];
#pragma unroll
    for (int j = 0; j < MAX_C; ++j) {
        acc[j] = 0.0f;
        if (j < c) {
            const int y_row = broadcast_tok ? plan->tok_idx[g][j] : plan->dst_slot[g][j];
            y_ptrs[j] = y_q8 + static_cast<size_t>(y_row) * blocks_per_row;
        } else {
            y_ptrs[j] = nullptr;
        }
    }

    for (int hb = lane; hb < num_hb; hb += 32) {
        const int kbx = hb >> 1;
        const int i4 = (hb & 1) << 2;
        const BlockQ8_0 * bw = row_w + kbx;
        const int v0 = get_int_b2(bw->qs, i4 + 0);
        const int v1 = get_int_b2(bw->qs, i4 + 1);
        const int v2 = get_int_b2(bw->qs, i4 + 2);
        const int v3 = get_int_b2(bw->qs, i4 + 3);
        const float wd = __half2float(bw->d);

#pragma unroll
        for (int j = 0; j < MAX_C; ++j) {
            if (j >= c) break;
            const BlockQ8_1 * bq8 = y_ptrs[j] + kbx;
            const int * y32 = reinterpret_cast<const int *>(bq8->qs) + i4;
            int sumi = __dp4a(v0, y32[0], 0);
            sumi = __dp4a(v1, y32[1], sumi);
            sumi = __dp4a(v2, y32[2], sumi);
            sumi = __dp4a(v3, y32[3], sumi);
            acc[j] += (wd * __low2float(bq8->ds)) * static_cast<float>(sumi);
        }
    }

#pragma unroll
    for (int j = 0; j < MAX_C; ++j) {
        if (j >= c) break;
        acc[j] = warp_reduce_sum32(acc[j]);
        if (lane == 0) {
            dst[static_cast<size_t>(plan->dst_slot[g][j]) * nrows + row] = acc[j];
        }
    }
}

// Expert-grouped Q5_K matmul (Slab 1 w1: blk.20..23).
// Matches ggml vec_dot_q5_K_q8_1: 16 work items per 256-element BlockQ5_K.
template <int MAX_C>
__global__ void grouped_moe_q5_k_kernel(const uint8_t * __restrict__ w_base,
                                        const BlockQ8_1 * __restrict__ y_q8,
                                        float * __restrict__ dst,
                                        const GroupedMoePlan * __restrict__ plan,
                                        int nrows, int ncols,
                                        size_t expert_stride_bytes,
                                        bool broadcast_tok) {
    const int g = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) return;
    const int lane = threadIdx.x;

    const int sl = plan->slot[g];
    const int c = plan->count[g];
    const int blocks_per_row = ncols >> 8; // ncols / 256
    const int q8_per_row = ncols >> 5;     // ncols / 32
    const int num_items = blocks_per_row * 16;

    const BlockQ5_K * row_w =
        reinterpret_cast<const BlockQ5_K *>(w_base + static_cast<size_t>(sl) * expert_stride_bytes) +
        static_cast<size_t>(row) * blocks_per_row;

    const BlockQ8_1 * y_ptrs[MAX_C];
    float acc[MAX_C];
#pragma unroll
    for (int j = 0; j < MAX_C; ++j) {
        acc[j] = 0.0f;
        if (j < c) {
            const int y_row = broadcast_tok ? plan->tok_idx[g][j] : plan->dst_slot[g][j];
            y_ptrs[j] = y_q8 + static_cast<size_t>(y_row) * q8_per_row;
        } else {
            y_ptrs[j] = nullptr;
        }
    }

    for (int it = lane; it < num_items; it += 32) {
        const int kbx = it >> 4;
        const int k = it & 15;
        const int bq8_offset = 2 * (k >> 2); // 0, 2, 4, 6
        const int sub = k & 3;               // 0, 1, 2, 3

        const BlockQ5_K * bq = row_w + kbx;
        const int * ql = reinterpret_cast<const int *>(bq->qs + 16 * bq8_offset + 4 * sub);
        const int * qh = reinterpret_cast<const int *>(bq->qh + 4 * sub);
        const int vl0 = ql[0];
        const int vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset;
        const int vh1 = qh[4] >> bq8_offset;

        const uint16_t * scales = reinterpret_cast<const uint16_t *>(bq->scales);
        const int j_blk = bq8_offset >> 1;
        const int jm = j_blk & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j_blk >= 2));
        const uint16_t aux0 = static_cast<uint16_t>(
            ((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
        const uint16_t aux1 = static_cast<uint16_t>(
            ((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
        const int sc0 = static_cast<int>(aux0 & 0xFFu);
        const int sc1 = static_cast<int>(aux0 >> 8);
        const int m0 = static_cast<int>(aux1 & 0xFFu);
        const int m1 = static_cast<int>(aux1 >> 8);
        const float2 dm5f = __half22float2(bq->dm);

        const int v00 = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
        const int v10 = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
        const int v01 = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010);
        const int v11 = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010);
        const int q8_base = kbx * 8 + bq8_offset;

#pragma unroll
        for (int t = 0; t < MAX_C; ++t) {
            if (t >= c) break;
            const BlockQ8_1 * bq8_0 = y_ptrs[t] + q8_base + 0;
            const BlockQ8_1 * bq8_1 = y_ptrs[t] + q8_base + 1;
            const int * q8_0 = reinterpret_cast<const int *>(bq8_0->qs) + sub;
            const int * q8_1 = reinterpret_cast<const int *>(bq8_1->qs) + sub;
            const int dot1_0 = __dp4a(v00, q8_0[0], __dp4a(v10, q8_0[4], 0));
            const int dot2_0 = __dp4a(0x01010101, q8_0[0], __dp4a(0x01010101, q8_0[4], 0));
            const int dot1_1 = __dp4a(v01, q8_1[0], __dp4a(v11, q8_1[4], 0));
            const int dot2_1 = __dp4a(0x01010101, q8_1[0], __dp4a(0x01010101, q8_1[4], 0));
            const float d8_0 = __low2float(bq8_0->ds);
            const float d8_1 = __low2float(bq8_1->ds);
            const float sumf_d = d8_0 * static_cast<float>(dot1_0 * sc0) +
                                 d8_1 * static_cast<float>(dot1_1 * sc1);
            const float sumf_m = d8_0 * static_cast<float>(dot2_0 * m0) +
                                 d8_1 * static_cast<float>(dot2_1 * m1);
            acc[t] += dm5f.x * sumf_d - dm5f.y * sumf_m;
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_C; ++t) {
        if (t >= c) break;
        acc[t] = warp_reduce_sum32(acc[t]);
        if (lane == 0) {
            dst[static_cast<size_t>(plan->dst_slot[g][t]) * nrows + row] = acc[t];
        }
    }
}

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

__global__ void activate_experts_active(const float * gate_up, const int * ids, const float * scales,
                                        const GroupedMoePlan * plan, int num_active,
                                        float * activated, int width,
                                        float gate_cap, float up_cap) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int a_idx = blockIdx.y;
    if (column >= width || a_idx >= num_active) return;
    const int slot = plan->active_slots[a_idx];
    const float scale = scales[ids[slot]];
    const float gate = __fmul_rn(gate_up[slot * 2 * width + column], scale);
    const float up = __fmul_rn(gate_up[slot * 2 * width + width + column], scale);
    const float soft_gate = __fmul_rn(tanhf(__fmul_rn(gate, 1.0f / gate_cap)), gate_cap);
    const float soft_up = __fmul_rn(tanhf(__fmul_rn(up, 1.0f / up_cap)), up_cap);
    const float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
    activated[slot * width + column] = __fmul_rn(__fmul_rn(soft_gate, sigmoid), soft_up);
}

__global__ void combine_experts(const float * down, const int * ids, const float * scales,
                                const float * weights, float * output, int width, int tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * width) return;
    const int tok = idx / width;
    const int column = idx % width;
    const int base = tok * 8;
    float result = 0.0f;
    bool initialized = false;
    for (int expert = 0; expert < 8; ++expert) {
        const int slot = base + expert;
        const float w = weights[slot];
        if (w == 0.0f) continue;
        const float value = __fmul_rn(down[slot * width + column], scales[ids[slot]]);
        const float term = __fmul_rn(value, w);
        result = initialized ? __fadd_rn(result, term) : term;
        initialized = true;
    }
    output[idx] = result;
}

__global__ void add_f32_kernel(float * dst, const float * src, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __fadd_rn(dst[i], src[i]);
}

// ============================================================================
// Batched Prefill MoE kernels (tiles of up to 8 tokens per expert, up to 512 tokens/chunk)
// ============================================================================
__global__ void prefill_act_q8_1_kernel(const float * __restrict__ gate_up,
                                        const float * __restrict__ up_scales_per_item,
                                        BlockQ8_1 * __restrict__ y_q8,
                                        int num_items, int inter,
                                        float inv_gcap, float gate_cap,
                                        float inv_ucap, float up_cap) {
    const int blocks_per_item = inter >> 5;
    const int blk = blockIdx.x * 4 + threadIdx.y;
    const int total_blocks = num_items * blocks_per_item;
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x;
    const int item = blk / blocks_per_item;
    const int col = (blk % blocks_per_item) * 32 + lane;
    const float sc = up_scales_per_item[item];
    const float * gu = gate_up + static_cast<size_t>(item) * (2 * inter);
    const float g = __fmul_rn(gu[col], sc);
    const float u = __fmul_rn(gu[inter + col], sc);
    const float sg = __fmul_rn(tanhf(__fmul_rn(g, inv_gcap)), gate_cap);
    const float su = __fmul_rn(tanhf(__fmul_rn(u, inv_ucap)), up_cap);
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
    const float xi = __fmul_rn(__fmul_rn(sg, sig), su);
    const float amax = warp_reduce_max32(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(xi / d));
    const int sum = warp_reduce_sum32_i(static_cast<int>(q));
    y_q8[blk].qs[lane] = q;
    if (lane == 0) {
        y_q8[blk].ds = __floats2half2_rn(d, d * static_cast<float>(sum));
    }
}

template <bool IS_W1>
__global__ void prefill_moe_nvfp4_kernel(const uint8_t * __restrict__ w_base,
                                         const BlockQ8_1 * __restrict__ y_q8,
                                         float * __restrict__ dst,
                                         const PrefillTile * __restrict__ tiles,
                                         int nrows, int ncols,
                                         size_t expert_stride_bytes) {
    const int ti = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) return;
    const int lane = threadIdx.x;

    const PrefillTile tile = tiles[ti];
    const int c = tile.count;
    const int blocks_per_row = ncols >> 6;
    const int num_sb = ncols >> 4;
    const int q8_per_row = ncols >> 5;

    const BlockNVFP4 * row_w =
        reinterpret_cast<const BlockNVFP4 *>(w_base + static_cast<size_t>(tile.slot) * expert_stride_bytes) +
        static_cast<size_t>(row) * blocks_per_row;

    const BlockQ8_1 * y_ptrs[8];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = 0.0f;
        if (j < c) {
            const int y_row = IS_W1 ? static_cast<int>(tile.tok_idx[j]) : (tile.dst_off + j);
            y_ptrs[j] = y_q8 + static_cast<size_t>(y_row) * q8_per_row;
        } else {
            y_ptrs[j] = nullptr;
        }
    }

    for (int sb = lane; sb < num_sb; sb += 32) {
        const BlockNVFP4 * bq4 = row_w + (sb >> 2);
        const int is = sb & 3;
        const uint32_t * qs32 = reinterpret_cast<const uint32_t *>(bq4->qs);
        const int2 v0 = unpack_fp4_table(qs32[2 * is + 0]);
        const int2 v1 = unpack_fp4_table(qs32[2 * is + 1]);
        const float wd = ue4m3_to_fp32_half(bq4->d[is]);
        const int q8_blk = sb >> 1;
        const int i8 = (is & 1) << 2;

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= c) break;
            const BlockQ8_1 * bq8 = y_ptrs[j] + q8_blk;
            const int * y32 = reinterpret_cast<const int *>(bq8->qs) + i8;
            int sumi = __dp4a(v0.x, y32[0], 0);
            sumi = __dp4a(v0.y, y32[2], sumi);
            sumi = __dp4a(v1.x, y32[1], sumi);
            sumi = __dp4a(v1.y, y32[3], sumi);
            acc[j] += (wd * __low2float(bq8->ds)) * static_cast<float>(sumi);
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= c) break;
        acc[j] = warp_reduce_sum32(acc[j]);
        if (lane == 0) {
            if constexpr (IS_W1) {
                dst[static_cast<size_t>(tile.dst_off + j) * nrows + row] = acc[j];
            } else {
                const size_t slot = static_cast<size_t>(tile.tok_idx[j]) * 8 +
                                    static_cast<size_t>(tile.slot_k[j]);
                dst[slot * nrows + row] = __fmul_rn(acc[j], tile.routing[j]);
            }
        }
    }
}

template <bool IS_W1>
__global__ void prefill_moe_q5_k_kernel(const uint8_t * __restrict__ w_base,
                                        const BlockQ8_1 * __restrict__ y_q8,
                                        float * __restrict__ dst,
                                        const PrefillTile * __restrict__ tiles,
                                        int nrows, int ncols,
                                        size_t expert_stride_bytes) {
    const int ti = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) return;
    const int lane = threadIdx.x;

    const PrefillTile tile = tiles[ti];
    const int c = tile.count;
    const int blocks_per_row = ncols >> 8;
    const int q8_per_row = ncols >> 5;
    const int num_items = blocks_per_row * 16;

    const BlockQ5_K * row_w =
        reinterpret_cast<const BlockQ5_K *>(w_base + static_cast<size_t>(tile.slot) * expert_stride_bytes) +
        static_cast<size_t>(row) * blocks_per_row;

    const BlockQ8_1 * y_ptrs[8];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = 0.0f;
        if (j < c) {
            const int y_row = IS_W1 ? static_cast<int>(tile.tok_idx[j]) : (tile.dst_off + j);
            y_ptrs[j] = y_q8 + static_cast<size_t>(y_row) * q8_per_row;
        } else {
            y_ptrs[j] = nullptr;
        }
    }

    for (int it = lane; it < num_items; it += 32) {
        const int kbx = it >> 4;
        const int k = it & 15;
        const int bq8_offset = 2 * (k >> 2);
        const int sub = k & 3;

        const BlockQ5_K * bq = row_w + kbx;
        const int * ql = reinterpret_cast<const int *>(bq->qs + 16 * bq8_offset + 4 * sub);
        const int * qh = reinterpret_cast<const int *>(bq->qh + 4 * sub);
        const int vl0 = ql[0];
        const int vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset;
        const int vh1 = qh[4] >> bq8_offset;

        const uint16_t * scales = reinterpret_cast<const uint16_t *>(bq->scales);
        const int j_blk = bq8_offset >> 1;
        const int jm = j_blk & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j_blk >= 2));
        const uint16_t aux0 = static_cast<uint16_t>(
            ((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
        const uint16_t aux1 = static_cast<uint16_t>(
            ((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
        const int sc0 = static_cast<int>(aux0 & 0xFFu);
        const int sc1 = static_cast<int>(aux0 >> 8);
        const int m0 = static_cast<int>(aux1 & 0xFFu);
        const int m1 = static_cast<int>(aux1 >> 8);
        const float2 dm5f = __half22float2(bq->dm);

        const int v00 = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
        const int v10 = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
        const int v01 = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010);
        const int v11 = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010);
        const int q8_base = kbx * 8 + bq8_offset;

#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= c) break;
            const BlockQ8_1 * bq8_0 = y_ptrs[t] + q8_base + 0;
            const BlockQ8_1 * bq8_1 = y_ptrs[t] + q8_base + 1;
            const int * q8_0 = reinterpret_cast<const int *>(bq8_0->qs) + sub;
            const int * q8_1 = reinterpret_cast<const int *>(bq8_1->qs) + sub;
            const int dot1_0 = __dp4a(v00, q8_0[0], __dp4a(v10, q8_0[4], 0));
            const int dot2_0 = __dp4a(0x01010101, q8_0[0], __dp4a(0x01010101, q8_0[4], 0));
            const int dot1_1 = __dp4a(v01, q8_1[0], __dp4a(v11, q8_1[4], 0));
            const int dot2_1 = __dp4a(0x01010101, q8_1[0], __dp4a(0x01010101, q8_1[4], 0));
            const float d8_0 = __low2float(bq8_0->ds);
            const float d8_1 = __low2float(bq8_1->ds);
            const float sumf_d = d8_0 * static_cast<float>(dot1_0 * sc0) +
                                 d8_1 * static_cast<float>(dot1_1 * sc1);
            const float sumf_m = d8_0 * static_cast<float>(dot2_0 * m0) +
                                 d8_1 * static_cast<float>(dot2_1 * m1);
            acc[t] += dm5f.x * sumf_d - dm5f.y * sumf_m;
        }
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= c) break;
        acc[t] = warp_reduce_sum32(acc[t]);
        if (lane == 0) {
            if constexpr (IS_W1) {
                dst[static_cast<size_t>(tile.dst_off + t) * nrows + row] = acc[t];
            } else {
                const size_t slot = static_cast<size_t>(tile.tok_idx[t]) * 8 +
                                    static_cast<size_t>(tile.slot_k[t]);
                dst[slot * nrows + row] = __fmul_rn(acc[t], tile.routing[t]);
            }
        }
    }
}

template <bool IS_W1>
__global__ void prefill_moe_q8_0_kernel(const uint8_t * __restrict__ w_base,
                                        const BlockQ8_1 * __restrict__ y_q8,
                                        float * __restrict__ dst,
                                        const PrefillTile * __restrict__ tiles,
                                        int nrows, int ncols,
                                        size_t expert_stride_bytes) {
    const int ti = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) return;
    const int lane = threadIdx.x;

    const PrefillTile tile = tiles[ti];
    const int c = tile.count;
    const int blocks_per_row = ncols >> 5;
    const int num_hb = ncols >> 4;

    const BlockQ8_0 * row_w =
        reinterpret_cast<const BlockQ8_0 *>(w_base + static_cast<size_t>(tile.slot) * expert_stride_bytes) +
        static_cast<size_t>(row) * blocks_per_row;

    const BlockQ8_1 * y_ptrs[8];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = 0.0f;
        if (j < c) {
            const int y_row = IS_W1 ? static_cast<int>(tile.tok_idx[j]) : (tile.dst_off + j);
            y_ptrs[j] = y_q8 + static_cast<size_t>(y_row) * blocks_per_row;
        } else {
            y_ptrs[j] = nullptr;
        }
    }

    for (int hb = lane; hb < num_hb; hb += 32) {
        const int kbx = hb >> 1;
        const int i4 = (hb & 1) << 2;
        const BlockQ8_0 * bw = row_w + kbx;
        const int v0 = get_int_b2(bw->qs, i4 + 0);
        const int v1 = get_int_b2(bw->qs, i4 + 1);
        const int v2 = get_int_b2(bw->qs, i4 + 2);
        const int v3 = get_int_b2(bw->qs, i4 + 3);
        const float wd = __half2float(bw->d);

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= c) break;
            const BlockQ8_1 * bq8 = y_ptrs[j] + kbx;
            const int * y32 = reinterpret_cast<const int *>(bq8->qs) + i4;
            int sumi = __dp4a(v0, y32[0], 0);
            sumi = __dp4a(v1, y32[1], sumi);
            sumi = __dp4a(v2, y32[2], sumi);
            sumi = __dp4a(v3, y32[3], sumi);
            acc[j] += (wd * __low2float(bq8->ds)) * static_cast<float>(sumi);
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= c) break;
        acc[j] = warp_reduce_sum32(acc[j]);
        if (lane == 0) {
            if constexpr (IS_W1) {
                dst[static_cast<size_t>(tile.dst_off + j) * nrows + row] = acc[j];
            } else {
                const size_t slot = static_cast<size_t>(tile.tok_idx[j]) * 8 +
                                    static_cast<size_t>(tile.slot_k[j]);
                dst[slot * nrows + row] = __fmul_rn(acc[j], tile.routing[j]);
            }
        }
    }
}
__global__ void prefill_reduce_slots_kernel(const float * __restrict__ down_slots,
                                            float * __restrict__ output,
                                            int tokens, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * width) return;
    const int tok = idx / width;
    const int col = idx % width;
    const size_t base = static_cast<size_t>(tok) * 8;
    float acc = down_slots[(base + 0) * width + col];
#pragma unroll
    for (int k = 1; k < 8; ++k) {
        acc = __fadd_rn(acc, down_slots[(base + k) * width + col]);
    }
    output[idx] = acc;
}
} // namespace

cudaError_t inkling_quantize_q8_1_rows(const float * x, void * y_q8_1, int ncols, int nrows,
                                       cudaStream_t stream) {
    const int blocks_per_row = ncols >> 5;
    const int total_blocks = nrows * blocks_per_row;
    const dim3 block(32, 4);
    const dim3 grid((total_blocks + 3) / 4);
    quantize_q8_1_rows_kernel<<<grid, block, 0, stream>>>(
        x, reinterpret_cast<BlockQ8_1 *>(y_q8_1), blocks_per_row, total_blocks);
    return cudaGetLastError();
}

cudaError_t inkling_quantize_q8_1_active(const float * x, const GroupedMoePlan * d_plan,
                                         int num_active, void * y_q8_1, int ncols,
                                         cudaStream_t stream) {
    if (num_active <= 0) return cudaSuccess;
    const int blocks_per_row = ncols >> 5;
    const dim3 block(32, 4);
    const dim3 grid((blocks_per_row + 3) / 4, num_active);
    quantize_q8_1_active_kernel<<<grid, block, 0, stream>>>(
        x, d_plan, num_active, reinterpret_cast<BlockQ8_1 *>(y_q8_1), blocks_per_row);
    return cudaGetLastError();
}

cudaError_t inkling_activate_experts_active(const float * gate_up, const int * ids,
                                            const float * scales, const GroupedMoePlan * d_plan,
                                            int num_active, float * activated, int width,
                                            float gate_cap, float up_cap, cudaStream_t stream) {
    if (num_active <= 0) return cudaSuccess;
    constexpr int threads = 128;
    const dim3 grid((width + threads - 1) / threads, num_active);
    activate_experts_active<<<grid, threads, 0, stream>>>(
        gate_up, ids, scales, d_plan, num_active, activated, width, gate_cap, up_cap);
    return cudaGetLastError();
}

cudaError_t inkling_grouped_moe_nvfp4(const void * w, const void * y_q8_1, float * dst,
                                      const GroupedMoePlan * d_plan, int num_groups,
                                      int max_group_count, int nrows, int ncols,
                                      size_t expert_stride_bytes, bool broadcast_tok,
                                      cudaStream_t stream) {
    if (num_groups <= 0) return cudaSuccess;
    const dim3 block(32, 4);
    const dim3 grid((nrows + 3) / 4, num_groups);
    const auto * wb = reinterpret_cast<const uint8_t *>(w);
    const auto * yq = reinterpret_cast<const BlockQ8_1 *>(y_q8_1);
    if (max_group_count <= 4) {
        grouped_moe_nvfp4_kernel<4><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_plan, nrows, ncols, expert_stride_bytes, broadcast_tok);
    } else {
        grouped_moe_nvfp4_kernel<8><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_plan, nrows, ncols, expert_stride_bytes, broadcast_tok);
    }
    return cudaGetLastError();
}

cudaError_t inkling_grouped_moe_q5_k(const void * w, const void * y_q8_1, float * dst,
                                     const GroupedMoePlan * d_plan, int num_groups,
                                     int max_group_count, int nrows, int ncols,
                                     size_t expert_stride_bytes, bool broadcast_tok,
                                     cudaStream_t stream) {
    if (num_groups <= 0) return cudaSuccess;
    const dim3 block(32, 4);
    const dim3 grid((nrows + 3) / 4, num_groups);
    const auto * wb = reinterpret_cast<const uint8_t *>(w);
    const auto * yq = reinterpret_cast<const BlockQ8_1 *>(y_q8_1);
    if (max_group_count <= 4) {
        grouped_moe_q5_k_kernel<4><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_plan, nrows, ncols, expert_stride_bytes, broadcast_tok);
    } else {
        grouped_moe_q5_k_kernel<8><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_plan, nrows, ncols, expert_stride_bytes, broadcast_tok);
    }
    return cudaGetLastError();
}

cudaError_t inkling_grouped_moe_q8_0(const void * w, const void * y_q8_1, float * dst,
                                     const GroupedMoePlan * d_plan, int num_groups,
                                     int max_group_count, int nrows, int ncols,
                                     size_t expert_stride_bytes, bool broadcast_tok,
                                     cudaStream_t stream) {
    if (num_groups <= 0) return cudaSuccess;
    const dim3 block(32, 4);
    const dim3 grid((nrows + 3) / 4, num_groups);
    const auto * wb = reinterpret_cast<const uint8_t *>(w);
    const auto * yq = reinterpret_cast<const BlockQ8_1 *>(y_q8_1);
    if (max_group_count <= 4) {
        grouped_moe_q8_0_kernel<4><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_plan, nrows, ncols, expert_stride_bytes, broadcast_tok);
    } else {
        grouped_moe_q8_0_kernel<8><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_plan, nrows, ncols, expert_stride_bytes, broadcast_tok);
    }
    return cudaGetLastError();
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

cudaError_t inkling_prefill_act_q8_1(const float * gate_up, const float * up_scales_per_item,
                                     void * y_q8_1, int num_items, int inter,
                                     float gate_cap, float up_cap, cudaStream_t stream) {
    if (num_items <= 0) return cudaSuccess;
    const int total_blocks = num_items * (inter >> 5);
    const dim3 block(32, 4);
    const dim3 grid((total_blocks + 3) / 4);
    prefill_act_q8_1_kernel<<<grid, block, 0, stream>>>(
        gate_up, up_scales_per_item, reinterpret_cast<BlockQ8_1 *>(y_q8_1),
        num_items, inter, 1.0f / gate_cap, gate_cap, 1.0f / up_cap, up_cap);
    return cudaGetLastError();
}

cudaError_t inkling_prefill_moe_nvfp4(const void * w, const void * y_q8_1, float * dst,
                                      const PrefillTile * d_tiles, int num_tiles,
                                      int nrows, int ncols, size_t expert_stride_bytes,
                                      bool is_w1, cudaStream_t stream) {
    if (num_tiles <= 0) return cudaSuccess;
    const dim3 block(32, 4);
    const dim3 grid((nrows + 3) / 4, num_tiles);
    const auto * wb = reinterpret_cast<const uint8_t *>(w);
    const auto * yq = reinterpret_cast<const BlockQ8_1 *>(y_q8_1);
    if (is_w1) {
        prefill_moe_nvfp4_kernel<true><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_tiles, nrows, ncols, expert_stride_bytes);
    } else {
        prefill_moe_nvfp4_kernel<false><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_tiles, nrows, ncols, expert_stride_bytes);
    }
    return cudaGetLastError();
}

cudaError_t inkling_prefill_moe_q5_k(const void * w, const void * y_q8_1, float * dst,
                                     const PrefillTile * d_tiles, int num_tiles,
                                     int nrows, int ncols, size_t expert_stride_bytes,
                                     bool is_w1, cudaStream_t stream) {
    if (num_tiles <= 0) return cudaSuccess;
    const dim3 block(32, 4);
    const dim3 grid((nrows + 3) / 4, num_tiles);
    const auto * wb = reinterpret_cast<const uint8_t *>(w);
    const auto * yq = reinterpret_cast<const BlockQ8_1 *>(y_q8_1);
    if (is_w1) {
        prefill_moe_q5_k_kernel<true><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_tiles, nrows, ncols, expert_stride_bytes);
    } else {
        prefill_moe_q5_k_kernel<false><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_tiles, nrows, ncols, expert_stride_bytes);
    }
    return cudaGetLastError();
}

cudaError_t inkling_prefill_moe_q8_0(const void * w, const void * y_q8_1, float * dst,
                                     const PrefillTile * d_tiles, int num_tiles,
                                     int nrows, int ncols, size_t expert_stride_bytes,
                                     bool is_w1, cudaStream_t stream) {
    if (num_tiles <= 0) return cudaSuccess;
    const dim3 block(32, 4);
    const dim3 grid((nrows + 3) / 4, num_tiles);
    const auto * wb = reinterpret_cast<const uint8_t *>(w);
    const auto * yq = reinterpret_cast<const BlockQ8_1 *>(y_q8_1);
    if (is_w1) {
        prefill_moe_q8_0_kernel<true><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_tiles, nrows, ncols, expert_stride_bytes);
    } else {
        prefill_moe_q8_0_kernel<false><<<grid, block, 0, stream>>>(
            wb, yq, dst, d_tiles, nrows, ncols, expert_stride_bytes);
    }
    return cudaGetLastError();
}

cudaError_t inkling_prefill_reduce_slots(const float * down_slots, float * output,
                                         int tokens, int width, cudaStream_t stream) {
    const int count = tokens * width;
    if (count <= 0) return cudaSuccess;
    const int threads = 256;
    prefill_reduce_slots_kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        down_slots, output, tokens, width);
    return cudaGetLastError();
}
