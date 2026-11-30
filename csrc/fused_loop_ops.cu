#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

constexpr int D = 2304;
constexpr int D4 = D / 4;  // 576
constexpr int R = 64;
constexpr int NUM_EXPERTS = 128;
constexpr int TOP_K = 8;
constexpr int MAX_T = 8;
constexpr int MAX_K = 8;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

// ============================================================================
// 1. Fused Attention Residual (BlockAttentionResidual Q=1 & MessageAttnRes Q=4)
//    Specialized on compile-time K = k_blk + 1 so all accumulators stay in registers.
// ============================================================================
template <int Q, int K>
__global__ void fused_attn_res_kernel(
    const float * __restrict__ block_states,  // [tokens, K-1, D] (null if K==1)
    const float * __restrict__ partial,       // [tokens, D]
    const float * __restrict__ query,         // [Q, D]
    float * __restrict__ out,                 // [Q, tokens, D]
    int tokens,
    float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int k_blk = K - 1;

    __shared__ float sh_sq[K][8];
    __shared__ float sh_dot[Q][K][8];
    __shared__ float sh_w[Q][K];

    const float4 * q_ptr[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        q_ptr[q] = reinterpret_cast<const float4 *>(query + q * D);
    }
    const float4 * s_ptr[K];
    #pragma unroll
    for (int k = 0; k < k_blk; ++k) {
        s_ptr[k] = reinterpret_cast<const float4 *>(block_states + ((t * k_blk + k) * D));
    }
    s_ptr[k_blk] = reinterpret_cast<const float4 *>(partial + t * D);

    float acc_sq[K];
    float acc_dot[Q][K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        acc_sq[k] = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) acc_dot[q][k] = 0.0f;
    }

    for (int i = tid; i < D4; i += 256) {
        float4 qv[Q];
        #pragma unroll
        for (int q = 0; q < Q; ++q) qv[q] = q_ptr[q][i];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const float4 sv = s_ptr[k][i];
            acc_sq[k] = fmaf(sv.x, sv.x, acc_sq[k]);
            acc_sq[k] = fmaf(sv.y, sv.y, acc_sq[k]);
            acc_sq[k] = fmaf(sv.z, sv.z, acc_sq[k]);
            acc_sq[k] = fmaf(sv.w, sv.w, acc_sq[k]);
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                float d = fmaf(qv[q].x, sv.x, acc_dot[q][k]);
                d = fmaf(qv[q].y, sv.y, d);
                d = fmaf(qv[q].z, sv.z, d);
                acc_dot[q][k] = fmaf(qv[q].w, sv.w, d);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        float s = warp_reduce_sum(acc_sq[k]);
        if (lane == 0) sh_sq[k][warp] = s;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            float d = warp_reduce_sum(acc_dot[q][k]);
            if (lane == 0) sh_dot[q][k][warp] = d;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float inv_rms[K];
        constexpr float inv_d = 1.0f / static_cast<float>(D);
        constexpr float inv_sqrt_d = 1.0f / 48.0f;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            float sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sq += sh_sq[k][w];
            inv_rms[k] = rsqrtf(sq * inv_d + eps);
        }
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            if constexpr (K == 1) {
                sh_w[q][0] = inv_rms[0];
            } else {
                float sc[K];
                float mx = -INFINITY;
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    float dt = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) dt += sh_dot[q][k][w];
                    sc[k] = dt * inv_rms[k] * inv_sqrt_d;
                    if (sc[k] > mx) mx = sc[k];
                }
                float ex[K];
                float denom = 0.0f;
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    ex[k] = expf(sc[k] - mx);
                    denom += ex[k];
                }
                const float inv_denom = 1.0f / denom;
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    sh_w[q][k] = (ex[k] * inv_denom) * inv_rms[k];
                }
            }
        }
    }
    __syncthreads();

    float4 * out_ptr[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        out_ptr[q] = reinterpret_cast<float4 *>(out + (q * tokens + t) * D);
    }

    for (int i = tid; i < D4; i += 256) {
        float4 sv[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) sv[k] = s_ptr[k][i];
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                const float w = sh_w[q][k];
                acc.x = fmaf(w, sv[k].x, acc.x);
                acc.y = fmaf(w, sv[k].y, acc.y);
                acc.z = fmaf(w, sv[k].z, acc.z);
                acc.w = fmaf(w, sv[k].w, acc.w);
            }
            out_ptr[q][i] = acc;
        }
    }
}

template <int Q>
void launch_attn_res_q(
    const float * block_states, const float * partial, const float * query, float * out,
    int tokens, int k_blk, float eps, cudaStream_t s) {
    switch (k_blk) {
        case 0: fused_attn_res_kernel<Q, 1><<<tokens, 256, 0, s>>>(block_states, partial, query, out, tokens, eps); break;
        case 1: fused_attn_res_kernel<Q, 2><<<tokens, 256, 0, s>>>(block_states, partial, query, out, tokens, eps); break;
        case 2: fused_attn_res_kernel<Q, 3><<<tokens, 256, 0, s>>>(block_states, partial, query, out, tokens, eps); break;
        case 3: fused_attn_res_kernel<Q, 4><<<tokens, 256, 0, s>>>(block_states, partial, query, out, tokens, eps); break;
        case 4: fused_attn_res_kernel<Q, 5><<<tokens, 256, 0, s>>>(block_states, partial, query, out, tokens, eps); break;
        case 5: fused_attn_res_kernel<Q, 6><<<tokens, 256, 0, s>>>(block_states, partial, query, out, tokens, eps); break;
        case 6: fused_attn_res_kernel<Q, 7><<<tokens, 256, 0, s>>>(block_states, partial, query, out, tokens, eps); break;
        default: throw std::invalid_argument("Unsupported k_blk for fused_attn_res_f32");
    }
}

// ============================================================================
// 2. Fused MessageGate (1 gate [MLP] or 3 gates sharing h [Q, K, V])
//    Specialized on compile-time T so all accumulators stay 100% in registers!
// ============================================================================
struct MessageGateBatch {
    const float * wd0; const float * wd1; const float * wd2;
    const float * wf0; const float * wf1; const float * wf2;
    const float * wg0; const float * wg1; const float * wg2;
    const float * m0;  const float * m1;  const float * m2;
    float * o0;        float * o1;        float * o2;
};

template <typename P>
__device__ __forceinline__ P sel3(int g, P p0, P p1, P p2) {
    return (g == 0) ? p0 : ((g == 1) ? p1 : p2);
}

__global__ void mg_inv_rms_kernel(
    const float * __restrict__ h,
    MessageGateBatch batch,
    float * __restrict__ inv_rms_out,
    int tokens,
    float eps) {
    const int idx = blockIdx.x;
    const float * src;
    if (idx < tokens) {
        src = h + idx * D;
    } else {
        const int rem = idx - tokens;
        const int g = rem / tokens;
        const int t = rem % tokens;
        src = sel3(g, batch.m0, batch.m1, batch.m2) + t * D;
    }
    const float4 * v = reinterpret_cast<const float4 *>(src);
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 x = v[i];
        sum = fmaf(x.x, x.x, sum);
        sum = fmaf(x.y, x.y, sum);
        sum = fmaf(x.z, x.z, sum);
        sum = fmaf(x.w, x.w, sum);
    }
    sum = warp_reduce_sum(sum);
    __shared__ float sh[8];
    if ((tid & 31) == 0) sh[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sh[w];
        inv_rms_out[idx] = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
    }
}

template <int T>
__global__ void mg_down_proj_kernel(
    const float * __restrict__ h,
    MessageGateBatch batch,
    const float * __restrict__ inv_rms,
    float * __restrict__ gate_h) {
    const int g = blockIdx.x / R;
    const int r = blockIdx.x % R;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float * wd = sel3(g, batch.wd0, batch.wd1, batch.wd2);
    const float * msg = sel3(g, batch.m0, batch.m1, batch.m2);
    const float4 * wd_h = reinterpret_cast<const float4 *>(wd + r * (2 * D));
    const float4 * wd_m = reinterpret_cast<const float4 *>(wd + r * (2 * D) + D);
    const float4 * h4 = reinterpret_cast<const float4 *>(h);
    const float4 * m4 = reinterpret_cast<const float4 *>(msg);

    float acc_h[T];
    float acc_m[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        acc_h[t] = 0.0f;
        acc_m[t] = 0.0f;
    }

    for (int i = tid; i < D4; i += 256) {
        const float4 wh = wd_h[i];
        const float4 wm = wd_m[i];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 hv = h4[t * D4 + i];
            const float4 mv = m4[t * D4 + i];
            float ah = fmaf(wh.x, hv.x, acc_h[t]);
            ah = fmaf(wh.y, hv.y, ah);
            ah = fmaf(wh.z, hv.z, ah);
            acc_h[t] = fmaf(wh.w, hv.w, ah);
            float am = fmaf(wm.x, mv.x, acc_m[t]);
            am = fmaf(wm.y, mv.y, am);
            am = fmaf(wm.z, mv.z, am);
            acc_m[t] = fmaf(wm.w, mv.w, am);
        }
    }

    __shared__ float sh[T][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const float val = acc_h[t] * inv_rms[t] + acc_m[t] * inv_rms[T + g * T + t];
        const float ws = warp_reduce_sum(val);
        if (lane == 0) sh[t][warp] = ws;
    }
    __syncthreads();

    if (tid < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sh[tid][w];
        gate_h[(g * T + tid) * R + r] = tot;
    }
}

template <int T>
__global__ void mg_up_mix_kernel(
    const float * __restrict__ h,
    MessageGateBatch batch,
    const float * __restrict__ gate_h) {
    const int g = blockIdx.x / 288;
    const int blk_in_g = blockIdx.x % 288;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blk_in_g * 8 + warp;

    __shared__ float sh_gh[T][R];
    constexpr int total_gh = T * R;
    for (int idx = threadIdx.x; idx < total_gh; idx += 256) {
        sh_gh[idx / R][idx % R] = gate_h[g * total_gh + idx];
    }
    __syncthreads();

    const float * wf_p = sel3(g, batch.wf0, batch.wf1, batch.wf2);
    const float * wg_p = sel3(g, batch.wg0, batch.wg1, batch.wg2);
    const float2 wf = reinterpret_cast<const float2 *>(wf_p + d * R)[lane];
    const float2 wg = reinterpret_cast<const float2 *>(wg_p + d * R)[lane];
    const int c0 = lane * 2;
    const int c1 = c0 + 1;

    const float * m_ptr = sel3(g, batch.m0, batch.m1, batch.m2);
    float * out_ptr = sel3(g, batch.o0, batch.o1, batch.o2);
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const float g0 = sh_gh[t][c0];
        const float g1 = sh_gh[t][c1];
        float sf = warp_reduce_sum(fmaf(wf.x, g0, wf.y * g1));
        float sg = warp_reduce_sum(fmaf(wg.x, g0, wg.y * g1));
        if (lane == 0) {
            const float fg = tanhf(sf);
            const float mg = tanhf(sg);
            const int off = t * D + d;
            out_ptr[off] = fmaf(1.0f - fg, h[off], mg * m_ptr[off]);
        }
    }
}

template <int T>
void launch_mg_t(const float * hp, MessageGateBatch b, float * ir, float * gh, int n_gates, float eps, cudaStream_t s) {
    mg_inv_rms_kernel<<<(1 + n_gates) * T, 256, 0, s>>>(hp, b, ir, T, eps);
    mg_down_proj_kernel<T><<<n_gates * R, 256, 0, s>>>(hp, b, ir, gh);
    mg_up_mix_kernel<T><<<n_gates * 288, 256, 0, s>>>(hp, b, gh);
}

void dispatch_mg(const float * hp, MessageGateBatch b, float * ir, float * gh, int n_gates, int tokens, float eps, cudaStream_t s) {
    switch (tokens) {
        case 1: launch_mg_t<1>(hp, b, ir, gh, n_gates, eps, s); break;
        case 2: launch_mg_t<2>(hp, b, ir, gh, n_gates, eps, s); break;
        case 3: launch_mg_t<3>(hp, b, ir, gh, n_gates, eps, s); break;
        case 4: launch_mg_t<4>(hp, b, ir, gh, n_gates, eps, s); break;
        case 5: launch_mg_t<5>(hp, b, ir, gh, n_gates, eps, s); break;
        case 6: launch_mg_t<6>(hp, b, ir, gh, n_gates, eps, s); break;
        case 7: launch_mg_t<7>(hp, b, ir, gh, n_gates, eps, s); break;
        case 8: launch_mg_t<8>(hp, b, ir, gh, n_gates, eps, s); break;
        default: throw std::invalid_argument("tokens out of range");
    }
}

// ============================================================================
// 3. Fused Top-K Router (specialized on compile-time T -> zero local spills)
// ============================================================================
template <int T>
__global__ void router_gemv_kernel(
    const float * __restrict__ x,
    const float * __restrict__ w,
    float * __restrict__ logits_out) {
    const int e = blockIdx.x;  // 0..127
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float4 * w4 = reinterpret_cast<const float4 *>(w + e * D);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);

    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    for (int i = tid; i < D4; i += 256) {
        const float4 wv = w4[i];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = x4[t * D4 + i];
            float a = fmaf(wv.x, xv.x, acc[t]);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            acc[t] = fmaf(wv.w, xv.w, a);
        }
    }

    __shared__ float sh[T][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        float ws = warp_reduce_sum(acc[t]);
        if (lane == 0) sh[t][warp] = ws;
    }
    __syncthreads();

    if (tid < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) tot += sh[tid][w_i];
        logits_out[tid * NUM_EXPERTS + e] = tot;
    }
}

__global__ void router_topk8_kernel(
    const float * __restrict__ logits,
    const float * __restrict__ bias,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_weights,
    float scale) {
    const int t = blockIdx.x;
    const int e = threadIdx.x;
    const int lane = e & 31;
    const int warp = e >> 5;

    const float s = 1.0f / (1.0f + expf(-logits[t * NUM_EXPERTS + e]));
    float b = s + bias[e];

    __shared__ float sh_s[NUM_EXPERTS];
    __shared__ float sh_wval[4];
    __shared__ int sh_widx[4];
    __shared__ int sh_sel_idx[TOP_K];
    __shared__ float sh_sel_s[TOP_K];

    sh_s[e] = s;
    __syncthreads();

    for (int k = 0; k < TOP_K; ++k) {
        float best_v = b;
        int best_i = e;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, offset);
            int oi = __shfl_down_sync(0xffffffff, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sh_wval[warp] = best_v;
            sh_widx[warp] = best_i;
        }
        __syncthreads();
        if (e == 0) {
            float mv = sh_wval[0];
            int mi = sh_widx[0];
            #pragma unroll
            for (int w_i = 1; w_i < 4; ++w_i) {
                if (sh_wval[w_i] > mv || (sh_wval[w_i] == mv && sh_widx[w_i] < mi)) {
                    mv = sh_wval[w_i];
                    mi = sh_widx[w_i];
                }
            }
            sh_sel_idx[k] = mi;
            sh_sel_s[k] = sh_s[mi];
        }
        __syncthreads();
        if (e == sh_sel_idx[k]) {
            b = -INFINITY;
        }
    }

    if (e < TOP_K) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) sum += sh_sel_s[k];
        out_ids[t * TOP_K + e] = sh_sel_idx[e];
        out_weights[t * TOP_K + e] = (sh_sel_s[e] / (sum + 1e-20f)) * scale;
    }
}

void check_cuda() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace

void fused_attn_res_f32(
    uintptr_t block_states, uintptr_t partial, uintptr_t query, uintptr_t out,
    int tokens, int k_blk, int num_queries, float eps, uintptr_t stream) {
    if (tokens < 1 || tokens > MAX_T || k_blk < 0 || k_blk >= MAX_K - 1) {
        throw std::invalid_argument("Unsupported tokens/k_blk for fused_attn_res_f32");
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const auto * bs = reinterpret_cast<const float *>(block_states);
    const auto * pt = reinterpret_cast<const float *>(partial);
    const auto * qr = reinterpret_cast<const float *>(query);
    auto * op = reinterpret_cast<float *>(out);
    if (num_queries == 1) {
        launch_attn_res_q<1>(bs, pt, qr, op, tokens, k_blk, eps, s);
    } else if (num_queries == 4) {
        launch_attn_res_q<4>(bs, pt, qr, op, tokens, k_blk, eps, s);
    } else {
        throw std::invalid_argument("fused_attn_res_f32 supports num_queries in {1, 4}");
    }
    check_cuda();
}

void fused_message_gate_1_f32(
    uintptr_t h, uintptr_t msg,
    uintptr_t w_down, uintptr_t w_forget, uintptr_t w_gain,
    uintptr_t out, uintptr_t scratch_inv_rms, uintptr_t scratch_gate_h,
    int tokens, float eps, uintptr_t stream) {
    MessageGateBatch b{};
    b.wd0 = reinterpret_cast<const float *>(w_down);
    b.wf0 = reinterpret_cast<const float *>(w_forget);
    b.wg0 = reinterpret_cast<const float *>(w_gain);
    b.m0 = reinterpret_cast<const float *>(msg);
    b.o0 = reinterpret_cast<float *>(out);
    dispatch_mg(reinterpret_cast<const float *>(h), b,
                reinterpret_cast<float *>(scratch_inv_rms),
                reinterpret_cast<float *>(scratch_gate_h),
                1, tokens, eps, reinterpret_cast<cudaStream_t>(stream));
    check_cuda();
}

void fused_message_gate_3_f32(
    uintptr_t h,
    uintptr_t msg0, uintptr_t msg1, uintptr_t msg2,
    uintptr_t wd0, uintptr_t wf0, uintptr_t wg0,
    uintptr_t wd1, uintptr_t wf1, uintptr_t wg1,
    uintptr_t wd2, uintptr_t wf2, uintptr_t wg2,
    uintptr_t out0, uintptr_t out1, uintptr_t out2,
    uintptr_t scratch_inv_rms, uintptr_t scratch_gate_h,
    int tokens, float eps, uintptr_t stream) {
    MessageGateBatch b{};
    b.wd0 = reinterpret_cast<const float *>(wd0);
    b.wf0 = reinterpret_cast<const float *>(wf0);
    b.wg0 = reinterpret_cast<const float *>(wg0);
    b.m0 = reinterpret_cast<const float *>(msg0);
    b.o0 = reinterpret_cast<float *>(out0);
    b.wd1 = reinterpret_cast<const float *>(wd1);
    b.wf1 = reinterpret_cast<const float *>(wf1);
    b.wg1 = reinterpret_cast<const float *>(wg1);
    b.m1 = reinterpret_cast<const float *>(msg1);
    b.o1 = reinterpret_cast<float *>(out1);
    b.wd2 = reinterpret_cast<const float *>(wd2);
    b.wf2 = reinterpret_cast<const float *>(wf2);
    b.wg2 = reinterpret_cast<const float *>(wg2);
    b.m2 = reinterpret_cast<const float *>(msg2);
    b.o2 = reinterpret_cast<float *>(out2);
    dispatch_mg(reinterpret_cast<const float *>(h), b,
                reinterpret_cast<float *>(scratch_inv_rms),
                reinterpret_cast<float *>(scratch_gate_h),
                3, tokens, eps, reinterpret_cast<cudaStream_t>(stream));
    check_cuda();
}

void fused_router_topk8_f32(
    uintptr_t x, uintptr_t w, uintptr_t bias,
    uintptr_t out_ids, uintptr_t out_weights, uintptr_t scratch_logits,
    int tokens, float scale, uintptr_t stream) {
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const auto * xp = reinterpret_cast<const float *>(x);
    const auto * wp = reinterpret_cast<const float *>(w);
    auto * lp = reinterpret_cast<float *>(scratch_logits);
    switch (tokens) {
        case 1: router_gemv_kernel<1><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        case 2: router_gemv_kernel<2><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        case 3: router_gemv_kernel<3><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        case 4: router_gemv_kernel<4><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        case 5: router_gemv_kernel<5><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        case 6: router_gemv_kernel<6><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        case 7: router_gemv_kernel<7><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        case 8: router_gemv_kernel<8><<<NUM_EXPERTS, 256, 0, s>>>(xp, wp, lp); break;
        default: throw std::invalid_argument("tokens out of range");
    }
    router_topk8_kernel<<<tokens, NUM_EXPERTS, 0, s>>>(
        lp, reinterpret_cast<const float *>(bias),
        reinterpret_cast<int32_t *>(out_ids),
        reinterpret_cast<float *>(out_weights),
        scale);
    check_cuda();
}
