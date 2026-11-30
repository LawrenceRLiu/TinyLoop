#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

namespace {

constexpr int WIDTH = 2304;
constexpr int INTER = 1152;
constexpr int TOP_K = 8;
constexpr int MAX_TOKENS = 8;
constexpr int MAX_SLOTS = MAX_TOKENS * TOP_K;
constexpr int NB_W1 = WIDTH / 64;   // 36 NVFP4 blocks per row
constexpr int NB_W2 = INTER / 64;   // 18 NVFP4 blocks per row
constexpr int Q8_W1 = WIDTH / 32;   // 72 Q8_0 blocks per token
constexpr int Q8_W2 = INTER / 32;   // 36 Q8_0 blocks per slot

struct block_nvfp4_local {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(block_nvfp4_local) == 36, "block_nvfp4 layout mismatch");

struct block_q8_0_local {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0_local) == 34, "block_q8_0 layout mismatch");

alignas(16) static const int8_t kvalues_fp4_x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct Ue4m3Table {
    float val[256];
    Ue4m3Table() {
        for (int i = 0; i < 256; ++i) {
            if (i == 0 || i == 0x7F) {
                val[i] = 0.0f;
                continue;
            }
            const int exp = (i >> 3) & 0xF;
            const int man = i & 0x7;
            const float raw = (exp == 0)
                                  ? std::ldexp(static_cast<float>(man), -9)
                                  : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
            val[i] = raw * 0.5f;
        }
    }
};

static const Ue4m3Table kUe4m3;

static inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline void quantize_q8_0_row(const float * __restrict__ src,
                                     block_q8_0_local * __restrict__ dst,
                                     int n) {
    const int nb = n / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < nb; ++i) {
        const float * p = src + i * 32;
        const __m256 v0 = _mm256_loadu_ps(p + 0);
        const __m256 v1 = _mm256_loadu_ps(p + 8);
        const __m256 v2 = _mm256_loadu_ps(p + 16);
        const __m256 v3 = _mm256_loadu_ps(p + 24);
        __m256 am = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)));
        __m128 am128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        am128 = _mm_max_ps(am128, _mm_movehl_ps(am128, am128));
        am128 = _mm_max_ss(am128, _mm_shuffle_ps(am128, am128, 1));
        const float amax = _mm_cvtss_f32(am128);
        const float d = amax / 127.0f;
        const float id = d ? (127.0f / amax) : 0.0f;
        dst[i].d = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        const __m256i p01 = _mm256_packs_epi32(q0, q1);
        const __m256i p23 = _mm256_packs_epi32(q2, q3);
        const __m256i b = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(p01, p23), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst[i].qs), b);
    }
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    return _mm_cvtss_f32(_mm_add_ss(lo, shuf));
}

template <int CNT>
static inline void vec_dot_nvfp4_q8_multi(
    int nb,
    const block_nvfp4_local * __restrict__ x,
    const block_q8_0_local * const * __restrict__ ys,
    float * __restrict__ out) {
    const __m128i values128 = _mm_load_si128(reinterpret_cast<const __m128i *>(kvalues_fp4_x2));
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    __m256 acc[CNT];
    for (int c = 0; c < CNT; ++c) acc[c] = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        const __m128i q4bits_01 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[ib].qs + 0));
        const __m128i q4bits_23 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[ib].qs + 16));
        const __m128i q4_01_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_01, m4b));
        const __m128i q4_01_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_01, 4), m4b));
        const __m128i q4_23_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_23, m4b));
        const __m128i q4_23_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_23, 4), m4b));
        const __m256i q4_01 = _mm256_set_m128i(
            _mm_unpackhi_epi64(q4_01_lo, q4_01_hi), _mm_unpacklo_epi64(q4_01_lo, q4_01_hi));
        const __m256i q4_23 = _mm256_set_m128i(
            _mm_unpackhi_epi64(q4_23_lo, q4_23_hi), _mm_unpacklo_epi64(q4_23_lo, q4_23_hi));
        const __m256i ax_01 = _mm256_sign_epi8(q4_01, q4_01);
        const __m256i ax_23 = _mm256_sign_epi8(q4_23, q4_23);

        const __m256 dx01 = _mm256_set_m128(
            _mm_set1_ps(kUe4m3.val[x[ib].d[1]]), _mm_set1_ps(kUe4m3.val[x[ib].d[0]]));
        const __m256 dx23 = _mm256_set_m128(
            _mm_set1_ps(kUe4m3.val[x[ib].d[3]]), _mm_set1_ps(kUe4m3.val[x[ib].d[2]]));

        for (int c = 0; c < CNT; ++c) {
            const block_q8_0_local * y = ys[c];
            const __m256i q8_01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[2 * ib + 0].qs));
            const __m256i q8_23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[2 * ib + 1].qs));
            const __m256i p_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_01, _mm256_sign_epi8(q8_01, q4_01)), mone);
            const __m256i p_2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax_23, _mm256_sign_epi8(q8_23, q4_23)), mone);
            const __m256 s01 = _mm256_mul_ps(dx01, _mm256_set1_ps(fp16_to_f32(y[2 * ib + 0].d)));
            const __m256 s23 = _mm256_mul_ps(dx23, _mm256_set1_ps(fp16_to_f32(y[2 * ib + 1].d)));
            acc[c] = _mm256_fmadd_ps(s01, _mm256_cvtepi32_ps(p_1), acc[c]);
            acc[c] = _mm256_fmadd_ps(s23, _mm256_cvtepi32_ps(p_2), acc[c]);
        }
    }
    for (int c = 0; c < CNT; ++c) out[c] = hsum256(acc[c]);
}

static inline void dispatch_dot_multi(
    int cnt, int nb,
    const block_nvfp4_local * x,
    const block_q8_0_local * const * ys,
    float * out) {
    switch (cnt) {
        case 1: vec_dot_nvfp4_q8_multi<1>(nb, x, ys, out); break;
        case 2: vec_dot_nvfp4_q8_multi<2>(nb, x, ys, out); break;
        case 3: vec_dot_nvfp4_q8_multi<3>(nb, x, ys, out); break;
        case 4: vec_dot_nvfp4_q8_multi<4>(nb, x, ys, out); break;
        case 5: vec_dot_nvfp4_q8_multi<5>(nb, x, ys, out); break;
        case 6: vec_dot_nvfp4_q8_multi<6>(nb, x, ys, out); break;
        case 7: vec_dot_nvfp4_q8_multi<7>(nb, x, ys, out); break;
        case 8: vec_dot_nvfp4_q8_multi<8>(nb, x, ys, out); break;
        default: break;
    }
}

struct UniqueExpertGroup {
    int expert;
    int count;
    int slot_base;
    int tok[MAX_TOKENS];
    float fac[MAX_TOKENS];  // down_scale[expert] * routing_weight
};

}  // namespace

void fast_parallel_memcpy_pair(void * dst,
                               const void * src1, size_t n1,
                               const void * src2, size_t n2) {
    auto * d1 = static_cast<uint8_t *>(dst);
    auto * d2 = d1 + n1;
    const auto * s1 = static_cast<const uint8_t *>(src1);
    const auto * s2 = static_cast<const uint8_t *>(src2);
    const size_t total = n1 + n2;
    if (total < 262144) {
        std::memcpy(d1, s1, n1);
        std::memcpy(d2, s2, n2);
        return;
    }
    // Keep pinned bounce buffer warm in 32 MiB L3 cache for coherent PCIe DMA snooping.
    constexpr int NT = 4;
    const size_t c1 = (n1 + NT - 1) / NT;
    const size_t c2 = (n2 + NT - 1) / NT;
    #pragma omp parallel num_threads(NT)
    {
        const int tid = omp_get_thread_num();
        const size_t off1 = static_cast<size_t>(tid) * c1;
        if (off1 < n1) {
            std::memcpy(d1 + off1, s1 + off1, std::min(c1, n1 - off1));
        }
        const size_t off2 = static_cast<size_t>(tid) * c2;
        if (off2 < n2) {
            std::memcpy(d2 + off2, s2 + off2, std::min(c2, n2 - off2));
        }
    }
}

void cpu_moe_nvfp4_grouped(
    const void * w1_base, size_t w1_stride,
    const void * w2_base, size_t w2_stride,
    const float * up_scale, const float * down_scale,
    const float * h_x,
    const int32_t * cpu_ids_local,
    const float * h_routing,
    float * h_miss_out,
    int tokens,
    float gate_cap, float up_cap,
    int n_threads,
    int * out_active_tokens,
    int * out_unique_misses,
    int * out_lo_tok,
    int * out_span_tok) {
    UniqueExpertGroup groups[MAX_SLOTS];
    int n_uniq = 0;
    bool tok_active[MAX_TOKENS] = {};
    int total_slots = 0;

    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < TOP_K; ++k) {
            const int idx = t * TOP_K + k;
            const int e = cpu_ids_local[idx];
            if (e < 0) continue;
            tok_active[t] = true;
            int g = -1;
            for (int u = 0; u < n_uniq; ++u) {
                if (groups[u].expert == e) { g = u; break; }
            }
            if (g < 0) {
                g = n_uniq++;
                groups[g].expert = e;
                groups[g].count = 0;
            }
            const int pos = groups[g].count++;
            groups[g].tok[pos] = t;
            groups[g].fac[pos] = down_scale[e] * h_routing[idx];
            ++total_slots;
        }
    }

    int slot_cursor = 0;
    int slot_expert[MAX_SLOTS];
    for (int u = 0; u < n_uniq; ++u) {
        groups[u].slot_base = slot_cursor;
        for (int c = 0; c < groups[u].count; ++c) {
            slot_expert[slot_cursor++] = groups[u].expert;
        }
    }

    int active_tokens = 0;
    int lo_tok = tokens, hi_tok = -1;
    block_q8_0_local q8_x[MAX_TOKENS][Q8_W1];
    for (int t = 0; t < tokens; ++t) {
        if (tok_active[t]) {
            ++active_tokens;
            if (t < lo_tok) lo_tok = t;
            if (t > hi_tok) hi_tok = t;
            quantize_q8_0_row(h_x + t * WIDTH, q8_x[t], WIDTH);
        }
    }
    *out_active_tokens = active_tokens;
    *out_unique_misses = n_uniq;
    *out_lo_tok = lo_tok;
    *out_span_tok = hi_tok - lo_tok + 1;

    std::memset(h_miss_out + lo_tok * WIDTH, 0,
                static_cast<size_t>(hi_tok - lo_tok + 1) * WIDTH * sizeof(float));

    // Thread-local scratch on the calling host thread, shared by pointer across OpenMP workers.
    alignas(64) thread_local float tl_gu_buf[MAX_SLOTS][2 * INTER];
    alignas(64) thread_local block_q8_0_local tl_q8_act[MAX_SLOTS][Q8_W2];
    auto * gu_buf = tl_gu_buf;
    auto * q8_act = tl_q8_act;
    const auto * w1_bytes = static_cast<const uint8_t *>(w1_base);
    const auto * w2_bytes = static_cast<const uint8_t *>(w2_base);
    const float inv_gcap = 1.0f / gate_cap;
    const float inv_ucap = 1.0f / up_cap;

    #pragma omp parallel num_threads(n_threads)
    {
        // Phase 1: W1 (gate + up) grouped by unique expert — each weight row decoded ONCE!
        for (int u = 0; u < n_uniq; ++u) {
            const auto & grp = groups[u];
            const uint8_t * ew1 = w1_bytes + static_cast<size_t>(grp.expert) * w1_stride;
            const block_q8_0_local * ys[MAX_TOKENS];
            for (int c = 0; c < grp.count; ++c) ys[c] = q8_x[grp.tok[c]];
            const int sb = grp.slot_base;
            const int cnt = grp.count;
            #pragma omp for schedule(static) nowait
            for (int row = 0; row < 2 * INTER; ++row) {
                float res[MAX_TOKENS];
                const auto * rw = reinterpret_cast<const block_nvfp4_local *>(
                    ew1 + static_cast<size_t>(row) * NB_W1 * sizeof(block_nvfp4_local));
                dispatch_dot_multi(cnt, NB_W1, rw, ys, res);
                for (int c = 0; c < cnt; ++c) {
                    gu_buf[sb + c][row] = res[c];
                }
            }
        }
        #pragma omp barrier

        // Phase 2: Parallel capped SiTU activation + Q8_0 quantization across all slots.
        #pragma omp for schedule(static)
        for (int s = 0; s < total_slots; ++s) {
            const float sc = up_scale[slot_expert[s]];
            const float * gu = gu_buf[s];
            float act[INTER];
            for (int c = 0; c < INTER; ++c) {
                const float g = gu[c] * sc;
                const float u = gu[INTER + c] * sc;
                const float sg = std::tanh(g * inv_gcap) * gate_cap;
                const float su = std::tanh(u * inv_ucap) * up_cap;
                const float sig = 1.0f / (1.0f + std::exp(-g));
                act[c] = sg * sig * su;
            }
            quantize_q8_0_row(act, q8_act[s], INTER);
        }

        // Phase 3: W2 (down) grouped by unique expert + direct accumulation into h_miss_out!
        // Disjoint `row` partitioning guarantees zero write races across threads.
        for (int u = 0; u < n_uniq; ++u) {
            const auto & grp = groups[u];
            const uint8_t * ew2 = w2_bytes + static_cast<size_t>(grp.expert) * w2_stride;
            const block_q8_0_local * ys[MAX_TOKENS];
            const int sb = grp.slot_base;
            const int cnt = grp.count;
            for (int c = 0; c < cnt; ++c) ys[c] = q8_act[sb + c];
            #pragma omp for schedule(static) nowait
            for (int row = 0; row < WIDTH; ++row) {
                float res[MAX_TOKENS];
                const auto * rw = reinterpret_cast<const block_nvfp4_local *>(
                    ew2 + static_cast<size_t>(row) * NB_W2 * sizeof(block_nvfp4_local));
                dispatch_dot_multi(cnt, NB_W2, rw, ys, res);
                for (int c = 0; c < cnt; ++c) {
                    h_miss_out[grp.tok[c] * WIDTH + row] += res[c] * grp.fac[c];
                }
            }
        }
    }
}
