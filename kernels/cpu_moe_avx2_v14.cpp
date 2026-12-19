/*
 * cpu_moe_avx2_v13.cpp: Persistent 12-Core Pinned AVX2+FMA+F16C CPU Expert Pool
 *   - 2-Plane Progressive Bit-Plane INT5 (BlockQ4_hi + lo1) for decode B<=4
 *   - Expert-Parallel Batched Prefill (P<=64) with zero inter-phase barriers
 *   - Parallel 12-Core NVMe pread() for Tier-3 Low-RAM Cold-Expert Fallback
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static constexpr int CPU_MAX_B = 4;
static constexpr int CPU_MAX_U = 32;
static constexpr int CPU_MAX_PF_B = 256;
static constexpr int CPU_MAX_PF_U = 256;
static constexpr int CPU_MAX_THREADS = 12; // 1 main + up to 11 workers

static constexpr size_t INT5_GU_Q4_OFF = 0;
static constexpr size_t INT5_GU_QH_OFF = 1048576;
static constexpr size_t INT5_GU_SC_OFF = 1310720;
static constexpr size_t INT5_DN_Q4_OFF = 1441792;
static constexpr size_t INT5_DN_QH_OFF = 1966080;
static constexpr size_t INT5_DN_SC_OFF = 2097152;
static constexpr size_t INT5_EXP_BYTES = 2162688;

static constexpr size_t INT4_GU_Q4_OFF = 0;
static constexpr size_t INT4_GU_SC_OFF = 1048576;
static constexpr size_t INT4_DN_Q4_OFF = 1179648;
static constexpr size_t INT4_DN_SC_OFF = 1703936;
static constexpr size_t INT4_EXP_BYTES = 1769472;

struct __attribute__((packed)) BlockQ4 {
    uint8_t  q4[16];
    uint16_t sc;
};
static_assert(sizeof(BlockQ4) == 18, "BlockQ4 must be 18B");

struct __attribute__((packed)) BlockQ2 {
    uint8_t q2[8];
    uint16_t sc;
    uint16_t mn;
};
static_assert(sizeof(BlockQ2) == 12, "BlockQ2 must be 12B");

struct __attribute__((packed)) BlockQ1 {
    uint8_t q1[4];
    uint16_t sc;
    uint16_t mn;
};
static_assert(sizeof(BlockQ1) == 8, "BlockQ1 must be 8B");

static constexpr size_t PROG_GU_HI4_OFF = 0;
static constexpr size_t PROG_DN_HI4_OFF = 1179648;
static constexpr size_t PROG_GU_LO1_OFF = 1769472;
static constexpr size_t PROG_DN_LO1_OFF = 2031616;
static constexpr size_t FQ4_GU_BYTES    = 1179648;
static constexpr size_t Q2_GU_BYTES     = 786432;   // 1024 * 64 * 12
static constexpr size_t Q2_DN_BYTES     = 393216;   // 2048 * 16 * 12
static constexpr size_t Q2_EXP_BYTES    = 1179648;  // 1.125 MiB (288 * 4 KiB)
static constexpr size_t Q1_GU_BYTES     = 524288;   // 1024 * 64 * 8
static constexpr size_t Q1_DN_BYTES     = 262144;   // 2048 * 16 * 8
static constexpr size_t Q1_EXP_BYTES    = 786432;   // 0.75 MiB (192 * 4 KiB)

struct alignas(64) ActQ8 {
    int8_t q[2048];
    float sc[64];
    float sc_2[64];
    float sc_sum1[64];
    float sc_sum15[64];
    float sc_sum145[64];
    float sc_sum8[64];
};

static inline void quantize_group32(const float *xg, int g, ActQ8 &out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 amax = _mm256_setzero_ps();
    for (int k = 0; k < 32; k += 8) {
        amax = _mm256_max_ps(amax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xg + k)));
    }
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(amax), _mm256_extractf128_ps(amax, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    float sc = _mm_cvtss_f32(m) / 127.0f;
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    out.sc[g] = sc;
    out.sc_2[g] = 2.0f * sc;

    __m256 vinv = _mm256_set1_ps(inv);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 0),  vinv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 8),  vinv));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 16), vinv));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 24), vinv));

    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256((__m256i *)(out.q + g * 32), p8);

    __m256i s = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
    __m128i ss = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0x4E));
    ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0xB1));
    float s_sc = sc * (float)_mm_cvtsi128_si32(ss);
    out.sc_sum1[g]   = s_sc;
    out.sc_sum15[g]  = 15.0f * s_sc;
    out.sc_sum145[g] = 14.5f * s_sc;
    out.sc_sum8[g]   =  8.0f * s_sc;
}

static inline void quantize_act_q8(const float *x, int K, ActQ8 &out) {
    int G = K >> 5;
    for (int g = 0; g < G; g++) quantize_group32(x + g * 32, g, out);
}

static inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float fast_silu(float x) { return x / (1.0f + std::exp(-x)); }

static inline __m256i unpack_u4_32(const uint8_t *q4_ptr) {
    __m128i raw = _mm_loadu_si128((const __m128i *)q4_ptr);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(raw, mask0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    __m128i n0 = _mm_unpacklo_epi8(lo, hi);
    __m128i n1 = _mm_unpackhi_epi8(lo, hi);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(n0), n1, 1);
}

static inline __m256i unpack_u5_from_hi4_lo1(const uint8_t *hi4_ptr, uint32_t lo1_bits) {
    __m256i hi4 = unpack_u4_32(hi4_ptr);
    __m256i hi4_x2 = _mm256_add_epi8(hi4, hi4);
    __m256i b = _mm256_set1_epi32((int)lo1_bits);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bm = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128,
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128);
    __m256i lo1 = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, shuf), bm), bm),
        _mm256_set1_epi8(1));
    return _mm256_or_si256(hi4_x2, lo1);
}

template <int NB>
static inline void dot_prog5(const BlockQ4 *hi4_row, const uint32_t *lo1_row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u5_from_hi4_lo1(hi4_row[g].q4, lo1_row[g]);
        float wsc = _cvtsh_ss(hi4_row[g].sc);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum15[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

template <int NB>
static inline void dot_prog4hi(const BlockQ4 *hi4_row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u4_32(hi4_row[g].q4);
        float wsc = _cvtsh_ss(hi4_row[g].sc);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc_2[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum145[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

template <int NB>
static inline void dot_q4_mtp(const BlockQ4 *row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u4_32(row[g].q4);
        float wsc = _cvtsh_ss(row[g].sc);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum8[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

static inline void dot_prog5_d(const BlockQ4 *h, const uint32_t *l, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_prog5<1>(h, l, G, xp, o);
    else if (nb == 2) dot_prog5<2>(h, l, G, xp, o);
    else if (nb == 3) dot_prog5<3>(h, l, G, xp, o);
    else dot_prog5<4>(h, l, G, xp, o);
}
static inline void dot_prog4hi_d(const BlockQ4 *h, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_prog4hi<1>(h, G, xp, o);
    else if (nb == 2) dot_prog4hi<2>(h, G, xp, o);
    else if (nb == 3) dot_prog4hi<3>(h, G, xp, o);
    else dot_prog4hi<4>(h, G, xp, o);
}
static inline void dot_q4_mtp_d(const BlockQ4 *h, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_q4_mtp<1>(h, G, xp, o);
    else if (nb == 2) dot_q4_mtp<2>(h, G, xp, o);
    else if (nb == 3) dot_q4_mtp<3>(h, G, xp, o);
    else dot_q4_mtp<4>(h, G, xp, o);
}

static inline __m256i unpack_u2_32(const uint8_t *q2_ptr) {
    uint64_t raw;
    std::memcpy(&raw, q2_ptr, 8);
    const uint64_t m = 0x0303030303030303ULL;
    return _mm256_set_epi64x(
        (long long)((raw >> 6) & m),
        (long long)((raw >> 4) & m),
        (long long)((raw >> 2) & m),
        (long long)(raw & m)
    );
}

template <int NB>
static inline void dot_q2(const BlockQ2 *row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u2_32(row[g].q2);
        float wsc = _cvtsh_ss(row[g].sc);
        float wmn = _cvtsh_ss(row[g].mn);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wmn, xb->sc_sum1[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) + bias[b];
}

static inline void dot_q2_d(const BlockQ2 *h, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_q2<1>(h, G, xp, o);
    else if (nb == 2) dot_q2<2>(h, G, xp, o);
    else if (nb == 3) dot_q2<3>(h, G, xp, o);
    else dot_q2<4>(h, G, xp, o);
}

static inline __m256i unpack_u1_32(const uint8_t *q1_ptr) {
    uint32_t raw;
    std::memcpy(&raw, q1_ptr, 4);
    __m256i v = _mm256_set1_epi32((int)raw);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    );
    const __m256i bitm = _mm256_set1_epi64x(0x8040201008040201LL);
    v = _mm256_and_si256(_mm256_shuffle_epi8(v, shuf), bitm);
    return _mm256_and_si256(_mm256_cmpeq_epi8(v, bitm), _mm256_set1_epi8(1));
}

template <int NB>
static inline void dot_q1(const BlockQ1 *row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u1_32(row[g].q1);
        float wsc = _cvtsh_ss(row[g].sc);
        float wmn = _cvtsh_ss(row[g].mn);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wmn, xb->sc_sum1[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) + bias[b];
}

static inline void dot_q1_d(const BlockQ1 *h, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_q1<1>(h, G, xp, o);
    else if (nb == 2) dot_q1<2>(h, G, xp, o);
    else if (nb == 3) dot_q1<3>(h, G, xp, o);
    else dot_q1<4>(h, G, xp, o);
}

struct CpuMoePool {
    int n_threads;
    pthread_t threads[24];
    std::atomic<int> stop{0};
    std::atomic<uint64_t> gen{0};
    // mode: 1=decode_prog, 2=decode_mtp_q4, 3=repack_load, 4=repack_promo, 5=repack_hi4, 6=prefill_prog, 7=pread_batch
    std::atomic<int> mode{0};
    std::atomic<int> phase{0};
    std::atomic<int> next_tile{0};
    std::atomic<int> total_tiles{0};
    std::atomic<int> done_threads{0};

    // Decode state (B <= 4)
    const uint8_t *ptrs[CPU_MAX_U];
    uint8_t tok_mask[CPU_MAX_U];
    uint8_t use_q4[CPU_MAX_U];
    float tok_w[CPU_MAX_U][CPU_MAX_B];
    int U, B;
    float *out;
    alignas(64) ActQ8 xq[CPU_MAX_PF_B];
    alignas(64) ActQ8 hq[CPU_MAX_U][CPU_MAX_B];

    // Repack state
    const uint8_t *repack_src;
    uint8_t *repack_dst;
    int repack_n;

    // Batched prefill state (P <= 64, U <= 256)
    const uint8_t **pf_ptrs;
    const int *pf_off;
    const int *pf_cnt;
    const uint8_t *pf_use_q4;
    const int *pf_tok_ids;
    const float *pf_tok_w;
    int pf_U, pf_B;
    float *pf_thread_out[CPU_MAX_THREADS]; // each [CPU_MAX_PF_B * 2048]

    // Parallel NVMe pread state
    int pread_fd;
    uint8_t **pread_dsts;
    const uint64_t *pread_offs;
    const size_t *pread_lens;
    int pread_n;
};

static inline void repack_one_soa_to_prog(const uint8_t *src, uint8_t *dst) {
    auto pack_mat = [](const uint8_t *q4, const uint32_t *qh, const uint16_t *sc,
                       BlockQ4 *hi4_out, uint32_t *lo1_out, int N) {
        for (int i = 0; i < N; i++) {
            const uint8_t *q4g = q4 + (size_t)i * 16;
            uint32_t qhg = qh[i];
            uint32_t lo1 = 0;
            for (int k = 0; k < 16; k++) {
                int j0 = k * 2, j1 = k * 2 + 1;
                uint8_t u0 = (q4g[k] & 0x0F) | (uint8_t)(((qhg >> j0) & 1u) << 4);
                uint8_t u1 = (q4g[k] >> 4)   | (uint8_t)(((qhg >> j1) & 1u) << 4);
                hi4_out[i].q4[k] = (uint8_t)((u0 >> 1) | ((u1 >> 1) << 4));
                lo1 |= ((uint32_t)(u0 & 1u) << j0) | ((uint32_t)(u1 & 1u) << j1);
            }
            hi4_out[i].sc = sc[i];
            lo1_out[i] = lo1;
        }
    };
    pack_mat(src + INT5_GU_Q4_OFF, (const uint32_t *)(src + INT5_GU_QH_OFF), (const uint16_t *)(src + INT5_GU_SC_OFF),
             (BlockQ4 *)(dst + PROG_GU_HI4_OFF), (uint32_t *)(dst + PROG_GU_LO1_OFF), 1024 * 64);
    pack_mat(src + INT5_DN_Q4_OFF, (const uint32_t *)(src + INT5_DN_QH_OFF), (const uint16_t *)(src + INT5_DN_SC_OFF),
             (BlockQ4 *)(dst + PROG_DN_HI4_OFF), (uint32_t *)(dst + PROG_DN_LO1_OFF), 2048 * 16);
}

static inline void unpack_prog_range_to_soa(
    const BlockQ4 *hi4_in, const uint32_t *lo1_in,
    uint8_t *q4_out, uint32_t *qh_out, uint16_t *sc_out, int g0, int g1
) {
    for (int i = g0; i < g1; i++) {
        const uint8_t *h4 = hi4_in[i].q4;
        uint32_t lo1 = lo1_in[i];
        uint32_t qh = 0;
        uint8_t *q4g = q4_out + (size_t)i * 16;
        for (int k = 0; k < 16; k++) {
            int j0 = k * 2, j1 = k * 2 + 1;
            uint8_t u0 = (uint8_t)(((h4[k] & 0x0F) << 1) | ((lo1 >> j0) & 1u));
            uint8_t u1 = (uint8_t)(((h4[k] >> 4)   << 1) | ((lo1 >> j1) & 1u));
            q4g[k] = (uint8_t)((u0 & 0x0F) | ((u1 & 0x0F) << 4));
            qh |= ((uint32_t)(u0 >> 4) << j0) | ((uint32_t)(u1 >> 4) << j1);
        }
        qh_out[i] = qh;
        sc_out[i] = hi4_in[i].sc;
    }
}

static void run_repack_load_worker(CpuMoePool *p) {
    int n = p->repack_n;
    while (true) {
        int e = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (e >= n) break;
        repack_one_soa_to_prog(p->repack_src + (size_t)e * INT5_EXP_BYTES,
                               p->repack_dst + (size_t)e * INT5_EXP_BYTES);
    }
}

static void run_repack_promo_worker(CpuMoePool *p) {
    const uint8_t *src = p->repack_src;
    uint8_t *dst = p->repack_dst;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= 48) break;
        if (t < 32) {
            int g0 = t * 2048, g1 = g0 + 2048;
            unpack_prog_range_to_soa(
                (const BlockQ4 *)(src + PROG_GU_HI4_OFF), (const uint32_t *)(src + PROG_GU_LO1_OFF),
                dst + INT5_GU_Q4_OFF, (uint32_t *)(dst + INT5_GU_QH_OFF), (uint16_t *)(dst + INT5_GU_SC_OFF), g0, g1
            );
        } else {
            int g0 = (t - 32) * 2048, g1 = g0 + 2048;
            unpack_prog_range_to_soa(
                (const BlockQ4 *)(src + PROG_DN_HI4_OFF), (const uint32_t *)(src + PROG_DN_LO1_OFF),
                dst + INT5_DN_Q4_OFF, (uint32_t *)(dst + INT5_DN_QH_OFF), (uint16_t *)(dst + INT5_DN_SC_OFF), g0, g1
            );
        }
    }
}

static void run_repack_hi4_to_soa_q4_worker(CpuMoePool *p) {
    const uint8_t *src = p->repack_src;
    uint8_t *dst = p->repack_dst;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= 48) break;
        if (t < 32) {
            int g0 = t * 2048, g1 = g0 + 2048;
            const BlockQ4 *in = (const BlockQ4 *)(src + PROG_GU_HI4_OFF);
            uint8_t *q4_out = dst + INT4_GU_Q4_OFF;
            uint16_t *sc_out = (uint16_t *)(dst + INT4_GU_SC_OFF);
            for (int i = g0; i < g1; i++) {
                std::memcpy(q4_out + (size_t)i * 16, in[i].q4, 16);
                sc_out[i] = in[i].sc;
            }
        } else {
            int g0 = (t - 32) * 2048, g1 = g0 + 2048;
            const BlockQ4 *in = (const BlockQ4 *)(src + PROG_DN_HI4_OFF);
            uint8_t *q4_out = dst + INT4_DN_Q4_OFF;
            uint16_t *sc_out = (uint16_t *)(dst + INT4_DN_SC_OFF);
            for (int i = g0; i < g1; i++) {
                std::memcpy(q4_out + (size_t)i * 16, in[i].q4, 16);
                sc_out[i] = in[i].sc;
            }
        }
    }
}

static void run_pread_worker(CpuMoePool *p) {
    int n = p->pread_n;
    int fd = p->pread_fd;
    while (true) {
        int i = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (i >= n) break;
        uint8_t *dst = p->pread_dsts[i];
        uint64_t off = p->pread_offs[i];
        size_t want = p->pread_lens[i];
        size_t got = 0;
        while (got < want) {
            ssize_t r = pread(fd, dst + got, want - got, (off_t)(off + got));
            if (r <= 0) { perror("pread tier3 expert"); break; }
            got += (size_t)r;
        }
    }
}

// Expert-parallel batched prefill worker (each thread owns whole cold experts, zero barriers!)
static void run_prefill_worker(CpuMoePool *p, int tid) {
    float *lout = p->pf_thread_out[tid];
    const int P = p->pf_B;
    std::memset(lout, 0, (size_t)P * 2048 * sizeof(float));

    const int U = p->pf_U;
    alignas(64) ActQ8 hq_local[4];
    alignas(32) float htmp[4][32];
    float gtmp[32][4];

    while (true) {
        int u = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (u >= U) break;
        const uint8_t *base = p->pf_ptrs[u];
        int off = p->pf_off[u];
        int cnt = p->pf_cnt[u];
        int use_q4 = p->pf_use_q4 ? p->pf_use_q4[u] : 0;

        const BlockQ4 *gu_hi4 = (const BlockQ4 *)(base + PROG_GU_HI4_OFF);
        const uint32_t *gu_lo1 = (const uint32_t *)(base + PROG_GU_LO1_OFF);
        const BlockQ4 *dn_hi4 = (const BlockQ4 *)(base + PROG_DN_HI4_OFF);
        const uint32_t *dn_lo1 = (const uint32_t *)(base + PROG_DN_LO1_OFF);

        for (int k0 = 0; k0 < cnt; k0 += 4) {
            int nb = (cnt - k0 > 4) ? 4 : (cnt - k0);
            int tids[4];
            float ws[4];
            const ActQ8 *xp[4];
            const ActQ8 *hp[4];
            for (int i = 0; i < nb; i++) {
                tids[i] = p->pf_tok_ids[off + k0 + i];
                ws[i] = p->pf_tok_w[off + k0 + i];
                xp[i] = &p->xq[tids[i]];
                hp[i] = &hq_local[i];
            }
            // Phase 1: Gate+Up -> SwiGLU -> Q8 hq_local[0..nb-1]
            for (int g = 0; g < 16; g++) {
                int r0 = g << 5;
                if (use_q4) {
                    for (int k = 0; k < 32; k++)
                        dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                    for (int k = 0; k < 32; k++) {
                        float uv[4];
                        dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                        for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                    }
                } else {
                    for (int k = 0; k < 32; k++)
                        dot_prog5_d(gu_hi4 + (size_t)(r0 + k) * 64, gu_lo1 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                    for (int k = 0; k < 32; k++) {
                        float uv[4];
                        dot_prog5_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, gu_lo1 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                        for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                    }
                }
                for (int i = 0; i < nb; i++) quantize_group32(htmp[i], g, hq_local[i]);
            }
            // Phase 2: Down -> accumulate into thread-local lout[tids[i]]
            if (use_q4) {
                for (int r = 0; r < 2048; r++) {
                    float dv[4];
                    dot_prog4hi_d(dn_hi4 + (size_t)r * 16, 16, hp, nb, dv);
                    for (int i = 0; i < nb; i++) lout[(size_t)tids[i] * 2048 + r] += dv[i] * ws[i];
                }
            } else {
                for (int r = 0; r < 2048; r++) {
                    float dv[4];
                    dot_prog5_d(dn_hi4 + (size_t)r * 16, dn_lo1 + (size_t)r * 16, 16, hp, nb, dv);
                    for (int i = 0; i < nb; i++) lout[(size_t)tids[i] * 2048 + r] += dv[i] * ws[i];
                }
            }
        }
    }
}

static void run_p1_worker(CpuMoePool *p, int mode) {
    const int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int u = t >> 4;
        int g = t & 15;
        int r0 = g << 5;
        uint8_t mask = p->tok_mask[u];
        int active_b[CPU_MAX_B];
        const ActQ8 *xp[CPU_MAX_B];
        int nb = 0;
        for (int b = 0; b < p->B; b++) {
            if (mask & (1u << b)) { active_b[nb] = b; xp[nb] = &p->xq[b]; nb++; }
        }
        if (nb == 0) continue;

        const uint8_t *base = p->ptrs[u];
        float gtmp[32][CPU_MAX_B];
        alignas(32) float htmp[CPU_MAX_B][32];
        if (mode == 1) {
            if (p->use_q4[u] == 3) {
                const BlockQ1 *gu_q1 = (const BlockQ1 *)base;
                for (int k = 0; k < 32; k++)
                    dot_q1_d(gu_q1 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                for (int k = 0; k < 32; k++) {
                    float uv[CPU_MAX_B];
                    dot_q1_d(gu_q1 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                    for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                }
            } else if (p->use_q4[u] == 2) {
                const BlockQ2 *gu_q2 = (const BlockQ2 *)base;
                for (int k = 0; k < 32; k++)
                    dot_q2_d(gu_q2 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                for (int k = 0; k < 32; k++) {
                    float uv[CPU_MAX_B];
                    dot_q2_d(gu_q2 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                    for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                }
            } else if (p->use_q4[u] == 1) {
                const BlockQ4 *gu_hi4 = (const BlockQ4 *)(base + PROG_GU_HI4_OFF);
                for (int k = 0; k < 32; k++)
                    dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                for (int k = 0; k < 32; k++) {
                    float uv[CPU_MAX_B];
                    dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                    for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                }
            } else {
                const BlockQ4 *gu_hi4 = (const BlockQ4 *)(base + PROG_GU_HI4_OFF);
                const uint32_t *gu_lo1 = (const uint32_t *)(base + PROG_GU_LO1_OFF);
                for (int k = 0; k < 32; k++)
                    dot_prog5_d(gu_hi4 + (size_t)(r0 + k) * 64, gu_lo1 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                for (int k = 0; k < 32; k++) {
                    float uv[CPU_MAX_B];
                    dot_prog5_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, gu_lo1 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                    for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                }
            }
        } else {
            const BlockQ4 *gu_q4 = (const BlockQ4 *)base;
            for (int k = 0; k < 32; k++)
                dot_q4_mtp_d(gu_q4 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
            for (int k = 0; k < 32; k++) {
                float uv[CPU_MAX_B];
                dot_q4_mtp_d(gu_q4 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
            }
        }
        for (int i = 0; i < nb; i++) quantize_group32(htmp[i], g, p->hq[u][active_b[i]]);
    }
}

static void run_p2_worker(CpuMoePool *p, int mode) {
    const int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    const int U = p->U;
    const int B = p->B;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int r0 = (t < 32) ? (t * 57) : (1824 + (t - 32) * 56);
        int nr = (t < 32) ? 57 : 56;
        float acc[CPU_MAX_B][64];
        std::memset(acc, 0, sizeof(acc));
        for (int u = 0; u < U; u++) {
            uint8_t mask = p->tok_mask[u];
            int active_b[CPU_MAX_B];
            const ActQ8 *hp[CPU_MAX_B];
            float ws[CPU_MAX_B];
            int nb = 0;
            for (int b = 0; b < B; b++) {
                if (mask & (1u << b)) { active_b[nb] = b; hp[nb] = &p->hq[u][b]; ws[nb] = p->tok_w[u][b]; nb++; }
            }
            if (nb == 0) continue;
            const uint8_t *base = p->ptrs[u];
            if (mode == 1) {
                if (p->use_q4[u] == 3) {
                    const BlockQ1 *dn_q1 = (const BlockQ1 *)(base + Q1_GU_BYTES);
                    for (int k = 0; k < nr; k++) {
                        float dv[CPU_MAX_B];
                        dot_q1_d(dn_q1 + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                        for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                    }
                } else if (p->use_q4[u] == 2) {
                    const BlockQ2 *dn_q2 = (const BlockQ2 *)(base + Q2_GU_BYTES);
                    for (int k = 0; k < nr; k++) {
                        float dv[CPU_MAX_B];
                        dot_q2_d(dn_q2 + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                        for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                    }
                } else if (p->use_q4[u] == 1) {
                    const BlockQ4 *dn_hi4 = (const BlockQ4 *)(base + PROG_DN_HI4_OFF);
                    for (int k = 0; k < nr; k++) {
                        float dv[CPU_MAX_B];
                        dot_prog4hi_d(dn_hi4 + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                        for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                    }
                } else {
                    const BlockQ4 *dn_hi4 = (const BlockQ4 *)(base + PROG_DN_HI4_OFF);
                    const uint32_t *dn_lo1 = (const uint32_t *)(base + PROG_DN_LO1_OFF);
                    for (int k = 0; k < nr; k++) {
                        float dv[CPU_MAX_B];
                        dot_prog5_d(dn_hi4 + (size_t)(r0 + k) * 16, dn_lo1 + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                        for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                    }
                }
            } else {
                const BlockQ4 *dn = (const BlockQ4 *)(base + FQ4_GU_BYTES);
                for (int k = 0; k < nr; k++) {
                    float dv[CPU_MAX_B];
                    dot_q4_mtp_d(dn + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                    for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                }
            }
        }
        for (int b = 0; b < B; b++) {
            std::memcpy(p->out + (size_t)b * 2048 + r0, acc[b], (size_t)nr * sizeof(float));
        }
    }
}

struct WorkerArg { CpuMoePool *pool; int core_id; int tid; };

static void *cpu_worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    CpuMoePool *p = wa->pool;
    int core_id = wa->core_id;
    int tid = wa->tid;
    free(wa);
    if (core_id >= 0) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(core_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    uint64_t seen_gen = 0;
    int idle_spins = 0;
    while (!p->stop.load(std::memory_order_relaxed)) {
        uint64_t g = p->gen.load(std::memory_order_acquire);
        if (g == seen_gen) {
            if (++idle_spins < 20000) _mm_pause();
            else sched_yield();
            continue;
        }
        seen_gen = g;
        idle_spins = 0;
        int m = p->mode.load(std::memory_order_relaxed);
        int ph = p->phase.load(std::memory_order_relaxed);
        if (m == 3) run_repack_load_worker(p);
        else if (m == 4) run_repack_promo_worker(p);
        else if (m == 5) run_repack_hi4_to_soa_q4_worker(p);
        else if (m == 6) run_prefill_worker(p, tid);
        else if (m == 7) run_pread_worker(p);
        else if (ph == 1) run_p1_worker(p, m);
        else run_p2_worker(p, m);
        p->done_threads.fetch_add(1, std::memory_order_release);
    }
    return nullptr;
}

static void dispatch_pool(CpuMoePool *p, int mode, int phase, int n_tiles) {
    p->mode.store(mode, std::memory_order_relaxed);
    p->phase.store(phase, std::memory_order_relaxed);
    p->next_tile.store(0, std::memory_order_relaxed);
    p->total_tiles.store(n_tiles, std::memory_order_relaxed);
    p->done_threads.store(0, std::memory_order_relaxed);
    p->gen.fetch_add(1, std::memory_order_release);
    if (mode == 3) run_repack_load_worker(p);
    else if (mode == 4) run_repack_promo_worker(p);
    else if (mode == 5) run_repack_hi4_to_soa_q4_worker(p);
    else if (mode == 6) run_prefill_worker(p, 0);
    else if (mode == 7) run_pread_worker(p);
    else if (phase == 1) run_p1_worker(p, mode);
    else run_p2_worker(p, mode);
    while (p->done_threads.load(std::memory_order_acquire) < p->n_threads) _mm_pause();
}

static void run_pool_common(
    CpuMoePool *p, int mode,
    const uint8_t **ptrs, const uint8_t *tok_mask, const float *tok_w_flat,
    const uint8_t *use_q4, int U, int B, const float *x, float *out
) {
    if (U <= 0) {
        std::memset(out, 0, (size_t)B * 2048 * sizeof(float));
        return;
    }
    p->U = U; p->B = B; p->out = out;
    for (int u = 0; u < U; u++) {
        p->ptrs[u] = ptrs[u];
        p->tok_mask[u] = tok_mask[u];
        p->use_q4[u] = use_q4 ? use_q4[u] : 0;
        for (int b = 0; b < CPU_MAX_B; b++) p->tok_w[u][b] = tok_w_flat[u * CPU_MAX_B + b];
    }
    for (int b = 0; b < B; b++) quantize_act_q8(x + (size_t)b * 2048, 2048, p->xq[b]);
    dispatch_pool(p, mode, 1, U * 16);
    dispatch_pool(p, mode, 2, 36);
}

extern "C" {

void *cpu_moe_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 11) n_threads = 11;
    CpuMoePool *p = new CpuMoePool();
    p->n_threads = n_threads;
    for (int t = 0; t < CPU_MAX_THREADS; t++) {
        if (t <= n_threads) {
            if (posix_memalign((void **)&p->pf_thread_out[t], 64, (size_t)CPU_MAX_PF_B * 2048 * sizeof(float)) != 0) {
                fprintf(stderr, "alloc pf_thread_out failed\n"); exit(1);
            }
        } else {
            p->pf_thread_out[t] = nullptr;
        }
    }
    cpu_set_t set0; CPU_ZERO(&set0); CPU_SET(0, &set0);
    pthread_setaffinity_np(pthread_self(), sizeof(set0), &set0);
    for (int t = 0; t < n_threads; t++) {
        WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
        wa->pool = p; wa->core_id = t + 1; wa->tid = t + 1;
        pthread_create(&p->threads[t], nullptr, cpu_worker_main, wa);
    }
    return (void *)p;
}

void cpu_moe_pool_destroy(void *handle) {
    CpuMoePool *p = (CpuMoePool *)handle;
    if (!p) return;
    p->stop.store(1, std::memory_order_release);
    for (int t = 0; t < p->n_threads; t++) pthread_join(p->threads[t], nullptr);
    for (int t = 0; t < CPU_MAX_THREADS; t++) if (p->pf_thread_out[t]) free(p->pf_thread_out[t]);
    cpu_set_t all_set; CPU_ZERO(&all_set);
    for (int c = 0; c < 24; c++) CPU_SET(c, &all_set);
    pthread_setaffinity_np(pthread_self(), sizeof(all_set), &all_set);
    delete p;
}

void cpu_moe_pool_run_prog(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, const uint8_t *use_q4, int U, int B, const float *x, float *out
) {
    run_pool_common((CpuMoePool *)handle, 1, ptrs, tok_mask, tok_w_flat, use_q4, U, B, x, out);
}

void cpu_moe_pool_run_q4(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, int U, int B, const float *x, float *out
) {
    run_pool_common((CpuMoePool *)handle, 2, ptrs, tok_mask, tok_w_flat, nullptr, U, B, x, out);
}

void cpu_moe_pool_run_prefill(
    void *handle,
    const uint8_t **ptrs, const int *offs, const int *cnts, const uint8_t *use_q4,
    int U, const int *tok_ids, const float *tok_w,
    int P, const float *x, float *out
) {
    CpuMoePool *p = (CpuMoePool *)handle;
    if (U <= 0 || P <= 0) {
        if (P > 0) std::memset(out, 0, (size_t)P * 2048 * sizeof(float));
        return;
    }
    p->pf_ptrs = ptrs; p->pf_off = offs; p->pf_cnt = cnts; p->pf_use_q4 = use_q4;
    p->pf_U = U; p->pf_tok_ids = tok_ids; p->pf_tok_w = tok_w; p->pf_B = P;
    for (int b = 0; b < P; b++) quantize_act_q8(x + (size_t)b * 2048, 2048, p->xq[b]);
    dispatch_pool(p, 6, 0, U);

    // Deterministic merge of thread-local outputs into out[P * 2048]
    const int n_tot = P * 2048;
    const int nt = p->n_threads + 1;
    std::memcpy(out, p->pf_thread_out[0], (size_t)n_tot * sizeof(float));
    for (int t = 1; t < nt; t++) {
        const float *src = p->pf_thread_out[t];
        int i = 0;
        for (; i + 8 <= n_tot; i += 8) {
            __m256 a = _mm256_loadu_ps(out + i);
            __m256 b = _mm256_loadu_ps(src + i);
            _mm256_storeu_ps(out + i, _mm256_add_ps(a, b));
        }
        for (; i < n_tot; i++) out[i] += src[i];
    }
}

void cpu_moe_pool_pread_batch(
    void *handle, int fd, uint8_t **dsts, const uint64_t *offs, const size_t *lens, int n
) {
    if (n <= 0) return;
    CpuMoePool *p = (CpuMoePool *)handle;
    p->pread_fd = fd; p->pread_dsts = dsts; p->pread_offs = offs; p->pread_lens = lens; p->pread_n = n;
    dispatch_pool(p, 7, 0, n);
}

void cpu_repack_soa_to_prog_parallel(void *handle, const uint8_t *src_soa, uint8_t *dst_prog, int n_experts) {
    CpuMoePool *p = (CpuMoePool *)handle;
    p->repack_src = src_soa; p->repack_dst = dst_prog; p->repack_n = n_experts;
    dispatch_pool(p, 3, 0, n_experts);
}

void cpu_repack_prog_to_soa_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa) {
    CpuMoePool *p = (CpuMoePool *)handle;
    p->repack_src = src_prog; p->repack_dst = dst_soa; p->repack_n = 1;
    dispatch_pool(p, 4, 0, 48);
}

void cpu_repack_prog_hi4_to_soa_q4_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa_q4) {
    CpuMoePool *p = (CpuMoePool *)handle;
    p->repack_src = src_prog; p->repack_dst = dst_soa_q4; p->repack_n = 1;
    dispatch_pool(p, 5, 0, 48);
}

void cpu_repack_soa_to_blockq4(const uint8_t *src_soa, uint8_t *dst_blockq4) {
    auto pack_mat = [](const uint8_t *q4, const uint16_t *sc, BlockQ4 *out, int N) {
        for (int i = 0; i < N; i++) {
            std::memcpy(out[i].q4, q4 + (size_t)i * 16, 16);
            out[i].sc = sc[i];
        }
    };
    pack_mat(src_soa + INT4_GU_Q4_OFF, (const uint16_t *)(src_soa + INT4_GU_SC_OFF), (BlockQ4 *)dst_blockq4, 1024 * 64);
    pack_mat(src_soa + INT4_DN_Q4_OFF, (const uint16_t *)(src_soa + INT4_DN_SC_OFF), (BlockQ4 *)(dst_blockq4 + FQ4_GU_BYTES), 2048 * 16);
}

void cpu_repack_blockq4_to_soa(const uint8_t *src_blockq4, uint8_t *dst_soa) {
    auto unpack_mat = [](const BlockQ4 *in, uint8_t *q4, uint16_t *sc, int N) {
        for (int i = 0; i < N; i++) {
            std::memcpy(q4 + (size_t)i * 16, in[i].q4, 16);
            sc[i] = in[i].sc;
        }
    };
    unpack_mat((const BlockQ4 *)src_blockq4, dst_soa + INT4_GU_Q4_OFF, (uint16_t *)(dst_soa + INT4_GU_SC_OFF), 1024 * 64);
    unpack_mat((const BlockQ4 *)(src_blockq4 + FQ4_GU_BYTES), dst_soa + INT4_DN_Q4_OFF, (uint16_t *)(dst_soa + INT4_DN_SC_OFF), 2048 * 16);
}

void cpu_quantize_prog_to_q2(const uint8_t *src_prog, uint8_t *dst_q2) {
    auto quant_mat = [](const BlockQ4 *hi4, const uint32_t *lo1, BlockQ2 *out, int N) {
        for (int i = 0; i < N; i++) {
            float wsc = _cvtsh_ss(hi4[i].sc);
            uint32_t l1 = lo1[i];
            const uint8_t *h4 = hi4[i].q4;
            float w[32];
            float wmin = 1e30f, wmax = -1e30f;
            for (int k = 0; k < 16; k++) {
                int j0 = k * 2, j1 = k * 2 + 1;
                int u0 = ((h4[k] & 0x0F) << 1) | ((l1 >> j0) & 1u);
                int u1 = ((h4[k] >> 4)   << 1) | ((l1 >> j1) & 1u);
                float v0 = wsc * (float)(u0 - 15);
                float v1 = wsc * (float)(u1 - 15);
                w[j0] = v0; w[j1] = v1;
                if (v0 < wmin) wmin = v0; if (v0 > wmax) wmax = v0;
                if (v1 < wmin) wmin = v1; if (v1 > wmax) wmax = v1;
            }
            float sc = (wmax - wmin) * (1.0f / 3.0f);
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            uint8_t q[32];
            for (int j = 0; j < 32; j++) {
                int qi = (int)std::lrintf((w[j] - wmin) * inv);
                if (qi < 0) qi = 0;
                if (qi > 3) qi = 3;
                q[j] = (uint8_t)qi;
            }
            for (int j = 0; j < 8; j++) {
                out[i].q2[j] = (uint8_t)(q[j] | (q[j + 8] << 2) | (q[j + 16] << 4) | (q[j + 24] << 6));
            }
            out[i].sc = _cvtss_sh(sc, _MM_FROUND_TO_NEAREST_INT);
            out[i].mn = _cvtss_sh(wmin, _MM_FROUND_TO_NEAREST_INT);
        }
    };
    quant_mat((const BlockQ4 *)(src_prog + PROG_GU_HI4_OFF), (const uint32_t *)(src_prog + PROG_GU_LO1_OFF),
              (BlockQ2 *)dst_q2, 1024 * 64);
    quant_mat((const BlockQ4 *)(src_prog + PROG_DN_HI4_OFF), (const uint32_t *)(src_prog + PROG_DN_LO1_OFF),
              (BlockQ2 *)(dst_q2 + Q2_GU_BYTES), 2048 * 16);
}

void cpu_quantize_prog_to_q1(const uint8_t *src_prog, uint8_t *dst_q1) {
    auto quant_mat = [](const BlockQ4 *hi4, const uint32_t *lo1, BlockQ1 *out, int N) {
        for (int i = 0; i < N; i++) {
            float wsc = _cvtsh_ss(hi4[i].sc);
            uint32_t l1 = lo1[i];
            const uint8_t *h4 = hi4[i].q4;
            float w[32];
            float sum = 0.0f;
            for (int k = 0; k < 16; k++) {
                int j0 = k * 2, j1 = k * 2 + 1;
                int u0 = ((h4[k] & 0x0F) << 1) | ((l1 >> j0) & 1u);
                int u1 = ((h4[k] >> 4)   << 1) | ((l1 >> j1) & 1u);
                w[j0] = wsc * (float)(u0 - 15);
                w[j1] = wsc * (float)(u1 - 15);
                sum += w[j0] + w[j1];
            }
            float mean = sum * (1.0f / 32.0f);
            float lo_sum = 0.0f, hi_sum = 0.0f;
            int lo_cnt = 0, hi_cnt = 0;
            uint32_t bits = 0;
            for (int j = 0; j < 32; j++) {
                if (w[j] >= mean) { bits |= (1u << j); hi_sum += w[j]; hi_cnt++; }
                else              { lo_sum += w[j]; lo_cnt++; }
            }
            float lo_m = (lo_cnt > 0) ? (lo_sum / (float)lo_cnt) : mean;
            float hi_m = (hi_cnt > 0) ? (hi_sum / (float)hi_cnt) : mean;
            std::memcpy(out[i].q1, &bits, 4);
            out[i].sc = _cvtss_sh(hi_m - lo_m, _MM_FROUND_TO_NEAREST_INT);
            out[i].mn = _cvtss_sh(lo_m, _MM_FROUND_TO_NEAREST_INT);
        }
    };
    quant_mat((const BlockQ4 *)(src_prog + PROG_GU_HI4_OFF), (const uint32_t *)(src_prog + PROG_GU_LO1_OFF),
              (BlockQ1 *)dst_q1, 1024 * 64);
    quant_mat((const BlockQ4 *)(src_prog + PROG_DN_HI4_OFF), (const uint32_t *)(src_prog + PROG_DN_LO1_OFF),
              (BlockQ1 *)(dst_q1 + Q1_GU_BYTES), 2048 * 16);
}

/* ============================================================================
 * Async NVMe Prefetch Ring (Phase 2B: Background POSIX pread pool on HT cores)
 * ============================================================================ */

static inline uint64_t pf_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static constexpr int PF_STATE_FREE      = 0;
static constexpr int PF_STATE_QUEUED    = 1;
static constexpr int PF_STATE_IN_FLIGHT = 2;
static constexpr int PF_STATE_READY     = 3;

struct PfSlot {
    std::atomic<int> state{PF_STATE_FREE};
    int layer{-1};
    int expert{-1};
    int is_plane_a{0};
    uint64_t stamp{0};
    uint64_t pin_gen{0};
};

struct NvmePrefetchRing {
    int fd{-1};
    int cap{0};
    int n_threads{0};
    int plane_a_only{0};
    size_t slot_stride{INT5_EXP_BYTES};
    uint8_t *buf{nullptr};
    PfSlot *slots{nullptr};
    int16_t lookup[48][256];

    // Circular job queue of slot indices
    int *q_slots{nullptr};
    int q_cap{0};
    int q_head{0};
    int q_tail{0};
    uint64_t clock_stamp{1};
    uint64_t cur_pin_gen{1};

    // Shared simulated SSD bandwidth token bucket (100% honest fg + bg contention)
    double sim_bw_gbps{0.0};
    double sim_lat_us{0.0};
    std::atomic<uint64_t> bus_free_ns{0};

    pthread_mutex_t mu;
    pthread_cond_t cv;
    std::atomic<int> stop{0};
    pthread_t threads[8];
};

static void pf_pace_bus(NvmePrefetchRing *r, uint64_t bytes, uint64_t t0_ns) {
    if (r->sim_bw_gbps <= 0.0) return;
    uint64_t dur_ns = (uint64_t)(r->sim_lat_us * 1e3 + (double)bytes / r->sim_bw_gbps);
    uint64_t prev = r->bus_free_ns.load(std::memory_order_relaxed);
    uint64_t start_ns, end_ns;
    do {
        start_ns = (t0_ns > prev) ? t0_ns : prev;
        end_ns = start_ns + dur_ns;
    } while (!r->bus_free_ns.compare_exchange_weak(prev, end_ns, std::memory_order_acq_rel));
    while (pf_now_ns() < end_ns) {
        if (r->stop.load(std::memory_order_relaxed)) break;
        _mm_pause();
    }
}

struct PfWorkerArg { NvmePrefetchRing *ring; int core_id; };

static void *pf_worker_main(void *arg) {
    PfWorkerArg *wa = (PfWorkerArg *)arg;
    NvmePrefetchRing *r = wa->ring;
    int core_id = wa->core_id;
    free(wa);
    if (core_id >= 0) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(core_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    while (true) {
        pthread_mutex_lock(&r->mu);
        while (r->q_head == r->q_tail && !r->stop.load(std::memory_order_relaxed)) {
            pthread_cond_wait(&r->cv, &r->mu);
        }
        if (r->stop.load(std::memory_order_relaxed)) {
            pthread_mutex_unlock(&r->mu);
            break;
        }
        int s = r->q_slots[r->q_head];
        r->q_head = (r->q_head + 1) % r->q_cap;
        int expected = PF_STATE_QUEUED;
        if (!r->slots[s].state.compare_exchange_strong(expected, PF_STATE_IN_FLIGHT, std::memory_order_acq_rel)) {
            pthread_mutex_unlock(&r->mu);
            continue;
        }
        int l = r->slots[s].layer;
        int e = r->slots[s].expert;
        size_t want = r->slots[s].is_plane_a ? (size_t)PROG_GU_LO1_OFF : INT5_EXP_BYTES;
        pthread_mutex_unlock(&r->mu);

        uint8_t *dst = r->buf + (size_t)s * r->slot_stride;
        uint64_t off = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)INT5_EXP_BYTES;
        uint64_t t0 = pf_now_ns();
        size_t got = 0;
        while (got < want) {
            ssize_t nr = pread(r->fd, dst + got, want - got, (off_t)(off + got));
            if (nr <= 0) break;
            got += (size_t)nr;
        }
        pf_pace_bus(r, (uint64_t)want, t0);
        r->slots[s].state.store(PF_STATE_READY, std::memory_order_release);
    }
    return nullptr;
}

void *nvme_pf_create(int fd, int n_slots, int n_threads, int plane_a_only) {
    if (n_slots < 16) n_slots = 16;
    if (n_slots > 512) n_slots = 512;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 6) n_threads = 6;
    NvmePrefetchRing *r = new NvmePrefetchRing();
    r->fd = fd;
    r->cap = n_slots;
    r->n_threads = n_threads;
    r->plane_a_only = plane_a_only ? 1 : 0;
    r->slot_stride = r->plane_a_only ? (size_t)PROG_GU_LO1_OFF : INT5_EXP_BYTES;
    if (posix_memalign((void **)&r->buf, 64, (size_t)r->cap * r->slot_stride) != 0) {
        fprintf(stderr, "nvme_pf_create: alloc failed\n");
        delete r;
        return nullptr;
    }
    r->slots = new PfSlot[r->cap];
    for (int l = 0; l < 48; l++)
        for (int e = 0; e < 256; e++) r->lookup[l][e] = -1;
    r->q_cap = r->cap * 2 + 16;
    r->q_slots = (int *)malloc((size_t)r->q_cap * sizeof(int));
    pthread_mutex_init(&r->mu, nullptr);
    pthread_cond_init(&r->cv, nullptr);
    for (int t = 0; t < r->n_threads; t++) {
        PfWorkerArg *wa = (PfWorkerArg *)malloc(sizeof(PfWorkerArg));
        wa->ring = r;
        wa->core_id = 12 + t; // Pin to SMT sibling cores 12..17 (zero contention with AVX2 cores 0..11!)
        pthread_create(&r->threads[t], nullptr, pf_worker_main, wa);
    }
    return (void *)r;
}

void nvme_pf_set_sim(void *handle, double bw_gbps, double lat_us) {
    if (!handle) return;
    NvmePrefetchRing *r = (NvmePrefetchRing *)handle;
    r->sim_bw_gbps = bw_gbps;
    r->sim_lat_us = lat_us;
}

void nvme_pf_begin_layer(void *handle) {
    if (!handle) return;
    NvmePrefetchRing *r = (NvmePrefetchRing *)handle;
    r->cur_pin_gen++;
}

void nvme_pf_submit_batch(void *handle, const int *layers, const int *eids, int n) {
    if (!handle || n <= 0) return;
    NvmePrefetchRing *r = (NvmePrefetchRing *)handle;
    pthread_mutex_lock(&r->mu);
    // Drop stale unstarted QUEUED items from previous step so fresh predictions take priority!
    while (r->q_head != r->q_tail) {
        int qs = r->q_slots[r->q_head];
        r->q_head = (r->q_head + 1) % r->q_cap;
        int exp_q = PF_STATE_QUEUED;
        if (r->slots[qs].state.compare_exchange_strong(exp_q, PF_STATE_FREE, std::memory_order_acq_rel)) {
            int ql = r->slots[qs].layer, qe = r->slots[qs].expert;
            if (ql >= 0 && qe >= 0 && r->lookup[ql][qe] == qs) r->lookup[ql][qe] = -1;
            r->slots[qs].layer = -1; r->slots[qs].expert = -1;
        }
    }

    int submitted = 0;
    for (int i = 0; i < n; i++) {
        int l = layers[i], e = eids[i];
        if (l < 0 || l >= 48 || e < 0 || e >= 256) continue;
        int cur = r->lookup[l][e];
        if (cur >= 0) {
            r->slots[cur].stamp = ++r->clock_stamp;
            continue;
        }
        // Pick a FREE slot, or oldest unpinned READY slot (never evict IN_FLIGHT or pinned!)
        int pick = -1;
        uint64_t best_stamp = UINT64_MAX;
        for (int s = 0; s < r->cap; s++) {
            int st = r->slots[s].state.load(std::memory_order_acquire);
            if (st == PF_STATE_FREE) { pick = s; break; }
            if (st == PF_STATE_READY && r->slots[s].pin_gen != r->cur_pin_gen && r->slots[s].stamp < best_stamp) {
                best_stamp = r->slots[s].stamp;
                pick = s;
            }
        }
        if (pick < 0) break;
        if (r->slots[pick].layer >= 0 && r->slots[pick].expert >= 0) {
            r->lookup[r->slots[pick].layer][r->slots[pick].expert] = -1;
        }
        r->slots[pick].layer = l;
        r->slots[pick].expert = e;
        r->slots[pick].is_plane_a = r->plane_a_only;
        r->slots[pick].stamp = ++r->clock_stamp;
        r->slots[pick].state.store(PF_STATE_QUEUED, std::memory_order_release);
        r->lookup[l][e] = (int16_t)pick;

        int next_tail = (r->q_tail + 1) % r->q_cap;
        if (next_tail != r->q_head) {
            r->q_slots[r->q_tail] = pick;
            r->q_tail = next_tail;
            submitted++;
        }
    }
    if (submitted > 0) pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

const uint8_t *nvme_pf_lookup_or_wait(
    void *handle, int l, int e, int need_full_int5, int *out_is_plane_a, uint64_t *out_wait_ns
) {
    if (out_wait_ns) *out_wait_ns = 0;
    if (!handle || l < 0 || l >= 48 || e < 0 || e >= 256) return nullptr;
    NvmePrefetchRing *r = (NvmePrefetchRing *)handle;
    pthread_mutex_lock(&r->mu);
    int s = r->lookup[l][e];
    if (s < 0) {
        pthread_mutex_unlock(&r->mu);
        return nullptr;
    }
    int st = r->slots[s].state.load(std::memory_order_acquire);
    if (st == PF_STATE_FREE || st == PF_STATE_QUEUED) {
        // Not started yet — let foreground parallel pread fetch it immediately instead of queuing!
        if (st == PF_STATE_QUEUED) {
            int exp_q = PF_STATE_QUEUED;
            if (r->slots[s].state.compare_exchange_strong(exp_q, PF_STATE_FREE, std::memory_order_acq_rel)) {
                r->lookup[l][e] = -1;
                r->slots[s].layer = -1; r->slots[s].expert = -1;
                pthread_mutex_unlock(&r->mu);
                return nullptr;
            }
            st = r->slots[s].state.load(std::memory_order_acquire);
        } else {
            pthread_mutex_unlock(&r->mu);
            return nullptr;
        }
    }
    if (need_full_int5 && r->slots[s].is_plane_a) {
        pthread_mutex_unlock(&r->mu);
        return nullptr;
    }
    // Pin slot so it cannot be evicted during this layer's CPU execution!
    r->slots[s].pin_gen = r->cur_pin_gen;
    r->slots[s].stamp = ++r->clock_stamp;
    int is_pa = r->slots[s].is_plane_a;
    pthread_mutex_unlock(&r->mu);

    if (st == PF_STATE_IN_FLIGHT) {
        uint64_t tw0 = pf_now_ns();
        while (r->slots[s].state.load(std::memory_order_acquire) != PF_STATE_READY) {
            _mm_pause();
        }
        if (out_wait_ns) *out_wait_ns = pf_now_ns() - tw0;
    }
    if (out_is_plane_a) *out_is_plane_a = is_pa;
    return r->buf + (size_t)s * r->slot_stride;
}

void nvme_pf_pace_fg(void *handle, uint64_t bytes, uint64_t t0_ns) {
    if (!handle) return;
    pf_pace_bus((NvmePrefetchRing *)handle, bytes, t0_ns);
}

void nvme_pf_destroy(void *handle) {
    if (!handle) return;
    NvmePrefetchRing *r = (NvmePrefetchRing *)handle;
    pthread_mutex_lock(&r->mu);
    r->stop.store(1, std::memory_order_release);
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    for (int t = 0; t < r->n_threads; t++) pthread_join(r->threads[t], nullptr);
    pthread_mutex_destroy(&r->mu);
    pthread_cond_destroy(&r->cv);
    if (r->buf) free(r->buf);
    if (r->slots) delete[] r->slots;
    if (r->q_slots) free(r->q_slots);
    delete r;
}

}  // extern "C"
