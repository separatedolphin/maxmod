/*
 * bench_cpu_moe_v2.cpp — Gate 0b (CPU-only, ZERO GPU)
 *
 * Tests:
 *   1. Thread count & pinning sweep for raw DDR4 read ceiling (12, 16, 20, 24 threads; pinned vs unpinned)
 *   2. 1-Stream Fused Row Layout + Split Gate/Up + Per-Expert Phase 2 Tiling + Template nb=1..4:
 *      - Fused Q5_0 x Q8_0 (INT5-g32, 2.0625 MiB/exp, 1-stream contiguous per row!)
 *      - Fused Q4_0 x Q8_0 (INT4-g32, 1.6875 MiB/exp, 1-stream contiguous per row!)
 *      - Hybrid INT4-gu + INT5-dn (1.8125 MiB/exp)
 *      - Fused Q3_0 x Q8_0 (INT3-g32, 1.3125 MiB/exp, 1-stream contiguous per row!)
 *   3. Exact numerical SNR of Fused Q5_0 x Q8_0 and Fused Q4_0 x Q8_0 vs FP32 INT5!
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static constexpr int MAX_B = 4;
static constexpr int MAX_U = 32;

// Disk INT5 layout
static constexpr size_t INT5_EXP_BYTES = 2162688;
static constexpr size_t INT5_GU_Q4_OFF = 0;
static constexpr size_t INT5_GU_QH_OFF = 1048576;
static constexpr size_t INT5_GU_SC_OFF = 1310720;
static constexpr size_t INT5_DN_Q4_OFF = 1441792;
static constexpr size_t INT5_DN_QH_OFF = 1966080;
static constexpr size_t INT5_DN_SC_OFF = 2097152;

// Fused 1-stream block structs (packed, zero padding!)
// Q5 block (32 weights): 16B q4 + 4B qh + 2B fp16 scale = 22B -> EXACT 2,162,688 B/expert!
struct __attribute__((packed)) BlockQ5 {
    uint8_t  q4[16];
    uint32_t qh;
    uint16_t sc;
};
static_assert(sizeof(BlockQ5) == 22, "BlockQ5 must be 22B");
static constexpr size_t FQ5_GU_BYTES = 1024ULL * 64 * 22; // 1,441,792
static constexpr size_t FQ5_DN_BYTES = 2048ULL * 16 * 22; //   720,896
static constexpr size_t FQ5_EXP_BYTES = FQ5_GU_BYTES + FQ5_DN_BYTES; // 2,162,688

// Q4 block (32 weights): 16B q4 + 2B fp16 scale = 18B -> 1,769,472 B = 1.6875 MiB/expert!
struct __attribute__((packed)) BlockQ4 {
    uint8_t  q4[16];
    uint16_t sc;
};
static_assert(sizeof(BlockQ4) == 18, "BlockQ4 must be 18B");
static constexpr size_t FQ4_GU_BYTES = 1024ULL * 64 * 18; // 1,179,648
static constexpr size_t FQ4_DN_BYTES = 2048ULL * 16 * 18; //   589,824
static constexpr size_t FQ4_EXP_BYTES = FQ4_GU_BYTES + FQ4_DN_BYTES; // 1,769,472

// Hybrid: Q4 gate_up (1,179,648) + Q5 down (720,896) = 1,900,544 B = 1.8125 MiB/expert!
static constexpr size_t HYB_EXP_BYTES = FQ4_GU_BYTES + FQ5_DN_BYTES;

// Q3 block (32 weights): 12B q3 (8B hi2 + 4B lo1) + 2B fp16 scale = 14B -> 1,376,256 B = 1.3125 MiB/expert!
struct __attribute__((packed)) BlockQ3 {
    uint8_t  hi2[8];
    uint32_t lo1;
    uint16_t sc;
};
static_assert(sizeof(BlockQ3) == 14, "BlockQ3 must be 14B");
static constexpr size_t FQ3_GU_BYTES = 1024ULL * 64 * 14;
static constexpr size_t FQ3_DN_BYTES = 2048ULL * 16 * 14;
static constexpr size_t FQ3_EXP_BYTES = FQ3_GU_BYTES + FQ3_DN_BYTES;

struct alignas(64) ActQ8 {
    int8_t q[2048];
    float sc[64];
    float sc_sum15[64];
    float sc_sum7[64];
    float sc_sum3[64];
};

static inline void quantize_act_q8(const float *x, int K, ActQ8 &out) {
    int G = K >> 5;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int g = 0; g < G; g++) {
        const float *xg = x + g * 32;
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
        out.sc_sum15[g] = 15.0f * s_sc;
        out.sc_sum7[g]  =  7.0f * s_sc;
        out.sc_sum3[g]  =  3.0f * s_sc;
    }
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

static inline __m256i unpack_u5_32(const BlockQ5 &blk) {
    __m256i nib32 = unpack_u4_32(blk.q4);
    __m256i qh_b = _mm256_set1_epi32((int)blk.qh);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bm = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128,
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128);
    __m256i hi16 = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(qh_b, shuf), bm), bm),
        _mm256_set1_epi8(16));
    return _mm256_or_si256(nib32, hi16);
}

static inline __m256i unpack_u3_32(const BlockQ3 &blk) {
    uint64_t raw64;
    std::memcpy(&raw64, blk.hi2, 8);
    __m256i v = _mm256_set1_epi64x((long long)raw64);
    const __m256i shuf2 = _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    __m256i b = _mm256_shuffle_epi8(v, shuf2);
    __m256i t0 = _mm256_and_si256(b, _mm256_set1_epi32(0x00000003));
    __m256i t1 = _mm256_and_si256(_mm256_srli_epi32(b, 2), _mm256_set1_epi32(0x00000300));
    __m256i t2 = _mm256_and_si256(_mm256_srli_epi32(b, 4), _mm256_set1_epi32(0x00030000));
    __m256i t3 = _mm256_and_si256(_mm256_srli_epi32(b, 6), _mm256_set1_epi32(0x03000000));
    __m256i hi2 = _mm256_slli_epi16(_mm256_or_si256(_mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3)), 1); // {0,2,4,6}

    __m256i lo_b = _mm256_set1_epi32((int)blk.lo1);
    const __m256i shuf1 = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bm = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128,
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128);
    __m256i lo1 = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(lo_b, shuf1), bm), bm),
        _mm256_set1_epi8(1));
    return _mm256_or_si256(hi2, lo1); // [0..6] (represents [-3..+3] + 3)
}

// Templated 1-stream fused dot products (fully unrolled over NB=1..4!)
template <int NB>
static inline void dot_q5_1stream(const BlockQ5 *row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u5_32(row[g]);
        float wsc = _cvtsh_ss(row[g].sc);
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
static inline void dot_q4_1stream(const BlockQ4 *row, int G, const ActQ8 *const *xp, float *out) {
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
            bias[b] = std::fmaf(wsc, xb->sc_sum7[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

template <int NB>
static inline void dot_q3_1stream(const BlockQ3 *row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u3_32(row[g]);
        float wsc = _cvtsh_ss(row[g].sc);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum3[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

template <typename BlkT, void (*Dot1)(const BlkT*, int, const ActQ8*const*, float*),
          void (*Dot2)(const BlkT*, int, const ActQ8*const*, float*),
          void (*Dot3)(const BlkT*, int, const ActQ8*const*, float*),
          void (*Dot4)(const BlkT*, int, const ActQ8*const*, float*)>
static inline void dot_dispatch(const BlkT *row, int G, const ActQ8 *const *xp, int nb, float *out) {
    if (nb == 1) Dot1(row, G, xp, out);
    else if (nb == 2) Dot2(row, G, xp, out);
    else if (nb == 3) Dot3(row, G, xp, out);
    else Dot4(row, G, xp, out);
}

// Pool supporting modes: 0=RAW, 1=FQ5, 2=FQ4, 3=HYB(Q4gu+Q5dn), 4=FQ3
struct PoolV2 {
    int n_workers;
    pthread_t threads[24];
    std::atomic<int> stop{0};
    std::atomic<uint64_t> gen{0};
    std::atomic<int> mode{0};
    std::atomic<int> phase{0};
    std::atomic<int> next_tile{0};
    std::atomic<int> total_tiles{0};
    std::atomic<int> done{0};

    const uint8_t *ptrs[MAX_U];
    uint8_t tok_mask[MAX_U];
    float tok_w[MAX_U][MAX_B];
    int U, B;
    float *out;
    alignas(64) ActQ8 xq[MAX_B];
    alignas(64) ActQ8 hq[MAX_U][MAX_B];
    alignas(64) float g_buf[MAX_U][MAX_B][512]; // temporary gate before up
    alignas(64) float h_buf[MAX_U][MAX_B][512];
    // Per-thread output accumulator for 100% sequential per-expert Phase 2!
    alignas(64) float thr_out[24][MAX_B][2048];

    const uint8_t *raw_buf;
    size_t raw_bytes;
    alignas(64) double raw_sink[24];
};

static void run_raw(PoolV2 *p, int tid) {
    int tot = p->n_workers + 1;
    int id = (tid < 0) ? p->n_workers : tid;
    size_t chunk = (p->raw_bytes / tot) & ~63ULL;
    const uint8_t *ptr = p->raw_buf + id * chunk;
    size_t n_vecs = chunk / 32;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    for (size_t i = 0; i + 3 < n_vecs; i += 4) {
        s0 = _mm256_xor_si256(s0, _mm256_load_si256((const __m256i *)(ptr + (i + 0) * 32)));
        s1 = _mm256_xor_si256(s1, _mm256_load_si256((const __m256i *)(ptr + (i + 1) * 32)));
        s2 = _mm256_xor_si256(s2, _mm256_load_si256((const __m256i *)(ptr + (i + 2) * 32)));
        s3 = _mm256_xor_si256(s3, _mm256_load_si256((const __m256i *)(ptr + (i + 3) * 32)));
    }
    __m256i s = _mm256_xor_si256(_mm256_xor_si256(s0, s1), _mm256_xor_si256(s2, s3));
    p->raw_sink[id] = (double)_mm256_extract_epi64(s, 0);
}

// Phase 1: Pure 1-stream sequential scan! Tile = 16 rows of gate OR 16 rows of up (64 tiles/expert)!
// Actually: 32 tiles of gate (r=0..511), then 32 tiles of up (r=512..1023) -> each tile reads 1 contiguous 22 KiB chunk!
static void run_p1_worker(PoolV2 *p, int mode) {
    int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int u = t >> 5;
        int r0 = (t & 31) << 4;
        uint8_t mask = p->tok_mask[u];
        int active_b[MAX_B];
        const ActQ8 *xp[MAX_B];
        int nb = 0;
        for (int b = 0; b < p->B; b++) {
            if (mask & (1u << b)) { active_b[nb] = b; xp[nb] = &p->xq[b]; nb++; }
        }
        if (nb == 0) continue;

        const uint8_t *base = p->ptrs[u];
        // Read 16 sequential gate rows FIRST (1 contiguous stream!)
        float gtmp[16][MAX_B];
        for (int k = 0; k < 16; k++) {
            int r = r0 + k;
            if (mode == 1) {
                const BlockQ5 *row = (const BlockQ5 *)base + (size_t)r * 64;
                dot_dispatch<BlockQ5, dot_q5_1stream<1>, dot_q5_1stream<2>, dot_q5_1stream<3>, dot_q5_1stream<4>>(row, 64, xp, nb, gtmp[k]);
            } else if (mode == 2 || mode == 3) {
                const BlockQ4 *row = (const BlockQ4 *)base + (size_t)r * 64;
                dot_dispatch<BlockQ4, dot_q4_1stream<1>, dot_q4_1stream<2>, dot_q4_1stream<3>, dot_q4_1stream<4>>(row, 64, xp, nb, gtmp[k]);
            } else {
                const BlockQ3 *row = (const BlockQ3 *)base + (size_t)r * 64;
                dot_dispatch<BlockQ3, dot_q3_1stream<1>, dot_q3_1stream<2>, dot_q3_1stream<3>, dot_q3_1stream<4>>(row, 64, xp, nb, gtmp[k]);
            }
        }
        // Read 16 sequential up rows SECOND (1 contiguous stream!) and fuse SiLU*up!
        for (int k = 0; k < 16; k++) {
            int ur = r0 + k + 512;
            float uv[MAX_B];
            if (mode == 1) {
                const BlockQ5 *row = (const BlockQ5 *)base + (size_t)ur * 64;
                dot_dispatch<BlockQ5, dot_q5_1stream<1>, dot_q5_1stream<2>, dot_q5_1stream<3>, dot_q5_1stream<4>>(row, 64, xp, nb, uv);
            } else if (mode == 2 || mode == 3) {
                const BlockQ4 *row = (const BlockQ4 *)base + (size_t)ur * 64;
                dot_dispatch<BlockQ4, dot_q4_1stream<1>, dot_q4_1stream<2>, dot_q4_1stream<3>, dot_q4_1stream<4>>(row, 64, xp, nb, uv);
            } else {
                const BlockQ3 *row = (const BlockQ3 *)base + (size_t)ur * 64;
                dot_dispatch<BlockQ3, dot_q3_1stream<1>, dot_q3_1stream<2>, dot_q3_1stream<3>, dot_q3_1stream<4>>(row, 64, xp, nb, uv);
            }
            for (int i = 0; i < nb; i++) {
                p->h_buf[u][active_b[i]][r0 + k] = fast_silu(gtmp[k][i]) * uv[i];
            }
        }
    }
}

// Phase 2: Sequential per-expert tiles (32 tiles/expert = 64 rows each) accumulating into per-thread thr_out!
static void run_p2_worker(PoolV2 *p, int mode, int tid) {
    int id = (tid < 0) ? p->n_workers : tid;
    int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    int B = p->B;
    for (int b = 0; b < B; b++) std::memset(p->thr_out[id][b], 0, 2048 * sizeof(float));

    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int u = t >> 5;
        int r0 = (t & 31) << 6; // 64 contiguous rows of 1 single expert!
        uint8_t mask = p->tok_mask[u];
        int active_b[MAX_B];
        const ActQ8 *hp[MAX_B];
        float ws[MAX_B];
        int nb = 0;
        for (int b = 0; b < B; b++) {
            if (mask & (1u << b)) { active_b[nb] = b; hp[nb] = &p->hq[u][b]; ws[nb] = p->tok_w[u][b]; nb++; }
        }
        if (nb == 0) continue;
        const uint8_t *base = p->ptrs[u];
        for (int r = r0; r < r0 + 64; r++) {
            float dv[MAX_B];
            if (mode == 1) {
                const BlockQ5 *row = (const BlockQ5 *)(base + FQ5_GU_BYTES) + (size_t)r * 16;
                dot_dispatch<BlockQ5, dot_q5_1stream<1>, dot_q5_1stream<2>, dot_q5_1stream<3>, dot_q5_1stream<4>>(row, 16, hp, nb, dv);
            } else if (mode == 2) {
                const BlockQ4 *row = (const BlockQ4 *)(base + FQ4_GU_BYTES) + (size_t)r * 16;
                dot_dispatch<BlockQ4, dot_q4_1stream<1>, dot_q4_1stream<2>, dot_q4_1stream<3>, dot_q4_1stream<4>>(row, 16, hp, nb, dv);
            } else if (mode == 3) {
                const BlockQ5 *row = (const BlockQ5 *)(base + FQ4_GU_BYTES) + (size_t)r * 16;
                dot_dispatch<BlockQ5, dot_q5_1stream<1>, dot_q5_1stream<2>, dot_q5_1stream<3>, dot_q5_1stream<4>>(row, 16, hp, nb, dv);
            } else {
                const BlockQ3 *row = (const BlockQ3 *)(base + FQ3_GU_BYTES) + (size_t)r * 16;
                dot_dispatch<BlockQ3, dot_q3_1stream<1>, dot_q3_1stream<2>, dot_q3_1stream<3>, dot_q3_1stream<4>>(row, 16, hp, nb, dv);
            }
            for (int i = 0; i < nb; i++) p->thr_out[id][active_b[i]][r] += dv[i] * ws[i];
        }
    }
}

struct WArg { PoolV2 *p; int tid; int pin_core; };
static void *worker_v2(void *arg) {
    WArg *wa = (WArg *)arg;
    PoolV2 *p = wa->p; int tid = wa->tid; int pin_core = wa->pin_core;
    free(wa);
    if (pin_core >= 0) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(pin_core, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    uint64_t seen = 0;
    int idle = 0;
    while (!p->stop.load(std::memory_order_relaxed)) {
        uint64_t g = p->gen.load(std::memory_order_acquire);
        if (g == seen) {
            if (++idle < 20000) _mm_pause(); else sched_yield();
            continue;
        }
        seen = g; idle = 0;
        int m = p->mode.load(std::memory_order_relaxed);
        int ph = p->phase.load(std::memory_order_relaxed);
        if (m == 0) run_raw(p, tid);
        else if (ph == 1) run_p1_worker(p, m);
        else run_p2_worker(p, m, tid);
        p->done.fetch_add(1, std::memory_order_release);
    }
    return nullptr;
}

static PoolV2 *create_pool_v2(int n_total_threads, bool pin) {
    PoolV2 *p = new PoolV2();
    p->n_workers = n_total_threads - 1;
    cpu_set_t all_set;
    CPU_ZERO(&all_set);
    for (int c = 0; c < 24; c++) CPU_SET(c, &all_set);
    if (pin) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(0, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    } else {
        pthread_setaffinity_np(pthread_self(), sizeof(all_set), &all_set);
    }
    for (int t = 0; t < p->n_workers; t++) {
        WArg *wa = (WArg *)malloc(sizeof(WArg));
        wa->p = p; wa->tid = t;
        wa->pin_core = pin ? ((t + 1) % 24) : -1;
        pthread_create(&p->threads[t], nullptr, worker_v2, wa);
    }
    return p;
}

static void destroy_pool_v2(PoolV2 *p) {
    p->stop.store(1, std::memory_order_release);
    for (int t = 0; t < p->n_workers; t++) pthread_join(p->threads[t], nullptr);
    cpu_set_t all_set;
    CPU_ZERO(&all_set);
    for (int c = 0; c < 24; c++) CPU_SET(c, &all_set);
    pthread_setaffinity_np(pthread_self(), sizeof(all_set), &all_set);
    delete p;
}

static void dispatch_v2(PoolV2 *p, int mode, int phase, int n_tiles) {
    p->mode.store(mode, std::memory_order_relaxed);
    p->phase.store(phase, std::memory_order_relaxed);
    p->next_tile.store(0, std::memory_order_relaxed);
    p->total_tiles.store(n_tiles, std::memory_order_relaxed);
    p->done.store(0, std::memory_order_relaxed);
    p->gen.fetch_add(1, std::memory_order_release);
    if (mode == 0) run_raw(p, -1);
    else if (phase == 1) run_p1_worker(p, mode);
    else run_p2_worker(p, mode, -1);
    while (p->done.load(std::memory_order_acquire) < p->n_workers) _mm_pause();
}

static void run_moe_v2(PoolV2 *p, int mode, const uint8_t **ptrs, const uint8_t *mask, const float *wf, int U, int B, const float *x, float *out) {
    p->U = U; p->B = B; p->out = out;
    for (int u = 0; u < U; u++) {
        p->ptrs[u] = ptrs[u]; p->tok_mask[u] = mask[u];
        for (int b = 0; b < MAX_B; b++) p->tok_w[u][b] = wf[u * MAX_B + b];
    }
    for (int b = 0; b < B; b++) quantize_act_q8(x + b * 2048, 2048, p->xq[b]);
    dispatch_v2(p, mode, 1, U * 32);
    for (int u = 0; u < U; u++) {
        for (int b = 0; b < B; b++) {
            if (mask[u] & (1u << b)) quantize_act_q8(p->h_buf[u][b], 512, p->hq[u][b]);
        }
    }
    dispatch_v2(p, mode, 2, U * 32);
    // Fast AVX2 sum across (n_workers + 1) thread accumulators (2048 floats = 8 KiB per thread -> ~2 us!)
    int nt = p->n_workers + 1;
    for (int b = 0; b < B; b++) {
        float *dst = out + (size_t)b * 2048;
        for (int i = 0; i < 2048; i += 8) {
            __m256 s = _mm256_load_ps(p->thr_out[0][b] + i);
            for (int t = 1; t < nt; t++) s = _mm256_add_ps(s, _mm256_load_ps(p->thr_out[t][b] + i));
            _mm256_storeu_ps(dst + i, s);
        }
    }
}

static void pack_fused_all(const uint8_t *src, uint8_t *fq5, uint8_t *fq4, uint8_t *hyb, uint8_t *fq3) {
    auto pack_q5 = [](const uint8_t *q4, const uint32_t *qh, const uint16_t *sc, BlockQ5 *dst, int N) {
        for (int i = 0; i < N; i++) {
            std::memcpy(dst[i].q4, q4 + (size_t)i * 16, 16);
            dst[i].qh = qh[i];
            dst[i].sc = sc[i];
        }
    };
    // Requantize INT5 [-15..+15] -> INT4 [-7..+7] (div by 2 with round, scale * 2) & INT3 [-3..+3] (div by 5, scale * 5)
    auto pack_q4 = [](const uint8_t *q4, const uint32_t *qh, const uint16_t *sc, BlockQ4 *dst, int N) {
        for (int i = 0; i < N; i++) {
            const uint8_t *q4g = q4 + (size_t)i * 16;
            uint32_t qhg = qh[i];
            float fsc = _cvtsh_ss(sc[i]) * (15.0f / 7.0f);
            dst[i].sc = _cvtss_sh(fsc, _MM_FROUND_TO_NEAREST_INT);
            for (int k = 0; k < 16; k++) {
                int j0 = k * 2, j1 = k * 2 + 1;
                int v0 = (int)((q4g[k] & 0x0F) | (((qhg >> j0) & 1u) << 4)) - 15;
                int v1 = (int)((q4g[k] >> 4)   | (((qhg >> j1) & 1u) << 4)) - 15;
                int r0 = (int)std::lrintf((float)v0 * (7.0f / 15.0f));
                int r1 = (int)std::lrintf((float)v1 * (7.0f / 15.0f));
                if (r0 < -7) r0 = -7; if (r0 > 7) r0 = 7;
                if (r1 < -7) r1 = -7; if (r1 > 7) r1 = 7;
                dst[i].q4[k] = (uint8_t)((r0 + 7) | ((r1 + 7) << 4));
            }
        }
    };
    auto pack_q3 = [](const uint8_t *q4, const uint32_t *qh, const uint16_t *sc, BlockQ3 *dst, int N) {
        for (int i = 0; i < N; i++) {
            const uint8_t *q4g = q4 + (size_t)i * 16;
            uint32_t qhg = qh[i];
            float fsc = _cvtsh_ss(sc[i]) * (15.0f / 3.0f);
            dst[i].sc = _cvtss_sh(fsc, _MM_FROUND_TO_NEAREST_INT);
            uint32_t lo1 = 0;
            for (int b = 0; b < 8; b++) {
                uint8_t h2 = 0;
                for (int k = 0; k < 4; k++) {
                    int j = b * 4 + k;
                    uint8_t nib = (j & 1) ? (q4g[j >> 1] >> 4) : (q4g[j >> 1] & 0x0F);
                    int v = (int)(nib | (((qhg >> j) & 1u) << 4)) - 15;
                    int r = (int)std::lrintf((float)v * (3.0f / 15.0f));
                    if (r < -3) r = -3; if (r > 3) r = 3;
                    int u = r + 3; // [0..6]
                    h2 |= ((u >> 1) & 3) << (k * 2);
                    lo1 |= ((uint32_t)(u & 1) << j);
                }
                dst[i].hi2[b] = h2;
            }
            dst[i].lo1 = lo1;
        }
    };
    const uint8_t  *gu_q4 = src + INT5_GU_Q4_OFF;
    const uint32_t *gu_qh = (const uint32_t *)(src + INT5_GU_QH_OFF);
    const uint16_t *gu_sc = (const uint16_t *)(src + INT5_GU_SC_OFF);
    const uint8_t  *dn_q4 = src + INT5_DN_Q4_OFF;
    const uint32_t *dn_qh = (const uint32_t *)(src + INT5_DN_QH_OFF);
    const uint16_t *dn_sc = (const uint16_t *)(src + INT5_DN_SC_OFF);

    pack_q5(gu_q4, gu_qh, gu_sc, (BlockQ5 *)fq5, 1024 * 64);
    pack_q5(dn_q4, dn_qh, dn_sc, (BlockQ5 *)(fq5 + FQ5_GU_BYTES), 2048 * 16);

    pack_q4(gu_q4, gu_qh, gu_sc, (BlockQ4 *)fq4, 1024 * 64);
    pack_q4(dn_q4, dn_qh, dn_sc, (BlockQ4 *)(fq4 + FQ4_GU_BYTES), 2048 * 16);

    std::memcpy(hyb, fq4, FQ4_GU_BYTES);
    std::memcpy(hyb + FQ4_GU_BYTES, fq5 + FQ5_GU_BYTES, FQ5_DN_BYTES);

    pack_q3(gu_q4, gu_qh, gu_sc, (BlockQ3 *)fq3, 1024 * 64);
    pack_q3(dn_q4, dn_qh, dn_sc, (BlockQ3 *)(fq3 + FQ3_GU_BYTES), 2048 * 16);
}

int main() {
    printf("=== Gate 0b: Fused 1-Stream AVX2 Q5/Q4/Hybrid/Q3 + Thread Sweep ===\n");
    const int N_EXP = 256;
    uint8_t *raw_i5 = nullptr, *fq5 = nullptr, *fq4 = nullptr, *hyb = nullptr, *fq3 = nullptr;
    posix_memalign((void **)&raw_i5, 64, (size_t)N_EXP * INT5_EXP_BYTES);
    posix_memalign((void **)&fq5, 64, (size_t)N_EXP * FQ5_EXP_BYTES);
    posix_memalign((void **)&fq4, 64, (size_t)N_EXP * FQ4_EXP_BYTES);
    posix_memalign((void **)&hyb, 64, (size_t)N_EXP * HYB_EXP_BYTES);
    posix_memalign((void **)&fq3, 64, (size_t)N_EXP * FQ3_EXP_BYTES);

    int fd = open("/media/ruti/Expansion/models/maxmod_5gb/experts_int5_g32.bin", O_RDONLY);
    size_t want = (size_t)N_EXP * INT5_EXP_BYTES, got = 0;
    while (got < want) { ssize_t r = read(fd, raw_i5 + got, want - got); if (r <= 0) break; got += r; }
    close(fd);
    for (int e = 0; e < N_EXP; e++) {
        pack_fused_all(raw_i5 + e * INT5_EXP_BYTES, fq5 + e * FQ5_EXP_BYTES,
                       fq4 + e * FQ4_EXP_BYTES, hyb + e * HYB_EXP_BYTES, fq3 + e * FQ3_EXP_BYTES);
    }

    // 1. Thread count sweep on raw DDR4 read ceiling
    printf("\n[Raw DDR4 Read Ceiling Sweep over 528 MiB]\n");
    int t_counts[] = {8, 12, 16, 20, 24};
    for (int tc : t_counts) {
        for (int pin = 0; pin <= 1; pin++) {
            PoolV2 *tp = create_pool_v2(tc, pin != 0);
            tp->raw_buf = fq5; tp->raw_bytes = (size_t)N_EXP * FQ5_EXP_BYTES;
            dispatch_v2(tp, 0, 1, 0);
            uint64_t t0 = now_ns();
            for (int it = 0; it < 5; it++) dispatch_v2(tp, 0, 1, 0);
            double sec = (double)(now_ns() - t0) / 1e9;
            printf("  threads=%2d pin=%d : %5.2f GB/s\n", tc, pin, (5.0 * tp->raw_bytes / 1e9) / sec);
            destroy_pool_v2(tp);
        }
    }

    // Pick best thread config (test 12 unpinned AND 16 unpinned!)
    alignas(64) float x[MAX_B * 2048], out_q5[MAX_B * 2048], out_q4[MAX_B * 2048], out_hyb[MAX_B * 2048], out_q3[MAX_B * 2048];
    srand(42);
    for (int i = 0; i < MAX_B * 2048; i++) x[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    PoolV2 *p12 = create_pool_v2(12, true);
    PoolV2 *p16 = create_pool_v2(16, false);

    // Accuracy vs FQ5
    {
        const uint8_t *p5[4], *p4[4], *ph[4], *p3[4];
        uint8_t mask[4] = {1,1,1,1};
        float wf[4 * MAX_B] = {0};
        for (int u = 0; u < 4; u++) {
            p5[u] = fq5 + u * FQ5_EXP_BYTES;
            p4[u] = fq4 + u * FQ4_EXP_BYTES;
            ph[u] = hyb + u * HYB_EXP_BYTES;
            p3[u] = fq3 + u * FQ3_EXP_BYTES;
            wf[u * MAX_B + 0] = 0.25f;
        }
        run_moe_v2(p12, 1, p5, mask, wf, 4, 1, x, out_q5);
        run_moe_v2(p12, 2, p4, mask, wf, 4, 1, x, out_q4);
        run_moe_v2(p12, 3, ph, mask, wf, 4, 1, x, out_hyb);
        run_moe_v2(p12, 4, p3, mask, wf, 4, 1, x, out_q3);
        auto snr = [&](const char *nm, const float *y) {
            double s = 0, e = 0;
            for (int i = 0; i < 2048; i++) {
                double d = y[i] - out_q5[i];
                s += (double)out_q5[i] * out_q5[i]; e += d * d;
            }
            printf("  [Accuracy vs INT5-g32] %-16s : SNR = %6.2f dB\n", nm, 10.0 * std::log10(s / (e + 1e-30)));
        };
        printf("\n");
        snr("INT4-g32", out_q4);
        snr("HYB(Q4gu+Q5dn)", out_hyb);
        snr("INT3-g32", out_q3);
    }

    auto bench = [&](PoolV2 *pl, const char *tag, int mode, const uint8_t *buf, size_t ebytes, int U, int B) {
        const uint8_t *ptrs[MAX_U];
        uint8_t mask[MAX_U];
        float wf[MAX_U * MAX_B]; std::memset(wf, 0, sizeof(wf));
        for (int u = 0; u < U; u++) {
            mask[u] = (B == 1) ? 1 : (uint8_t)((u % 2 == 0) ? 7 : 3);
            for (int b = 0; b < B; b++) wf[u * MAX_B + b] = 0.125f;
        }
        for (int l = 0; l < 40; l++) {
            for (int u = 0; u < U; u++) ptrs[u] = buf + (size_t)((l * 7 + u * 13) % N_EXP) * ebytes;
            run_moe_v2(pl, mode, ptrs, mask, wf, U, B, x, out_q5);
        }
        double best = 1e9, sum = 0;
        for (int run = 0; run < 5; run++) {
            uint64_t t0 = now_ns();
            for (int l = 0; l < 40; l++) {
                for (int u = 0; u < U; u++) ptrs[u] = buf + (size_t)((run * 41 + l * 7 + u * 13) % N_EXP) * ebytes;
                run_moe_v2(pl, mode, ptrs, mask, wf, U, B, x, out_q5);
            }
            double ms = (double)(now_ns() - t0) / 1e6;
            sum += ms; if (ms < best) best = ms;
        }
        double avg = sum / 5.0;
        double mib = 40.0 * U * (double)ebytes / (1024.0 * 1024.0);
        double gb  = 40.0 * U * (double)ebytes / 1e9;
        printf("  %-34s | U=%2d B=%d | %6.1f MiB | avg %6.2f ms (best %6.2f ms) | %5.2f GB/s (best %5.2f GB/s)\n",
               tag, U, B, mib, avg, best, gb / (avg / 1e3), gb / (best / 1e3));
    };

    printf("\n[40-Layer Cold Expert Benchmarks — 12 Threads Unpinned, 1-Stream Fused]\n");
    bench(p12, "Fused Q5xQ8 (2.06 MiB)",  1, fq5, FQ5_EXP_BYTES, 3, 1);
    bench(p12, "Fused Q5xQ8 (MTP-2 B=3)", 1, fq5, FQ5_EXP_BYTES, 6, 3);
    bench(p12, "Fused Q4xQ8 (1.69 MiB)",  2, fq4, FQ4_EXP_BYTES, 3, 1);
    bench(p12, "Fused Q4xQ8 (MTP-2 B=3)", 2, fq4, FQ4_EXP_BYTES, 6, 3);
    bench(p12, "Hybrid Q4gu+Q5dn (B=1)",  3, hyb, HYB_EXP_BYTES, 3, 1);
    bench(p12, "Hybrid Q4gu+Q5dn (B=3)",  3, hyb, HYB_EXP_BYTES, 6, 3);
    bench(p12, "Fused Q3xQ8 (1.31 MiB)",  4, fq3, FQ3_EXP_BYTES, 3, 1);
    bench(p12, "Fused Q3xQ8 (MTP-2 B=3)", 4, fq3, FQ3_EXP_BYTES, 6, 3);

    printf("\n[40-Layer Cold Expert Benchmarks — 16 Threads Unpinned, 1-Stream Fused]\n");
    bench(p16, "Fused Q5xQ8 (2.06 MiB)",  1, fq5, FQ5_EXP_BYTES, 3, 1);
    bench(p16, "Fused Q5xQ8 (MTP-2 B=3)", 1, fq5, FQ5_EXP_BYTES, 6, 3);
    bench(p16, "Fused Q4xQ8 (1.69 MiB)",  2, fq4, FQ4_EXP_BYTES, 3, 1);
    bench(p16, "Fused Q4xQ8 (MTP-2 B=3)", 2, fq4, FQ4_EXP_BYTES, 6, 3);
    bench(p16, "Hybrid Q4gu+Q5dn (B=3)",  3, hyb, HYB_EXP_BYTES, 6, 3);

    destroy_pool_v2(p12);
    destroy_pool_v2(p16);
    free(raw_i5); free(fq5); free(fq4); free(hyb); free(fq3);
    return 0;
}
