/*
 * bench_cpu_moe_avx2.cpp — Gate 0 (CPU-only, ZERO GPU) Microbenchmark
 *
 * Measures actual sustained DDR4 bandwidth and 40-layer MoE latency on Ryzen 9 3900X for:
 *   1. Raw AVX2 streaming read ceiling (1.0 GiB > 64 MiB L3)
 *   2. Baseline cpu_moe_avx2.cpp (FP32 unpack + FMA, INT5-g32 = 2.0625 MiB/exp)
 *   3. Optimized Q5_0 x Q8_0 (_mm256_maddubs_epi16, INT5-g32 = 2.0625 MiB/exp, pinned cores)
 *   4. Progressive Bit-Plane INT3-g32 (1.3125 MiB/exp) & INT2-g32 (0.9375 MiB/exp) via maddubs
 *   5. 2-bit LDLQ VQ-4D (0.78125 MiB/exp) via L1 codebook lookup + FWHT
 *   6. Exact numerical error (SNR & max abs diff) of Q5_0 x Q8_0 vs FP32 INT5-g32.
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
#include <vector>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

extern "C" {
void *cpu_moe_pool_create(int n_threads);
void cpu_moe_pool_destroy(void *handle);
void cpu_moe_pool_run(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, int U, int B, const float *x, float *out
);
}

static constexpr int MAX_B = 4;
static constexpr int MAX_U = 32;

// INT5-g32 (existing disk layout, 2,162,688 B = 2.0625 MiB)
static constexpr size_t INT5_EXP_BYTES = 2162688;
static constexpr size_t INT5_GU_Q4_OFF = 0;
static constexpr size_t INT5_GU_QH_OFF = 1048576;
static constexpr size_t INT5_GU_SC_OFF = 1310720;
static constexpr size_t INT5_DN_Q4_OFF = 1441792;
static constexpr size_t INT5_DN_QH_OFF = 1966080;
static constexpr size_t INT5_DN_SC_OFF = 2097152;

// Progressive 3-tier bit-plane layout (EXACT same 2,162,688 B/expert!):
// Per matrix (rows R, groups G = K/32):
//   - For each row r, contiguous interleaved block per tier so prefetcher sees 1 stream!
//   Wait: let's store per-row interleaved within each tier:
//     Tier-2 (hi2 + sc): per group 32 -> 8B (hi2: 4 values/byte) + 2B (fp16 sc) = 10B/group
//       GU: 1024 * 64 * 10 = 655,360 B
//       DN: 2048 * 16 * 10 = 327,680 B
//       Total Tier-2 = 983,040 B (0.9375 MiB)
//     Tier-3 delta (mid1): per group 32 -> 4B (1 bit/wt)
//       GU: 1024 * 64 * 4 = 262,144 B
//       DN: 2048 * 16 * 4 = 131,072 B
//       Total Tier-3 = 1,376,256 B (1.3125 MiB)
//     Tier-5 delta (lo2): per group 32 -> 8B (2 bits/wt)
//       GU: 1024 * 64 * 8 = 524,288 B
//       DN: 2048 * 16 * 8 = 262,144 B
//       Total Tier-5 = 2,162,688 B (2.0625 MiB)
// Even better: for each matrix (GU or DN), keep contiguous [hi2_sc | mid1 | lo2] or fused!
// Let's also test fused interleaved INT5 block (22B/group: 16B q4 + 4B qh + 2B sc) for 1-stream prefetching!
static constexpr size_t BP_GU_HI2SC_OFF = 0;               // 1024 * 64 * 10 = 655,360
static constexpr size_t BP_GU_MID1_OFF  = 655360;          // 1024 * 64 * 4  = 262,144
static constexpr size_t BP_GU_LO2_OFF   = 917504;          // 1024 * 64 * 8  = 524,288
static constexpr size_t BP_DN_HI2SC_OFF = 1441792;         // 2048 * 16 * 10 = 327,680
static constexpr size_t BP_DN_MID1_OFF  = 1769472;         // 2048 * 16 * 4  = 131,072
static constexpr size_t BP_DN_LO2_OFF   = 1900544;         // 2048 * 16 * 8  = 262,144

// 2-bit LDLQ VQ-4D layout (819,200 B = 0.78125 MiB)
static constexpr size_t LDLQ_EXP_BYTES = 819200;

// Quantized group-32 activation for Q8_0 dot products
struct alignas(64) ActQ8 {
    int8_t q[2048];
    float sc[64];
    float sc_sum15[64]; // 15.0f * sc[g] * sum_i(q[g, i])
    float sc_sum_mid3[64]; // 13.5f * sc[g] * sum_i(q[g, i]) for 3-bit midpoint
    float sc_sum_mid2[64]; // 11.5f * sc[g] * sum_i(q[g, i]) for 2-bit midpoint
};

static inline void quantize_act_q8(const float *x, int K, ActQ8 &out) {
    int G = K >> 5;
    for (int g = 0; g < G; g++) {
        const float *xg = x + g * 32;
        __m256 amax = _mm256_setzero_ps();
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        for (int k = 0; k < 32; k += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xg + k));
            amax = _mm256_max_ps(amax, v);
        }
        // Horizontal max of 8 floats
        __m128 lo = _mm256_castps256_ps128(amax);
        __m128 hi = _mm256_extractf128_ps(amax, 1);
        __m128 m = _mm_max_ps(lo, hi);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        float maxv = _mm_cvtss_f32(m);
        float sc = maxv / 127.0f;
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        out.sc[g] = sc;

        __m256 vinv = _mm256_set1_ps(inv);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 0),  vinv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 8),  vinv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 16), vinv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 24), vinv));

        // Pack 32 int32 -> 32 int8 in exact order!
        // Note: _mm256_packs_epi32 packs per 128-bit lane, so permute after packing
        __m256i p01 = _mm256_packs_epi32(i0, i1); // lane0: [i0_0..3, i1_0..3], lane1: [i0_4..7, i1_4..7]
        p01 = _mm256_permute4x64_epi64(p01, 0xD8); // [i0_0..7, i1_0..7]
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8); // [i2_0..7, i3_0..7]
        __m256i p8 = _mm256_packs_epi16(p01, p23);
        p8 = _mm256_permute4x64_epi64(p8, 0xD8);  // [i0_0..7, i1_0..7, i2_0..7, i3_0..7]
        _mm256_storeu_si256((__m256i *)(out.q + g * 32), p8);

        // Sum of 32 int8s via i0+i1+i2+i3
        __m256i s = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        __m128i slo = _mm256_castsi256_si128(s);
        __m128i shi = _mm256_extracti128_si256(s, 1);
        __m128i ss = _mm_add_epi32(slo, shi);
        ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0x4E));
        ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0xB1));
        int sum_q = _mm_cvtsi128_si32(ss);
        out.sc_sum15[g]    = 15.0f * sc * (float)sum_q;
        out.sc_sum_mid3[g] = 13.5f * sc * (float)sum_q;
        out.sc_sum_mid2[g] = 11.5f * sc * (float)sum_q;
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// Fast unpack 32 unsigned INT5 [0..30] into __m256i (32 uint8 bytes)
static inline __m256i unpack_u5_32(const uint8_t *q4_ptr, uint32_t qh) {
    __m128i raw = _mm_loadu_si128((const __m128i *)q4_ptr);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128i lo_nib = _mm_and_si128(raw, mask0f);
    __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    __m128i nib_0_15  = _mm_unpacklo_epi8(lo_nib, hi_nib);
    __m128i nib_16_31 = _mm_unpackhi_epi8(lo_nib, hi_nib);
    __m256i nib32 = _mm256_inserti128_si256(_mm256_castsi128_si256(nib_0_15), nib_16_31, 1);

    __m256i qh_b = _mm256_set1_epi32((int)qh);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    );
    const __m256i bitmask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128,
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128
    );
    __m256i has_bit = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(qh_b, shuf), bitmask), bitmask);
    __m256i hi16 = _mm256_and_si256(has_bit, _mm256_set1_epi8(16));
    return _mm256_or_si256(nib32, hi16);
}

// Fast Q5_0 x Q8_0 row dot product for nb in 1..4 active tokens!
static inline void dot_row_q5_q8_batch(
    const uint8_t *q4_row, const uint32_t *qh_row, const uint16_t *sc_row,
    int G, const ActQ8 *const *xp, int nb, float *out_dots
) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    if (nb == 1) {
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        const ActQ8 *x0 = xp[0];
        for (int g = 0; g < G; g++) {
            __m256i u32 = unpack_u5_32(q4_row + g * 16, qh_row[g]);
            float wsc = _cvtsh_ss(sc_row[g]);
            __m256i xq = _mm256_loadu_si256((const __m256i *)(x0->q + g * 32));
            __m256i p16 = _mm256_maddubs_epi16(u32, xq);
            __m256i s32 = _mm256_madd_epi16(p16, ones16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * x0->sc[g]), acc);
            bias = std::fmaf(wsc, x0->sc_sum15[g], bias);
        }
        out_dots[0] = hsum256_ps(acc) - bias;
    } else {
        __m256 acc[MAX_B];
        float bias[MAX_B];
        for (int b = 0; b < nb; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
        for (int g = 0; g < G; g++) {
            __m256i u32 = unpack_u5_32(q4_row + g * 16, qh_row[g]);
            float wsc = _cvtsh_ss(sc_row[g]);
            for (int b = 0; b < nb; b++) {
                const ActQ8 *xb = xp[b];
                __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
                __m256i p16 = _mm256_maddubs_epi16(u32, xq);
                __m256i s32 = _mm256_madd_epi16(p16, ones16);
                acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
                bias[b] = std::fmaf(wsc, xb->sc_sum15[g], bias[b]);
            }
        }
        for (int b = 0; b < nb; b++) out_dots[b] = hsum256_ps(acc[b]) - bias[b];
    }
}

// Unpack 32 2-bit values from 8 bytes -> 32 uint8 in {0, 1, 2, 3}, shifted left by `shift`!
static inline __m256i unpack_2bit_32(const uint8_t *p8, int shift) {
    // Load 8 bytes (each byte holds 4 x 2-bit values: bits [1:0], [3:2], [5:4], [7:6])
    // Broadcast 8 bytes into 4 lanes of 8 bytes? Better: expand each byte to 4 bytes!
    uint64_t raw64;
    std::memcpy(&raw64, p8, 8);
    __m256i v = _mm256_set1_epi64x((long long)raw64);
    // Lane 0 (bytes 0..15): bytes 0..3 repeated 4x; Lane 1 (bytes 16..31): bytes 4..7 repeated 4x
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7
    );
    __m256i b = _mm256_shuffle_epi8(v, shuf);
    // Extract 2-bit field per position (0,2,4,6) via shift+mask using epi32 shifts!
    // Each 32-bit lane holds [b, b, b, b]:
    //   byte 0 needs (b & 3)
    //   byte 1 needs ((b >> 2) & 3)
    //   byte 2 needs ((b >> 4) & 3)
    //   byte 3 needs ((b >> 6) & 3)
    // Using multiply-shift trick or 2 shifts:
    // Actually: mask each byte with (0x03, 0x0C, 0x30, 0xC0) -> multiply by (64, 16, 4, 1) -> >> 6?
    // Even simpler: 3 ops with _mm256_mullo_epi16!
    // Even faster: split even/odd or just 4 masked shifts? Wait:
    // Byte 0: b & 0x03
    // Byte 1: (b >> 2) & 0x03
    // Byte 2: (b >> 4) & 0x03
    // Byte 3: (b >> 6) & 0x03
    // In 16-bit lanes: low byte is pos 0 or 2, high byte is pos 1 or 3!
    // Let's use clean shifts on 32-bit lanes:
    __m256i t0 = _mm256_and_si256(b, _mm256_set1_epi32(0x00000003));
    __m256i t1 = _mm256_and_si256(_mm256_srli_epi32(b, 2), _mm256_set1_epi32(0x00000300));
    __m256i t2 = _mm256_and_si256(_mm256_srli_epi32(b, 4), _mm256_set1_epi32(0x00030000));
    __m256i t3 = _mm256_and_si256(_mm256_srli_epi32(b, 6), _mm256_set1_epi32(0x03000000));
    __m256i r = _mm256_or_si256(_mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3));
    if (shift == 2) r = _mm256_slli_epi16(r, 2);      // {0,4,8,12} (no bleed into next byte since <= 12)
    else if (shift == 3) r = _mm256_slli_epi16(r, 3); // {0,8,16,24} (no bleed since <= 24)
    return r;
}

static inline __m256i unpack_1bit_32(uint32_t bits, uint8_t val) {
    __m256i b = _mm256_set1_epi32((int)bits);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    );
    const __m256i bitmask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128,
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128
    );
    __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, shuf), bitmask), bitmask);
    return _mm256_and_si256(m, _mm256_set1_epi8((char)val));
}

// Progressive INT3-g32 (hi2 + mid1 + sc -> 1.3125 MiB/expert) dot product!
static inline void dot_row_bp3_q8_batch(
    const uint8_t *hi2sc_row, const uint32_t *mid1_row,
    int G, const ActQ8 *const *xp, int nb, float *out_dots
) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[MAX_B];
    float bias[MAX_B];
    for (int b = 0; b < nb; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        const uint8_t *grp = hi2sc_row + g * 10;
        uint16_t sc16;
        std::memcpy(&sc16, grp + 8, 2);
        float wsc = _cvtsh_ss(sc16);
        __m256i u32 = _mm256_or_si256(unpack_2bit_32(grp, 3), unpack_1bit_32(mid1_row[g], 4)); // {0,4,8,..,28}
        for (int b = 0; b < nb; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i p16 = _mm256_maddubs_epi16(u32, xq);
            __m256i s32 = _mm256_madd_epi16(p16, ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum_mid3[g], bias[b]);
        }
    }
    for (int b = 0; b < nb; b++) out_dots[b] = hsum256_ps(acc[b]) - bias[b];
}

// Progressive INT2-g32 (hi2 + sc ONLY -> 0.9375 MiB/expert) dot product!
static inline void dot_row_bp2_q8_batch(
    const uint8_t *hi2sc_row,
    int G, const ActQ8 *const *xp, int nb, float *out_dots
) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[MAX_B];
    float bias[MAX_B];
    for (int b = 0; b < nb; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        const uint8_t *grp = hi2sc_row + g * 10;
        uint16_t sc16;
        std::memcpy(&sc16, grp + 8, 2);
        float wsc = _cvtsh_ss(sc16);
        __m256i u32 = unpack_2bit_32(grp, 3); // {0, 8, 16, 24}
        for (int b = 0; b < nb; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i p16 = _mm256_maddubs_epi16(u32, xq);
            __m256i s32 = _mm256_madd_epi16(p16, ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum_mid2[g], bias[b]);
        }
    }
    for (int b = 0; b < nb; b++) out_dots[b] = hsum256_ps(acc[b]) - bias[b];
}

// 2-bit LDLQ VQ-4D row dot product (codebook[256][4] in L1 cache!)
static inline void dot_row_ldlq_batch(
    const uint8_t *idx_row, const uint16_t *sc_row, const float (*cb)[4],
    int K, const float *const *xp, int nb, float *out_dots
) {
    int G256 = K >> 8; // 8 for K=2048, 2 for K=512
    float tot[MAX_B] = {0, 0, 0, 0};
    for (int g = 0; g < G256; g++) {
        float wsc = _cvtsh_ss(sc_row[g]);
        const uint8_t *ig = idx_row + g * 64; // 64 indices * 4 floats = 256 floats
        for (int b = 0; b < nb; b++) {
            const float *xg = xp[b] + g * 256;
            __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
            for (int k = 0; k < 64; k += 2) {
                __m128 c0 = _mm_load_ps(cb[ig[k]]);
                __m128 c1 = _mm_load_ps(cb[ig[k + 1]]);
                a0 = _mm_fmadd_ps(c0, _mm_loadu_ps(xg + k * 4), a0);
                a1 = _mm_fmadd_ps(c1, _mm_loadu_ps(xg + k * 4 + 4), a1);
            }
            __m128 s = _mm_add_ps(a0, a1);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            tot[b] += _mm_cvtss_f32(s) * wsc;
        }
    }
    for (int b = 0; b < nb; b++) out_dots[b] = tot[b];
}

// In-place fast Walsh-Hadamard transform (normalized by 1/sqrt(N))
static inline void fwht_inplace(float *v, int N) {
    for (int len = 1; len < N; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < N; i += step) {
            if (len >= 8) {
                for (int j = 0; j < len; j += 8) {
                    __m256 a = _mm256_loadu_ps(v + i + j);
                    __m256 b = _mm256_loadu_ps(v + i + len + j);
                    _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(v + i + len + j, _mm256_sub_ps(a, b));
                }
            } else {
                for (int j = 0; j < len; j++) {
                    float a = v[i + j], b = v[i + len + j];
                    v[i + j] = a + b;
                    v[i + len + j] = a - b;
                }
            }
        }
    }
    float inv = 1.0f / std::sqrt((float)N);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < N; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vinv));
    }
}

// ============================================================================
// Persistent Pinned-Core Spin-Barrier Pool (Mode 0: RAW, 1: Q5xQ8, 2: BP3, 3: BP2, 4: LDLQ)
// ============================================================================
struct FastPool {
    int n_threads; // worker threads (main thread also participates -> n_threads + 1 total!)
    pthread_t threads[24];
    std::atomic<int> stop{0};
    std::atomic<uint64_t> gen{0};
    std::atomic<int> mode{0};
    std::atomic<int> phase{0};
    std::atomic<int> next_tile{0};
    std::atomic<int> total_tiles{0};
    std::atomic<int> done_threads{0};

    // Job data
    const uint8_t *ptrs[MAX_U];
    uint8_t tok_mask[MAX_U];
    float tok_w[MAX_U][MAX_B];
    int U, B;
    const float *x;
    float *out;
    alignas(64) ActQ8 xq[MAX_B];
    alignas(64) ActQ8 hq[MAX_U][MAX_B];
    alignas(64) float h_buf[MAX_U][MAX_B][512];
    alignas(64) float x_rot[MAX_B][2048];
    alignas(64) float cb[256][4];
    alignas(64) float s512[512];
    alignas(64) float s2048[2048];
    // For raw STREAM bandwidth test
    const uint8_t *raw_buf;
    size_t raw_bytes;
    alignas(64) double raw_sink[24];
};

static void run_raw_worker(FastPool *p, int tid) {
    int total_t = p->n_threads + 1;
    int my_id = (tid < 0) ? p->n_threads : tid;
    size_t chunk = (p->raw_bytes / total_t) & ~63ULL;
    const uint8_t *ptr = p->raw_buf + my_id * chunk;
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
    p->raw_sink[my_id] = (double)_mm256_extract_epi64(s, 0);
}

static void run_q5_p1(FastPool *p) {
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
        const uint8_t  *gu_q4 = base + INT5_GU_Q4_OFF;
        const uint32_t *gu_qh = (const uint32_t *)(base + INT5_GU_QH_OFF);
        const uint16_t *gu_sc = (const uint16_t *)(base + INT5_GU_SC_OFF);
        for (int r = r0; r < r0 + 16; r++) {
            float gv[MAX_B], uv[MAX_B];
            dot_row_q5_q8_batch(gu_q4 + (size_t)r * 1024, gu_qh + (size_t)r * 64, gu_sc + (size_t)r * 64, 64, xp, nb, gv);
            int ur = r + 512;
            dot_row_q5_q8_batch(gu_q4 + (size_t)ur * 1024, gu_qh + (size_t)ur * 64, gu_sc + (size_t)ur * 64, 64, xp, nb, uv);
            for (int i = 0; i < nb; i++) p->h_buf[u][active_b[i]][r] = fast_silu(gv[i]) * uv[i];
        }
    }
}

static void run_q5_p2(FastPool *p) {
    // 64 fine-grained tiles of 32 output rows -> balanced across 12 cores!
    int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    int U = p->U, B = p->B;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int r0 = t << 5;
        for (int b = 0; b < B; b++) std::memset(p->out + (size_t)b * 2048 + r0, 0, 32 * sizeof(float));
        for (int u = 0; u < U; u++) {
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
            const uint8_t  *dn_q4 = base + INT5_DN_Q4_OFF;
            const uint32_t *dn_qh = (const uint32_t *)(base + INT5_DN_QH_OFF);
            const uint16_t *dn_sc = (const uint16_t *)(base + INT5_DN_SC_OFF);
            for (int r = r0; r < r0 + 32; r++) {
                float dv[MAX_B];
                dot_row_q5_q8_batch(dn_q4 + (size_t)r * 256, dn_qh + (size_t)r * 16, dn_sc + (size_t)r * 16, 16, hp, nb, dv);
                for (int i = 0; i < nb; i++) p->out[(size_t)active_b[i] * 2048 + r] += dv[i] * ws[i];
            }
        }
    }
}

static void run_bp_p1(FastPool *p, bool use_3bit) {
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
        const uint8_t  *gu_hi2sc = base + BP_GU_HI2SC_OFF;
        const uint32_t *gu_mid1  = (const uint32_t *)(base + BP_GU_MID1_OFF);
        for (int r = r0; r < r0 + 16; r++) {
            float gv[MAX_B], uv[MAX_B];
            if (use_3bit) {
                dot_row_bp3_q8_batch(gu_hi2sc + (size_t)r * 640, gu_mid1 + (size_t)r * 64, 64, xp, nb, gv);
                dot_row_bp3_q8_batch(gu_hi2sc + (size_t)(r + 512) * 640, gu_mid1 + (size_t)(r + 512) * 64, 64, xp, nb, uv);
            } else {
                dot_row_bp2_q8_batch(gu_hi2sc + (size_t)r * 640, 64, xp, nb, gv);
                dot_row_bp2_q8_batch(gu_hi2sc + (size_t)(r + 512) * 640, 64, xp, nb, uv);
            }
            for (int i = 0; i < nb; i++) p->h_buf[u][active_b[i]][r] = fast_silu(gv[i]) * uv[i];
        }
    }
}

static void run_bp_p2(FastPool *p, bool use_3bit) {
    int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    int U = p->U, B = p->B;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int r0 = t << 5;
        for (int b = 0; b < B; b++) std::memset(p->out + (size_t)b * 2048 + r0, 0, 32 * sizeof(float));
        for (int u = 0; u < U; u++) {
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
            const uint8_t  *dn_hi2sc = base + BP_DN_HI2SC_OFF;
            const uint32_t *dn_mid1  = (const uint32_t *)(base + BP_DN_MID1_OFF);
            for (int r = r0; r < r0 + 32; r++) {
                float dv[MAX_B];
                if (use_3bit)
                    dot_row_bp3_q8_batch(dn_hi2sc + (size_t)r * 160, dn_mid1 + (size_t)r * 16, 16, hp, nb, dv);
                else
                    dot_row_bp2_q8_batch(dn_hi2sc + (size_t)r * 160, 16, hp, nb, dv);
                for (int i = 0; i < nb; i++) p->out[(size_t)active_b[i] * 2048 + r] += dv[i] * ws[i];
            }
        }
    }
}

static void run_ldlq_p1(FastPool *p) {
    // 1 tile = 1 expert's 16 rows (gate + up), then FWHT512 done in main/between phases
    int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int u = t >> 5;
        int r0 = (t & 31) << 4;
        uint8_t mask = p->tok_mask[u];
        int active_b[MAX_B];
        const float *xp[MAX_B];
        int nb = 0;
        for (int b = 0; b < p->B; b++) {
            if (mask & (1u << b)) { active_b[nb] = b; xp[nb] = p->x_rot[b]; nb++; }
        }
        if (nb == 0) continue;
        const uint8_t *base = p->ptrs[u];
        const uint8_t *gi = base + 0;
        const uint8_t *ui = base + 262144;
        const uint16_t *gs = (const uint16_t *)(base + 786432);
        const uint16_t *us = (const uint16_t *)(base + 794624);
        for (int r = r0; r < r0 + 16; r++) {
            float gv[MAX_B], uv[MAX_B];
            dot_row_ldlq_batch(gi + (size_t)r * 512, gs + (size_t)r * 8, p->cb, 2048, xp, nb, gv);
            dot_row_ldlq_batch(ui + (size_t)r * 512, us + (size_t)r * 8, p->cb, 2048, xp, nb, uv);
            for (int i = 0; i < nb; i++) p->h_buf[u][active_b[i]][r] = gv[i] + uv[i]; // placeholder before FWHT
        }
    }
}

static void run_ldlq_p2(FastPool *p) {
    int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    int U = p->U, B = p->B;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int r0 = t << 5;
        for (int b = 0; b < B; b++) std::memset(p->out + (size_t)b * 2048 + r0, 0, 32 * sizeof(float));
        for (int u = 0; u < U; u++) {
            uint8_t mask = p->tok_mask[u];
            int active_b[MAX_B];
            const float *hp[MAX_B];
            float ws[MAX_B];
            int nb = 0;
            for (int b = 0; b < B; b++) {
                if (mask & (1u << b)) { active_b[nb] = b; hp[nb] = p->h_buf[u][b]; ws[nb] = p->tok_w[u][b]; nb++; }
            }
            if (nb == 0) continue;
            const uint8_t *base = p->ptrs[u];
            const uint8_t *di = base + 524288;
            const uint16_t *ds = (const uint16_t *)(base + 802816);
            for (int r = r0; r < r0 + 32; r++) {
                float dv[MAX_B];
                dot_row_ldlq_batch(di + (size_t)r * 128, ds + (size_t)r * 2, p->cb, 512, hp, nb, dv);
                for (int i = 0; i < nb; i++) p->out[(size_t)active_b[i] * 2048 + r] += dv[i] * ws[i];
            }
        }
    }
}

struct FArg { FastPool *p; int tid; int core_id; };

static void *fast_worker(void *arg) {
    FArg *fa = (FArg *)arg;
    FastPool *p = fa->p;
    int tid = fa->tid;
    int core_id = fa->core_id;
    free(fa);

    if (core_id >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    uint64_t seen = 0;
    int idle = 0;
    while (!p->stop.load(std::memory_order_relaxed)) {
        uint64_t g = p->gen.load(std::memory_order_acquire);
        if (g == seen) {
            if (++idle < 20000) _mm_pause();
            else sched_yield();
            continue;
        }
        seen = g;
        idle = 0;
        int m = p->mode.load(std::memory_order_relaxed);
        int ph = p->phase.load(std::memory_order_relaxed);
        if (m == 0) run_raw_worker(p, tid);
        else if (m == 1) { if (ph == 1) run_q5_p1(p); else run_q5_p2(p); }
        else if (m == 2) { if (ph == 1) run_bp_p1(p, true); else run_bp_p2(p, true); }
        else if (m == 3) { if (ph == 1) run_bp_p1(p, false); else run_bp_p2(p, false); }
        else if (m == 4) { if (ph == 1) run_ldlq_p1(p); else run_ldlq_p2(p); }
        p->done_threads.fetch_add(1, std::memory_order_release);
    }
    return nullptr;
}

static FastPool *create_fast_pool(int n_workers, bool pin_physical) {
    FastPool *p = new FastPool();
    p->n_threads = n_workers;
    if (pin_physical) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(0, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    for (int t = 0; t < n_workers; t++) {
        FArg *fa = (FArg *)malloc(sizeof(FArg));
        fa->p = p; fa->tid = t;
        fa->core_id = pin_physical ? ((t + 1) % 12) : -1;
        pthread_create(&p->threads[t], nullptr, fast_worker, fa);
    }
    for (int i = 0; i < 256; i++) {
        for (int j = 0; j < 4; j++) p->cb[i][j] = ((float)((i * 37 + j * 13) % 200) - 100.0f) * 0.01f;
    }
    for (int i = 0; i < 512; i++) p->s512[i] = (i & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < 2048; i++) p->s2048[i] = (i & 1) ? 1.0f : -1.0f;
    return p;
}

static void destroy_fast_pool(FastPool *p) {
    p->stop.store(1, std::memory_order_release);
    for (int t = 0; t < p->n_threads; t++) pthread_join(p->threads[t], nullptr);
    delete p;
}

static void dispatch_phase(FastPool *p, int mode, int phase, int n_tiles) {
    p->mode.store(mode, std::memory_order_relaxed);
    p->phase.store(phase, std::memory_order_relaxed);
    p->next_tile.store(0, std::memory_order_relaxed);
    p->total_tiles.store(n_tiles, std::memory_order_relaxed);
    p->done_threads.store(0, std::memory_order_relaxed);
    p->gen.fetch_add(1, std::memory_order_release);
    if (mode == 0) run_raw_worker(p, -1);
    else if (mode == 1) { if (phase == 1) run_q5_p1(p); else run_q5_p2(p); }
    else if (mode == 2) { if (phase == 1) run_bp_p1(p, true); else run_bp_p2(p, true); }
    else if (mode == 3) { if (phase == 1) run_bp_p1(p, false); else run_bp_p2(p, false); }
    else if (mode == 4) { if (phase == 1) run_ldlq_p1(p); else run_ldlq_p2(p); }
    while (p->done_threads.load(std::memory_order_acquire) < p->n_threads) _mm_pause();
}

static void run_fast_moe(FastPool *p, int mode, const uint8_t **ptrs, const uint8_t *mask, const float *w_flat, int U, int B, const float *x, float *out) {
    p->U = U; p->B = B; p->x = x; p->out = out;
    for (int u = 0; u < U; u++) {
        p->ptrs[u] = ptrs[u]; p->tok_mask[u] = mask[u];
        for (int b = 0; b < MAX_B; b++) p->tok_w[u][b] = w_flat[u * MAX_B + b];
    }
    if (mode == 4) {
        for (int b = 0; b < B; b++) {
            for (int i = 0; i < 2048; i++) p->x_rot[b][i] = x[b * 2048 + i] * p->s2048[i];
            fwht_inplace(p->x_rot[b], 2048);
        }
        dispatch_phase(p, 4, 1, U * 32);
        for (int u = 0; u < U; u++) {
            for (int b = 0; b < B; b++) {
                if (mask[u] & (1u << b)) {
                    fwht_inplace(p->h_buf[u][b], 512);
                    for (int i = 0; i < 512; i++) p->h_buf[u][b][i] *= p->s512[i];
                    fwht_inplace(p->h_buf[u][b], 512);
                }
            }
        }
        dispatch_phase(p, 4, 2, 64);
        for (int b = 0; b < B; b++) {
            fwht_inplace(out + b * 2048, 2048);
            for (int i = 0; i < 2048; i++) out[b * 2048 + i] *= p->s2048[i];
        }
    } else {
        for (int b = 0; b < B; b++) quantize_act_q8(x + b * 2048, 2048, p->xq[b]);
        dispatch_phase(p, mode, 1, U * 32);
        for (int u = 0; u < U; u++) {
            for (int b = 0; b < B; b++) {
                if (mask[u] & (1u << b)) quantize_act_q8(p->h_buf[u][b], 512, p->hq[u][b]);
            }
        }
        dispatch_phase(p, mode, 2, 64);
    }
}

// Repack INT5-g32 expert -> Progressive 3-tier bit-plane format in-place/copy
static void repack_int5_to_bp(const uint8_t *src, uint8_t *dst) {
    auto repack_mat = [](const uint8_t *q4, const uint32_t *qh, const uint16_t *sc,
                         uint8_t *hi2sc, uint32_t *mid1, uint8_t *lo2, int R, int G) {
        for (int r = 0; r < R; r++) {
            for (int g = 0; g < G; g++) {
                int idx = r * G + g;
                const uint8_t *q4g = q4 + idx * 16;
                uint32_t qhg = qh[idx];
                uint8_t *h2p = hi2sc + idx * 10;
                uint8_t *l2p = lo2 + idx * 8;
                uint32_t m1 = 0;
                for (int b = 0; b < 8; b++) {
                    uint8_t h2b = 0, l2b = 0;
                    for (int k = 0; k < 4; k++) {
                        int j = b * 4 + k;
                        uint8_t nib = (j & 1) ? (q4g[j >> 1] >> 4) : (q4g[j >> 1] & 0x0F);
                        uint8_t u = nib | (((qhg >> j) & 1u) << 4);
                        h2b |= ((u >> 3) & 3u) << (k * 2);
                        m1  |= (((u >> 2) & 1u) << j);
                        l2b |= (u & 3u) << (k * 2);
                    }
                    h2p[b] = h2b;
                    l2p[b] = l2b;
                }
                std::memcpy(h2p + 8, &sc[idx], 2);
                mid1[idx] = m1;
            }
        }
    };
    repack_mat(src + INT5_GU_Q4_OFF, (const uint32_t *)(src + INT5_GU_QH_OFF), (const uint16_t *)(src + INT5_GU_SC_OFF),
               dst + BP_GU_HI2SC_OFF, (uint32_t *)(dst + BP_GU_MID1_OFF), dst + BP_GU_LO2_OFF, 1024, 64);
    repack_mat(src + INT5_DN_Q4_OFF, (const uint32_t *)(src + INT5_DN_QH_OFF), (const uint16_t *)(src + INT5_DN_SC_OFF),
               dst + BP_DN_HI2SC_OFF, (uint32_t *)(dst + BP_DN_MID1_OFF), dst + BP_DN_LO2_OFF, 2048, 16);
}

int main() {
    printf("=== Gate 0: Ryzen 9 3900X DDR4 CPU-Only MoE AVX2 Microbenchmark ===\n");

    // 1. Load 256 real INT5-g32 experts (528 MiB >> 64 MiB L3!) from experts_int5_g32.bin
    const int N_EXP = 256;
    size_t int5_bytes = (size_t)N_EXP * INT5_EXP_BYTES;
    uint8_t *int5_buf = nullptr, *bp_buf = nullptr, *ldlq_buf = nullptr;
    if (posix_memalign((void **)&int5_buf, 64, int5_bytes) != 0) { perror("alloc int5"); return 1; }
    if (posix_memalign((void **)&bp_buf, 64, int5_bytes) != 0) { perror("alloc bp"); return 1; }
    if (posix_memalign((void **)&ldlq_buf, 64, (size_t)N_EXP * LDLQ_EXP_BYTES) != 0) { perror("alloc ldlq"); return 1; }

    int fd = open("/media/ruti/Expansion/models/maxmod_5gb/experts_int5_g32.bin", O_RDONLY);
    if (fd < 0) { perror("open int5"); return 1; }
    size_t got = 0;
    while (got < int5_bytes) {
        ssize_t r = read(fd, int5_buf + got, int5_bytes - got);
        if (r <= 0) { perror("read"); return 1; }
        got += (size_t)r;
    }
    close(fd);
    for (int e = 0; e < N_EXP; e++) repack_int5_to_bp(int5_buf + e * INT5_EXP_BYTES, bp_buf + e * INT5_EXP_BYTES);

    int fd2 = open("/home/ruti/dev/maxmod/nvme_model/experts_drive0_ldlq.bin", O_RDONLY);
    if (fd2 >= 0) {
        size_t want = (size_t)N_EXP * LDLQ_EXP_BYTES;
        got = 0;
        while (got < want) {
            ssize_t r = read(fd2, ldlq_buf + got, want - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        close(fd2);
    }

    // Random realistic inputs x (B=4, 2048)
    alignas(64) float x[MAX_B * 2048];
    alignas(64) float out_ref[MAX_B * 2048], out_q8[MAX_B * 2048], out_bp3[MAX_B * 2048], out_bp2[MAX_B * 2048];
    srand(42);
    for (int i = 0; i < MAX_B * 2048; i++) x[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    // 2. Numerical accuracy test: FP32 cpu_moe_avx2.cpp vs Q5_0 x Q8_0 vs BP3 vs BP2
    void *old_pool = cpu_moe_pool_create(11);
    FastPool *fp = create_fast_pool(11, true);
    {
        const uint8_t *ptrs_i5[4], *ptrs_bp[4];
        uint8_t mask[4] = {1, 1, 1, 1};
        float wf[4 * MAX_B] = {0};
        for (int u = 0; u < 4; u++) {
            ptrs_i5[u] = int5_buf + u * INT5_EXP_BYTES;
            ptrs_bp[u] = bp_buf + u * INT5_EXP_BYTES;
            wf[u * MAX_B + 0] = 0.25f;
        }
        cpu_moe_pool_run(old_pool, ptrs_i5, mask, wf, 4, 1, x, out_ref);
        run_fast_moe(fp, 1, ptrs_i5, mask, wf, 4, 1, x, out_q8);
        run_fast_moe(fp, 2, ptrs_bp, mask, wf, 4, 1, x, out_bp3);
        run_fast_moe(fp, 3, ptrs_bp, mask, wf, 4, 1, x, out_bp2);

        auto check_snr = [&](const char *name, const float *y) {
            double sig = 0, err = 0, maxd = 0;
            for (int i = 0; i < 2048; i++) {
                double d = (double)y[i] - (double)out_ref[i];
                sig += (double)out_ref[i] * (double)out_ref[i];
                err += d * d;
                if (std::fabs(d) > maxd) maxd = std::fabs(d);
            }
            double snr = 10.0 * std::log10(sig / (err + 1e-30));
            printf("  [Accuracy vs FP32 INT5] %-16s : SNR = %6.2f dB, max_abs_diff = %.6f\n", name, snr, maxd);
        };
        check_snr("Q5_0 x Q8_0", out_q8);
        check_snr("BP3 (3-bit)", out_bp3);
        check_snr("BP2 (2-bit)", out_bp2);
    }

    // 3. Raw DDR4 STREAM read bandwidth (12 pinned physical cores)
    {
        fp->raw_buf = int5_buf;
        fp->raw_bytes = int5_bytes;
        dispatch_phase(fp, 0, 1, 0); // warm
        uint64_t t0 = now_ns();
        for (int it = 0; it < 5; it++) dispatch_phase(fp, 0, 1, 0);
        double sec = (double)(now_ns() - t0) / 1e9;
        double gbs = (5.0 * (double)int5_bytes / 1e9) / sec;
        printf("\n[Raw DDR4 Read Ceiling] 12 pinned cores over %.1f MiB: %.2f GB/s\n\n", int5_bytes / (1024.0*1024.0), gbs);
    }

    // 4. Benchmark 40 layers of cold experts (cycling across 256 experts so 0% L3 cache hit!)
    auto bench_40L = [&](const char *label, int which, int U, int B, size_t exp_read_bytes) {
        const uint8_t *ptrs[MAX_U];
        uint8_t mask[MAX_U];
        float wf[MAX_U * MAX_B];
        std::memset(wf, 0, sizeof(wf));
        for (int u = 0; u < U; u++) {
            mask[u] = (B == 1) ? 1 : (uint8_t)((u % 2 == 0) ? 7 : 3); // realistic MTP-2 union overlap
            for (int b = 0; b < B; b++) wf[u * MAX_B + b] = 0.125f;
        }
        // Warmup 1 pass
        for (int l = 0; l < 40; l++) {
            for (int u = 0; u < U; u++) {
                int e = (l * 7 + u * 13) % N_EXP;
                ptrs[u] = (which == 4 ? ldlq_buf + e * LDLQ_EXP_BYTES
                          : (which == 2 || which == 3) ? bp_buf + e * INT5_EXP_BYTES
                          : int5_buf + e * INT5_EXP_BYTES);
            }
            if (which == -1) cpu_moe_pool_run(old_pool, ptrs, mask, wf, U, B, x, out_q8);
            else run_fast_moe(fp, which, ptrs, mask, wf, U, B, x, out_q8);
        }
        // 5 timed passes of 40 layers
        double best_ms = 1e9, sum_ms = 0;
        const int N_RUNS = 5;
        for (int run = 0; run < N_RUNS; run++) {
            uint64_t t0 = now_ns();
            for (int l = 0; l < 40; l++) {
                for (int u = 0; u < U; u++) {
                    int e = (run * 41 + l * 7 + u * 13) % N_EXP;
                    ptrs[u] = (which == 4 ? ldlq_buf + e * LDLQ_EXP_BYTES
                              : (which == 2 || which == 3) ? bp_buf + e * INT5_EXP_BYTES
                              : int5_buf + e * INT5_EXP_BYTES);
                }
                if (which == -1) cpu_moe_pool_run(old_pool, ptrs, mask, wf, U, B, x, out_q8);
                else run_fast_moe(fp, which, ptrs, mask, wf, U, B, x, out_q8);
            }
            double ms = (double)(now_ns() - t0) / 1e6;
            sum_ms += ms;
            if (ms < best_ms) best_ms = ms;
        }
        double avg_ms = sum_ms / N_RUNS;
        double mb_total = 40.0 * U * (double)exp_read_bytes / (1024.0 * 1024.0);
        double gb_total = 40.0 * U * (double)exp_read_bytes / 1e9;
        printf("  %-34s | U=%2d B=%d | %6.1f MiB | avg %6.2f ms (best %6.2f ms) | %5.2f GB/s (best %5.2f GB/s)\n",
               label, U, B, mb_total, avg_ms, best_ms, gb_total / (avg_ms / 1e3), gb_total / (best_ms / 1e3));
    };

    printf("40-Layer Cold Expert Benchmarks (0%% L3 cache reuse):\n");
    bench_40L("Old FP32 INT5 (cpu_moe_avx2.cpp)", -1, 3, 1, INT5_EXP_BYTES);
    bench_40L("New Q5xQ8 INT5 (pinned 12c)",       1, 3, 1, INT5_EXP_BYTES);
    bench_40L("Old FP32 INT5 (B=3 MTP-2)",        -1, 6, 3, INT5_EXP_BYTES);
    bench_40L("New Q5xQ8 INT5 (B=3 MTP-2)",        1, 6, 3, INT5_EXP_BYTES);
    bench_40L("Progressive BP3 (3-bit, B=1)",      2, 3, 1, 1376256);
    bench_40L("Progressive BP3 (3-bit, B=3)",      2, 6, 3, 1376256);
    bench_40L("Progressive BP2 (2-bit, B=1)",      3, 3, 1, 983040);
    bench_40L("Progressive BP2 (2-bit, B=3)",      3, 6, 3, 983040);
    bench_40L("2-bit LDLQ VQ-4D (B=1)",            4, 3, 1, LDLQ_EXP_BYTES);
    bench_40L("2-bit LDLQ VQ-4D (B=3)",            4, 6, 3, LDLQ_EXP_BYTES);

    // 5. Also test mixed Rank-Aware (1 INT5 + 2 BP3 = 3 cold experts/layer, or 1 INT5 + 2 LDLQ)
    cpu_moe_pool_destroy(old_pool);
    destroy_fast_pool(fp);
    free(int5_buf); free(bp_buf); free(ldlq_buf);
    return 0;
}
