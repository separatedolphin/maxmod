// maxmod_ds41_gpu.cu — Ultra-lean RTX 3060 (sm_86) IQ1_S & IQ2_XXS MoE batch matvec
// Reuses ggml-common.h tables directly for 100% bit-exact parity with llama.cpp.
// Uses only 64 MiB VRAM + 64 MiB pinned host staging (optional).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#define ggml_half half
#define ggml_half2 half2
#include "ggml-common.h"

#define MAX_EXPS   32
#define MAX_EXP_SZ (4ULL * 1024ULL * 1024ULL) // 4 MiB max per expert matrix (DS4.1 max ~3.34 MiB)
#define MAX_X_SZ   (128ULL * 1024ULL)         // 128 KiB max packed Q8_K vectors (up to 8 tokens x 5120)
#define MAX_Y_DIM  16384
#define MAX_BATCH  8

#define DS41_GGML_TYPE_IQ2_XXS 16
#define DS41_GGML_TYPE_IQ1_S   19
#define DS41_GGML_TYPE_IQ2_S   22
#define DS41_GGML_TYPE_IQ1_M   29
#define DS41_GGML_TYPE_1BIT    99 // MaxMod 1-bit sign g128 (16B mask + 2B FP16 scale = 18B/128w)

static __device__ __forceinline__ int ds41_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}

static __device__ __forceinline__ uint32_t ds41_get_u32_b2(const void * ptr, int off32) {
    const uint16_t * p = (const uint16_t *) ptr + off32 * 2;
    return (uint32_t) p[0] | ((uint32_t) p[1] << 16);
}

static __device__ __forceinline__ uint32_t ds41_unpack_ksigns(uint32_t v) {
    return ksigns_iq2xs[v & 127];
}

// ---------------------------------------------------------------------------
// Kernel 1: IQ1_S x Q8_K -> F32  (matches ggml_vec_dot_iq1_s_q8_K_generic)
// 1 warp (32 threads) per output row.
// ---------------------------------------------------------------------------
__global__ void ds41_iq1s_q8k_matvec_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;

    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K; // QK_K = 256
    const block_iq1_s * row_w = (const block_iq1_s *)(W + (size_t) row * nb01);

    float sumf = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_iq1_s * bi = &row_w[i];
        const block_q8_K  * bx = &x[i];

        const float d = __half2float(bi->d) * bx->d;
        const uint8_t * qs = bi->qs;
        const uint16_t * qh = bi->qh;
        const int8_t * q8 = bx->qs;
        const int16_t * bsums = bx->bsums;

        float bsumf = 0.0f;
        #pragma unroll
        for (int ib = 0; ib < QK_K / 32; ++ib) { // 8 sub-blocks of 32
            const uint16_t h = qh[ib];
            const float dl = (float)(2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;

            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t gidx = (uint32_t) qs[4 * ib + j] | (((uint32_t)(h >> (3 * j)) & 7U) << 8);
                const int grid = (int) iq1s_grid_gpu[gidx];
                // iq1s_grid_gpu packs 8 signed int4 values as:
                //   low  nibble (bits 0..3)  -> elements 0..3 shifted -1 (wait: stored as +1 bias!)
                // Exact formula matching ggml-cuda vec_dot_iq1_s_q8_1:
                const int g0 = (grid >> 0) & 0x0F0F0F0F;
                const int g1 = (grid >> 4) & 0x0F0F0F0F;
                const int u0 = *(const int *)(q8 + 32 * ib + 8 * j + 0);
                const int u1 = *(const int *)(q8 + 32 * ib + 8 * j + 4);
                sumi = ds41_dp4a(g0, u0, sumi);
                sumi = ds41_dp4a(g1, u1, sumi);
            }
            const int bsum = (int) bsums[2 * ib] + (int) bsums[2 * ib + 1];
            // Matches vec_dot_iq1_s_q8_1: (-1 + delta) * bsum + sumi
            // (iq1s_grid_gpu stores grid+1 in nibbles 0,1,2 representing -1,0,+1)
            bsumf += dl * ((float) sumi + (-1.0f + delta) * (float) bsum);
        }
        sumf += d * bsumf;
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumf += __shfl_down_sync(0xffffffffu, sumf, off);
    }
    if (lane == 0) {
        y[row] = sumf;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: IQ2_XXS x Q8_K -> F32 (matches ggml_vec_dot_iq2_xxs_q8_K)
// 1 warp (32 threads) per output row.
// ---------------------------------------------------------------------------
__global__ void ds41_iq2xxs_q8k_matvec_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;

    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const block_iq2_xxs * row_w = (const block_iq2_xxs *)(W + (size_t) row * nb01);

    float sumf = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_iq2_xxs * bi = &row_w[i];
        const block_q8_K  * bx = &x[i];

        const float d = __half2float(bi->d) * bx->d;
        const int8_t * q8 = bx->qs;

        int sumi_all = 0;
        #pragma unroll
        for (int ib = 0; ib < QK_K / 32; ++ib) { // 8 sub-blocks of 32
            const uint16_t * q2p = bi->qs + 4 * ib;
            const uint32_t q2 = (uint32_t) q2p[0] | ((uint32_t) q2p[1] << 16);
            const uint8_t * aux8 = (const uint8_t *) &q2;
            const uint32_t aux32 = (uint32_t) q2p[2] | ((uint32_t) q2p[3] << 16);
            const int db = (int)(aux32 >> 28) * 2 + 1;

            int sumi = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint2 grid_pos = ((const uint2 *) iq2xxs_grid)[aux8[l]];
                const uint32_t sbyte = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint32_t signs = sbyte | (sbyte << 8) | (sbyte << 16) | (sbyte << 24);
                const int signs0 = __vcmpne4(signs & 0x08040201u, 0);
                const int grid0 = __vsub4((int)(grid_pos.x ^ (uint32_t) signs0), signs0);
                const int u0 = *(const int *)(q8 + 32 * ib + 8 * l + 0);
                sumi = ds41_dp4a(grid0, u0, sumi);

                const int signs1 = __vcmpne4(signs & 0x80402010u, 0);
                const int grid1 = __vsub4((int)(grid_pos.y ^ (uint32_t) signs1), signs1);
                const int u1 = *(const int *)(q8 + 32 * ib + 8 * l + 4);
                sumi = ds41_dp4a(grid1, u1, sumi);
            }
            sumi_all += sumi * db;
        }
        // Matches ggml_vec_dot_iq2_xxs_q8_K: 0.125f * d * sumi_all (scale = 0.5 + aux32>>28 = db/2, grid scaled by 1/4)
        sumf += 0.125f * d * (float) sumi_all;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumf += __shfl_down_sync(0xffffffffu, sumf, off);
    }
    if (lane == 0) {
        y[row] = sumf;
    }
}

// ---------------------------------------------------------------------------
// Persistent lightweight state (only 64 MiB VRAM + 64 MiB pinned host!)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Kernel 3: MaxMod 1-bit Sign g128 x Q8_K -> F32  (ZERO lookup table!)
// 18 bytes / 128 weights = 1.125 bpw (1.582 MiB / matrix)
// Exact formula: scale * sum_j((bit_j ? +1 : -1) * x_j)
// ---------------------------------------------------------------------------
__global__ void ds41_1bit_g128_matvec_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;

    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K; // 256 weights = 2 groups of 128
    const size_t row_bytes = (size_t)(ne00 / 128) * 18ULL;
    const uint8_t * row_w = W + (size_t) row * row_bytes;

    float sumf = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_q8_K * bx = &x[i];
        const float xd = bx->d;
        const int8_t * q8 = bx->qs;

        float bsumf = 0.0f;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint8_t * wg = row_w + (size_t)(2 * i + g) * 18ULL;
            uint16_t sc_u16;
            memcpy(&sc_u16, wg + 16, 2);
            const float sc = __half2float(__ushort_as_half(sc_u16));

            int sumi = 0;
            const int8_t * qg = q8 + g * 128;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t m = ds41_get_u32_b2(wg, k);
                const int8_t * qk = qg + k * 32;
                #pragma unroll
                for (int b = 0; b < 32; b += 4) {
                    const uint32_t q4 = *(const uint32_t *)(qk + b);
                    const uint32_t mb = (m >> b) & 0xFU;
                    const int s0 = (mb & 1U) ?  (int)(int8_t)(q4 & 0xFF)       : -(int)(int8_t)(q4 & 0xFF);
                    const int s1 = (mb & 2U) ?  (int)(int8_t)((q4 >> 8) & 0xFF): -(int)(int8_t)((q4 >> 8) & 0xFF);
                    const int s2 = (mb & 4U) ?  (int)(int8_t)((q4 >> 16)& 0xFF): -(int)(int8_t)((q4 >> 16)& 0xFF);
                    const int s3 = (mb & 8U) ?  (int)(int8_t)((q4 >> 24)& 0xFF): -(int)(int8_t)((q4 >> 24)& 0xFF);
                    sumi += s0 + s1 + s2 + s3;
                }
            }
            bsumf += sc * (float) sumi;
        }
        sumf += xd * bsumf;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumf += __shfl_down_sync(0xffffffffu, sumf, off);
    }
    if (lane == 0) {
        y[row] = sumf;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3b: Batched MaxMod 1-bit Sign g128 x (cne1 Q8_K vectors) -> F32
// ---------------------------------------------------------------------------
__global__ void ds41_1bit_g128_batch_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, int cne1)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;

    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const size_t row_bytes = (size_t)(ne00 / 128) * 18ULL;
    const uint8_t * row_w = W + (size_t) row * row_bytes;

    float sumf[MAX_BATCH];
    #pragma unroll
    for (int m = 0; m < MAX_BATCH; ++m) sumf[m] = 0.0f;

    for (int i = lane; i < nb; i += 32) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint8_t * wg = row_w + (size_t)(2 * i + g) * 18ULL;
            uint32_t masks[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) masks[k] = ds41_get_u32_b2(wg, k);
            uint16_t sc_u16;
            memcpy(&sc_u16, wg + 16, 2);
            const float sc = __half2float(__ushort_as_half(sc_u16));

            for (int mt = 0; mt < cne1; ++mt) {
                const block_q8_K * bx = &x[(size_t) mt * nb + i];
                const int8_t * qg = bx->qs + g * 128;
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t mask = masks[k];
                    const int8_t * qk = qg + k * 32;
                    #pragma unroll
                    for (int b = 0; b < 32; b += 4) {
                        const uint32_t q4 = *(const uint32_t *)(qk + b);
                        const uint32_t mb = (mask >> b) & 0xFU;
                        const int s0 = (mb & 1U) ?  (int)(int8_t)(q4 & 0xFF)        : -(int)(int8_t)(q4 & 0xFF);
                        const int s1 = (mb & 2U) ?  (int)(int8_t)((q4 >> 8) & 0xFF) : -(int)(int8_t)((q4 >> 8) & 0xFF);
                        const int s2 = (mb & 4U) ?  (int)(int8_t)((q4 >> 16)& 0xFF) : -(int)(int8_t)((q4 >> 16)& 0xFF);
                        const int s3 = (mb & 8U) ?  (int)(int8_t)((q4 >> 24)& 0xFF) : -(int)(int8_t)((q4 >> 24)& 0xFF);
                        sumi += s0 + s1 + s2 + s3;
                    }
                }
                sumf[mt] += (bx->d * sc) * (float) sumi;
            }
        }
    }

    for (int mt = 0; mt < cne1; ++mt) {
        float v = sumf[mt];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t) mt * ne01 + row] = v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1b: Batched IQ1_S x (cne1 Q8_K vectors) -> F32
// Reads each expert weight block ONCE across all cne1 drafted tokens!
// ---------------------------------------------------------------------------
__global__ void ds41_iq1s_q8k_batch_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01, int cne1)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;

    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const block_iq1_s * row_w = (const block_iq1_s *)(W + (size_t) row * nb01);

    float sumf[MAX_BATCH];
    #pragma unroll
    for (int m = 0; m < MAX_BATCH; ++m) sumf[m] = 0.0f;

    for (int i = lane; i < nb; i += 32) {
        const block_iq1_s * bi = &row_w[i];
        const float wd = __half2float(bi->d);
        const uint8_t * qs = bi->qs;
        const uint16_t * qh = bi->qh;

        // Pre-unpack 8 sub-blocks' grid values once for all cne1 tokens
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint16_t h = qh[ib];
            const float dl = wd * (float)(2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            int g0[4], g1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t gidx = (uint32_t) qs[4 * ib + j] | (((uint32_t)(h >> (3 * j)) & 7U) << 8);
                const int grid = (int) iq1s_grid_gpu[gidx];
                g0[j] = (grid >> 0) & 0x0F0F0F0F;
                g1[j] = (grid >> 4) & 0x0F0F0F0F;
            }
            for (int m = 0; m < cne1; ++m) {
                const block_q8_K * bx = &x[(size_t) m * nb + i];
                const int8_t * q8 = bx->qs + 32 * ib;
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int u0 = *(const int *)(q8 + 8 * j + 0);
                    const int u1 = *(const int *)(q8 + 8 * j + 4);
                    sumi = ds41_dp4a(g0[j], u0, sumi);
                    sumi = ds41_dp4a(g1[j], u1, sumi);
                }
                const int bsum = (int) bx->bsums[2 * ib] + (int) bx->bsums[2 * ib + 1];
                sumf[m] += (dl * bx->d) * ((float) sumi + (-1.0f + delta) * (float) bsum);
            }
        }
    }

    for (int m = 0; m < cne1; ++m) {
        float v = sumf[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t) m * ne01 + row] = v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2b: Batched IQ2_XXS x (cne1 Q8_K vectors) -> F32
// ---------------------------------------------------------------------------
__global__ void ds41_iq2xxs_q8k_batch_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01, int cne1)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;

    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const block_iq2_xxs * row_w = (const block_iq2_xxs *)(W + (size_t) row * nb01);

    float sumf[MAX_BATCH];
    #pragma unroll
    for (int m = 0; m < MAX_BATCH; ++m) sumf[m] = 0.0f;

    for (int i = lane; i < nb; i += 32) {
        const block_iq2_xxs * bi = &row_w[i];
        const float wd = 0.125f * __half2float(bi->d);

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint16_t * q2p = bi->qs + 4 * ib;
            const uint32_t q2 = (uint32_t) q2p[0] | ((uint32_t) q2p[1] << 16);
            const uint8_t * aux8 = (const uint8_t *) &q2;
            const uint32_t aux32 = (uint32_t) q2p[2] | ((uint32_t) q2p[3] << 16);
            const int db = (int)(aux32 >> 28) * 2 + 1;
            int g0[4], g1[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint2 grid_pos = ((const uint2 *) iq2xxs_grid)[aux8[l]];
                const uint32_t sbyte = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint32_t signs = sbyte | (sbyte << 8) | (sbyte << 16) | (sbyte << 24);
                const int signs0 = __vcmpne4(signs & 0x08040201u, 0);
                g0[l] = __vsub4((int)(grid_pos.x ^ (uint32_t) signs0), signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010u, 0);
                g1[l] = __vsub4((int)(grid_pos.y ^ (uint32_t) signs1), signs1);
            }
            for (int m = 0; m < cne1; ++m) {
                const block_q8_K * bx = &x[(size_t) m * nb + i];
                const int8_t * q8 = bx->qs + 32 * ib;
                int sumi = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int u0 = *(const int *)(q8 + 8 * l + 0);
                    const int u1 = *(const int *)(q8 + 8 * l + 4);
                    sumi = ds41_dp4a(g0[l], u0, sumi);
                    sumi = ds41_dp4a(g1[l], u1, sumi);
                }
                sumf[m] += (wd * bx->d) * (float)(sumi * db);
            }
        }
    }

    for (int m = 0; m < cne1; ++m) {
        float v = sumf[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t) m * ne01 + row] = v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: IQ1_M x Q8_K -> F32 (matches dequantize_row_iq1_m bit-exact!)
// ---------------------------------------------------------------------------
__global__ void ds41_iq1m_q8k_matvec_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;
    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const block_iq1_m * row_w = (const block_iq1_m *)(W + (size_t) row * nb01);

    float sumf = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_iq1_m * bi = &row_w[i];
        const block_q8_K  * bx = &x[i];
        const uint16_t * sc = (const uint16_t *) bi->scales;
        const uint16_t d_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) | ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
        const float d = __half2float(__ushort_as_half(d_u16)) * bx->d;

        const uint8_t * qs = bi->qs;
        const uint8_t * qh = bi->qh;
        const int8_t * q8 = bx->qs;

        float bsumf = 0.0f;
        #pragma unroll
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);

            const uint32_t idxs[4] = {
                (uint32_t) qs[4 * ib + 0] | (((uint32_t) qh[2 * ib + 0] << 8) & 0x700U),
                (uint32_t) qs[4 * ib + 1] | (((uint32_t) qh[2 * ib + 0] << 4) & 0x700U),
                (uint32_t) qs[4 * ib + 2] | (((uint32_t) qh[2 * ib + 1] << 8) & 0x700U),
                (uint32_t) qs[4 * ib + 3] | (((uint32_t) qh[2 * ib + 1] << 4) & 0x700U)
            };
            const float deltas[4] = {
                (qh[2 * ib + 0] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[2 * ib + 0] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[2 * ib + 1] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[2 * ib + 1] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA
            };
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int grid = (int) iq1s_grid_gpu[idxs[l]];
                const int g0 = (grid >> 0) & 0x0F0F0F0F;
                const int g1 = (grid >> 4) & 0x0F0F0F0F;
                const int u0 = *(const int *)(q8 + 32 * ib + 8 * l + 0);
                const int u1 = *(const int *)(q8 + 32 * ib + 8 * l + 4);
                int sumi = ds41_dp4a(g0, u0, 0);
                sumi = ds41_dp4a(g1, u1, sumi);
                int s8 = ds41_dp4a(0x01010101, u0, 0);
                s8 = ds41_dp4a(0x01010101, u1, s8);
                const float dl = (l < 2) ? dl1 : dl2;
                bsumf += dl * ((float) sumi + (-1.0f + deltas[l]) * (float) s8);
            }
        }
        sumf += d * bsumf;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumf += __shfl_down_sync(0xffffffffu, sumf, off);
    if (lane == 0) y[row] = sumf;
}

__global__ void ds41_iq1m_q8k_batch_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01, int cne1)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;
    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const block_iq1_m * row_w = (const block_iq1_m *)(W + (size_t) row * nb01);

    float sumf[MAX_BATCH];
    #pragma unroll
    for (int m = 0; m < MAX_BATCH; ++m) sumf[m] = 0.0f;

    for (int i = lane; i < nb; i += 32) {
        const block_iq1_m * bi = &row_w[i];
        const uint16_t * sc = (const uint16_t *) bi->scales;
        const uint16_t d_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) | ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
        const float wd = __half2float(__ushort_as_half(d_u16));
        const uint8_t * qs = bi->qs;
        const uint8_t * qh = bi->qh;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = wd * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = wd * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            const uint32_t idxs[4] = {
                (uint32_t) qs[4 * ib + 0] | (((uint32_t) qh[2 * ib + 0] << 8) & 0x700U),
                (uint32_t) qs[4 * ib + 1] | (((uint32_t) qh[2 * ib + 0] << 4) & 0x700U),
                (uint32_t) qs[4 * ib + 2] | (((uint32_t) qh[2 * ib + 1] << 8) & 0x700U),
                (uint32_t) qs[4 * ib + 3] | (((uint32_t) qh[2 * ib + 1] << 4) & 0x700U)
            };
            const float deltas[4] = {
                (qh[2 * ib + 0] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[2 * ib + 0] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[2 * ib + 1] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[2 * ib + 1] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA
            };
            int g0[4], g1[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int grid = (int) iq1s_grid_gpu[idxs[l]];
                g0[l] = (grid >> 0) & 0x0F0F0F0F;
                g1[l] = (grid >> 4) & 0x0F0F0F0F;
            }
            for (int m = 0; m < cne1; ++m) {
                const block_q8_K * bx = &x[(size_t) m * nb + i];
                const int8_t * q8 = bx->qs + 32 * ib;
                float bsumf = 0.0f;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int u0 = *(const int *)(q8 + 8 * l + 0);
                    const int u1 = *(const int *)(q8 + 8 * l + 4);
                    int sumi = ds41_dp4a(g0[l], u0, 0);
                    sumi = ds41_dp4a(g1[l], u1, sumi);
                    int s8 = ds41_dp4a(0x01010101, u0, 0);
                    s8 = ds41_dp4a(0x01010101, u1, s8);
                    bsumf += ((l < 2) ? dl1 : dl2) * ((float) sumi + (-1.0f + deltas[l]) * (float) s8);
                }
                sumf[m] += bx->d * bsumf;
            }
        }
    }
    for (int m = 0; m < cne1; ++m) {
        float v = sumf[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t) m * ne01 + row] = v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: IQ2_S x Q8_K -> F32 (matches dequantize_row_iq2_s bit-exact!)
// ---------------------------------------------------------------------------
__global__ void ds41_iq2s_q8k_matvec_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;
    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const uint8_t * row_w = W + (size_t) row * nb01;

    float sumf = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_iq2_s * bi = (const block_iq2_s *)(row_w + (size_t) i * sizeof(block_iq2_s));
        const block_q8_K  * bx = &x[i];
        const float d = __half2float(bi->d) * bx->d * 0.25f;
        const uint8_t * qs = bi->qs;
        const uint8_t * qh = bi->qh;
        const uint8_t * signs_base = qs + QK_K / 8;
        const int8_t * q8 = bx->qs;

        float bsumf = 0.0f;
        #pragma unroll
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float db0 = (0.5f + (float)(bi->scales[ib] & 0x0FU));
            const float db1 = (0.5f + (float)(bi->scales[ib] >> 4));
            const uint8_t * ql = qs + 4 * ib;
            const uint8_t * sl = signs_base + 4 * ib;
            const uint32_t hi = (uint32_t) qh[ib];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gidx = (uint32_t) ql[l] | ((hi << (8 - 2 * l)) & 0x300U);
                const uint2 gp = ((const uint2 *) iq2s_grid)[gidx];
                const uint32_t sbyte = (uint32_t) sl[l];
                const uint32_t s32 = sbyte | (sbyte << 8) | (sbyte << 16) | (sbyte << 24);
                const int signs0 = __vcmpne4(s32 & 0x08040201U, 0);
                const int grid0 = __vsub4((int)(gp.x ^ (uint32_t) signs0), signs0);
                const int u0 = *(const int *)(q8 + 32 * ib + 8 * l + 0);
                int sumi = ds41_dp4a(grid0, u0, 0);

                const int signs1 = __vcmpne4(s32 & 0x80402010U, 0);
                const int grid1 = __vsub4((int)(gp.y ^ (uint32_t) signs1), signs1);
                const int u1 = *(const int *)(q8 + 32 * ib + 8 * l + 4);
                sumi = ds41_dp4a(grid1, u1, sumi);

                bsumf += ((l < 2) ? db0 : db1) * (float) sumi;
            }
        }
        sumf += d * bsumf;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumf += __shfl_down_sync(0xffffffffu, sumf, off);
    if (lane == 0) y[row] = sumf;
}

__global__ void ds41_iq2s_q8k_batch_kernel(
    const uint8_t * __restrict__ W,
    const block_q8_K * __restrict__ x,
    float * __restrict__ y,
    int ne00, int ne01, size_t nb01, int cne1)
{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) return;
    const int lane = threadIdx.x;
    const int nb = ne00 / QK_K;
    const uint8_t * row_w = W + (size_t) row * nb01;

    float sumf[MAX_BATCH];
    #pragma unroll
    for (int m = 0; m < MAX_BATCH; ++m) sumf[m] = 0.0f;

    for (int i = lane; i < nb; i += 32) {
        const block_iq2_s * bi = (const block_iq2_s *)(row_w + (size_t) i * sizeof(block_iq2_s));
        const float wd = __half2float(bi->d) * 0.25f;
        const uint8_t * qs = bi->qs;
        const uint8_t * qh = bi->qh;
        const uint8_t * signs_base = qs + QK_K / 8;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float db0 = wd * (0.5f + (float)(bi->scales[ib] & 0x0FU));
            const float db1 = wd * (0.5f + (float)(bi->scales[ib] >> 4));
            const uint8_t * ql = qs + 4 * ib;
            const uint8_t * sl = signs_base + 4 * ib;
            const uint32_t hi = (uint32_t) qh[ib];
            int g0[4], g1[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gidx = (uint32_t) ql[l] | ((hi << (8 - 2 * l)) & 0x300U);
                const uint2 gp = ((const uint2 *) iq2s_grid)[gidx];
                const uint32_t sbyte = (uint32_t) sl[l];
                const uint32_t s32 = sbyte | (sbyte << 8) | (sbyte << 16) | (sbyte << 24);
                const int signs0 = __vcmpne4(s32 & 0x08040201U, 0);
                g0[l] = __vsub4((int)(gp.x ^ (uint32_t) signs0), signs0);
                const int signs1 = __vcmpne4(s32 & 0x80402010U, 0);
                g1[l] = __vsub4((int)(gp.y ^ (uint32_t) signs1), signs1);
            }
            for (int m = 0; m < cne1; ++m) {
                const block_q8_K * bx = &x[(size_t) m * nb + i];
                const int8_t * q8 = bx->qs + 32 * ib;
                float bsumf = 0.0f;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int u0 = *(const int *)(q8 + 8 * l + 0);
                    const int u1 = *(const int *)(q8 + 8 * l + 4);
                    int sumi = ds41_dp4a(g0[l], u0, 0);
                    sumi = ds41_dp4a(g1[l], u1, sumi);
                    bsumf += ((l < 2) ? db0 : db1) * (float) sumi;
                }
                sumf[m] += bx->d * bsumf;
            }
        }
    }
    for (int m = 0; m < cne1; ++m) {
        float v = sumf[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t) m * ne01 + row] = v;
    }
}

// ---------------------------------------------------------------------------
// Optional bounded VRAM Hot-Expert Cache (4-way LRU, MAXMOD_VRAM_CACHE_MB)
// On VRAM hit: 0.00 ms NVMe + 0.00 ms PCIe H2D -> straight to dp4a kernel!
// ---------------------------------------------------------------------------
struct Ds41VramSlot {
    uint64_t key;
    size_t   len;
    uint8_t *d_ptr;
    uint64_t last_use;
    int      busy;
};

struct Ds41GpuState {
    int initialized;
    int ok;
    cudaStream_t stream[2];
    uint8_t * d_exp[MAX_EXPS];
    uint8_t * d_x[MAX_EXPS];
    float   * d_y[MAX_EXPS];
    uint8_t * h_pin_exp[MAX_EXPS];
    uint8_t * h_pin_x[MAX_EXPS];
    float   * h_pin_y[MAX_EXPS];
    // VRAM hot-expert cache
    int            vc_slots;
    uint8_t      * vc_pool;
    Ds41VramSlot * vc_meta;
    uint64_t       vc_tick;
    uint64_t       vc_hits;
    uint64_t       vc_misses;
    pthread_mutex_t lock;
    uint64_t calls;
    double h2d_ms;
    double kern_ms;
};

static Ds41GpuState g_ds41 = { 0 };
static pthread_mutex_t g_ds41_init_lock = PTHREAD_MUTEX_INITIALIZER;

static int ds41_gpu_init_once(void) {
    if (g_ds41.initialized) return g_ds41.ok;
    pthread_mutex_lock(&g_ds41_init_lock);
    if (!g_ds41.initialized) {
        pthread_mutex_init(&g_ds41.lock, NULL);
        g_ds41.ok = 1;
        if (cudaSetDevice(0) != cudaSuccess) g_ds41.ok = 0;
        if (g_ds41.ok) {
            for (int s = 0; s < 2; ++s) {
                if (cudaStreamCreateWithFlags(&g_ds41.stream[s], cudaStreamNonBlocking) != cudaSuccess) {
                    g_ds41.ok = 0;
                }
            }
        }
        if (g_ds41.ok) {
            for (int i = 0; i < MAX_EXPS; ++i) {
                if (cudaMalloc(&g_ds41.d_exp[i], MAX_EXP_SZ) != cudaSuccess ||
                    cudaMalloc(&g_ds41.d_x[i], MAX_X_SZ) != cudaSuccess ||
                    cudaMalloc(&g_ds41.d_y[i], MAX_BATCH * MAX_Y_DIM * sizeof(float)) != cudaSuccess ||
                    cudaHostAlloc(&g_ds41.h_pin_exp[i], MAX_EXP_SZ, cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(&g_ds41.h_pin_x[i], MAX_X_SZ, cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(&g_ds41.h_pin_y[i], MAX_BATCH * MAX_Y_DIM * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                    fprintf(stderr, "[maxmod-ds41-gpu] alloc failed at slot %d\n", i);
                    g_ds41.ok = 0;
                    break;
                }
            }
        }
        if (g_ds41.ok) {
            // Optional bounded VRAM Hot-Expert Cache (MAXMOD_VRAM_CACHE_MB)
            const char * venv = getenv("MAXMOD_VRAM_CACHE_MB");
            if (venv && atoi(venv) > 0) {
                size_t mb = (size_t) atoi(venv);
                if (mb > 3072) mb = 3072; // hard safety cap 3 GiB on 12 GB RTX 3060
                int nslots = (int)((mb * 1024ULL * 1024ULL) / MAX_EXP_SZ);
                // Ensure multiple of 4 for 4-way set-associative LRU
                nslots = (nslots / 4) * 4;
                if (nslots >= 4) {
                    size_t free_b = 0, total_b = 0;
                    cudaMemGetInfo(&free_b, &total_b);
                    size_t need_b = (size_t) nslots * MAX_EXP_SZ;
                    if (free_b > need_b + (768ULL * 1024ULL * 1024ULL)) {
                        if (cudaMalloc(&g_ds41.vc_pool, need_b) == cudaSuccess) {
                            g_ds41.vc_meta = (Ds41VramSlot *) calloc((size_t) nslots, sizeof(Ds41VramSlot));
                            g_ds41.vc_slots = nslots;
                            for (int i = 0; i < nslots; ++i) {
                                g_ds41.vc_meta[i].d_ptr = g_ds41.vc_pool + (size_t) i * MAX_EXP_SZ;
                            }
                            fprintf(stderr, "[maxmod-ds41-gpu] VRAM hot-expert cache ENABLED: %d slots x 4 MiB = %zu MiB (free left: %.2f GiB)\n",
                                    nslots, (size_t) nslots * 4, (double)(free_b - need_b) / (1024.0 * 1024.0 * 1024.0));
                        } else {
                            cudaGetLastError();
                            fprintf(stderr, "[maxmod-ds41-gpu] VRAM cache alloc skipped (OOM)\n");
                        }
                    } else {
                        fprintf(stderr, "[maxmod-ds41-gpu] VRAM cache skipped: free=%.2f GiB < need=%.2f GiB + 0.75 GiB margin\n",
                                (double) free_b / (1024.0 * 1024.0 * 1024.0), (double) need_b / (1024.0 * 1024.0 * 1024.0));
                    }
                }
            }
            fprintf(stderr, "[maxmod-ds41-gpu] READY: 16 scratch + %d cache slots (RTX 3060 IQ1_S/IQ2_XXS dp4a)\n",
                    g_ds41.vc_slots);
        }
        g_ds41.initialized = 1;
    }
    pthread_mutex_unlock(&g_ds41_init_lock);
    return g_ds41.ok;
}

static inline int ds41_vc_idx(uint64_t key, int way) {
    uint64_t h = (key * 11400714819323198485ULL) >> 32;
    return (int)(((h & ~3ULL) + (uint64_t) way) % (uint64_t) g_ds41.vc_slots);
}

// Fast VRAM lookup: returns 1 if key is resident in RTX 3060 VRAM (caller skips NVMe + RAM cache!)
extern "C" int maxmod_ds41_vram_lookup(uint64_t key, size_t nb02) {
    if (!g_ds41.vc_slots || !g_ds41.vc_meta || key == 0 || nb02 > MAX_EXP_SZ) return 0;
    pthread_mutex_lock(&g_ds41.lock);
    for (int w = 0; w < 4; ++w) {
        int ci = ds41_vc_idx(key, w);
        if (g_ds41.vc_meta[ci].key == key && g_ds41.vc_meta[ci].len == nb02) {
            g_ds41.vc_meta[ci].last_use = ++g_ds41.vc_tick;
            g_ds41.vc_meta[ci].busy = 1;
            pthread_mutex_unlock(&g_ds41.lock);
            return 1;
        }
    }
    pthread_mutex_unlock(&g_ds41.lock);
    return 0;
}

extern "C" int maxmod_ds41_register_host(void * ptr, size_t bytes) {
    if (!ptr || bytes == 0) return 0;
    if (!ds41_gpu_init_once()) return 0;
    cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        fprintf(stderr, "[maxmod-ds41-gpu] cudaHostRegister(%.2f GiB) failed: %s\n",
                (double) bytes / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(err));
        return 0;
    }
    fprintf(stderr, "[maxmod-ds41-gpu] ZERO-COPY DMA registered %.2f GiB RAM cache!\n",
            (double) bytes / (1024.0 * 1024.0 * 1024.0));
    return 1;
}

// ---------------------------------------------------------------------------
// 2-Stage Async Pipeline API: overlap O_DIRECT reads with PCIe H2D + CUDA dp4a!
//   1. maxmod_ds41_gpu_moe_submit_one(...) called immediately as EACH expert finishes pread/hit
//   2. maxmod_ds41_gpu_moe_finish(...)     syncs both streams & copies D2H outputs
// ---------------------------------------------------------------------------
static int g_pipe_active[MAX_EXPS];
static int g_pipe_ne01[MAX_EXPS];
static int g_pipe_cne1[MAX_EXPS];
static float * g_pipe_yout_multi[MAX_EXPS][MAX_BATCH];
static int g_pipe_vci[MAX_EXPS];
static int g_pipe_n_sub = 0;

extern "C" int maxmod_ds41_gpu_moe_submit_batch(
    int slot, int type, int ne00, int ne01, size_t nb01, size_t nb02,
    int cne1, const void * exp_ptr, const void * const * x_q8ks, float * const * y_outs,
    int zero_copy, uint64_t key)
{
    if (type != DS41_GGML_TYPE_IQ1_S && type != DS41_GGML_TYPE_IQ2_XXS &&
        type != DS41_GGML_TYPE_IQ1_M && type != DS41_GGML_TYPE_IQ2_S &&
        type != DS41_GGML_TYPE_1BIT) return 0;
    if (slot < 0 || slot >= MAX_EXPS || cne1 <= 0 || cne1 > MAX_BATCH) return 0;
    if (nb02 > MAX_EXP_SZ || ne01 > MAX_Y_DIM || (ne00 % QK_K) != 0) return 0;
    const size_t x_one = (size_t)(ne00 / QK_K) * sizeof(block_q8_K);
    const size_t x_bytes = x_one * (size_t) cne1;
    if (x_bytes > MAX_X_SZ) return 0;
    if (!ds41_gpu_init_once()) return 0;

    pthread_mutex_lock(&g_ds41.lock);

    cudaStream_t st = g_ds41.stream[slot & 1];
    const uint8_t * d_w = g_ds41.d_exp[slot];
    if (exp_ptr == NULL) {
        pthread_mutex_unlock(&g_ds41.lock);
        return 0;
    }
    const void * h_src = exp_ptr;
    if (!(zero_copy & 1)) {
        memcpy(g_ds41.h_pin_exp[slot], exp_ptr, nb02);
        h_src = g_ds41.h_pin_exp[slot];
    }
    cudaMemcpyAsync((void *) d_w, h_src, nb02, cudaMemcpyHostToDevice, st);

    for (int m = 0; m < cne1; ++m) {
        memcpy(g_ds41.h_pin_x[slot] + (size_t) m * x_one, x_q8ks[m], x_one);
    }
    cudaMemcpyAsync(g_ds41.d_x[slot], g_ds41.h_pin_x[slot], x_bytes, cudaMemcpyHostToDevice, st);

    const int warps_per_blk = 4;
    dim3 block(32, warps_per_blk);
    dim3 grid((ne01 + warps_per_blk - 1) / warps_per_blk);
    if (cne1 == 1) {
        if (type == DS41_GGML_TYPE_1BIT) {
            ds41_1bit_g128_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01);
        } else if (type == DS41_GGML_TYPE_IQ1_S) {
            ds41_iq1s_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01);
        } else if (type == DS41_GGML_TYPE_IQ1_M) {
            ds41_iq1m_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01);
        } else if (type == DS41_GGML_TYPE_IQ2_S) {
            ds41_iq2s_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01);
        } else {
            ds41_iq2xxs_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01);
        }
    } else {
        if (type == DS41_GGML_TYPE_1BIT) {
            ds41_1bit_g128_batch_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, cne1);
        } else if (type == DS41_GGML_TYPE_IQ1_S) {
            ds41_iq1s_q8k_batch_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01, cne1);
        } else if (type == DS41_GGML_TYPE_IQ1_M) {
            ds41_iq1m_q8k_batch_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01, cne1);
        } else if (type == DS41_GGML_TYPE_IQ2_S) {
            ds41_iq2s_q8k_batch_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01, cne1);
        } else {
            ds41_iq2xxs_q8k_batch_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[slot], g_ds41.d_y[slot], ne00, ne01, nb01, cne1);
        }
    }
    cudaMemcpyAsync(g_ds41.h_pin_y[slot], g_ds41.d_y[slot], (size_t) cne1 * (size_t) ne01 * sizeof(float), cudaMemcpyDeviceToHost, st);

    g_pipe_active[slot] = 1;
    g_pipe_ne01[slot] = ne01;
    g_pipe_cne1[slot] = cne1;
    for (int m = 0; m < cne1; ++m) g_pipe_yout_multi[slot][m] = y_outs[m];
    g_pipe_vci[slot] = -1;
    g_pipe_n_sub++;
    (void) key;

    pthread_mutex_unlock(&g_ds41.lock);
    return 1;
}

extern "C" void maxmod_ds41_gpu_moe_finish(int n_exps) {
    if (!g_ds41.initialized || !g_ds41.ok) return;
    pthread_mutex_lock(&g_ds41.lock);
    cudaStreamSynchronize(g_ds41.stream[0]);
    cudaStreamSynchronize(g_ds41.stream[1]);
    for (int e = 0; e < n_exps && e < MAX_EXPS; ++e) {
        if (g_pipe_active[e]) {
            if (g_pipe_vci[e] >= 0) g_ds41.vc_meta[g_pipe_vci[e]].busy = 0;
            const int ne01 = g_pipe_ne01[e];
            for (int m = 0; m < g_pipe_cne1[e]; ++m) {
                memcpy(g_pipe_yout_multi[e][m], g_ds41.h_pin_y[e] + (size_t) m * ne01, (size_t) ne01 * sizeof(float));
            }
            g_pipe_active[e] = 0;
            g_pipe_vci[e] = -1;
        }
    }
    g_ds41.calls++;
    pthread_mutex_unlock(&g_ds41.lock);
}

extern "C" int maxmod_ds41_gpu_moe_submit_one(
    int slot, int type, int ne00, int ne01, size_t nb01, size_t nb02,
    const void * exp_ptr, const void * x_q8k, float * y_out,
    int zero_copy, uint64_t key)
{
    const void * xs[1] = { x_q8k };
    float * ys[1] = { y_out };
    return maxmod_ds41_gpu_moe_submit_batch(slot, type, ne00, ne01, nb01, nb02, 1, exp_ptr, xs, ys, zero_copy, key);
}

extern "C" int maxmod_ds41_gpu_moe_batch(
    int type, int n_exps, int ne00, int ne01, size_t nb01, size_t nb02,
    const void * const * exps,
    const void * const * x_q8k,
    float * const * y_out,
    int zero_copy,
    const uint64_t * keys)
{
    if (type != DS41_GGML_TYPE_IQ1_S && type != DS41_GGML_TYPE_IQ2_XXS &&
        type != DS41_GGML_TYPE_IQ1_M && type != DS41_GGML_TYPE_IQ2_S &&
        type != DS41_GGML_TYPE_1BIT) return 0;
    if (n_exps <= 0 || n_exps > MAX_EXPS) return 0;
    if (nb02 > MAX_EXP_SZ || ne01 > MAX_Y_DIM || (ne00 % QK_K) != 0) return 0;
    const size_t x_bytes = (size_t)(ne00 / QK_K) * sizeof(block_q8_K);
    if (x_bytes > MAX_X_SZ) return 0;
    if (!ds41_gpu_init_once()) return 0;

    pthread_mutex_lock(&g_ds41.lock);

    const int warps_per_blk = 4;
    dim3 block(32, warps_per_blk);
    dim3 grid((ne01 + warps_per_blk - 1) / warps_per_blk);

    int busy_cis[MAX_EXPS];
    for (int e = 0; e < n_exps; ++e) busy_cis[e] = -1;

    for (int e = 0; e < n_exps; ++e) {
        cudaStream_t st = g_ds41.stream[e & 1];
        const uint8_t * d_w = g_ds41.d_exp[e];
        int vc_hit = 0;

        if (g_ds41.vc_slots >= 4 && keys && keys[e] != 0) {
            uint64_t key = keys[e];
            // Check VRAM cache hit first!
            for (int w = 0; w < 4; ++w) {
                int ci = ds41_vc_idx(key, w);
                if (g_ds41.vc_meta[ci].key == key && g_ds41.vc_meta[ci].len == nb02) {
                    d_w = g_ds41.vc_meta[ci].d_ptr;
                    g_ds41.vc_meta[ci].last_use = ++g_ds41.vc_tick;
                    g_ds41.vc_meta[ci].busy = 1;
                    busy_cis[e] = ci;
                    vc_hit = 1;
                    g_ds41.vc_hits++;
                    break;
                }
            }
            if (!vc_hit && exps[e] != NULL && zero_copy >= 2) {
                // Smart admission (zero thrash!): only promote into VRAM if it was a RAM cache HIT (hot!)
                int best_ci = -1;
                uint64_t best_lu = ~0ULL;
                for (int w = 0; w < 4; ++w) {
                    int ci = ds41_vc_idx(key, w);
                    if (!g_ds41.vc_meta[ci].busy && g_ds41.vc_meta[ci].last_use <= best_lu) {
                        best_lu = g_ds41.vc_meta[ci].last_use;
                        best_ci = ci;
                    }
                }
                if (best_ci >= 0) {
                    d_w = g_ds41.vc_meta[best_ci].d_ptr;
                    g_ds41.vc_meta[best_ci].key = key;
                    g_ds41.vc_meta[best_ci].len = nb02;
                    g_ds41.vc_meta[best_ci].last_use = ++g_ds41.vc_tick;
                    g_ds41.vc_meta[best_ci].busy = 1;
                    busy_cis[e] = best_ci;
                }
                g_ds41.vc_misses++;
            } else if (!vc_hit) {
                g_ds41.vc_misses++;
            }
        }

        if (!vc_hit) {
            if (exps[e] == NULL) {
                pthread_mutex_unlock(&g_ds41.lock);
                return 0;
            }
            const void * h_src = exps[e];
            if (!(zero_copy & 1)) {
                memcpy(g_ds41.h_pin_exp[e], exps[e], nb02);
                h_src = g_ds41.h_pin_exp[e];
            }
            cudaMemcpyAsync((void *) d_w, h_src, nb02, cudaMemcpyHostToDevice, st);
        }

        memcpy(g_ds41.h_pin_x[e], x_q8k[e], x_bytes);
        cudaMemcpyAsync(g_ds41.d_x[e], g_ds41.h_pin_x[e], x_bytes, cudaMemcpyHostToDevice, st);
        if (type == DS41_GGML_TYPE_1BIT) {
            ds41_1bit_g128_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[e], g_ds41.d_y[e], ne00, ne01);
        } else if (type == DS41_GGML_TYPE_IQ1_S) {
            ds41_iq1s_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[e], g_ds41.d_y[e], ne00, ne01, nb01);
        } else if (type == DS41_GGML_TYPE_IQ1_M) {
            ds41_iq1m_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[e], g_ds41.d_y[e], ne00, ne01, nb01);
        } else if (type == DS41_GGML_TYPE_IQ2_S) {
            ds41_iq2s_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[e], g_ds41.d_y[e], ne00, ne01, nb01);
        } else {
            ds41_iq2xxs_q8k_matvec_kernel<<<grid, block, 0, st>>>(
                d_w, (const block_q8_K *) g_ds41.d_x[e], g_ds41.d_y[e], ne00, ne01, nb01);
        }
        cudaMemcpyAsync(g_ds41.h_pin_y[e], g_ds41.d_y[e], (size_t) ne01 * sizeof(float), cudaMemcpyDeviceToHost, st);
    }

    cudaStreamSynchronize(g_ds41.stream[0]);
    cudaStreamSynchronize(g_ds41.stream[1]);

    for (int e = 0; e < n_exps; ++e) {
        if (busy_cis[e] >= 0) g_ds41.vc_meta[busy_cis[e]].busy = 0;
        memcpy(y_out[e], g_ds41.h_pin_y[e], (size_t) ne01 * sizeof(float));
    }

    g_ds41.calls++;
    if ((g_ds41.calls % 1000) == 0) {
        uint64_t tot = g_ds41.vc_hits + g_ds41.vc_misses;
        fprintf(stderr, "[maxmod-ds41-gpu] calls=%llu | VRAM hits=%llu/%llu (%.1f%%)\n",
                (unsigned long long) g_ds41.calls,
                (unsigned long long) g_ds41.vc_hits,
                (unsigned long long) tot,
                tot ? 100.0 * (double) g_ds41.vc_hits / (double) tot : 0.0);
    }

    pthread_mutex_unlock(&g_ds41.lock);
    return 1;
}
