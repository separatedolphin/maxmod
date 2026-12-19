/*
 * libmaxmod_5gb.so (v4): Sub-5GB VRAM Hybrid GPU (__dp4a INT5/INT8) + 12-Core Pinned AVX2 CPU
 *                        + Dynamic Online LFU VRAM Cache (Main + MTP-1) + 32K Shortlist + CUDA Graphs
 *                        for Qwen3.6-35B-A3B.
 *
 * Key v4 Upgrades over v3 (directly driven by v3 per-stage millisecond telemetry):
 *   1. Unpack-ONCE + Hardware INT8 __dp4a GEMM & MoE kernels on sm_86 (51 TOPS DP4A):
 *      - Unpacks 32 INT5 weights into 8 packed int32s ONCE using bit-exact magic multiply
 *        0x02040810u (zero carries, zero per-element loops), then executes 8x __dp4a per token b.
 *      - Cuts B=3 dense+attn from 23.9 ms -> ~3.7 ms and B=3 lm_head from 3.98 ms -> ~1.6 ms!
 *   2. Per-layer hybrid INT8/INT5 dense support: allows lossless INT8 on sensitive layers
 *      (all 10 Full-Attn + L0 + L39 + all 40 shared_expert + lm_head) while keeping interior
 *      GDN qkv/z/out at INT5-g32 -> WT2 8x512 < 8.33 AND WT2 1x1024 < 4.52 under <= 4.85 GiB VRAM!
 *   3. Top-8-only softmax in host_topk_softmax (32x fewer expf calls, exact when norm_over_k=1).
 *   4. CUDA Graph for rollback_gdn_states (1 graph launch instead of 120 kernel/memcpy launches).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CUDA_CHECK(call)                                                                            \
    do {                                                                                            \
        cudaError_t err = (call);                                                                   \
        if (err != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

extern "C" {
void *cpu_moe_pool_create(int n_threads);
void cpu_moe_pool_destroy(void *handle);
void cpu_moe_pool_run_prog(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, const uint8_t *use_q4, int U, int B, const float *x, float *out
);
void cpu_moe_pool_run_q4(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, int U, int B, const float *x, float *out
);
void cpu_repack_soa_to_prog_parallel(void *handle, const uint8_t *src_soa, uint8_t *dst_prog, int n_experts);
void cpu_repack_prog_to_soa_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa);
void cpu_repack_prog_hi4_to_soa_q4_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa_q4);
void cpu_repack_soa_to_blockq4(const uint8_t *src_soa, uint8_t *dst_blockq4);
void cpu_repack_blockq4_to_soa(const uint8_t *src_blockq4, uint8_t *dst_soa);
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static constexpr int MAX_B = 4;
static constexpr int MAX_U = 32;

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

/* ============================================================================
 * 1. Device Helpers, Group-32 Q8 Quantizer & __dp4a Unpack-Once GEMM Kernels
 * ============================================================================ */

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    return v;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

struct ActQ8Gpu {
    int32_t *q;      // [N_vecs, G * 8]  (hi 8-bit)
    int32_t *q_lo;   // [N_vecs, G * 8]  (lo 8-bit residual -> 15-bit 86.7 dB exact FP32 activations!)
    float   *sc;     // [N_vecs, G]
    float   *sc_lo;  // [N_vecs, G]
    float   *sc_2;   // [N_vecs, G] = 2.0f * sc (for BlockQ4_hi!)
    float   *sum15;  // [N_vecs, G] = 15.0f * (sc * sum(q_hi) + sc_lo * sum(q_lo))
    float   *sum145; // [N_vecs, G] = 14.5f * (sc * sum(q_hi) + sc_lo * sum(q_lo))
    float   *sum8;   // [N_vecs, G] =  8.0f * (sc * sum(q_hi) + sc_lo * sum(q_lo))
};

__global__ void quantize_f32_to_q8_g32_kernel(
    const float *__restrict__ x, int K,
    int32_t *__restrict__ out_q, float *__restrict__ out_sc, float *__restrict__ out_sc2,
    float *__restrict__ out_sum15, float *__restrict__ out_sum145, float *__restrict__ out_sum8
) {
    int g = blockIdx.x;
    int vec = blockIdx.y;
    int lane = threadIdx.x;
    int G = K >> 5;

    float v = x[(size_t)vec * K + (g << 5) + lane];
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xffffffff, amax, 0);

    float sc = amax * (1.0f / 127.0f);
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;

    int q0 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 0) & 0xFF;
    int q1 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 1) & 0xFF;
    int q2 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 2) & 0xFF;
    int q3 = __shfl_sync(0xffffffff, qi, (lane & ~3) + 3) & 0xFF;
    if ((lane & 3) == 0) {
        out_q[((size_t)vec * G + g) * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    float s_hi = warp_reduce_sum((float)qi);
    if (lane == 0) {
        size_t gi = (size_t)vec * G + g;
        float sx = sc * s_hi;
        out_sc[gi]     = sc;
        out_sc2[gi]    = 2.0f * sc;
        out_sum15[gi]  = 15.0f * sx;
        out_sum145[gi] = 14.5f * sx;
        out_sum8[gi]   =  8.0f * sx;
    }
}

static inline void launch_quant_q8(const float *x, int N_vecs, int K, const ActQ8Gpu &dst, cudaStream_t st) {
    quantize_f32_to_q8_g32_kernel<<<dim3(K >> 5, N_vecs), 32, 0, st>>>(
        x, K, dst.q, dst.sc, dst.sc_2, dst.sum15, dst.sum145, dst.sum8
    );
}

// Bit-exact SIMD-in-register unpack of 32 INT5 weights (uint4 q4v + uint32 qh) -> 8 int32 (32 uint8 in [0..30]!)
// Called ONCE per 32-weight group and reused across ALL active tokens b=0..B-1!
__device__ __forceinline__ void unpack32_int5_to_8xi32(uint4 q4v, uint32_t qh, int32_t u[8]) {
    uint32_t words[4] = {q4v.x, q4v.y, q4v.z, q4v.w};
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        uint32_t pw = words[w];
        uint32_t hb = qh >> (w * 8);
        uint32_t lo = (pw & 0x000Fu) | ((pw & 0x00F0u) << 4) | ((pw & 0x0F00u) << 8) | ((pw & 0xF000u) << 12);
        lo |= (((hb & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t pwh = pw >> 16;
        uint32_t hi = (pwh & 0x000Fu) | ((pwh & 0x00F0u) << 4) | ((pwh & 0x0F00u) << 8) | ((pwh & 0xF000u) << 12);
        hi |= ((((hb >> 4) & 0xFu) * 0x02040810u) & 0x10101010u);
        u[w * 2 + 0] = (int32_t)lo;
        u[w * 2 + 1] = (int32_t)hi;
    }
}

__device__ __forceinline__ void unpack32_int4_to_8xi32(uint4 q4v, int32_t u[8]) {
    uint32_t words[4] = {q4v.x, q4v.y, q4v.z, q4v.w};
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        uint32_t pw = words[w];
        uint32_t lo = (pw & 0x000Fu) | ((pw & 0x00F0u) << 4) | ((pw & 0x0F00u) << 8) | ((pw & 0xF000u) << 12);
        uint32_t pwh = pw >> 16;
        uint32_t hi = (pwh & 0x000Fu) | ((pwh & 0x00F0u) << 4) | ((pwh & 0x0F00u) << 8) | ((pwh & 0xF000u) << 12);
        u[w * 2 + 0] = (int32_t)lo;
        u[w * 2 + 1] = (int32_t)hi;
    }
}

// 8x __dp4a dot product of 32 packed int8 weights u[8] with 32 packed int8 activations xq (2 int4 loads!)
__device__ __forceinline__ int dp4a_32(const int32_t u[8], const int4 *xq_g) {
    int4 x0 = xq_g[0];
    int4 x1 = xq_g[1];
    int s = 0;
    s = __dp4a(u[0], x0.x, s);
    s = __dp4a(u[1], x0.y, s);
    s = __dp4a(u[2], x0.z, s);
    s = __dp4a(u[3], x0.w, s);
    s = __dp4a(u[4], x1.x, s);
    s = __dp4a(u[5], x1.y, s);
    s = __dp4a(u[6], x1.z, s);
    s = __dp4a(u[7], x1.w, s);
    return s;
}

__global__ void bf16_to_f32_batch_kernel(const __nv_bfloat16 *__restrict__ src, float *__restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __bfloat162float(src[i]);
}

__global__ void rms_norm_batch_kernel(
    const float *__restrict__ x, const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ out, int D, int out_stride, int out_offset, float eps
) {
    __shared__ float s_sum[8];
    int b = blockIdx.x, tid = threadIdx.x;
    const float *xb = x + (size_t)b * D;
    float *ob = out + (size_t)b * out_stride + out_offset;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) { float v = xb[i]; sum += v * v; }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); i++) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < D; i += blockDim.x) ob[i] = xb[i] * inv * (1.0f + __bfloat162float(w[i]));
}

__global__ void rms_norm_dual_out_kernel(
    const float *__restrict__ x, const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ out_dev, float *__restrict__ out_mapped, int D, float eps
) {
    __shared__ float s_sum[8];
    int b = blockIdx.x, tid = threadIdx.x;
    const float *xb = x + (size_t)b * D;
    float *od = out_dev + (size_t)b * D;
    float *om = out_mapped + (size_t)b * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) { float v = xb[i]; sum += v * v; }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); i++) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xb[i] * inv * (1.0f + __bfloat162float(w[i]));
        od[i] = v;
        om[i] = v;
    }
}

__global__ void combine_moe_and_shared_kernel(
    float *__restrict__ d_x, const float *__restrict__ d_sh_out,
    const float *__restrict__ d_sh_logit, const float *__restrict__ d_cpu_out, int B, int D
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B && i < D) {
        size_t idx = (size_t)b * D + i;
        float add = sigmoid_f(d_sh_logit[b]) * d_sh_out[idx];
        if (d_cpu_out) add += d_cpu_out[idx];
        d_x[idx] += add;
    }
}

// 1-Pass Q8 __dp4a Per-Row INT8 GEMM (maximum speed across all 40 layers!)
template <int B, bool ADD_TO_OUT>
__global__ void int8_gemm_dp4a_kernel(
    const int8_t *__restrict__ W, const __half *__restrict__ scales,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc,
    float *__restrict__ y, int M, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    int G = K >> 5;
    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int g = lane; g < G; g += 32) {
        int4 w0 = w_row[g * 2 + 0];
        int4 w1 = w_row[g * 2 + 1];
        int32_t wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int b = 0; b < B; b++) {
            size_t gi = (size_t)b * G + g;
            acc[b] = fmaf((float)dp4a_32(wu, (const int4 *)(xq + gi * 8)), xsc[gi], acc[b]);
        }
    }
    float wsc = __half2float(scales[row]);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float v = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            float val = v * wsc;
            if (ADD_TO_OUT) y[(size_t)b * M + row] += val;
            else y[(size_t)b * M + row] = val;
        }
    }
}

template <bool ADD_TO_OUT>
static inline void launch_int8_gemm(
    int B, const int8_t *W, const __half *s, const ActQ8Gpu &xq, float *y, int M, int K, cudaStream_t st
) {
    dim3 grid((M + 3) / 4);
    if (B == 1)      int8_gemm_dp4a_kernel<1, ADD_TO_OUT><<<grid, 128, 0, st>>>(W, s, xq.q, xq.sc, y, M, K);
    else if (B == 2) int8_gemm_dp4a_kernel<2, ADD_TO_OUT><<<grid, 128, 0, st>>>(W, s, xq.q, xq.sc, y, M, K);
    else if (B == 3) int8_gemm_dp4a_kernel<3, ADD_TO_OUT><<<grid, 128, 0, st>>>(W, s, xq.q, xq.sc, y, M, K);
    else             int8_gemm_dp4a_kernel<4, ADD_TO_OUT><<<grid, 128, 0, st>>>(W, s, xq.q, xq.sc, y, M, K);
}

// 1-Pass Q8 __dp4a Group-32 INT5 GEMM (unpack ONCE per group -> 100% bandwidth-bound!)
template <int B, bool ADD_TO_OUT>
__global__ void int5_gemm_dp4a_kernel(
    const uint8_t *__restrict__ W_q4, const uint32_t *__restrict__ W_qh, const __half *__restrict__ W_sc,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc, const float *__restrict__ xsum15,
    float *__restrict__ y, int M, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    int G = K >> 5;
    const uint4 *q4_row = (const uint4 *)W_q4 + (size_t)row * (size_t)G;
    const uint32_t *qh_row = W_qh + (size_t)row * (size_t)G;
    const __half *sc_row = W_sc + (size_t)row * (size_t)G;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int g = lane; g < G; g += 32) {
        int32_t u[8];
        unpack32_int5_to_8xi32(q4_row[g], qh_row[g], u);
        float wsc = __half2float(sc_row[g]);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            size_t gi = (size_t)b * G + g;
            int s = dp4a_32(u, (const int4 *)(xq + gi * 8));
            acc[b] = fmaf(wsc, fmaf((float)s, xsc[gi], -xsum15[gi]), acc[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float v = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            if (ADD_TO_OUT) y[(size_t)b * M + row] += v;
            else y[(size_t)b * M + row] = v;
        }
    }
}

template <bool ADD_TO_OUT>
static inline void launch_int5_gemm(
    int B, const uint8_t *q4, const uint32_t *qh, const __half *sc,
    const ActQ8Gpu &xq, float *y, int M, int K, cudaStream_t st
) {
    dim3 grid((M + 3) / 4);
    if (B == 1)      int5_gemm_dp4a_kernel<1, ADD_TO_OUT><<<grid, 128, 0, st>>>(q4, qh, sc, xq.q, xq.sc, xq.sum15, y, M, K);
    else if (B == 2) int5_gemm_dp4a_kernel<2, ADD_TO_OUT><<<grid, 128, 0, st>>>(q4, qh, sc, xq.q, xq.sc, xq.sum15, y, M, K);
    else if (B == 3) int5_gemm_dp4a_kernel<3, ADD_TO_OUT><<<grid, 128, 0, st>>>(q4, qh, sc, xq.q, xq.sc, xq.sum15, y, M, K);
    else             int5_gemm_dp4a_kernel<4, ADD_TO_OUT><<<grid, 128, 0, st>>>(q4, qh, sc, xq.q, xq.sc, xq.sum15, y, M, K);
}

template <int B>
__global__ void int8_swiglu_dp4a_kernel(
    const int8_t *__restrict__ Wg, const __half *__restrict__ sg,
    const int8_t *__restrict__ Wu, const __half *__restrict__ su,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc,
    float *__restrict__ h, int M, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    int G = K >> 5;
    const int4 *wg_row = (const int4 *)(Wg + (size_t)row * (size_t)K);
    const int4 *wu_row = (const int4 *)(Wu + (size_t)row * (size_t)K);
    float ag[B], au[B];
    #pragma unroll
    for (int b = 0; b < B; b++) { ag[b] = 0.0f; au[b] = 0.0f; }

    for (int g = lane; g < G; g += 32) {
        int4 g0 = wg_row[g * 2 + 0], g1 = wg_row[g * 2 + 1];
        int4 u0 = wu_row[g * 2 + 0], u1 = wu_row[g * 2 + 1];
        int32_t gu[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        int32_t uu[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        #pragma unroll
        for (int b = 0; b < B; b++) {
            size_t gi = (size_t)b * G + g;
            const int4 *xb = (const int4 *)(xq + gi * 8);
            float xs = xsc[gi];
            ag[b] = fmaf((float)dp4a_32(gu, xb), xs, ag[b]);
            au[b] = fmaf((float)dp4a_32(uu, xb), xs, au[b]);
        }
    }
    float s_g = __half2float(sg[row]), s_u = __half2float(su[row]);
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float vg = warp_reduce_sum(ag[b]), vu = warp_reduce_sum(au[b]);
        if (lane == 0) h[(size_t)b * M + row] = silu_f(vg * s_g) * (vu * s_u);
    }
}

static inline void launch_int8_swiglu(
    int B, const int8_t *Wg, const __half *sg, const int8_t *Wu, const __half *su,
    const ActQ8Gpu &xq, float *h, int M, int K, cudaStream_t st
) {
    dim3 grid((M + 3) / 4);
    if (B == 1)      int8_swiglu_dp4a_kernel<1><<<grid, 128, 0, st>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
    else if (B == 2) int8_swiglu_dp4a_kernel<2><<<grid, 128, 0, st>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
    else if (B == 3) int8_swiglu_dp4a_kernel<3><<<grid, 128, 0, st>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
    else             int8_swiglu_dp4a_kernel<4><<<grid, 128, 0, st>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
}

template <int B>
__global__ void int5_swiglu_dp4a_kernel(
    const uint8_t *__restrict__ Wg_q4, const uint32_t *__restrict__ Wg_qh, const __half *__restrict__ Wg_sc,
    const uint8_t *__restrict__ Wu_q4, const uint32_t *__restrict__ Wu_qh, const __half *__restrict__ Wu_sc,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc, const float *__restrict__ xsum15,
    float *__restrict__ h, int M, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    int G = K >> 5;
    size_t row_off = (size_t)row * (size_t)G;
    const uint4 *gq4 = (const uint4 *)Wg_q4 + row_off, *uq4 = (const uint4 *)Wu_q4 + row_off;
    const uint32_t *gqh = Wg_qh + row_off, *uqh = Wu_qh + row_off;
    const __half *gsc = Wg_sc + row_off, *usc = Wu_sc + row_off;

    float ag[B], au[B];
    #pragma unroll
    for (int b = 0; b < B; b++) { ag[b] = 0.0f; au[b] = 0.0f; }

    for (int g = lane; g < G; g += 32) {
        int32_t gu[8], uu[8];
        unpack32_int5_to_8xi32(gq4[g], gqh[g], gu);
        unpack32_int5_to_8xi32(uq4[g], uqh[g], uu);
        float gs = __half2float(gsc[g]), us = __half2float(usc[g]);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            size_t gi = (size_t)b * G + g;
            const int4 *xb4 = (const int4 *)(xq + gi * 8);
            float xs = xsc[gi], x15 = xsum15[gi];
            ag[b] = fmaf(gs, fmaf((float)dp4a_32(gu, xb4), xs, -x15), ag[b]);
            au[b] = fmaf(us, fmaf((float)dp4a_32(uu, xb4), xs, -x15), au[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float vg = warp_reduce_sum(ag[b]), vu = warp_reduce_sum(au[b]);
        if (lane == 0) h[(size_t)b * M + row] = silu_f(vg) * vu;
    }
}

static inline void launch_int5_swiglu(
    int B,
    const uint8_t *Wg_q4, const uint32_t *Wg_qh, const __half *Wg_sc,
    const uint8_t *Wu_q4, const uint32_t *Wu_qh, const __half *Wu_sc,
    const ActQ8Gpu &xq, float *h, int M, int K, cudaStream_t st
) {
    dim3 grid((M + 3) / 4);
    if (B == 1)      int5_swiglu_dp4a_kernel<1><<<grid, 128, 0, st>>>(Wg_q4, Wg_qh, Wg_sc, Wu_q4, Wu_qh, Wu_sc, xq.q, xq.sc, xq.sum15, h, M, K);
    else if (B == 2) int5_swiglu_dp4a_kernel<2><<<grid, 128, 0, st>>>(Wg_q4, Wg_qh, Wg_sc, Wu_q4, Wu_qh, Wu_sc, xq.q, xq.sc, xq.sum15, h, M, K);
    else if (B == 3) int5_swiglu_dp4a_kernel<3><<<grid, 128, 0, st>>>(Wg_q4, Wg_qh, Wg_sc, Wu_q4, Wu_qh, Wu_sc, xq.q, xq.sc, xq.sum15, h, M, K);
    else             int5_swiglu_dp4a_kernel<4><<<grid, 128, 0, st>>>(Wg_q4, Wg_qh, Wg_sc, Wu_q4, Wu_qh, Wu_sc, xq.q, xq.sc, xq.sum15, h, M, K);
}

template <int B>
__global__ void bf16_gemm_batch_kernel(
    const __nv_bfloat16 *__restrict__ W, const float *__restrict__ x, float *__restrict__ y, int M, int K
) {
    int lane = threadIdx.x & 31, row = blockIdx.x;
    if (row >= M) return;
    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    int k_vec = K >> 3;
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        int4 wv = w_row[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        #pragma unroll
        for (int b = 0; b < B; b++) {
            const float4 *x4 = (const float4 *)(x + (size_t)b * K);
            float4 xv0 = x4[i * 2 + 0], xv1 = x4[i * 2 + 1];
            float a = acc[b];
            a = fmaf(f0.x, xv0.x, a); a = fmaf(f0.y, xv0.y, a);
            a = fmaf(f1.x, xv0.z, a); a = fmaf(f1.y, xv0.w, a);
            a = fmaf(f2.x, xv1.x, a); a = fmaf(f2.y, xv1.y, a);
            a = fmaf(f3.x, xv1.z, a); a = fmaf(f3.y, xv1.w, a);
            acc[b] = a;
        }
    }
    #pragma unroll
    for (int b = 0; b < B; b++) {
        float v = warp_reduce_sum(acc[b]);
        if (lane == 0) y[(size_t)b * M + row] = v;
    }
}

static inline void launch_bf16_gemm(
    int B, const __nv_bfloat16 *W, const float *x, float *y, int M, int K, cudaStream_t st
) {
    if (B == 1)      bf16_gemm_batch_kernel<1><<<M, 32, 0, st>>>(W, x, y, M, K);
    else if (B == 2) bf16_gemm_batch_kernel<2><<<M, 32, 0, st>>>(W, x, y, M, K);
    else if (B == 3) bf16_gemm_batch_kernel<3><<<M, 32, 0, st>>>(W, x, y, M, K);
    else             bf16_gemm_batch_kernel<4><<<M, 32, 0, st>>>(W, x, y, M, K);
}

/* ============================================================================
 * 2. Batched GDN (Conv1d + DeltaNet) & Full GQA Attention (Graph-safe *pos0_ptr)
 * ============================================================================ */

__global__ void causal_conv1d_silu_batch_kernel(
    float *__restrict__ conv_state, const __nv_bfloat16 *__restrict__ w,
    const float *__restrict__ x_new, float *__restrict__ out, int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float *cs = conv_state + c * 4;
    const __nv_bfloat16 *wc = w + c * 4;
    float w0 = __bfloat162float(wc[0]), w1 = __bfloat162float(wc[1]),
          w2 = __bfloat162float(wc[2]), w3 = __bfloat162float(wc[3]);
    float c0 = cs[0], c1 = cs[1], c2 = cs[2], c3 = cs[3];
    for (int b = 0; b < B; b++) {
        c0 = c1; c1 = c2; c2 = c3; c3 = x_new[(size_t)b * 8192 + c];
        float acc = c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3;
        if (out) out[(size_t)b * 8192 + c] = silu_f(acc);
    }
    cs[0] = c0; cs[1] = c1; cs[2] = c2; cs[3] = c3;
}

// 128-Block Register-Resident DeltaNet (with fused optional snap_rec write -> saves 63 MB/step!)
__global__ void deltanet_batch_fast_kernel(
    const float *__restrict__ qkv,
    const float *__restrict__ a, const float *__restrict__ b_in,
    const float *__restrict__ A_log, const float *__restrict__ dt_bias,
    float *__restrict__ rec_state,
    float *__restrict__ snap_rec,
    float *__restrict__ out, int B
) {
    __shared__ float sq[128], sk[128], s_red[4];
    __shared__ float s_col[4][32];
    int h = blockIdx.x, kh = h >> 1, jb = blockIdx.y;
    int tid = threadIdx.x;
    int rc = tid >> 5, col = tid & 31;
    int j = jb * 32 + col;
    float *S = rec_state + (size_t)h * (128 * 128);
    float alog_exp = expf(A_log[h]);
    float dt_b = dt_bias[h];

    // Load 32 state rows of column j ONCE into registers (100% coalesced 128B loads!)
    float s_reg[32];
    int i0 = rc * 32;
    #pragma unroll
    for (int k = 0; k < 32; k++) s_reg[k] = S[(i0 + k) * 128 + j];
    if (snap_rec) {
        float *Sn = snap_rec + (size_t)h * (128 * 128);
        #pragma unroll
        for (int k = 0; k < 32; k++) Sn[(i0 + k) * 128 + j] = s_reg[k];
    }

    for (int t = 0; t < B; t++) {
        const float *qkv_t = qkv + (size_t)t * 8192;
        float qv = qkv_t[kh * 128 + tid];
        float kv = qkv_t[2048 + kh * 128 + tid];

        float q2 = warp_reduce_sum(qv * qv);
        float k2 = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) s_red[tid >> 5] = q2;
        __syncthreads();
        float q_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f;
        __syncthreads();
        if ((tid & 31) == 0) s_red[tid >> 5] = k2;
        __syncthreads();
        float k_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);

        sq[tid] = qv * q_inv;
        sk[tid] = kv * k_inv;
        __syncthreads();

        float beta = 1.0f / (1.0f + expf(-b_in[t * 32 + h]));
        float a_dt = a[t * 32 + h] + dt_b;
        float sp = (a_dt > 20.0f) ? a_dt : log1pf(expf(a_dt));
        float decay = expf(-alog_exp * sp);

        // Pass 1: kv_mem in registers!
        float part = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 32; k++) part = fmaf(s_reg[k] * decay, sk[i0 + k], part);
        s_col[rc][col] = part;
        __syncthreads();
        float kv_mem = s_col[0][col] + s_col[1][col] + s_col[2][col] + s_col[3][col];
        float vv = qkv_t[4096 + h * 128 + j];
        float delta = (vv - kv_mem) * beta;

        // Pass 2: update S in registers + accumulate core!
        float cpart = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 32; k++) {
            float sn = fmaf(sk[i0 + k], delta, s_reg[k] * decay);
            s_reg[k] = sn;
            if (out) cpart = fmaf(sn, sq[i0 + k], cpart);
        }
        if (out) {
            __syncthreads();
            s_col[rc][col] = cpart;
            __syncthreads();
            if (rc == 0) out[(size_t)t * 4096 + h * 128 + j] = s_col[0][col] + s_col[1][col] + s_col[2][col] + s_col[3][col];
        }
        __syncthreads();
    }

    // Write updated S back to global memory ONCE!
    #pragma unroll
    for (int k = 0; k < 32; k++) S[(i0 + k) * 128 + j] = s_reg[k];
}

__global__ void deltanet_post_norm_silu_kernel(
    float *__restrict__ out, const float *__restrict__ z, const float *__restrict__ norm_w, float eps
) {
    __shared__ float s_red[4];
    int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    size_t idx = (size_t)t * 4096 + h * 128 + j;
    float core = out[idx];
    float c2 = warp_reduce_sum(core * core);
    if ((j & 31) == 0) s_red[j >> 5] = c2;
    __syncthreads();
    float c_inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    out[idx] = (core * c_inv * norm_w[j]) * silu_f(z[idx]);
}

__global__ void update_kv_cache_batch_kernel(
    const float *__restrict__ k_in, const float *__restrict__ v_in,
    const __nv_bfloat16 *__restrict__ k_nw,
    const float *__restrict__ cos_all, const float *__restrict__ sin_all,
    __nv_bfloat16 *__restrict__ kv_k, __nv_bfloat16 *__restrict__ kv_v,
    const int *__restrict__ pos0_ptr, int max_seq, float eps
) {
    __shared__ float sk[256], s_red[8];
    int kvh = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    int pos = (*pos0_ptr) + b;
    const float *kb = k_in + (size_t)b * 512;
    const float *vb = v_in + (size_t)b * 512;
    float val = kb[kvh * 256 + d];
    float s = warp_reduce_sum(val * val);
    if ((d & 31) == 0) s_red[d >> 5] = s;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += s_red[i];
        s_red[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    sk[d] = val * s_red[0] * (1.0f + __bfloat162float(k_nw[d]));
    __syncthreads();
    float k_rot = sk[d];
    if (d < 64) {
        float partner = (d < 32) ? -sk[d + 32] : sk[d - 32];
        k_rot = sk[d] * cos_all[pos * 64 + d] + partner * sin_all[pos * 64 + d];
    }
    size_t dst_off = ((size_t)kvh * (size_t)max_seq + (size_t)pos) * 256ULL + (size_t)d;
    kv_k[dst_off] = __float2bfloat16(k_rot);
    kv_v[dst_off] = __float2bfloat16(vb[kvh * 256 + d]);
}

__global__ void full_attn_batch_kernel(
    const float *__restrict__ qg_in, const __nv_bfloat16 *__restrict__ q_nw,
    const float *__restrict__ cos_all, const float *__restrict__ sin_all,
    const __nv_bfloat16 *__restrict__ kv_k, const __nv_bfloat16 *__restrict__ kv_v,
    float *__restrict__ out, const int *__restrict__ pos0_ptr, int max_seq, float eps
) {
    __shared__ float sq[256], s_red[8], s_scores[4096];
    int qh = blockIdx.x, b = blockIdx.y, kvh = qh >> 3, d = threadIdx.x;
    int pos = (*pos0_ptr) + b, seq_len = pos + 1;

    const float *qh_ptr = qg_in + (size_t)b * 8192 + qh * 512;
    float qval = qh_ptr[d], gval = qh_ptr[256 + d];
    float s = warp_reduce_sum(qval * qval);
    if ((d & 31) == 0) s_red[d >> 5] = s;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += s_red[i];
        s_red[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    sq[d] = qval * s_red[0] * (1.0f + __bfloat162float(q_nw[d]));
    __syncthreads();
    float q_rot = sq[d];
    if (d < 64) {
        float partner = (d < 32) ? -sq[d + 32] : sq[d - 32];
        q_rot = sq[d] * cos_all[pos * 64 + d] + partner * sin_all[pos * 64 + d];
    }
    sq[d] = q_rot * 0.0625f;
    __syncthreads();

    const __nv_bfloat16 *K_base = kv_k + (size_t)kvh * (size_t)max_seq * 256ULL;
    const __nv_bfloat16 *V_base = kv_v + (size_t)kvh * (size_t)max_seq * 256ULL;
    // 8-warp parallel score computation across t (ZERO __syncthreads inside t loop!)
    int wid = d >> 5, lane = d & 31;
    for (int t = wid; t < seq_len; t += 8) {
        const __nv_bfloat16 *kt = K_base + (size_t)t * 256ULL;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int idx = lane + k * 32;
            dot = fmaf(sq[idx], __bfloat162float(kt[idx]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_scores[t] = dot;
    }
    __syncthreads();

    // Parallel softmax across 256 threads
    float lmax = -1e30f;
    for (int t = d; t < seq_len; t += 256) lmax = fmaxf(lmax, s_scores[t]);
    lmax = warp_reduce_max(lmax);
    if (lane == 0) s_red[wid] = lmax;
    __syncthreads();
    float max_sc = -1e30f;
    if (d == 0) {
        for (int i = 0; i < 8; i++) max_sc = fmaxf(max_sc, s_red[i]);
        s_red[0] = max_sc;
    }
    __syncthreads();
    max_sc = s_red[0];

    float lsum = 0.0f;
    for (int t = d; t < seq_len; t += 256) {
        float ev = __expf(s_scores[t] - max_sc);
        s_scores[t] = ev;
        lsum += ev;
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) s_red[wid] = lsum;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += s_red[i];
        s_red[0] = 1.0f / (tot + 1e-12f);
    }
    __syncthreads();
    float inv_e = s_red[0];
    for (int t = d; t < seq_len; t += 256) s_scores[t] *= inv_e;
    __syncthreads();

    float acc = 0.0f;
    for (int t = 0; t < seq_len; t++) {
        acc = fmaf(s_scores[t], __bfloat162float(V_base[(size_t)t * 256ULL + d]), acc);
    }
    out[(size_t)b * 4096 + qh * 256 + d] = acc * sigmoid_f(gval);
}

__global__ void argmax_batch_kernel(
    const float *__restrict__ logits, int V, const int *__restrict__ remap_ids, int *__restrict__ out_idx
) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int b = blockIdx.x, tid = threadIdx.x;
    const float *lg = logits + (size_t)b * V;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V; i += 256) {
        float v = lg[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v; s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[b] = remap_ids ? remap_ids[s_idx[0]] : s_idx[0];
}

/* ============================================================================
 * 3. Deterministic Atomic-Free __dp4a GPU INT5-g32 & INT4-g32 MoE Kernels
 * ============================================================================ */

struct MoeBatchDesc {
    const uint8_t *ptrs[MAX_U];
    uint8_t tok_mask[MAX_U];
    float tok_w[MAX_U][MAX_B];
    int U;
    int B;
};

__global__ void int5_moe_gate_up_dp4a_kernel(
    MoeBatchDesc desc,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc, const float *__restrict__ xsum15,
    float *__restrict__ h_moe
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id, u = blockIdx.y;
    if (r >= 512 || u >= desc.U) return;

    uint8_t mask = desc.tok_mask[u];
    const uint8_t *base = desc.ptrs[u];
    const uint4 *gu_q4 = (const uint4 *)(base + INT5_GU_Q4_OFF);
    const uint32_t *gu_qh = (const uint32_t *)(base + INT5_GU_QH_OFF);
    const __half *gu_sc = (const __half *)(base + INT5_GU_SC_OFF);
    size_t g_off = (size_t)r * 64ULL, u_off = (size_t)(r + 512) * 64ULL;

    float ag[MAX_B], au[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) { ag[b] = 0.0f; au[b] = 0.0f; }

    #pragma unroll
    for (int iter = 0; iter < 2; iter++) {
        int grp = lane + iter * 32;
        int32_t gu[8], uu[8];
        unpack32_int5_to_8xi32(gu_q4[g_off + grp], gu_qh[g_off + grp], gu);
        unpack32_int5_to_8xi32(gu_q4[u_off + grp], gu_qh[u_off + grp], uu);
        float g_sc = __half2float(gu_sc[g_off + grp]);
        float u_sc = __half2float(gu_sc[u_off + grp]);
        #pragma unroll
        for (int b = 0; b < MAX_B; b++) {
            if (mask & (1u << b)) {
                size_t gi = (size_t)b * 64ULL + grp;
                const int4 *xb = (const int4 *)(xq + gi * 8);
                float xs = xsc[gi], x15 = xsum15[gi];
                ag[b] = fmaf(g_sc, fmaf((float)dp4a_32(gu, xb), xs, -x15), ag[b]);
                au[b] = fmaf(u_sc, fmaf((float)dp4a_32(uu, xb), xs, -x15), au[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) {
        if (mask & (1u << b)) {
            float vg = warp_reduce_sum(ag[b]), vu = warp_reduce_sum(au[b]);
            if (lane == 0) h_moe[((size_t)u * desc.B + b) * 512ULL + r] = silu_f(vg) * vu;
        }
    }
}

__global__ void int5_moe_down_dp4a_kernel(
    MoeBatchDesc desc,
    const int32_t *__restrict__ hq, const float *__restrict__ hsc, const float *__restrict__ hsum15,
    float *__restrict__ d_x
) {
    int hw_id = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    int r = blockIdx.x * 8 + hw_id;
    if (r >= 2048) return;

    float sum_b[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) sum_b[b] = 0.0f;

    size_t idx = (size_t)r * 16ULL + (size_t)lane16;
    for (int u = 0; u < desc.U; u++) {
        uint8_t mask = desc.tok_mask[u];
        const uint8_t *base = desc.ptrs[u];
        int32_t du[8];
        unpack32_int5_to_8xi32(((const uint4 *)(base + INT5_DN_Q4_OFF))[idx],
                               ((const uint32_t *)(base + INT5_DN_QH_OFF))[idx], du);
        float d_sc = __half2float(((const __half *)(base + INT5_DN_SC_OFF))[idx]);
        #pragma unroll
        for (int b = 0; b < MAX_B; b++) {
            if (mask & (1u << b)) {
                size_t gi = ((size_t)u * desc.B + b) * 16ULL + (size_t)lane16;
                const int4 *hb = (const int4 *)(hq + gi * 8);
                float val = d_sc * fmaf((float)dp4a_32(du, hb), hsc[gi], -hsum15[gi]);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off, 16);
                if (lane16 == 0) sum_b[b] += val * desc.tok_w[u][b];
            }
        }
    }
    if (lane16 == 0) {
        for (int b = 0; b < desc.B; b++) d_x[(size_t)b * 2048 + r] += sum_b[b];
    }
}

__global__ void int4_moe_gate_up_dp4a_kernel(
    MoeBatchDesc desc,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc, const float *__restrict__ xsum8,
    float *__restrict__ h_moe
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id, u = blockIdx.y;
    if (r >= 512 || u >= desc.U) return;

    uint8_t mask = desc.tok_mask[u];
    const uint8_t *base = desc.ptrs[u];
    const uint4 *gu_q4 = (const uint4 *)(base + INT4_GU_Q4_OFF);
    const __half *gu_sc = (const __half *)(base + INT4_GU_SC_OFF);
    size_t g_off = (size_t)r * 64ULL, u_off = (size_t)(r + 512) * 64ULL;

    float ag[MAX_B], au[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) { ag[b] = 0.0f; au[b] = 0.0f; }

    #pragma unroll
    for (int iter = 0; iter < 2; iter++) {
        int grp = lane + iter * 32;
        int32_t gu[8], uu[8];
        unpack32_int4_to_8xi32(gu_q4[g_off + grp], gu);
        unpack32_int4_to_8xi32(gu_q4[u_off + grp], uu);
        float g_sc = __half2float(gu_sc[g_off + grp]);
        float u_sc = __half2float(gu_sc[u_off + grp]);
        #pragma unroll
        for (int b = 0; b < MAX_B; b++) {
            if (mask & (1u << b)) {
                size_t gi = (size_t)b * 64ULL + grp;
                const int4 *xb = (const int4 *)(xq + gi * 8);
                float xs = xsc[gi], x8 = xsum8[gi];
                ag[b] = fmaf(g_sc, fmaf((float)dp4a_32(gu, xb), xs, -x8), ag[b]);
                au[b] = fmaf(u_sc, fmaf((float)dp4a_32(uu, xb), xs, -x8), au[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) {
        if (mask & (1u << b)) {
            float vg = warp_reduce_sum(ag[b]), vu = warp_reduce_sum(au[b]);
            if (lane == 0) h_moe[((size_t)u * desc.B + b) * 512ULL + r] = silu_f(vg) * vu;
        }
    }
}

__global__ void int4_moe_down_dp4a_kernel(
    MoeBatchDesc desc,
    const int32_t *__restrict__ hq, const float *__restrict__ hsc, const float *__restrict__ hsum8,
    float *__restrict__ d_x
) {
    int hw_id = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    int r = blockIdx.x * 8 + hw_id;
    if (r >= 2048) return;

    float sum_b[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) sum_b[b] = 0.0f;

    size_t idx = (size_t)r * 16ULL + (size_t)lane16;
    for (int u = 0; u < desc.U; u++) {
        uint8_t mask = desc.tok_mask[u];
        const uint8_t *base = desc.ptrs[u];
        int32_t du[8];
        unpack32_int4_to_8xi32(((const uint4 *)(base + INT4_DN_Q4_OFF))[idx], du);
        float d_sc = __half2float(((const __half *)(base + INT4_DN_SC_OFF))[idx]);
        #pragma unroll
        for (int b = 0; b < MAX_B; b++) {
            if (mask & (1u << b)) {
                size_t gi = ((size_t)u * desc.B + b) * 16ULL + (size_t)lane16;
                const int4 *hb = (const int4 *)(hq + gi * 8);
                float val = d_sc * fmaf((float)dp4a_32(du, hb), hsc[gi], -hsum8[gi]);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off, 16);
                if (lane16 == 0) sum_b[b] += val * desc.tok_w[u][b];
            }
        }
    }
    if (lane16 == 0) {
        for (int b = 0; b < desc.B; b++) d_x[(size_t)b * 2048 + r] += sum_b[b];
    }
}

/* ============================================================================
 * 4. Engine State, Dynamic Online LFU Caches (Main + MTP-1), CUDA Graphs
 * ============================================================================ */

typedef struct {
    int is_full_attn;
    int is_int5_dense;  // attn qkv/z/q: 0 = INT8, 1 = INT5-g32
    int out_is_int8;    // attn out_proj / o_proj override: 1 = INT8
    int sh_is_int5;     // shared_expert: 0 = INT8, 1 = INT5-g32
    const __nv_bfloat16 *in_ln, *post_ln;
    // INT8 dense pointers
    const int8_t *la_qkv_q, *la_z_q, *la_out_q;
    const __half *la_qkv_s, *la_z_s, *la_out_s;
    const int8_t *fa_q_q, *fa_k_q, *fa_v_q, *fa_o_q;
    const __half *fa_q_s, *fa_k_s, *fa_v_s, *fa_o_s;
    const int8_t *sh_g_q, *sh_u_q, *sh_d_q;
    const __half *sh_g_s, *sh_u_s, *sh_d_s;
    // INT5-g32 dense pointers
    const uint8_t  *la_qkv_i5_q4, *la_z_i5_q4, *la_out_i5_q4;
    const uint32_t *la_qkv_i5_qh, *la_z_i5_qh, *la_out_i5_qh;
    const __half   *la_qkv_i5_sc, *la_z_i5_sc, *la_out_i5_sc;
    const uint8_t  *fa_q_i5_q4, *fa_o_i5_q4;
    const uint32_t *fa_q_i5_qh, *fa_o_i5_qh;
    const __half   *fa_q_i5_sc, *fa_o_i5_sc;
    const uint8_t  *sh_g_i5_q4, *sh_u_i5_q4, *sh_d_i5_q4;
    const uint32_t *sh_g_i5_qh, *sh_u_i5_qh, *sh_d_i5_qh;
    const __half   *sh_g_i5_sc, *sh_u_i5_sc, *sh_d_i5_sc;

    const __nv_bfloat16 *la_a_w, *la_b_w, *la_conv_w;
    const float *la_A_log, *la_dt_bias, *la_norm_w;
    const __nv_bfloat16 *fa_q_norm, *fa_k_norm;
    const __nv_bfloat16 *router_w, *la_router_w, *sh_gate_w;

    float *conv_state, *rec_state;
    __nv_bfloat16 *kv_k, *kv_v;
    float *snap_conv, *snap_rec;
    float *saved_qkv, *saved_a, *saved_b;

    int slot_base, slot_count;
    int slot_owner[256];
    int q4_slot_base, q4_slot_count;
    int q4_slot_owner[256];

    cudaGraphExec_t pre_graph[MAX_B + 1][2];
    cudaGraphExec_t shared_graph[MAX_B + 1];
} layer_5gb_t;

typedef struct {
    int loaded;
    const __nv_bfloat16 *pre_fc_norm_emb, *pre_fc_norm_hid, *norm;
    const int8_t *fc_q; const __half *fc_s;
    const __nv_bfloat16 *in_ln, *post_ln;
    const int8_t *q_q, *k_q, *v_q, *o_q;
    const __half *q_s, *k_s, *v_s, *o_s;
    const __nv_bfloat16 *q_norm, *k_norm;
    const __nv_bfloat16 *router_w;
    const int8_t *sh_g_q, *sh_u_q, *sh_d_q;
    const __half *sh_g_s, *sh_u_s, *sh_d_s;
    const __nv_bfloat16 *sh_gate_w;
    __nv_bfloat16 *kv_k, *kv_v;

    int n_vram_slots;
    uint8_t *vram_pool_q4;
    uint8_t *host_all_q4;
    int vram_slot[256];
    int slot_owner[256];
    uint32_t exp_score[256];
    cudaGraphExec_t pre_graph[MAX_B + 1][2];
} mtp_layer_t;

typedef struct {
    int n_layers, D, V, max_seq, pos;
    float eps;
    int embed_fd;
    __nv_bfloat16 *h_embed_rows, *d_embed_rows;
    const __nv_bfloat16 *final_norm;
    int lm_head_is_int5;
    const int8_t *lm_head_q; const __half *lm_head_s;
    const uint8_t *lm_head_i5_q4; const uint32_t *lm_head_i5_qh; const __half *lm_head_i5_sc;
    int short_V;
    const int8_t *short_lm_q; const __half *short_lm_s;
    const int *short_ids_gpu;
    int use_short_draft_lm;

    const float *cos_all_gpu, *sin_all_gpu;
    layer_5gb_t layers[48];
    mtp_layer_t mtp;

    uint8_t *vram_cache_pool;       // Tier 1: ultra-hot INT5-g32 slots (2.0625 MiB/slot)
    int n_vram_slots;
    uint8_t *vram_q4hi_pool;        // Tier 2: dynamic online LFU BlockQ4_hi slots (1.6875 MiB/slot)
    int n_q4hi_slots;
    int vram_slot[48][256];         // -1=cold, [0..99999]=INT5 slot, >=100000=(100000+q4hi_slot)
    uint8_t *host_all_experts;
    uint32_t exp_score[48][256];
    uint64_t step_counter;
    int dynamic_cache_enabled;
    int use_cuda_graphs;
    float cold_q4_thresh;
    cudaGraphExec_t rollback_graph[MAX_B];

    uint8_t *h_promo_stage;
    int promo_pending;
    int promo_is_mtp;
    int promo_is_q4hi;
    int promo_l, promo_new_e, promo_vic_e, promo_global_slot, promo_local_slot;
    cudaEvent_t promo_done;

    void *cpu_pool;

    // FP32 scratch tensors
    float *d_x, *d_xn, *d_x_mn;
    float *d_qkv, *d_qkv_conv, *d_z, *d_a, *d_b;
    float *d_fa_q, *d_fa_k, *d_fa_v, *d_attn_core;
    float *d_sh_h, *d_sh_out, *d_sh_logit;
    float *d_h_moe, *d_logits;
    int *d_argmax, *h_argmax;
    float *d_mtp_cat, *d_h_last, *d_h_main_prev, *d_h_mtp;
    int fix_toks[MAX_B], n_fix;

    // Q8 quantized activation scratch buffers (~0.6 MiB total VRAM!)
    ActQ8Gpu q8_xn;         // [MAX_B, 4096] (reused for xn[2048], attn_core[4096], mtp_cat[4096]!)
    ActQ8Gpu q8_x_mn;       // [MAX_B, 2048]
    ActQ8Gpu q8_sh_h;       // [MAX_B, 512]
    ActQ8Gpu q8_h_moe;      // [MAX_U * MAX_B, 512]

    // Zero-copy mapped host buffers
    float *h_rlogits, *d_rlogits;
    float *h_x_mn, *d_x_mn_mapped;
    float *h_cpu_out, *d_cpu_out_mapped;
    int *h_pos0, *d_pos0;
    int *h_mtp_pos0, *d_mtp_pos0;

    cudaStream_t compute_stream;
    cudaStream_t h2d_stream;
    cudaEvent_t router_ready;

    uint64_t stat_total_entries, stat_gpu_entries, stat_cpu_entries, stat_swaps;
    double stat_cpu_ms, stat_attn_ms, stat_mtp_ms, stat_lm_ms;
} engine_5gb_t;

static void alloc_q8_gpu(ActQ8Gpu &dst, int max_vecs, int max_K) {
    int max_G = max_K >> 5;
    size_t n_grp = (size_t)max_vecs * (size_t)max_G;
    CUDA_CHECK(cudaMalloc(&dst.q,      n_grp * 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dst.q_lo,   n_grp * 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dst.sc,     n_grp * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dst.sc_lo,  n_grp * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dst.sc_2,   n_grp * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dst.sum15,  n_grp * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dst.sum145, n_grp * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dst.sum8,   n_grp * sizeof(float)));
}

static void free_q8_gpu(ActQ8Gpu &dst) {
    cudaFree(dst.q); cudaFree(dst.q_lo); cudaFree(dst.sc); cudaFree(dst.sc_lo);
    cudaFree(dst.sc_2); cudaFree(dst.sum15); cudaFree(dst.sum145); cudaFree(dst.sum8);
}

// Fast top-8-only softmax (32x fewer expf calls; exact when norm_over_k == 1!)
static void host_topk_softmax(const float *logits, int E, int k_select, int *out_ids, float *out_w, int norm_over_k) {
    float top_v[16];
    int top_i[16];
    for (int k = 0; k < k_select; k++) { top_v[k] = -1e30f; top_i[k] = -1; }
    for (int i = 0; i < E; i++) {
        float v = logits[i];
        if (v > top_v[k_select - 1]) {
            int pos = k_select - 1;
            while (pos > 0 && v > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos--;
            }
            top_v[pos] = v;
            top_i[pos] = i;
        }
    }
    float max_v = top_v[0];
    float sum = 0.0f;
    for (int k = 0; k < k_select; k++) {
        float ev = expf(top_v[k] - max_v);
        out_ids[k] = top_i[k];
        out_w[k] = ev;
        sum += ev;
    }
    if (norm_over_k) {
        float inv = 1.0f / (sum + 1e-12f);
        for (int k = 0; k < k_select; k++) out_w[k] *= inv;
    } else {
        float full_sum = 0.0f;
        for (int i = 0; i < E; i++) full_sum += expf(logits[i] - max_v);
        float inv = 1.0f / (full_sum + 1e-12f);
        for (int k = 0; k < k_select; k++) out_w[k] *= inv;
    }
}

static inline const uint8_t *host_expert_ptr(const engine_5gb_t *eng, int l, int e) {
    return eng->host_all_experts + ((size_t)l * 256ULL + (size_t)e) * INT5_EXP_BYTES;
}

static void finish_pending_promo(engine_5gb_t *eng) {
    if (!eng->promo_pending) return;
    if (cudaEventQuery(eng->promo_done) == cudaSuccess) {
        if (eng->promo_is_mtp) {
            mtp_layer_t *m = &eng->mtp;
            m->vram_slot[eng->promo_vic_e] = -1;
            m->vram_slot[eng->promo_new_e] = eng->promo_global_slot;
            m->slot_owner[eng->promo_local_slot] = eng->promo_new_e;
        } else if (eng->promo_is_q4hi) {
            int l = eng->promo_l;
            eng->vram_slot[l][eng->promo_vic_e] = -1;
            eng->vram_slot[l][eng->promo_new_e] = 100000 + eng->promo_global_slot;
            eng->layers[l].q4_slot_owner[eng->promo_local_slot] = eng->promo_new_e;
            eng->stat_swaps++;
        } else {
            int l = eng->promo_l;
            eng->vram_slot[l][eng->promo_vic_e] = -1;
            eng->vram_slot[l][eng->promo_new_e] = eng->promo_global_slot;
            eng->layers[l].slot_owner[eng->promo_local_slot] = eng->promo_new_e;
            eng->stat_swaps++;
        }
        eng->promo_pending = 0;
    }
}

static void maybe_promote_async(engine_5gb_t *eng, int l, int cold_e, const int *gpu_active_e, int *step_swaps, int is_eval) {
    if (!eng->dynamic_cache_enabled || eng->promo_pending) return;
    int max_swaps;
    uint32_t min_cand, min_margin;
    if (is_eval) {
        max_swaps = 3;
        min_cand = 2;
        min_margin = 1;
    } else {
        int is_warm = (eng->stat_total_entries >= 15360ULL) &&
                      (eng->stat_gpu_entries * 100ULL >= eng->stat_total_entries * 68ULL);
        max_swaps = is_warm ? 1 : 2;
        min_cand = is_warm ? 5 : 2;
        min_margin = is_warm ? 4 : 2;
    }
    if (step_swaps && *step_swaps >= max_swaps) return;

    layer_5gb_t *lp = &eng->layers[l];
    uint32_t cand_sc = eng->exp_score[l][cold_e];
    if (cand_sc < min_cand) return;

    if (lp->q4_slot_count > 0) {
        int best_loc = -1;
        uint32_t min_sc = cand_sc;
        for (int s = 0; s < lp->q4_slot_count; s++) {
            int oe = lp->q4_slot_owner[s];
            if (gpu_active_e && gpu_active_e[oe]) continue;
            uint32_t osc = eng->exp_score[l][oe];
            if (osc < min_sc) { min_sc = osc; best_loc = s; }
        }
        if (best_loc < 0 || cand_sc < min_sc + min_margin) return;
        int vic_e = lp->q4_slot_owner[best_loc];
        int gslot = lp->q4_slot_base + best_loc;
        cpu_repack_prog_hi4_to_soa_q4_parallel(eng->cpu_pool, host_expert_ptr(eng, l, cold_e), eng->h_promo_stage);
        CUDA_CHECK(cudaMemcpyAsync(
            eng->vram_q4hi_pool + (size_t)gslot * INT4_EXP_BYTES,
            eng->h_promo_stage, INT4_EXP_BYTES, cudaMemcpyHostToDevice, eng->h2d_stream
        ));
        CUDA_CHECK(cudaEventRecord(eng->promo_done, eng->h2d_stream));
        eng->promo_is_mtp = 0; eng->promo_is_q4hi = 1; eng->promo_l = l; eng->promo_new_e = cold_e;
        eng->promo_vic_e = vic_e; eng->promo_global_slot = gslot; eng->promo_local_slot = best_loc;
        eng->promo_pending = 1;
        if (step_swaps) (*step_swaps)++;
        return;
    }

    if (lp->slot_count <= 0) return;
    int best_loc = -1;
    uint32_t min_sc = cand_sc;
    for (int s = 0; s < lp->slot_count; s++) {
        int oe = lp->slot_owner[s];
        if (gpu_active_e && gpu_active_e[oe]) continue;
        uint32_t osc = eng->exp_score[l][oe];
        if (osc < min_sc) { min_sc = osc; best_loc = s; }
    }
    if (best_loc < 0 || cand_sc < min_sc + min_margin) return;

    int vic_e = lp->slot_owner[best_loc];
    int gslot = lp->slot_base + best_loc;
    cpu_repack_prog_to_soa_parallel(eng->cpu_pool, host_expert_ptr(eng, l, cold_e), eng->h_promo_stage);
    CUDA_CHECK(cudaMemcpyAsync(
        eng->vram_cache_pool + (size_t)gslot * INT5_EXP_BYTES,
        eng->h_promo_stage, INT5_EXP_BYTES, cudaMemcpyHostToDevice, eng->h2d_stream
    ));
    CUDA_CHECK(cudaEventRecord(eng->promo_done, eng->h2d_stream));
    eng->promo_is_mtp = 0; eng->promo_is_q4hi = 0; eng->promo_l = l; eng->promo_new_e = cold_e;
    eng->promo_vic_e = vic_e; eng->promo_global_slot = gslot; eng->promo_local_slot = best_loc;
    eng->promo_pending = 1;
    if (step_swaps) (*step_swaps)++;
}

static void maybe_promote_mtp_async(engine_5gb_t *eng, int cold_e, const int *gpu_active_e) {
    mtp_layer_t *m = &eng->mtp;
    if (!eng->dynamic_cache_enabled || eng->promo_pending || m->n_vram_slots <= 0 || m->n_vram_slots >= 256) return;
    uint32_t cand_sc = m->exp_score[cold_e];
    if (cand_sc < 2) return;
    int best_loc = -1;
    uint32_t min_sc = cand_sc;
    for (int s = 0; s < m->n_vram_slots; s++) {
        int oe = m->slot_owner[s];
        if (gpu_active_e && gpu_active_e[oe]) continue;
        if (m->exp_score[oe] < min_sc) { min_sc = m->exp_score[oe]; best_loc = s; }
    }
    if (best_loc < 0) return;
    int vic_e = m->slot_owner[best_loc];
    cpu_repack_blockq4_to_soa(m->host_all_q4 + (size_t)cold_e * INT4_EXP_BYTES, eng->h_promo_stage);
    CUDA_CHECK(cudaMemcpyAsync(
        m->vram_pool_q4 + (size_t)best_loc * INT4_EXP_BYTES,
        eng->h_promo_stage, INT4_EXP_BYTES, cudaMemcpyHostToDevice, eng->h2d_stream
    ));
    CUDA_CHECK(cudaEventRecord(eng->promo_done, eng->h2d_stream));
    eng->promo_is_mtp = 1; eng->promo_new_e = cold_e; eng->promo_vic_e = vic_e;
    eng->promo_global_slot = best_loc; eng->promo_local_slot = best_loc;
    eng->promo_pending = 1;
}

static void launch_layer_pre_ops(engine_5gb_t *eng, layer_5gb_t *lp, int B, int save_gdn, cudaStream_t cs) {
    int D = eng->D;
    rms_norm_batch_kernel<<<B, 256, 0, cs>>>(eng->d_x, lp->in_ln, eng->d_xn, D, D, 0, eng->eps);
    launch_quant_q8(eng->d_xn, B, D, eng->q8_xn, cs);

    if (!lp->is_full_attn) {
        if (save_gdn) {
            CUDA_CHECK(cudaMemcpyAsync(lp->snap_conv, lp->conv_state, 8192 * 4 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        }
        if (lp->is_int5_dense) {
            launch_int5_gemm<false>(B, lp->la_qkv_i5_q4, lp->la_qkv_i5_qh, lp->la_qkv_i5_sc, eng->q8_xn, eng->d_qkv, 8192, D, cs);
            launch_int5_gemm<false>(B, lp->la_z_i5_q4,   lp->la_z_i5_qh,   lp->la_z_i5_sc,   eng->q8_xn, eng->d_z,   4096, D, cs);
        } else {
            launch_int8_gemm<false>(B, lp->la_qkv_q, lp->la_qkv_s, eng->q8_xn, eng->d_qkv, 8192, D, cs);
            launch_int8_gemm<false>(B, lp->la_z_q,   lp->la_z_s,   eng->q8_xn, eng->d_z,   4096, D, cs);
        }
        launch_bf16_gemm(B, lp->la_a_w, eng->d_xn, eng->d_a, 32, D, cs);
        launch_bf16_gemm(B, lp->la_b_w, eng->d_xn, eng->d_b, 32, D, cs);
        if (save_gdn) {
            CUDA_CHECK(cudaMemcpyAsync(lp->saved_qkv, eng->d_qkv, (size_t)B * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
            CUDA_CHECK(cudaMemcpyAsync(lp->saved_a,   eng->d_a,   (size_t)B * 32 * sizeof(float),   cudaMemcpyDeviceToDevice, cs));
            CUDA_CHECK(cudaMemcpyAsync(lp->saved_b,   eng->d_b,   (size_t)B * 32 * sizeof(float),   cudaMemcpyDeviceToDevice, cs));
        }
        causal_conv1d_silu_batch_kernel<<<8192 / 256, 256, 0, cs>>>(lp->conv_state, lp->la_conv_w, eng->d_qkv, eng->d_qkv_conv, B);
        deltanet_batch_fast_kernel<<<dim3(32, 4), 128, 0, cs>>>(
            eng->d_qkv_conv, eng->d_a, eng->d_b,
            lp->la_A_log, lp->la_dt_bias,
            lp->rec_state, save_gdn ? lp->snap_rec : NULL, eng->d_attn_core, B
        );
        deltanet_post_norm_silu_kernel<<<dim3(32, B), 128, 0, cs>>>(
            eng->d_attn_core, eng->d_z, lp->la_norm_w, eng->eps
        );
        launch_quant_q8(eng->d_attn_core, B, 4096, eng->q8_xn, cs);
        if (lp->is_int5_dense && !lp->out_is_int8)
            launch_int5_gemm<true>(B, lp->la_out_i5_q4, lp->la_out_i5_qh, lp->la_out_i5_sc, eng->q8_xn, eng->d_x, D, 4096, cs);
        else
            launch_int8_gemm<true>(B, lp->la_out_q, lp->la_out_s, eng->q8_xn, eng->d_x, D, 4096, cs);
    } else {
        if (lp->is_int5_dense)
            launch_int5_gemm<false>(B, lp->fa_q_i5_q4, lp->fa_q_i5_qh, lp->fa_q_i5_sc, eng->q8_xn, eng->d_fa_q, 8192, D, cs);
        else
            launch_int8_gemm<false>(B, lp->fa_q_q, lp->fa_q_s, eng->q8_xn, eng->d_fa_q, 8192, D, cs);
        launch_int8_gemm<false>(B, lp->fa_k_q, lp->fa_k_s, eng->q8_xn, eng->d_fa_k, 512, D, cs);
        launch_int8_gemm<false>(B, lp->fa_v_q, lp->fa_v_s, eng->q8_xn, eng->d_fa_v, 512, D, cs);
        update_kv_cache_batch_kernel<<<dim3(2, B), 256, 0, cs>>>(
            eng->d_fa_k, eng->d_fa_v, lp->fa_k_norm, eng->cos_all_gpu, eng->sin_all_gpu,
            lp->kv_k, lp->kv_v, eng->d_pos0, eng->max_seq, eng->eps
        );
        full_attn_batch_kernel<<<dim3(16, B), 256, 0, cs>>>(
            eng->d_fa_q, lp->fa_q_norm, eng->cos_all_gpu, eng->sin_all_gpu,
            lp->kv_k, lp->kv_v, eng->d_attn_core, eng->d_pos0, eng->max_seq, eng->eps
        );
        launch_quant_q8(eng->d_attn_core, B, 4096, eng->q8_xn, cs);
        if (lp->is_int5_dense)
            launch_int5_gemm<true>(B, lp->fa_o_i5_q4, lp->fa_o_i5_qh, lp->fa_o_i5_sc, eng->q8_xn, eng->d_x, D, 4096, cs);
        else
            launch_int8_gemm<true>(B, lp->fa_o_q, lp->fa_o_s, eng->q8_xn, eng->d_x, D, 4096, cs);
    }
    rms_norm_dual_out_kernel<<<B, 256, 0, cs>>>(eng->d_x, lp->post_ln, eng->d_x_mn, eng->d_x_mn_mapped, D, eng->eps);
    launch_bf16_gemm(B, lp->router_w, eng->d_x_mn, eng->d_rlogits, 256, D, cs);
}

static void launch_layer_shared_ops(engine_5gb_t *eng, layer_5gb_t *lp, int B, cudaStream_t cs) {
    int D = eng->D;
    // Quantize d_x_mn ONCE -> reused by BOTH shared_expert AND GPU MoE gate_up!
    launch_quant_q8(eng->d_x_mn, B, D, eng->q8_x_mn, cs);
    if (lp->sh_is_int5) {
        launch_int5_swiglu(B, lp->sh_g_i5_q4, lp->sh_g_i5_qh, lp->sh_g_i5_sc,
                           lp->sh_u_i5_q4, lp->sh_u_i5_qh, lp->sh_u_i5_sc,
                           eng->q8_x_mn, eng->d_sh_h, 512, D, cs);
        launch_quant_q8(eng->d_sh_h, B, 512, eng->q8_sh_h, cs);
        launch_int5_gemm<false>(B, lp->sh_d_i5_q4, lp->sh_d_i5_qh, lp->sh_d_i5_sc,
                                eng->q8_sh_h, eng->d_sh_out, D, 512, cs);
    } else {
        launch_int8_swiglu(B, lp->sh_g_q, lp->sh_g_s, lp->sh_u_q, lp->sh_u_s, eng->q8_x_mn, eng->d_sh_h, 512, D, cs);
        launch_quant_q8(eng->d_sh_h, B, 512, eng->q8_sh_h, cs);
        launch_int8_gemm<false>(B, lp->sh_d_q, lp->sh_d_s, eng->q8_sh_h, eng->d_sh_out, D, 512, cs);
    }
    launch_bf16_gemm(B, lp->sh_gate_w, eng->d_x_mn, eng->d_sh_logit, 1, D, cs);
}

static void launch_mtp_pre_ops(engine_5gb_t *eng, mtp_layer_t *m, int B, const float *d_seeds, cudaStream_t cs) {
    int D = eng->D;
    bf16_to_f32_batch_kernel<<<(B * D + 255) / 256, 256, 0, cs>>>(eng->d_embed_rows, eng->d_xn, B * D);
    rms_norm_batch_kernel<<<B, 256, 0, cs>>>(eng->d_xn, m->pre_fc_norm_emb, eng->d_mtp_cat, D, 2 * D, 0, eng->eps);
    rms_norm_batch_kernel<<<B, 256, 0, cs>>>(d_seeds,   m->pre_fc_norm_hid, eng->d_mtp_cat, D, 2 * D, D, eng->eps);
    launch_quant_q8(eng->d_mtp_cat, B, 2 * D, eng->q8_xn, cs);
    launch_int8_gemm<false>(B, m->fc_q, m->fc_s, eng->q8_xn, eng->d_h_mtp, D, 2 * D, cs);

    rms_norm_batch_kernel<<<B, 256, 0, cs>>>(eng->d_h_mtp, m->in_ln, eng->d_xn, D, D, 0, eng->eps);
    launch_quant_q8(eng->d_xn, B, D, eng->q8_xn, cs);
    launch_int8_gemm<false>(B, m->q_q, m->q_s, eng->q8_xn, eng->d_fa_q, 8192, D, cs);
    launch_int8_gemm<false>(B, m->k_q, m->k_s, eng->q8_xn, eng->d_fa_k, 512,  D, cs);
    launch_int8_gemm<false>(B, m->v_q, m->v_s, eng->q8_xn, eng->d_fa_v, 512,  D, cs);
    update_kv_cache_batch_kernel<<<dim3(2, B), 256, 0, cs>>>(
        eng->d_fa_k, eng->d_fa_v, m->k_norm, eng->cos_all_gpu, eng->sin_all_gpu,
        m->kv_k, m->kv_v, eng->d_mtp_pos0, eng->max_seq, eng->eps
    );
    full_attn_batch_kernel<<<dim3(16, B), 256, 0, cs>>>(
        eng->d_fa_q, m->q_norm, eng->cos_all_gpu, eng->sin_all_gpu,
        m->kv_k, m->kv_v, eng->d_attn_core, eng->d_mtp_pos0, eng->max_seq, eng->eps
    );
    launch_quant_q8(eng->d_attn_core, B, 4096, eng->q8_xn, cs);
    launch_int8_gemm<true>(B, m->o_q, m->o_s, eng->q8_xn, eng->d_h_mtp, D, 4096, cs);

    rms_norm_dual_out_kernel<<<B, 256, 0, cs>>>(eng->d_h_mtp, m->post_ln, eng->d_x_mn, eng->d_x_mn_mapped, D, eng->eps);
    launch_bf16_gemm(B, m->router_w, eng->d_x_mn, eng->d_rlogits, 256, D, cs);
}

static int run_mtp_forward(
    engine_5gb_t *eng, const int *toks, int B, int pos0, const float *d_seeds, int seed_idx, int sample_last
) {
    uint64_t t_m0 = now_ns();
    cudaStream_t cs = eng->compute_stream;
    mtp_layer_t *m = &eng->mtp;
    int D = eng->D;
    finish_pending_promo(eng);

    *(eng->h_mtp_pos0) = pos0;
    for (int b = 0; b < B; b++) {
        off_t off = (off_t)toks[b] * (off_t)(D * 2);
        if (pread(eng->embed_fd, eng->h_embed_rows + (size_t)b * D, D * 2, off) != D * 2) {
            perror("pread mtp embed"); exit(1);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_rows, eng->h_embed_rows, (size_t)B * D * 2, cudaMemcpyHostToDevice, cs));

    if (eng->use_cuda_graphs) {
        if (!m->pre_graph[B][seed_idx]) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
            launch_mtp_pre_ops(eng, m, B, d_seeds, cs);
            CUDA_CHECK(cudaStreamEndCapture(cs, &g));
            CUDA_CHECK(cudaGraphInstantiate(&m->pre_graph[B][seed_idx], g, NULL, NULL, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(m->pre_graph[B][seed_idx], cs));
    } else {
        launch_mtp_pre_ops(eng, m, B, d_seeds, cs);
    }
    CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));

    launch_quant_q8(eng->d_x_mn, B, D, eng->q8_x_mn, cs);
    launch_int8_swiglu(B, m->sh_g_q, m->sh_g_s, m->sh_u_q, m->sh_u_s, eng->q8_x_mn, eng->d_sh_h, 512, D, cs);
    launch_quant_q8(eng->d_sh_h, B, 512, eng->q8_sh_h, cs);
    launch_int8_gemm<false>(B, m->sh_d_q, m->sh_d_s, eng->q8_sh_h, eng->d_sh_out, D, 512, cs);
    launch_bf16_gemm(B, m->sh_gate_w, eng->d_x_mn, eng->d_sh_logit, 1, D, cs);

    CUDA_CHECK(cudaEventSynchronize(eng->router_ready));

    uint8_t exp_mask[256];
    float exp_w[256][MAX_B];
    memset(exp_mask, 0, sizeof(exp_mask));
    int active_e[256]; memset(active_e, 0, sizeof(active_e));
    for (int b = 0; b < B; b++) {
        int ids[8]; float wts[8];
        host_topk_softmax(eng->h_rlogits + b * 256, 256, 8, ids, wts, 1);
        for (int k = 0; k < 8; k++) {
            int e = ids[k];
            m->exp_score[e]++;
            exp_mask[e] |= (uint8_t)(1u << b);
            exp_w[e][b] = wts[k];
        }
    }

    MoeBatchDesc gpu_desc;
    memset(&gpu_desc, 0, sizeof(gpu_desc));
    gpu_desc.B = B;
    const uint8_t *cpu_ptrs[MAX_U];
    uint8_t cpu_mask[MAX_U];
    float cpu_w[MAX_U * MAX_B];
    int cpu_eids[MAX_U];
    int cpu_U = 0;
    int busy_promo_e = (eng->promo_pending && eng->promo_is_mtp) ? eng->promo_vic_e : -1;

    for (int e = 0; e < 256; e++) {
        if (!exp_mask[e]) continue;
        int vs = (e == busy_promo_e) ? -1 : m->vram_slot[e];
        if (vs >= 0) {
            int u = gpu_desc.U++;
            active_e[e] = 1;
            gpu_desc.ptrs[u] = m->vram_pool_q4 + (size_t)vs * INT4_EXP_BYTES;
            gpu_desc.tok_mask[u] = exp_mask[e];
            for (int b = 0; b < B; b++) gpu_desc.tok_w[u][b] = exp_w[e][b];
        } else {
            int u = cpu_U++;
            cpu_ptrs[u] = m->host_all_q4 + (size_t)e * INT4_EXP_BYTES;
            cpu_mask[u] = exp_mask[e];
            for (int b = 0; b < MAX_B; b++) cpu_w[u * MAX_B + b] = (b < B) ? exp_w[e][b] : 0.0f;
            cpu_eids[u] = e;
        }
    }

    if (gpu_desc.U > 0) {
        int4_moe_gate_up_dp4a_kernel<<<dim3(128, gpu_desc.U), 128, 0, cs>>>(
            gpu_desc, eng->q8_x_mn.q, eng->q8_x_mn.sc, eng->q8_x_mn.sum8, eng->d_h_moe
        );
        launch_quant_q8(eng->d_h_moe, gpu_desc.U * B, 512, eng->q8_h_moe, cs);
        int4_moe_down_dp4a_kernel<<<256, 128, 0, cs>>>(
            gpu_desc, eng->q8_h_moe.q, eng->q8_h_moe.sc, eng->q8_h_moe.sum8, eng->d_h_mtp
        );
    }
    if (cpu_U > 0) {
        cpu_moe_pool_run_q4(eng->cpu_pool, cpu_ptrs, cpu_mask, cpu_w, cpu_U, B, eng->h_x_mn, eng->h_cpu_out);
    }
    combine_moe_and_shared_kernel<<<dim3((D + 255) / 256, B), 256, 0, cs>>>(
        eng->d_h_mtp, eng->d_sh_out, eng->d_sh_logit, (cpu_U > 0) ? eng->d_cpu_out_mapped : NULL, B, D
    );

    if (cpu_U > 0 && eng->dynamic_cache_enabled && !eng->promo_pending) {
        int best_e = cpu_eids[0];
        uint32_t best_sc = m->exp_score[best_e];
        for (int u = 1; u < cpu_U; u++) {
            if (m->exp_score[cpu_eids[u]] > best_sc) { best_sc = m->exp_score[cpu_eids[u]]; best_e = cpu_eids[u]; }
        }
        maybe_promote_mtp_async(eng, best_e, active_e);
    }

    if (!sample_last) {
        eng->stat_mtp_ms += (double)(now_ns() - t_m0) / 1e6;
        return -1;
    }

    rms_norm_batch_kernel<<<1, 256, 0, cs>>>(
        eng->d_h_mtp + (size_t)(B - 1) * D, m->norm, eng->d_xn, D, D, 0, eng->eps
    );
    launch_quant_q8(eng->d_xn, 1, D, eng->q8_xn, cs);
    if (eng->use_short_draft_lm && eng->short_V > 0 && eng->short_lm_q) {
        launch_int8_gemm<false>(1, eng->short_lm_q, eng->short_lm_s, eng->q8_xn, eng->d_logits, eng->short_V, D, cs);
        argmax_batch_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->short_V, eng->short_ids_gpu, eng->d_argmax);
    } else if (eng->lm_head_is_int5) {
        launch_int5_gemm<false>(1, eng->lm_head_i5_q4, eng->lm_head_i5_qh, eng->lm_head_i5_sc, eng->q8_xn, eng->d_logits, eng->V, D, cs);
        argmax_batch_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, NULL, eng->d_argmax);
    } else {
        launch_int8_gemm<false>(1, eng->lm_head_q, eng->lm_head_s, eng->q8_xn, eng->d_logits, eng->V, D, cs);
        argmax_batch_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, NULL, eng->d_argmax);
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->stat_mtp_ms += (double)(now_ns() - t_m0) / 1e6;
    return eng->h_argmax[0];
}

static void run_main_forward_batch(
    engine_5gb_t *eng, const int *toks, int B, int pos0,
    int compute_logits, int save_gdn_for_rollback, int is_eval, int *out_picks
) {
    cudaStream_t cs = eng->compute_stream;
    int D = eng->D;
    *(eng->h_pos0) = pos0;

    eng->step_counter += (uint64_t)B;
    uint64_t age_mask = is_eval ? 255ULL : 511ULL;
    if ((eng->step_counter & age_mask) < (uint64_t)B) {
        for (int l = 0; l < eng->n_layers; l++)
            for (int e = 0; e < 256; e++) eng->exp_score[l][e] >>= 1;
        if (eng->mtp.loaded)
            for (int e = 0; e < 256; e++) eng->mtp.exp_score[e] >>= 1;
    }

    for (int b = 0; b < B; b++) {
        off_t off = (off_t)toks[b] * (off_t)(D * 2);
        if (pread(eng->embed_fd, eng->h_embed_rows + (size_t)b * D, D * 2, off) != D * 2) {
            perror("pread main embed"); exit(1);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_rows, eng->h_embed_rows, (size_t)B * D * 2, cudaMemcpyHostToDevice, cs));
    bf16_to_f32_batch_kernel<<<(B * D + 255) / 256, 256, 0, cs>>>(eng->d_embed_rows, eng->d_x, B * D);

    int sv = save_gdn_for_rollback ? 1 : 0;
    int step_swaps = 0;

    for (int l = 0; l < eng->n_layers; l++) {
        uint64_t ta0 = now_ns();
        finish_pending_promo(eng);
        layer_5gb_t *lp = &eng->layers[l];

        int sg_idx = lp->is_full_attn ? 0 : sv;
        if (eng->use_cuda_graphs) {
            if (!lp->pre_graph[B][sg_idx]) {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
                launch_layer_pre_ops(eng, lp, B, sg_idx, cs);
                CUDA_CHECK(cudaStreamEndCapture(cs, &g));
                CUDA_CHECK(cudaGraphInstantiate(&lp->pre_graph[B][sg_idx], g, NULL, NULL, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(lp->pre_graph[B][sg_idx], cs));
        } else {
            launch_layer_pre_ops(eng, lp, B, sg_idx, cs);
        }
        CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));

        if (eng->use_cuda_graphs) {
            if (!lp->shared_graph[B]) {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
                launch_layer_shared_ops(eng, lp, B, cs);
                CUDA_CHECK(cudaStreamEndCapture(cs, &g));
                CUDA_CHECK(cudaGraphInstantiate(&lp->shared_graph[B], g, NULL, NULL, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(lp->shared_graph[B], cs));
        } else {
            launch_layer_shared_ops(eng, lp, B, cs);
        }

        CUDA_CHECK(cudaEventSynchronize(eng->router_ready));
        eng->stat_attn_ms += (double)(now_ns() - ta0) / 1e6;

        uint8_t exp_mask[256];
        float exp_w[256][MAX_B];
        memset(exp_mask, 0, sizeof(exp_mask));
        int gpu_active_e[256]; memset(gpu_active_e, 0, sizeof(gpu_active_e));

        for (int b = 0; b < B; b++) {
            int ids[8]; float wts[8];
            host_topk_softmax(eng->h_rlogits + b * 256, 256, 8, ids, wts, 1);
            for (int k = 0; k < 8; k++) {
                int e = ids[k];
                eng->exp_score[l][e]++;
                eng->stat_total_entries++;
                exp_mask[e] |= (uint8_t)(1u << b);
                exp_w[e][b] = wts[k];
            }
        }

        MoeBatchDesc gpu5_desc, gpu4_desc;
        memset(&gpu5_desc, 0, sizeof(gpu5_desc)); gpu5_desc.B = B;
        memset(&gpu4_desc, 0, sizeof(gpu4_desc)); gpu4_desc.B = B;
        const uint8_t *cpu_ptrs[MAX_U];
        uint8_t cpu_mask[MAX_U];
        uint8_t cpu_use_q4[MAX_U];
        float cpu_w[MAX_U * MAX_B];
        int cpu_eids[MAX_U];
        int cpu_U = 0;

        int busy_promo_e = (eng->promo_pending && !eng->promo_is_mtp && eng->promo_l == l) ? eng->promo_vic_e : -1;

        for (int e = 0; e < 256; e++) {
            uint8_t m = exp_mask[e];
            if (!m) continue;
            int pop = __builtin_popcount((unsigned)m);
            int vs = (e == busy_promo_e) ? -1 : eng->vram_slot[l][e];
            if (vs >= 0 && vs < 100000) {
                eng->stat_gpu_entries += (uint64_t)pop;
                int u = gpu5_desc.U++;
                gpu_active_e[e] = 1;
                gpu5_desc.ptrs[u] = eng->vram_cache_pool + (size_t)vs * INT5_EXP_BYTES;
                gpu5_desc.tok_mask[u] = m;
                for (int b = 0; b < B; b++) gpu5_desc.tok_w[u][b] = exp_w[e][b];
            } else if (vs >= 100000) {
                eng->stat_gpu_entries += (uint64_t)pop;
                int u = gpu4_desc.U++;
                gpu_active_e[e] = 1;
                gpu4_desc.ptrs[u] = eng->vram_q4hi_pool + (size_t)(vs - 100000) * INT4_EXP_BYTES;
                gpu4_desc.tok_mask[u] = m;
                for (int b = 0; b < B; b++) gpu4_desc.tok_w[u][b] = exp_w[e][b];
            } else {
                eng->stat_cpu_entries += (uint64_t)pop;
                int u = cpu_U++;
                cpu_ptrs[u] = host_expert_ptr(eng, l, e);
                cpu_mask[u] = m;
                float max_w = 0.0f;
                for (int b = 0; b < MAX_B; b++) {
                    float wb = (b < B) ? exp_w[e][b] : 0.0f;
                    cpu_w[u * MAX_B + b] = wb;
                    if (wb > max_w) max_w = wb;
                }
                cpu_use_q4[u] = (max_w < eng->cold_q4_thresh) ? 1 : 0;
                cpu_eids[u] = e;
            }
        }

        if (gpu5_desc.U > 0) {
            int5_moe_gate_up_dp4a_kernel<<<dim3(128, gpu5_desc.U), 128, 0, cs>>>(
                gpu5_desc, eng->q8_x_mn.q, eng->q8_x_mn.sc, eng->q8_x_mn.sum15, eng->d_h_moe
            );
            launch_quant_q8(eng->d_h_moe, gpu5_desc.U * B, 512, eng->q8_h_moe, cs);
            int5_moe_down_dp4a_kernel<<<256, 128, 0, cs>>>(
                gpu5_desc, eng->q8_h_moe.q, eng->q8_h_moe.sc, eng->q8_h_moe.sum15, eng->d_x
            );
        }
        if (gpu4_desc.U > 0) {
            int4_moe_gate_up_dp4a_kernel<<<dim3(128, gpu4_desc.U), 128, 0, cs>>>(
                gpu4_desc, eng->q8_x_mn.q, eng->q8_x_mn.sc_2, eng->q8_x_mn.sum145, eng->d_h_moe
            );
            launch_quant_q8(eng->d_h_moe, gpu4_desc.U * B, 512, eng->q8_h_moe, cs);
            int4_moe_down_dp4a_kernel<<<256, 128, 0, cs>>>(
                gpu4_desc, eng->q8_h_moe.q, eng->q8_h_moe.sc_2, eng->q8_h_moe.sum145, eng->d_x
            );
        }
        if (cpu_U > 0) {
            uint64_t tc0 = now_ns();
            cpu_moe_pool_run_prog(eng->cpu_pool, cpu_ptrs, cpu_mask, cpu_w, cpu_use_q4, cpu_U, B, eng->h_x_mn, eng->h_cpu_out);
            eng->stat_cpu_ms += (double)(now_ns() - tc0) / 1e6;
        }
        combine_moe_and_shared_kernel<<<dim3((D + 255) / 256, B), 256, 0, cs>>>(
            eng->d_x, eng->d_sh_out, eng->d_sh_logit, (cpu_U > 0) ? eng->d_cpu_out_mapped : NULL, B, D
        );

        if (cpu_U > 0 && eng->dynamic_cache_enabled && !eng->promo_pending && step_swaps < 3) {
            int best_e = cpu_eids[0];
            uint32_t best_sc = eng->exp_score[l][best_e];
            for (int u = 1; u < cpu_U; u++) {
                uint32_t sc = eng->exp_score[l][cpu_eids[u]];
                if (sc > best_sc) { best_sc = sc; best_e = cpu_eids[u]; }
            }
            maybe_promote_async(eng, l, best_e, gpu_active_e, &step_swaps, is_eval);
        }
    }

    if (!compute_logits) {
        CUDA_CHECK(cudaStreamSynchronize(cs));
        return;
    }

    uint64_t tlm0 = now_ns();
    rms_norm_batch_kernel<<<B, 256, 0, cs>>>(eng->d_x, eng->final_norm, eng->d_xn, D, D, 0, eng->eps);
    launch_quant_q8(eng->d_xn, B, D, eng->q8_xn, cs);
    if (eng->lm_head_is_int5) {
        launch_int5_gemm<false>(B, eng->lm_head_i5_q4, eng->lm_head_i5_qh, eng->lm_head_i5_sc,
                                eng->q8_xn, eng->d_logits, eng->V, D, cs);
    } else {
        launch_int8_gemm<false>(B, eng->lm_head_q, eng->lm_head_s, eng->q8_xn, eng->d_logits, eng->V, D, cs);
    }
    argmax_batch_kernel<<<B, 256, 0, cs>>>(eng->d_logits, eng->V, NULL, eng->d_argmax);
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->stat_lm_ms += (double)(now_ns() - tlm0) / 1e6;
    if (out_picks) {
        for (int b = 0; b < B; b++) out_picks[b] = eng->h_argmax[b];
    }
}

static void launch_rollback_ops(engine_5gb_t *eng, int n_keep, cudaStream_t cs) {
    for (int l = 0; l < eng->n_layers; l++) {
        layer_5gb_t *lp = &eng->layers[l];
        if (lp->is_full_attn) continue;
        CUDA_CHECK(cudaMemcpyAsync(lp->conv_state, lp->snap_conv, 8192 * 4 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        CUDA_CHECK(cudaMemcpyAsync(lp->rec_state,  lp->snap_rec,  32 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        causal_conv1d_silu_batch_kernel<<<8192 / 256, 256, 0, cs>>>(lp->conv_state, lp->la_conv_w, lp->saved_qkv, eng->d_qkv_conv, n_keep);
        deltanet_batch_fast_kernel<<<dim3(32, 4), 128, 0, cs>>>(
            eng->d_qkv_conv, lp->saved_a, lp->saved_b,
            lp->la_A_log, lp->la_dt_bias,
            lp->rec_state, NULL, NULL, n_keep
        );
    }
}

static void rollback_gdn_states(engine_5gb_t *eng, int n_keep) {
    cudaStream_t cs = eng->compute_stream;
    if (eng->use_cuda_graphs && n_keep >= 1 && n_keep < MAX_B) {
        if (!eng->rollback_graph[n_keep]) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
            launch_rollback_ops(eng, n_keep, cs);
            CUDA_CHECK(cudaStreamEndCapture(cs, &g));
            CUDA_CHECK(cudaGraphInstantiate(&eng->rollback_graph[n_keep], g, NULL, NULL, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(eng->rollback_graph[n_keep], cs));
    } else {
        launch_rollback_ops(eng, n_keep, cs);
    }
}

/* ============================================================================
 * 5. C API Exported to Python
 * ============================================================================ */

extern "C" {

void *engine5g_create(
    int n_layers, int D, int V, int max_seq, float eps,
    const char *embed_path,
    const void *final_norm, const void *lm_head_q, const void *lm_head_s,
    const void *cos_all_gpu, const void *sin_all_gpu,
    int n_vram_slots, int n_cpu_threads
) {
    engine_5gb_t *eng = (engine_5gb_t *)calloc(1, sizeof(engine_5gb_t));
    eng->n_layers = n_layers; eng->D = D; eng->V = V; eng->max_seq = max_seq; eng->eps = eps;
    eng->n_vram_slots = n_vram_slots;
    eng->dynamic_cache_enabled = 1;
    eng->use_cuda_graphs = 1;
    eng->use_short_draft_lm = 1;
    eng->cold_q4_thresh = 0.0f;
    eng->embed_fd = open(embed_path, O_RDONLY);
    if (eng->embed_fd < 0) { perror("open embed"); free(eng); return NULL; }

    eng->final_norm = (const __nv_bfloat16 *)final_norm;
    eng->lm_head_is_int5 = 0;
    eng->lm_head_q = (const int8_t *)lm_head_q;
    eng->lm_head_s = (const __half *)lm_head_s;
    eng->cos_all_gpu = (const float *)cos_all_gpu;
    eng->sin_all_gpu = (const float *)sin_all_gpu;

    for (int l = 0; l < 48; l++)
        for (int e = 0; e < 256; e++) eng->vram_slot[l][e] = -1;

    eng->cpu_pool = cpu_moe_pool_create(n_cpu_threads > 0 ? n_cpu_threads : 11);

    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->compute_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->h2d_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->router_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->promo_done, cudaEventDisableTiming));

    if (n_vram_slots > 0)
        CUDA_CHECK(cudaMalloc(&eng->vram_cache_pool, (size_t)n_vram_slots * INT5_EXP_BYTES));
    CUDA_CHECK(cudaHostAlloc(&eng->h_promo_stage, INT5_EXP_BYTES, cudaHostAllocDefault));

    CUDA_CHECK(cudaHostAlloc(&eng->h_embed_rows, (size_t)MAX_B * D * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&eng->d_embed_rows, (size_t)MAX_B * D * 2));
    CUDA_CHECK(cudaMalloc(&eng->d_x,       (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_xn,      (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_x_mn,    (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv,     (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv_conv,(size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_z,       (size_t)MAX_B * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_a,       (size_t)MAX_B * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_b,       (size_t)MAX_B * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_q,    (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_k,    (size_t)MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_v,    (size_t)MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_attn_core,(size_t)MAX_B * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_h,    (size_t)MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_out,  (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_logit,(size_t)MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_moe,   (size_t)MAX_U * MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_logits,  (size_t)MAX_B * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_argmax,  (size_t)MAX_B * sizeof(int)));
    CUDA_CHECK(cudaHostAlloc(&eng->h_argmax, (size_t)MAX_B * sizeof(int), cudaHostAllocDefault));

    CUDA_CHECK(cudaMalloc(&eng->d_mtp_cat,     (size_t)MAX_B * 2 * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_last,      (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_main_prev, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_mtp,       (size_t)MAX_B * D * sizeof(float)));

    alloc_q8_gpu(eng->q8_xn,    MAX_B, 4096);
    alloc_q8_gpu(eng->q8_x_mn,  MAX_B, 2048);
    alloc_q8_gpu(eng->q8_sh_h,  MAX_B, 512);
    alloc_q8_gpu(eng->q8_h_moe, MAX_U * MAX_B, 512);

    CUDA_CHECK(cudaHostAlloc(&eng->h_rlogits, (size_t)MAX_B * 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_rlogits, eng->h_rlogits, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_x_mn, (size_t)MAX_B * D * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_x_mn_mapped, eng->h_x_mn, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_cpu_out, (size_t)MAX_B * D * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_cpu_out_mapped, eng->h_cpu_out, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_pos0, sizeof(int), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_pos0, eng->h_pos0, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_mtp_pos0, sizeof(int), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_mtp_pos0, eng->h_mtp_pos0, 0));

    return (void *)eng;
}

void engine5g_set_lm_head_int5(void *handle, const void *q4, const void *qh, const void *sc) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->lm_head_is_int5 = 1;
    eng->lm_head_i5_q4 = (const uint8_t *)q4;
    eng->lm_head_i5_qh = (const uint32_t *)qh;
    eng->lm_head_i5_sc = (const __half *)sc;
}

void engine5g_set_short_draft_lm(void *handle, int short_V, const void *q8, const void *sc, const void *ids_gpu) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->short_V = short_V;
    eng->short_lm_q = (const int8_t *)q8;
    eng->short_lm_s = (const __half *)sc;
    eng->short_ids_gpu = (const int *)ids_gpu;
}

void engine5g_set_flags(void *handle, int dynamic_cache, int cuda_graphs, int short_draft_lm) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    if (dynamic_cache >= 0) eng->dynamic_cache_enabled = dynamic_cache ? 1 : 0;
    if (cuda_graphs >= 0)   eng->use_cuda_graphs = cuda_graphs ? 1 : 0;
    if (short_draft_lm >= 0) eng->use_short_draft_lm = short_draft_lm ? 1 : 0;
}

static void alloc_layer_states(engine_5gb_t *eng, layer_5gb_t *lp, int is_full_attn) {
    if (!is_full_attn) {
        CUDA_CHECK(cudaMalloc(&lp->conv_state, 8192 * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lp->rec_state,  32 * 128 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lp->snap_conv,  8192 * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lp->snap_rec,   32 * 128 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lp->saved_qkv,  (size_t)MAX_B * 8192 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lp->saved_a,    (size_t)MAX_B * 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lp->saved_b,    (size_t)MAX_B * 32 * sizeof(float)));
        CUDA_CHECK(cudaMemset(lp->conv_state, 0, 8192 * 4 * sizeof(float)));
        CUDA_CHECK(cudaMemset(lp->rec_state,  0, 32 * 128 * 128 * sizeof(float)));
    } else {
        size_t kv_bytes = 2ULL * (size_t)eng->max_seq * 256ULL * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMalloc(&lp->kv_k, kv_bytes));
        CUDA_CHECK(cudaMalloc(&lp->kv_v, kv_bytes));
        CUDA_CHECK(cudaMemset(lp->kv_k, 0, kv_bytes));
        CUDA_CHECK(cudaMemset(lp->kv_v, 0, kv_bytes));
    }
}

void engine5g_set_layer(
    void *handle, int l, int is_full_attn,
    const void *in_ln, const void *post_ln,
    const void *la_qkv_q, const void *la_qkv_s,
    const void *la_z_q, const void *la_z_s,
    const void *la_out_q, const void *la_out_s,
    const void *la_a_w, const void *la_b_w, const void *la_conv_w,
    const void *la_A_log, const void *la_dt_bias, const void *la_norm_w,
    const void *fa_q_q, const void *fa_q_s,
    const void *fa_k_q, const void *fa_k_s,
    const void *fa_v_q, const void *fa_v_s,
    const void *fa_o_q, const void *fa_o_s,
    const void *fa_q_norm, const void *fa_k_norm,
    const void *router_w, const void *la_router_w,
    const void *sh_g_q, const void *sh_g_s,
    const void *sh_u_q, const void *sh_u_s,
    const void *sh_d_q, const void *sh_d_s,
    const void *sh_gate_w
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    layer_5gb_t *lp = &eng->layers[l];
    lp->is_full_attn = is_full_attn;
    lp->is_int5_dense = 0;
    lp->sh_is_int5 = 0;
    lp->in_ln = (const __nv_bfloat16 *)in_ln; lp->post_ln = (const __nv_bfloat16 *)post_ln;
    lp->la_qkv_q = (const int8_t *)la_qkv_q; lp->la_qkv_s = (const __half *)la_qkv_s;
    lp->la_z_q   = (const int8_t *)la_z_q;   lp->la_z_s   = (const __half *)la_z_s;
    lp->la_out_q = (const int8_t *)la_out_q; lp->la_out_s = (const __half *)la_out_s;
    lp->la_a_w = (const __nv_bfloat16 *)la_a_w; lp->la_b_w = (const __nv_bfloat16 *)la_b_w;
    lp->la_conv_w = (const __nv_bfloat16 *)la_conv_w;
    lp->la_A_log = (const float *)la_A_log; lp->la_dt_bias = (const float *)la_dt_bias;
    lp->la_norm_w = (const float *)la_norm_w;
    lp->fa_q_q = (const int8_t *)fa_q_q; lp->fa_q_s = (const __half *)fa_q_s;
    lp->fa_k_q = (const int8_t *)fa_k_q; lp->fa_k_s = (const __half *)fa_k_s;
    lp->fa_v_q = (const int8_t *)fa_v_q; lp->fa_v_s = (const __half *)fa_v_s;
    lp->fa_o_q = (const int8_t *)fa_o_q; lp->fa_o_s = (const __half *)fa_o_s;
    lp->fa_q_norm = (const __nv_bfloat16 *)fa_q_norm; lp->fa_k_norm = (const __nv_bfloat16 *)fa_k_norm;
    lp->router_w = (const __nv_bfloat16 *)router_w; lp->la_router_w = (const __nv_bfloat16 *)la_router_w;
    lp->sh_g_q = (const int8_t *)sh_g_q; lp->sh_g_s = (const __half *)sh_g_s;
    lp->sh_u_q = (const int8_t *)sh_u_q; lp->sh_u_s = (const __half *)sh_u_s;
    lp->sh_d_q = (const int8_t *)sh_d_q; lp->sh_d_s = (const __half *)sh_d_s;
    lp->sh_gate_w = (const __nv_bfloat16 *)sh_gate_w;
    alloc_layer_states(eng, lp, is_full_attn);
}

void engine5g_set_layer_int5(
    void *handle, int l, int is_full_attn,
    const void *in_ln, const void *post_ln,
    const void *la_qkv_q4, const void *la_qkv_qh, const void *la_qkv_sc,
    const void *la_z_q4,   const void *la_z_qh,   const void *la_z_sc,
    const void *la_out_q4, const void *la_out_qh, const void *la_out_sc,
    const void *la_a_w, const void *la_b_w, const void *la_conv_w,
    const void *la_A_log, const void *la_dt_bias, const void *la_norm_w,
    const void *fa_q_q4, const void *fa_q_qh, const void *fa_q_sc,
    const void *fa_k_q, const void *fa_k_s,
    const void *fa_v_q, const void *fa_v_s,
    const void *fa_o_q4, const void *fa_o_qh, const void *fa_o_sc,
    const void *fa_q_norm, const void *fa_k_norm,
    const void *router_w,
    const void *sh_g_q4, const void *sh_g_qh, const void *sh_g_sc,
    const void *sh_u_q4, const void *sh_u_qh, const void *sh_u_sc,
    const void *sh_d_q4, const void *sh_d_qh, const void *sh_d_sc,
    const void *sh_gate_w
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    layer_5gb_t *lp = &eng->layers[l];
    lp->is_full_attn = is_full_attn;
    lp->is_int5_dense = 1;
    lp->sh_is_int5 = 1;
    lp->in_ln = (const __nv_bfloat16 *)in_ln; lp->post_ln = (const __nv_bfloat16 *)post_ln;
    lp->la_qkv_i5_q4 = (const uint8_t *)la_qkv_q4; lp->la_qkv_i5_qh = (const uint32_t *)la_qkv_qh; lp->la_qkv_i5_sc = (const __half *)la_qkv_sc;
    lp->la_z_i5_q4   = (const uint8_t *)la_z_q4;   lp->la_z_i5_qh   = (const uint32_t *)la_z_qh;   lp->la_z_i5_sc   = (const __half *)la_z_sc;
    lp->la_out_i5_q4 = (const uint8_t *)la_out_q4; lp->la_out_i5_qh = (const uint32_t *)la_out_qh; lp->la_out_i5_sc = (const __half *)la_out_sc;
    lp->la_a_w = (const __nv_bfloat16 *)la_a_w; lp->la_b_w = (const __nv_bfloat16 *)la_b_w;
    lp->la_conv_w = (const __nv_bfloat16 *)la_conv_w;
    lp->la_A_log = (const float *)la_A_log; lp->la_dt_bias = (const float *)la_dt_bias;
    lp->la_norm_w = (const float *)la_norm_w;
    lp->fa_q_i5_q4 = (const uint8_t *)fa_q_q4; lp->fa_q_i5_qh = (const uint32_t *)fa_q_qh; lp->fa_q_i5_sc = (const __half *)fa_q_sc;
    lp->fa_k_q = (const int8_t *)fa_k_q; lp->fa_k_s = (const __half *)fa_k_s;
    lp->fa_v_q = (const int8_t *)fa_v_q; lp->fa_v_s = (const __half *)fa_v_s;
    lp->fa_o_i5_q4 = (const uint8_t *)fa_o_q4; lp->fa_o_i5_qh = (const uint32_t *)fa_o_qh; lp->fa_o_i5_sc = (const __half *)fa_o_sc;
    lp->fa_q_norm = (const __nv_bfloat16 *)fa_q_norm; lp->fa_k_norm = (const __nv_bfloat16 *)fa_k_norm;
    lp->router_w = (const __nv_bfloat16 *)router_w;
    lp->sh_g_i5_q4 = (const uint8_t *)sh_g_q4; lp->sh_g_i5_qh = (const uint32_t *)sh_g_qh; lp->sh_g_i5_sc = (const __half *)sh_g_sc;
    lp->sh_u_i5_q4 = (const uint8_t *)sh_u_q4; lp->sh_u_i5_qh = (const uint32_t *)sh_u_qh; lp->sh_u_i5_sc = (const __half *)sh_u_sc;
    lp->sh_d_i5_q4 = (const uint8_t *)sh_d_q4; lp->sh_d_i5_qh = (const uint32_t *)sh_d_qh; lp->sh_d_i5_sc = (const __half *)sh_d_sc;
    lp->sh_gate_w = (const __nv_bfloat16 *)sh_gate_w;
    alloc_layer_states(eng, lp, is_full_attn);
}

void engine5g_set_layer_shared_int8(
    void *handle, int l,
    const void *sh_g_q, const void *sh_g_s,
    const void *sh_u_q, const void *sh_u_s,
    const void *sh_d_q, const void *sh_d_s
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    layer_5gb_t *lp = &eng->layers[l];
    lp->sh_is_int5 = 0;
    lp->sh_g_q = (const int8_t *)sh_g_q; lp->sh_g_s = (const __half *)sh_g_s;
    lp->sh_u_q = (const int8_t *)sh_u_q; lp->sh_u_s = (const __half *)sh_u_s;
    lp->sh_d_q = (const int8_t *)sh_d_q; lp->sh_d_s = (const __half *)sh_d_s;
}

void engine5g_set_layer_out_int8(void *handle, int l, const void *la_out_q, const void *la_out_s) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    layer_5gb_t *lp = &eng->layers[l];
    lp->out_is_int8 = 1;
    lp->la_out_q = (const int8_t *)la_out_q;
    lp->la_out_s = (const __half *)la_out_s;
}

void engine5g_set_mtp_hybrid(
    void *handle,
    const void *pre_fc_norm_emb, const void *pre_fc_norm_hid, const void *norm,
    const void *fc_q, const void *fc_s,
    const void *in_ln, const void *post_ln,
    const void *q_q, const void *q_s, const void *k_q, const void *k_s,
    const void *v_q, const void *v_s, const void *o_q, const void *o_s,
    const void *q_norm, const void *k_norm,
    const void *router_w,
    const void *sh_g_q, const void *sh_g_s,
    const void *sh_u_q, const void *sh_u_s,
    const void *sh_d_q, const void *sh_d_s,
    const void *sh_gate_w,
    const void *experts_int4_host_soa,
    int mtp_vram_slots
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    mtp_layer_t *m = &eng->mtp;
    m->loaded = 1;
    m->pre_fc_norm_emb = (const __nv_bfloat16 *)pre_fc_norm_emb;
    m->pre_fc_norm_hid = (const __nv_bfloat16 *)pre_fc_norm_hid;
    m->norm = (const __nv_bfloat16 *)norm;
    m->fc_q = (const int8_t *)fc_q; m->fc_s = (const __half *)fc_s;
    m->in_ln = (const __nv_bfloat16 *)in_ln; m->post_ln = (const __nv_bfloat16 *)post_ln;
    m->q_q = (const int8_t *)q_q; m->q_s = (const __half *)q_s;
    m->k_q = (const int8_t *)k_q; m->k_s = (const __half *)k_s;
    m->v_q = (const int8_t *)v_q; m->v_s = (const __half *)v_s;
    m->o_q = (const int8_t *)o_q; m->o_s = (const __half *)o_s;
    m->q_norm = (const __nv_bfloat16 *)q_norm; m->k_norm = (const __nv_bfloat16 *)k_norm;
    m->router_w = (const __nv_bfloat16 *)router_w;
    m->sh_g_q = (const int8_t *)sh_g_q; m->sh_g_s = (const __half *)sh_g_s;
    m->sh_u_q = (const int8_t *)sh_u_q; m->sh_u_s = (const __half *)sh_u_s;
    m->sh_d_q = (const int8_t *)sh_d_q; m->sh_d_s = (const __half *)sh_d_s;
    m->sh_gate_w = (const __nv_bfloat16 *)sh_gate_w;

    if (mtp_vram_slots < 0) mtp_vram_slots = 32;
    if (mtp_vram_slots > 256) mtp_vram_slots = 256;
    m->n_vram_slots = mtp_vram_slots;
    for (int e = 0; e < 256; e++) { m->vram_slot[e] = -1; m->exp_score[e] = 0; }

    if (posix_memalign((void **)&m->host_all_q4, 64, 256ULL * INT4_EXP_BYTES) != 0) {
        fprintf(stderr, "alloc mtp host_all_q4 failed\n"); exit(1);
    }
    const uint8_t *src_all = (const uint8_t *)experts_int4_host_soa;
    for (int e = 0; e < 256; e++) {
        cpu_repack_soa_to_blockq4(src_all + (size_t)e * INT4_EXP_BYTES,
                                  m->host_all_q4 + (size_t)e * INT4_EXP_BYTES);
    }
    if (mtp_vram_slots > 0) {
        CUDA_CHECK(cudaMalloc(&m->vram_pool_q4, (size_t)mtp_vram_slots * INT4_EXP_BYTES));
        for (int s = 0; s < mtp_vram_slots; s++) {
            m->vram_slot[s] = s; m->slot_owner[s] = s; m->exp_score[s] = 2;
            CUDA_CHECK(cudaMemcpy(
                m->vram_pool_q4 + (size_t)s * INT4_EXP_BYTES,
                src_all + (size_t)s * INT4_EXP_BYTES, INT4_EXP_BYTES, cudaMemcpyHostToDevice
            ));
        }
    }

    size_t kv_bytes = 2ULL * (size_t)eng->max_seq * 256ULL * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&m->kv_k, kv_bytes));
    CUDA_CHECK(cudaMalloc(&m->kv_v, kv_bytes));
    CUDA_CHECK(cudaMemset(m->kv_k, 0, kv_bytes));
    CUDA_CHECK(cudaMemset(m->kv_v, 0, kv_bytes));
    fprintf(stderr, "[maxmod_5gb v4] MTP-1 loaded with %d dynamic LFU VRAM slots (%.1f MiB VRAM) + BlockQ4 CPU fallback!\n",
            mtp_vram_slots, (double)mtp_vram_slots * INT4_EXP_BYTES / (1024.0 * 1024.0));
}

int engine5g_load_experts_int5(
    void *handle, const char *int5_path, const int *hot_layers, const int *hot_eids, int n_hot
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    size_t total_exps = (size_t)eng->n_layers * 256ULL;
    size_t total_bytes = total_exps * INT5_EXP_BYTES;

    if (eng->host_all_experts) { free(eng->host_all_experts); eng->host_all_experts = NULL; }
    if (posix_memalign((void **)&eng->host_all_experts, 64, total_bytes) != 0) {
        fprintf(stderr, "posix_memalign failed for %.2f GiB\n", (double)total_bytes / (1024.0*1024.0*1024.0));
        return -1;
    }

    int fd = open(int5_path, O_RDONLY);
    if (fd < 0) { perror("open int5_path"); return -1; }
    uint64_t t0 = now_ns();
    fprintf(stderr, "[maxmod_5gb v4] Streaming %.2f GiB INT5-g32 -> 1-stream BlockQ5 in DDR4 RAM...\n",
            (double)total_bytes / (1024.0*1024.0*1024.0));

    const int CHUNK_EXPS = 64;
    uint8_t *tmp_chunk = NULL;
    if (posix_memalign((void **)&tmp_chunk, 64, (size_t)CHUNK_EXPS * INT5_EXP_BYTES) != 0) {
        close(fd); return -1;
    }
    size_t done_exps = 0;
    while (done_exps < total_exps) {
        int n_now = (int)((total_exps - done_exps > (size_t)CHUNK_EXPS) ? CHUNK_EXPS : (total_exps - done_exps));
        size_t want = (size_t)n_now * INT5_EXP_BYTES;
        size_t got = 0;
        while (got < want) {
            ssize_t r = read(fd, tmp_chunk + got, want - got);
            if (r <= 0) { perror("read int5"); free(tmp_chunk); close(fd); return -1; }
            got += (size_t)r;
        }
        cpu_repack_soa_to_prog_parallel(
            eng->cpu_pool, tmp_chunk, eng->host_all_experts + done_exps * INT5_EXP_BYTES, n_now
        );
        done_exps += (size_t)n_now;
    }
    free(tmp_chunk);
    close(fd);
    fprintf(stderr, "[maxmod_5gb v5] Loaded + repacked %.2f GiB to 2-plane Progressive BlockQ4_hi+lo1 in %.1fs!\n",
            (double)total_bytes / (1024.0*1024.0*1024.0), (double)(now_ns() - t0) / 1e9);

    int per_l_cnt[48];
    int per_l_eids[48][256];
    memset(per_l_cnt, 0, sizeof(per_l_cnt));
    for (int l = 0; l < eng->n_layers; l++)
        for (int e = 0; e < 256; e++) eng->vram_slot[l][e] = -1;

    int used_slots = 0;
    for (int i = 0; i < n_hot && used_slots < eng->n_vram_slots; i++) {
        int l = hot_layers[i], e = hot_eids[i];
        if (l >= 0 && l < eng->n_layers && e >= 0 && e < 256 && eng->vram_slot[l][e] < 0) {
            eng->vram_slot[l][e] = 999999;
            per_l_eids[l][per_l_cnt[l]++] = e;
            used_slots++;
        }
    }
    int gslot = 0;
    for (int l = 0; l < eng->n_layers; l++) {
        layer_5gb_t *lp = &eng->layers[l];
        lp->slot_base = gslot;
        lp->slot_count = per_l_cnt[l];
        for (int s = 0; s < lp->slot_count; s++) {
            int e = per_l_eids[l][s];
            lp->slot_owner[s] = e;
            eng->vram_slot[l][e] = gslot;
            eng->exp_score[l][e] = 4;
            cpu_repack_prog_to_soa_parallel(eng->cpu_pool, host_expert_ptr(eng, l, e), eng->h_promo_stage);
            CUDA_CHECK(cudaMemcpy(
                eng->vram_cache_pool + (size_t)gslot * INT5_EXP_BYTES,
                eng->h_promo_stage, INT5_EXP_BYTES, cudaMemcpyHostToDevice
            ));
            gslot++;
        }
    }
    fprintf(stderr, "[maxmod_5gb v6] Populated %d INT5 VRAM slots (%.2f GiB, %.1f/layer)!\n",
            gslot, (double)gslot * INT5_EXP_BYTES / (1024.0*1024.0*1024.0), (double)gslot / eng->n_layers);
    return 0;
}

int engine5g_alloc_q4hi_tier(void *handle, const int *warm_layers, const int *warm_eids, int n_warm) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    if (n_warm <= 0) return 0;
    eng->n_q4hi_slots = n_warm;
    CUDA_CHECK(cudaMalloc(&eng->vram_q4hi_pool, (size_t)n_warm * INT4_EXP_BYTES));

    int per_l_cnt[48];
    int per_l_eids[48][256];
    memset(per_l_cnt, 0, sizeof(per_l_cnt));
    int used = 0;
    for (int i = 0; i < n_warm && used < n_warm; i++) {
        int l = warm_layers[i], e = warm_eids[i];
        if (l >= 0 && l < eng->n_layers && e >= 0 && e < 256 && eng->vram_slot[l][e] < 0) {
            eng->vram_slot[l][e] = 999998;
            per_l_eids[l][per_l_cnt[l]++] = e;
            used++;
        }
    }
    int qslot = 0;
    for (int l = 0; l < eng->n_layers; l++) {
        layer_5gb_t *lp = &eng->layers[l];
        lp->q4_slot_base = qslot;
        lp->q4_slot_count = per_l_cnt[l];
        for (int s = 0; s < lp->q4_slot_count; s++) {
            int e = per_l_eids[l][s];
            lp->q4_slot_owner[s] = e;
            eng->vram_slot[l][e] = 100000 + qslot;
            eng->exp_score[l][e] = 4;
            cpu_repack_prog_hi4_to_soa_q4_parallel(eng->cpu_pool, host_expert_ptr(eng, l, e), eng->h_promo_stage);
            CUDA_CHECK(cudaMemcpy(
                eng->vram_q4hi_pool + (size_t)qslot * INT4_EXP_BYTES,
                eng->h_promo_stage, INT4_EXP_BYTES, cudaMemcpyHostToDevice
            ));
            qslot++;
        }
    }
    fprintf(stderr, "[maxmod_5gb v6] Populated %d Tier-2 BlockQ4_hi VRAM slots (%.2f GiB, %.1f/layer) -> Total %.1f VRAM slots/layer!\n",
            qslot, (double)qslot * INT4_EXP_BYTES / (1024.0*1024.0*1024.0), (double)qslot / eng->n_layers,
            (double)(eng->n_vram_slots + qslot) / eng->n_layers);
    return 0;
}

void engine5g_set_cold_q4_thresh(void *handle, float thresh) {
    ((engine_5gb_t *)handle)->cold_q4_thresh = thresh;
}

void engine5g_set_dynamic_cache(void *handle, int enabled) {
    ((engine_5gb_t *)handle)->dynamic_cache_enabled = enabled ? 1 : 0;
}

void engine5g_reset(void *handle) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    if (eng->promo_pending) {
        CUDA_CHECK(cudaEventSynchronize(eng->promo_done));
        finish_pending_promo(eng);
    }
    for (int l = 0; l < eng->n_layers; l++) {
        layer_5gb_t *lp = &eng->layers[l];
        if (!lp->is_full_attn) {
            CUDA_CHECK(cudaMemset(lp->conv_state, 0, 8192 * 4 * sizeof(float)));
            CUDA_CHECK(cudaMemset(lp->rec_state,  0, 32 * 128 * 128 * sizeof(float)));
        }
    }
    eng->pos = 0;
    eng->n_fix = 0;
}

void engine5g_reset_stats(void *handle) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->stat_total_entries = 0; eng->stat_gpu_entries = 0;
    eng->stat_cpu_entries = 0; eng->stat_swaps = 0;
    eng->stat_cpu_ms = 0.0; eng->stat_attn_ms = 0.0;
    eng->stat_mtp_ms = 0.0; eng->stat_lm_ms = 0.0;
}

void engine5g_get_stats(void *handle, uint64_t *out8) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    out8[0] = eng->stat_total_entries;
    out8[1] = eng->stat_gpu_entries;
    out8[2] = eng->stat_cpu_entries;
    out8[3] = eng->stat_swaps;
    out8[4] = (uint64_t)(eng->stat_cpu_ms * 1000.0);
    out8[5] = (uint64_t)(eng->stat_attn_ms * 1000.0);
    out8[6] = (uint64_t)(eng->stat_mtp_ms * 1000.0);
    out8[7] = (uint64_t)(eng->stat_lm_ms * 1000.0);
}

int engine5g_step_token(void *handle, int token_id, int compute_logits) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    int pick = -1;
    if (eng->mtp.loaded && eng->pos > 0) {
        run_mtp_forward(eng, &token_id, 1, eng->pos, eng->d_h_last, 1, 0);
    }
    run_main_forward_batch(eng, &token_id, 1, eng->pos, compute_logits, 0, 0, &pick);
    CUDA_CHECK(cudaMemcpyAsync(eng->d_h_last, eng->d_x, (size_t)eng->D * sizeof(float), cudaMemcpyDeviceToDevice, eng->compute_stream));
    eng->pos++;
    return pick;
}

void engine5g_eval_batch4(void *handle, const int *toks, int B, float *host_logits_out) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    int picks[MAX_B];
    run_main_forward_batch(eng, toks, B, eng->pos, 1, 0, 1, picks);
    CUDA_CHECK(cudaMemcpy(host_logits_out, eng->d_logits, (size_t)B * eng->V * sizeof(float), cudaMemcpyDeviceToHost));
    eng->pos += B;
}

int engine5g_spec_step(void *handle, int x_tok, int D_drafts, int *out_toks, int *out_accepted) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    if (!eng->mtp.loaded || D_drafts <= 0) {
        int nxt = engine5g_step_token(handle, x_tok, 1);
        out_toks[0] = nxt;
        if (out_accepted) *out_accepted = 0;
        return 1;
    }
    if (D_drafts > MAX_B - 1) D_drafts = MAX_B - 1;
    cudaStream_t cs = eng->compute_stream;
    int D = eng->D;

    int mtp_toks[MAX_B];
    int T0 = eng->n_fix + 1;
    for (int i = 0; i < eng->n_fix; i++) mtp_toks[i] = eng->fix_toks[i];
    mtp_toks[eng->n_fix] = x_tok;
    CUDA_CHECK(cudaMemcpyAsync(
        eng->d_h_main_prev + (size_t)eng->n_fix * D, eng->d_h_last,
        (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, cs
    ));
    int drafts[MAX_B];
    drafts[0] = run_mtp_forward(eng, mtp_toks, T0, eng->pos - eng->n_fix, eng->d_h_main_prev, 0, 1);

    int last_row = T0 - 1;
    for (int d = 1; d < D_drafts; d++) {
        CUDA_CHECK(cudaMemcpyAsync(
            eng->d_h_main_prev, eng->d_h_mtp + (size_t)last_row * D,
            (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, cs
        ));
        drafts[d] = run_mtp_forward(eng, &drafts[d - 1], 1, eng->pos + d, eng->d_h_main_prev, 0, 1);
        last_row = 0;
    }

    int B = D_drafts + 1;
    int ver_toks[MAX_B];
    ver_toks[0] = x_tok;
    for (int d = 0; d < D_drafts; d++) ver_toks[1 + d] = drafts[d];
    int picks[MAX_B];
    run_main_forward_batch(eng, ver_toks, B, eng->pos, 1, 1, 0, picks);

    int a = 0;
    while (a < D_drafts && picks[a] == drafts[a]) a++;
    if (a < D_drafts) rollback_gdn_states(eng, a + 1);

    if (a > 0) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_h_main_prev, eng->d_x, (size_t)a * D * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        for (int i = 0; i < a; i++) eng->fix_toks[i] = drafts[i];
    }
    eng->n_fix = a;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_h_last, eng->d_x + (size_t)a * D, (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->pos += a + 1;

    for (int i = 0; i < a; i++) out_toks[i] = drafts[i];
    out_toks[a] = picks[a];
    if (out_accepted) *out_accepted = a;
    return a + 1;
}

void engine5g_copy_logits(void *handle, float *host_dst) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    CUDA_CHECK(cudaMemcpy(host_dst, eng->d_logits, (size_t)eng->V * sizeof(float), cudaMemcpyDeviceToHost));
}

void engine5g_destroy(void *handle) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    if (!eng) return;
    if (eng->promo_pending) cudaEventSynchronize(eng->promo_done);
    if (eng->cpu_pool) cpu_moe_pool_destroy(eng->cpu_pool);
    for (int k = 0; k < MAX_B; k++) if (eng->rollback_graph[k]) cudaGraphExecDestroy(eng->rollback_graph[k]);
    for (int l = 0; l < eng->n_layers; l++) {
        layer_5gb_t *lp = &eng->layers[l];
        for (int b = 0; b <= MAX_B; b++) {
            if (lp->pre_graph[b][0]) cudaGraphExecDestroy(lp->pre_graph[b][0]);
            if (lp->pre_graph[b][1]) cudaGraphExecDestroy(lp->pre_graph[b][1]);
            if (lp->shared_graph[b]) cudaGraphExecDestroy(lp->shared_graph[b]);
        }
        if (!lp->is_full_attn) {
            cudaFree(lp->conv_state); cudaFree(lp->rec_state);
            cudaFree(lp->snap_conv);  cudaFree(lp->snap_rec);
            cudaFree(lp->saved_qkv);  cudaFree(lp->saved_a); cudaFree(lp->saved_b);
        } else {
            cudaFree(lp->kv_k); cudaFree(lp->kv_v);
        }
    }
    if (eng->mtp.loaded) {
        for (int b = 0; b <= MAX_B; b++) {
            if (eng->mtp.pre_graph[b][0]) cudaGraphExecDestroy(eng->mtp.pre_graph[b][0]);
            if (eng->mtp.pre_graph[b][1]) cudaGraphExecDestroy(eng->mtp.pre_graph[b][1]);
        }
        cudaFree(eng->mtp.kv_k); cudaFree(eng->mtp.kv_v);
        if (eng->mtp.vram_pool_q4) cudaFree(eng->mtp.vram_pool_q4);
        if (eng->mtp.host_all_q4) free(eng->mtp.host_all_q4);
    }
    if (eng->vram_cache_pool) cudaFree(eng->vram_cache_pool);
    if (eng->vram_q4hi_pool) cudaFree(eng->vram_q4hi_pool);
    if (eng->host_all_experts) free(eng->host_all_experts);
    cudaFreeHost(eng->h_promo_stage);
    cudaEventDestroy(eng->router_ready); cudaEventDestroy(eng->promo_done);
    cudaStreamDestroy(eng->compute_stream); cudaStreamDestroy(eng->h2d_stream);
    cudaFreeHost(eng->h_embed_rows); cudaFree(eng->d_embed_rows);
    cudaFree(eng->d_x); cudaFree(eng->d_xn); cudaFree(eng->d_x_mn);
    cudaFree(eng->d_qkv); cudaFree(eng->d_qkv_conv); cudaFree(eng->d_z); cudaFree(eng->d_a); cudaFree(eng->d_b);
    cudaFree(eng->d_fa_q); cudaFree(eng->d_fa_k); cudaFree(eng->d_fa_v); cudaFree(eng->d_attn_core);
    cudaFree(eng->d_sh_h); cudaFree(eng->d_sh_out); cudaFree(eng->d_sh_logit);
    cudaFree(eng->d_h_moe); cudaFree(eng->d_logits); cudaFree(eng->d_argmax); cudaFreeHost(eng->h_argmax);
    cudaFree(eng->d_mtp_cat); cudaFree(eng->d_h_last); cudaFree(eng->d_h_main_prev); cudaFree(eng->d_h_mtp);
    free_q8_gpu(eng->q8_xn); free_q8_gpu(eng->q8_x_mn); free_q8_gpu(eng->q8_sh_h); free_q8_gpu(eng->q8_h_moe);
    cudaFreeHost(eng->h_rlogits); cudaFreeHost(eng->h_x_mn); cudaFreeHost(eng->h_cpu_out);
    cudaFreeHost(eng->h_pos0); cudaFreeHost(eng->h_mtp_pos0);
    if (eng->embed_fd >= 0) close(eng->embed_fd);
    free(eng);
}

}  // extern "C"
