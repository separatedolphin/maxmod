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
void cpu_moe_pool_run_prefill(
    void *handle,
    const uint8_t **ptrs, const int *offs, const int *cnts, const uint8_t *use_q4,
    int U, const int *tok_ids, const float *tok_w,
    int P, const float *x, float *out
);
void cpu_moe_pool_pread_batch(
    void *handle, int fd, uint8_t **dsts, const uint64_t *offs, const size_t *lens, int n
);
void cpu_repack_soa_to_prog_parallel(void *handle, const uint8_t *src_soa, uint8_t *dst_prog, int n_experts);
void cpu_repack_prog_to_soa_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa);
void cpu_repack_prog_hi4_to_soa_q4_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa_q4);
void cpu_repack_soa_to_blockq4(const uint8_t *src_soa, uint8_t *dst_blockq4);
void cpu_repack_blockq4_to_soa(const uint8_t *src_blockq4, uint8_t *dst_soa);
void *nvme_pf_create(int fd, int n_slots, int n_threads, int plane_a_only);
void nvme_pf_set_sim(void *handle, double bw_gbps, double lat_us);
void nvme_pf_begin_layer(void *handle);
void nvme_pf_submit_batch(void *handle, const int *layers, const int *eids, int n);
const uint8_t *nvme_pf_lookup_or_wait(
    void *handle, int l, int e, int need_full_int5, int *out_is_plane_a, uint64_t *out_wait_ns
);
void nvme_pf_pace_fg(void *handle, uint64_t bytes, uint64_t t0_ns);
void nvme_pf_destroy(void *handle);
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static constexpr int MAX_B = 4;
static constexpr int MAX_U = 32;
static constexpr int PREFILL_B = 256;
static constexpr int PREFILL_MAX_PAIRS = PREFILL_B * 8;
static constexpr int PREFILL_TILE = 8;
static constexpr size_t PROG_PLANE_A_BYTES = 1769472;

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
__global__ void int8_gemm_dp4a_tiled8_kernel(
    const int8_t *__restrict__ W, const __half *__restrict__ scales,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc,
    float *__restrict__ y, int M, int K, int P
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int b0 = blockIdx.y * PREFILL_TILE;
    if (row >= M || b0 >= P) return;
    int nb = min(PREFILL_TILE, P - b0);
    int G = K >> 5;
    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    float acc[PREFILL_TILE];
    #pragma unroll
    for (int t = 0; t < PREFILL_TILE; t++) acc[t] = 0.0f;

    for (int g = lane; g < G; g += 32) {
        int4 w0 = w_row[g * 2 + 0];
        int4 w1 = w_row[g * 2 + 1];
        int32_t wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        for (int t = 0; t < nb; t++) {
            size_t gi = (size_t)(b0 + t) * G + g;
            acc[t] = fmaf((float)dp4a_32(wu, (const int4 *)(xq + gi * 8)), xsc[gi], acc[t]);
        }
    }
    float wsc = __half2float(scales[row]);
    for (int t = 0; t < nb; t++) {
        float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            float val = v * wsc;
            if (ADD_TO_OUT) y[(size_t)(b0 + t) * M + row] += val;
            else y[(size_t)(b0 + t) * M + row] = val;
        }
    }
}

template <bool ADD_TO_OUT>
static inline void launch_int8_gemm(
    int B, const int8_t *W, const __half *s, const ActQ8Gpu &xq, float *y, int M, int K, cudaStream_t st
) {
    if (B > 4) {
        dim3 grid((M + 3) / 4, (B + PREFILL_TILE - 1) / PREFILL_TILE);
        int8_gemm_dp4a_tiled8_kernel<ADD_TO_OUT><<<grid, 128, 0, st>>>(W, s, xq.q, xq.sc, y, M, K, B);
        return;
    }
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
__global__ void int5_gemm_dp4a_tiled8_kernel(
    const uint8_t *__restrict__ W_q4, const uint32_t *__restrict__ W_qh, const __half *__restrict__ W_sc,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc, const float *__restrict__ xsum15,
    float *__restrict__ y, int M, int K, int P
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int b0 = blockIdx.y * PREFILL_TILE;
    if (row >= M || b0 >= P) return;
    int nb = min(PREFILL_TILE, P - b0);
    int G = K >> 5;
    const uint4 *q4_row = (const uint4 *)W_q4 + (size_t)row * (size_t)G;
    const uint32_t *qh_row = W_qh + (size_t)row * (size_t)G;
    const __half *sc_row = W_sc + (size_t)row * (size_t)G;

    float acc[PREFILL_TILE];
    #pragma unroll
    for (int t = 0; t < PREFILL_TILE; t++) acc[t] = 0.0f;

    for (int g = lane; g < G; g += 32) {
        int32_t u[8];
        unpack32_int5_to_8xi32(q4_row[g], qh_row[g], u);
        float wsc = __half2float(sc_row[g]);
        for (int t = 0; t < nb; t++) {
            size_t gi = (size_t)(b0 + t) * G + g;
            int s = dp4a_32(u, (const int4 *)(xq + gi * 8));
            acc[t] = fmaf(wsc, fmaf((float)s, xsc[gi], -xsum15[gi]), acc[t]);
        }
    }
    for (int t = 0; t < nb; t++) {
        float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            if (ADD_TO_OUT) y[(size_t)(b0 + t) * M + row] += v;
            else y[(size_t)(b0 + t) * M + row] = v;
        }
    }
}

template <bool ADD_TO_OUT>
static inline void launch_int5_gemm(
    int B, const uint8_t *q4, const uint32_t *qh, const __half *sc,
    const ActQ8Gpu &xq, float *y, int M, int K, cudaStream_t st
) {
    if (B > 4) {
        dim3 grid((M + 3) / 4, (B + PREFILL_TILE - 1) / PREFILL_TILE);
        int5_gemm_dp4a_tiled8_kernel<ADD_TO_OUT><<<grid, 128, 0, st>>>(q4, qh, sc, xq.q, xq.sc, xq.sum15, y, M, K, B);
        return;
    }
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

__global__ void int8_swiglu_dp4a_tiled8_kernel(
    const int8_t *__restrict__ Wg, const __half *__restrict__ sg,
    const int8_t *__restrict__ Wu, const __half *__restrict__ su,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc,
    float *__restrict__ h, int M, int K, int P
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int b0 = blockIdx.y * PREFILL_TILE;
    if (row >= M || b0 >= P) return;
    int nb = min(PREFILL_TILE, P - b0);
    int G = K >> 5;
    const int4 *wg_row = (const int4 *)(Wg + (size_t)row * (size_t)K);
    const int4 *wu_row = (const int4 *)(Wu + (size_t)row * (size_t)K);
    float ag[PREFILL_TILE], au[PREFILL_TILE];
    #pragma unroll
    for (int t = 0; t < PREFILL_TILE; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int g = lane; g < G; g += 32) {
        int4 g0 = wg_row[g * 2 + 0], g1 = wg_row[g * 2 + 1];
        int4 u0 = wu_row[g * 2 + 0], u1 = wu_row[g * 2 + 1];
        int32_t gu[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        int32_t uu[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        for (int t = 0; t < nb; t++) {
            size_t gi = (size_t)(b0 + t) * G + g;
            const int4 *xb = (const int4 *)(xq + gi * 8);
            float xs = xsc[gi];
            ag[t] = fmaf((float)dp4a_32(gu, xb), xs, ag[t]);
            au[t] = fmaf((float)dp4a_32(uu, xb), xs, au[t]);
        }
    }
    float s_g = __half2float(sg[row]), s_u = __half2float(su[row]);
    for (int t = 0; t < nb; t++) {
        float vg = warp_reduce_sum(ag[t]), vu = warp_reduce_sum(au[t]);
        if (lane == 0) h[(size_t)(b0 + t) * M + row] = silu_f(vg * s_g) * (vu * s_u);
    }
}

static inline void launch_int8_swiglu(
    int B, const int8_t *Wg, const __half *sg, const int8_t *Wu, const __half *su,
    const ActQ8Gpu &xq, float *h, int M, int K, cudaStream_t st
) {
    if (B > 4) {
        dim3 grid((M + 3) / 4, (B + PREFILL_TILE - 1) / PREFILL_TILE);
        int8_swiglu_dp4a_tiled8_kernel<<<grid, 128, 0, st>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K, B);
        return;
    }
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

__global__ void int5_swiglu_dp4a_tiled8_kernel(
    const uint8_t *__restrict__ Wg_q4, const uint32_t *__restrict__ Wg_qh, const __half *__restrict__ Wg_sc,
    const uint8_t *__restrict__ Wu_q4, const uint32_t *__restrict__ Wu_qh, const __half *__restrict__ Wu_sc,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc, const float *__restrict__ xsum15,
    float *__restrict__ h, int M, int K, int P
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int b0 = blockIdx.y * PREFILL_TILE;
    if (row >= M || b0 >= P) return;
    int nb = min(PREFILL_TILE, P - b0);
    int G = K >> 5;
    size_t row_off = (size_t)row * (size_t)G;
    const uint4 *gq4 = (const uint4 *)Wg_q4 + row_off, *uq4 = (const uint4 *)Wu_q4 + row_off;
    const uint32_t *gqh = Wg_qh + row_off, *uqh = Wu_qh + row_off;
    const __half *gsc = Wg_sc + row_off, *usc = Wu_sc + row_off;
    float ag[PREFILL_TILE], au[PREFILL_TILE];
    #pragma unroll
    for (int t = 0; t < PREFILL_TILE; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int g = lane; g < G; g += 32) {
        int32_t gu[8], uu[8];
        unpack32_int5_to_8xi32(gq4[g], gqh[g], gu);
        unpack32_int5_to_8xi32(uq4[g], uqh[g], uu);
        float gs = __half2float(gsc[g]), us = __half2float(usc[g]);
        for (int t = 0; t < nb; t++) {
            size_t gi = (size_t)(b0 + t) * G + g;
            const int4 *xb4 = (const int4 *)(xq + gi * 8);
            float xs = xsc[gi], x15 = xsum15[gi];
            ag[t] = fmaf(gs, fmaf((float)dp4a_32(gu, xb4), xs, -x15), ag[t]);
            au[t] = fmaf(us, fmaf((float)dp4a_32(uu, xb4), xs, -x15), au[t]);
        }
    }
    for (int t = 0; t < nb; t++) {
        float vg = warp_reduce_sum(ag[t]), vu = warp_reduce_sum(au[t]);
        if (lane == 0) h[(size_t)(b0 + t) * M + row] = silu_f(vg) * vu;
    }
}

static inline void launch_int5_swiglu(
    int B,
    const uint8_t *Wg_q4, const uint32_t *Wg_qh, const __half *Wg_sc,
    const uint8_t *Wu_q4, const uint32_t *Wu_qh, const __half *Wu_sc,
    const ActQ8Gpu &xq, float *h, int M, int K, cudaStream_t st
) {
    if (B > 4) {
        dim3 grid((M + 3) / 4, (B + PREFILL_TILE - 1) / PREFILL_TILE);
        int5_swiglu_dp4a_tiled8_kernel<<<grid, 128, 0, st>>>(Wg_q4, Wg_qh, Wg_sc, Wu_q4, Wu_qh, Wu_sc, xq.q, xq.sc, xq.sum15, h, M, K, B);
        return;
    }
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

__global__ void bf16_gemm_tiled8_kernel(
    const __nv_bfloat16 *__restrict__ W, const float *__restrict__ x, float *__restrict__ y, int M, int K, int P
) {
    int lane = threadIdx.x & 31, row = blockIdx.x;
    int b0 = blockIdx.y * PREFILL_TILE;
    if (row >= M || b0 >= P) return;
    int nb = min(PREFILL_TILE, P - b0);
    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    int k_vec = K >> 3;
    float acc[PREFILL_TILE];
    #pragma unroll
    for (int t = 0; t < PREFILL_TILE; t++) acc[t] = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        int4 wv = w_row[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        for (int t = 0; t < nb; t++) {
            const float4 *x4 = (const float4 *)(x + (size_t)(b0 + t) * K);
            float4 xv0 = x4[i * 2 + 0], xv1 = x4[i * 2 + 1];
            float a = acc[t];
            a = fmaf(f0.x, xv0.x, a); a = fmaf(f0.y, xv0.y, a);
            a = fmaf(f1.x, xv0.z, a); a = fmaf(f1.y, xv0.w, a);
            a = fmaf(f2.x, xv1.x, a); a = fmaf(f2.y, xv1.y, a);
            a = fmaf(f3.x, xv1.z, a); a = fmaf(f3.y, xv1.w, a);
            acc[t] = a;
        }
    }
    for (int t = 0; t < nb; t++) {
        float v = warp_reduce_sum(acc[t]);
        if (lane == 0) y[(size_t)(b0 + t) * M + row] = v;
    }
}

static inline void launch_bf16_gemm(
    int B, const __nv_bfloat16 *W, const float *x, float *y, int M, int K, cudaStream_t st
) {
    if (B > 4) {
        dim3 grid(M, (B + PREFILL_TILE - 1) / PREFILL_TILE);
        bf16_gemm_tiled8_kernel<<<grid, 32, 0, st>>>(W, x, y, M, K, B);
        return;
    }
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

// Online Flash-Softmax Full-Attention Kernel (TILE_T=256, 2 KB shared mem, arbitrary max_seq: 16K/32K/64K+!)
__global__ void full_attn_batch_kernel(
    const float *__restrict__ qg_in, const __nv_bfloat16 *__restrict__ q_nw,
    const float *__restrict__ cos_all, const float *__restrict__ sin_all,
    const __nv_bfloat16 *__restrict__ kv_k, const __nv_bfloat16 *__restrict__ kv_v,
    float *__restrict__ out, const int *__restrict__ pos0_ptr, int max_seq, float eps
) {
    __shared__ float sq[256], s_red[8], s_scores[256];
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
    int wid = d >> 5, lane = d & 31;

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc = 0.0f;

    for (int t0 = 0; t0 < seq_len; t0 += 256) {
        int tile_len = min(256, seq_len - t0);
        for (int dt = wid; dt < tile_len; dt += 8) {
            const __nv_bfloat16 *kt = K_base + (size_t)(t0 + dt) * 256ULL;
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int idx = lane + k * 32;
                dot = fmaf(sq[idx], __bfloat162float(kt[idx]), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) s_scores[dt] = dot;
        }
        __syncthreads();

        float my_sc = (d < tile_len) ? s_scores[d] : -1e30f;
        float wmax = warp_reduce_max(my_sc);
        if (lane == 0) s_red[wid] = wmax;
        __syncthreads();
        if (d == 0) {
            float tmax = -1e30f;
            for (int i = 0; i < 8; i++) tmax = fmaxf(tmax, s_red[i]);
            s_red[0] = tmax;
        }
        __syncthreads();
        float tile_max = s_red[0];
        float m_new = fmaxf(m_prev, tile_max);
        float alpha = (m_prev > -1e20f) ? __expf(m_prev - m_new) : 0.0f;
        acc *= alpha;
        l_prev *= alpha;

        float ev = (d < tile_len) ? __expf(my_sc - m_new) : 0.0f;
        if (d < tile_len) s_scores[d] = ev;
        float wsum = warp_reduce_sum(ev);
        if (lane == 0) s_red[wid] = wsum;
        __syncthreads();
        if (d == 0) {
            float tsum = 0.0f;
            for (int i = 0; i < 8; i++) tsum += s_red[i];
            s_red[0] = tsum;
        }
        __syncthreads();
        l_prev += s_red[0];
        m_prev = m_new;

        for (int dt = 0; dt < tile_len; dt++) {
            acc = fmaf(s_scores[dt], __bfloat162float(V_base[(size_t)(t0 + dt) * 256ULL + d]), acc);
        }
        __syncthreads();
    }

    out[(size_t)b * 4096 + qh * 256 + d] = (acc / (l_prev + 1e-12f)) * sigmoid_f(gval);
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

// Batched Prefill GPU INT5 MoE kernels (P <= 64, up to 512 token-expert pairs, unpack ONCE per 8 tokens!)
__global__ void int5_moe_prefill_gate_up_kernel(
    const uint8_t *const *__restrict__ exp_ptrs,
    const int *__restrict__ exp_offs,
    const int *__restrict__ exp_cnts,
    const int *__restrict__ pair_toks,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc, const float *__restrict__ xsum15,
    float *__restrict__ h_moe, int U
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id, u = blockIdx.y;
    if (r >= 512 || u >= U) return;

    int off = exp_offs[u], cnt = exp_cnts[u];
    const uint8_t *base = exp_ptrs[u];
    const uint4 *gu_q4 = (const uint4 *)(base + INT5_GU_Q4_OFF);
    const uint32_t *gu_qh = (const uint32_t *)(base + INT5_GU_QH_OFF);
    const __half *gu_sc = (const __half *)(base + INT5_GU_SC_OFF);
    size_t g_off = (size_t)r * 64ULL, u_off = (size_t)(r + 512) * 64ULL;

    for (int k0 = 0; k0 < cnt; k0 += PREFILL_TILE) {
        int nb = min(PREFILL_TILE, cnt - k0);
        int tids[PREFILL_TILE];
        float ag[PREFILL_TILE], au[PREFILL_TILE];
        for (int t = 0; t < nb; t++) {
            tids[t] = pair_toks[off + k0 + t];
            ag[t] = 0.0f; au[t] = 0.0f;
        }
        #pragma unroll
        for (int iter = 0; iter < 2; iter++) {
            int grp = lane + iter * 32;
            int32_t gu[8], uu[8];
            unpack32_int5_to_8xi32(gu_q4[g_off + grp], gu_qh[g_off + grp], gu);
            unpack32_int5_to_8xi32(gu_q4[u_off + grp], gu_qh[u_off + grp], uu);
            float g_sc = __half2float(gu_sc[g_off + grp]);
            float u_sc = __half2float(gu_sc[u_off + grp]);
            for (int t = 0; t < nb; t++) {
                size_t gi = (size_t)tids[t] * 64ULL + grp;
                const int4 *xb = (const int4 *)(xq + gi * 8);
                float xs = xsc[gi], x15 = xsum15[gi];
                ag[t] = fmaf(g_sc, fmaf((float)dp4a_32(gu, xb), xs, -x15), ag[t]);
                au[t] = fmaf(u_sc, fmaf((float)dp4a_32(uu, xb), xs, -x15), au[t]);
            }
        }
        for (int t = 0; t < nb; t++) {
            float vg = warp_reduce_sum(ag[t]), vu = warp_reduce_sum(au[t]);
            if (lane == 0) h_moe[(size_t)(off + k0 + t) * 512ULL + r] = silu_f(vg) * vu;
        }
    }
}

__global__ void int5_moe_prefill_down_kernel(
    const uint8_t *const *__restrict__ exp_ptrs,
    const int *__restrict__ exp_offs,
    const int *__restrict__ exp_cnts,
    const int *__restrict__ pair_toks,
    const float *__restrict__ pair_w,
    const int32_t *__restrict__ hq, const float *__restrict__ hsc, const float *__restrict__ hsum15,
    float *__restrict__ d_x, int U
) {
    int hw_id = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    int r = blockIdx.x * 8 + hw_id, u = blockIdx.y;
    if (r >= 2048 || u >= U) return;

    int off = exp_offs[u], cnt = exp_cnts[u];
    const uint8_t *base = exp_ptrs[u];
    size_t idx = (size_t)r * 16ULL + (size_t)lane16;
    int32_t du[8];
    unpack32_int5_to_8xi32(((const uint4 *)(base + INT5_DN_Q4_OFF))[idx],
                           ((const uint32_t *)(base + INT5_DN_QH_OFF))[idx], du);
    float d_sc = __half2float(((const __half *)(base + INT5_DN_SC_OFF))[idx]);

    for (int k = 0; k < cnt; k++) {
        int pair_idx = off + k;
        size_t gi = (size_t)pair_idx * 16ULL + (size_t)lane16;
        const int4 *hb = (const int4 *)(hq + gi * 8);
        float val = d_sc * fmaf((float)dp4a_32(du, hb), hsc[gi], -hsum15[gi]);
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o, 16);
        if (lane16 == 0) {
            atomicAdd(&d_x[(size_t)pair_toks[pair_idx] * 2048ULL + r], val * pair_w[pair_idx]);
        }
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
    int ram_slot_base, ram_slot_count;
    int ram_slot_owner[256];
    int ram_q4_slot_base, ram_q4_slot_count;
    int ram_q4_slot_owner[256];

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
    __half *d_blob;
    const __half *norm1, *norm2, *w1, *b1, *w2;
    const __half *norm_r, *w_up, *b_up, *w_dn, *b_dn;
    const __half *norm_o, *w_out, *b_out;
} mep_head_t;

typedef struct {
    int loaded;
    int enable_micro;
    int enable_macro;
    int prefetch_k;
    int pf_plane_a_only;
    float recent_alpha;
    float min_prob;
    float auto_miss_thresh;
    float rolling_miss_rate;
    mep_head_t micro, macro;
    void *pf_ring;
    float *d_x1, *d_x2, *d_z0, *d_zn, *d_h_up;
    float *h_x2;
    float *h_logits, *d_logits_mapped;
    float *d_pre_mean, *d_pre_max;
    int pre_count;
    int fast_warmup_steps;
    float recent_score[48][256];
} mep_state_t;

typedef struct {
    int enabled;
    int core_k;
    float bias_t2[48];
    float bias_t3[48];
    float margin_t2[48];
    float margin_t3[48];
    float drop_t3_w_thresh[48];
    float cold_q4_thresh[48];
} tier_routing_cfg_t;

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
    // Tier-2 bounded DDR4 RAM + Tier-3 NVMe2 fallback (enabled when tiered_mode == 1)
    int tiered_mode;
    int nvme_fd;
    int n_ram_slots;
    int n_ram_q4_slots;
    int ram_slot[48][256];          // -1 = Tier 3 NVMe, [0..99999] = Tier 2 INT5, >=100000 = Tier 2 Plane-A Q4
    uint8_t *host_ram_pool;         // n_ram_slots * INT5_EXP_BYTES
    uint8_t *host_ram_q4hi_pool;    // n_ram_q4_slots * PROG_PLANE_A_BYTES
    uint8_t *es_fast_backing;       // optional full 10,240-expert RAM mirror for zero-I/O ES fitness eval
    uint8_t *nvme_stage_pool;       // PREFILL_MAX_NVME_STAGE * INT5_EXP_BYTES
    int nvme_stage_cap;
    tier_routing_cfg_t tier_cfg;
    mep_state_t mep;
    double sim_nvme_bw_gbps;        // 0 = real unthrottled NVMe; >0 = simulated SSD bandwidth (GB/s)
    double sim_nvme_lat_us;         // simulated base SSD latency per batch (us)
    uint8_t *trace_eids;            // optional [cap_toks, 40, 8] uint8 capture buffer
    uint16_t *trace_h_last_f16;     // optional [cap_toks, D] fp16 capture buffer
    __half *d_trace_h_f16;          // [PREFILL_B, D] fp16 scratch on GPU
    int trace_cap_toks;
    int trace_pos;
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
    uint64_t stat_ram_entries, stat_nvme_entries;
    uint64_t stat_nvme_bytes, stat_t2_swaps, stat_t3_swaps, stat_t3_drops;
    uint64_t stat_pf_hits, stat_pf_misses;
    double stat_swap_logit_delta;
    double stat_cpu_ms, stat_attn_ms, stat_mtp_ms, stat_lm_ms, stat_nvme_ms;

    // Lazy-allocated Batched Prefill (P <= 64) scratch (~18 MiB VRAM)
    int pf_alloc;
    __nv_bfloat16 *h_pf_embed, *d_pf_embed;
    float *d_pf_x, *d_pf_xn, *d_pf_x_mn;
    float *d_pf_qkv, *d_pf_qkv_conv, *d_pf_z, *d_pf_a, *d_pf_b;
    float *d_pf_fa_q, *d_pf_fa_k, *d_pf_fa_v, *d_pf_attn_core;
    float *d_pf_sh_h, *d_pf_sh_out, *d_pf_sh_logit, *d_pf_h_moe;
    ActQ8Gpu pf_q8_xn, pf_q8_x_mn, pf_q8_sh_h, pf_q8_h_moe;
    float *h_pf_rlogits, *d_pf_rlogits;
    float *h_pf_x_mn, *d_pf_x_mn_mapped;
    float *h_pf_cpu_out, *d_pf_cpu_out_mapped;
    const uint8_t **d_pf_gpu_ptrs;
    int *d_pf_gpu_offs, *d_pf_gpu_cnts, *d_pf_pair_toks;
    float *d_pf_pair_w;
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

__global__ void f32_to_f16_batch_kernel(const float *__restrict__ src, __half *__restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2half(src[i]);
}

/* ============================================================================
 * MEP Sidecar FP16 Kernels (< 0.08 ms per 10,240-expert forward pass!)
 * ============================================================================ */

__global__ void mep_rmsnorm_kernel(const float *__restrict__ x, const __half *__restrict__ w, float *__restrict__ out, int D) {
    __shared__ float s_sum[8];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); i++) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)D + 1e-6f);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < D; i += blockDim.x) {
        out[i] = x[i] * inv * __half2float(w[i]);
    }
}

__global__ void mep_dual_linear_silu_kernel(
    const float *__restrict__ x1, const float *__restrict__ x2,
    const __half *__restrict__ w1, const __half *__restrict__ b1,
    const __half *__restrict__ w2, float *__restrict__ out, int R, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;
    const __half *r1 = w1 + (size_t)r * K;
    const __half *r2 = w2 + (size_t)r * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__half2float(r1[k]), x1[k], acc);
        acc = fmaf(__half2float(r2[k]), x2[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[r] = silu_f(acc + __half2float(b1[r]));
}

template <int MODE> // 0=linear+bias, 1=linear+bias+silu, 2=linear+bias+add_to_out
__global__ void mep_linear_f16_kernel(
    const float *__restrict__ x, const __half *__restrict__ w, const __half *__restrict__ b,
    float *__restrict__ out, int R, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;
    const __half *rw = w + (size_t)r * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__half2float(rw[k]), x[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float v = acc + __half2float(b[r]);
        if (MODE == 1) out[r] = silu_f(v);
        else if (MODE == 2) out[r] += v;
        else out[r] = v;
    }
}

__global__ void mep_accum_prefix_kernel(
    const float *__restrict__ h_batch, int P, int D,
    float *__restrict__ d_mean, float *__restrict__ d_max, int prev_cnt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float sum = (prev_cnt > 0) ? (d_mean[i] * (float)prev_cnt) : 0.0f;
    float mx  = (prev_cnt > 0) ? d_max[i] : -1e30f;
    for (int p = 0; p < P; p++) {
        float v = h_batch[(size_t)p * D + i];
        sum += v;
        if (v > mx) mx = v;
    }
    d_mean[i] = sum / (float)(prev_cnt + P);
    d_max[i]  = mx;
}

static void run_mep_head_gpu(
    engine_5gb_t *eng, const mep_head_t *hd, const float *d_in1, const float *d_in2, cudaStream_t cs
) {
    mep_state_t *ms = &eng->mep;
    mep_rmsnorm_kernel<<<1, 256, 0, cs>>>(d_in1, hd->norm1, ms->d_x1, 2048);
    mep_rmsnorm_kernel<<<1, 256, 0, cs>>>(d_in2, hd->norm2, ms->d_x2, 2048);
    mep_dual_linear_silu_kernel<<<512 / 4, 128, 0, cs>>>(ms->d_x1, ms->d_x2, hd->w1, hd->b1, hd->w2, ms->d_z0, 512, 2048);
    mep_rmsnorm_kernel<<<1, 128, 0, cs>>>(ms->d_z0, hd->norm_r, ms->d_zn, 512);
    mep_linear_f16_kernel<1><<<1024 / 4, 128, 0, cs>>>(ms->d_zn, hd->w_up, hd->b_up, ms->d_h_up, 1024, 512);
    mep_linear_f16_kernel<2><<<512 / 4, 128, 0, cs>>>(ms->d_h_up, hd->w_dn, hd->b_dn, ms->d_z0, 512, 1024);
    mep_rmsnorm_kernel<<<1, 128, 0, cs>>>(ms->d_z0, hd->norm_o, ms->d_zn, 512);
    mep_linear_f16_kernel<0><<<(40 * 256) / 4, 128, 0, cs>>>(ms->d_zn, hd->w_out, hd->b_out, ms->d_logits_mapped, 40 * 256, 512);
}

static void run_mep_micro_prefetch(engine_5gb_t *eng, const int *toks, int n_toks) {
    mep_state_t *ms = &eng->mep;
    if (!ms->loaded || !ms->enable_micro || !ms->pf_ring || ms->prefetch_k <= 0 || !eng->tiered_mode) return;
    if (ms->auto_miss_thresh > 0.0f && ms->rolling_miss_rate < ms->auto_miss_thresh) return;
    int D = eng->D;
    // Compute mean embedding of upcoming burst tokens from embed_fd (< 3 us!)
    float *h_emb = ms->h_x2;
    memset(h_emb, 0, (size_t)D * sizeof(float));
    uint16_t raw_bf16[2048];
    float inv_n = 1.0f / (float)n_toks;
    for (int b = 0; b < n_toks; b++) {
        off_t off = (off_t)toks[b] * (off_t)(D * 2);
        if (pread(eng->embed_fd, raw_bf16, (size_t)D * 2, off) == (ssize_t)(D * 2)) {
            for (int i = 0; i < D; i++) {
                uint32_t u = ((uint32_t)raw_bf16[i]) << 16;
                float fv;
                memcpy(&fv, &u, sizeof(float));
                h_emb[i] += fv * inv_n;
            }
        }
    }
    cudaStream_t cs = eng->compute_stream;
    CUDA_CHECK(cudaMemcpyAsync(ms->d_x2, h_emb, (size_t)D * sizeof(float), cudaMemcpyHostToDevice, cs));
    run_mep_head_gpu(eng, &ms->micro, eng->d_h_last, ms->d_x2, cs);
    CUDA_CHECK(cudaStreamSynchronize(cs));

    // Filter to Tier-3 non-resident experts only, pick top-K, sort by layer 0..39 for earliest arrival!
    int K = ms->prefetch_k;
    if (K > 128) K = 128;
    float top_sc[128];
    int top_le[128];
    int n_cand = 0;
    float r_alpha = ms->recent_alpha;
    float min_p = ms->min_prob;
    for (int l = 0; l < eng->n_layers; l++) {
        const float *lg = ms->h_logits + (size_t)l * 256;
        for (int e = 0; e < 256; e++) {
            if (eng->vram_slot[l][e] >= 0 || eng->ram_slot[l][e] >= 0) continue;
            float lv = lg[e];
            if (lv < -6.0f && ms->recent_score[l][e] <= 0.0f) continue;
            float sc = 1.0f / (1.0f + expf(-lv)) + r_alpha * ms->recent_score[l][e];
            if (sc < min_p) continue; // Confidence gate: never clog NVMe bus with low-prob guesses!
            if (n_cand < K) {
                int pos = n_cand++;
                while (pos > 0 && sc > top_sc[pos - 1]) {
                    top_sc[pos] = top_sc[pos - 1]; top_le[pos] = top_le[pos - 1]; pos--;
                }
                top_sc[pos] = sc; top_le[pos] = (l << 8) | e;
            } else if (sc > top_sc[K - 1]) {
                int pos = K - 1;
                while (pos > 0 && sc > top_sc[pos - 1]) {
                    top_sc[pos] = top_sc[pos - 1]; top_le[pos] = top_le[pos - 1]; pos--;
                }
                top_sc[pos] = sc; top_le[pos] = (l << 8) | e;
            }
        }
    }
    if (n_cand <= 0) return;
    // Sort selected top-K ascending by layer with l>=3 prioritized ahead of l<3 (so workers beat the compute wave!)
    auto prio_key = [](int le) -> int {
        int l = le >> 8;
        int pl = (l >= 3) ? (l - 3) : (40 + l);
        return (pl << 8) | (le & 255);
    };
    for (int i = 1; i < n_cand; i++) {
        int key = top_le[i];
        int pk = prio_key(key);
        int j = i - 1;
        while (j >= 0 && prio_key(top_le[j]) > pk) { top_le[j + 1] = top_le[j]; j--; }
        top_le[j + 1] = key;
    }
    int pf_l[128], pf_e[128];
    for (int i = 0; i < n_cand; i++) {
        pf_l[i] = top_le[i] >> 8;
        pf_e[i] = top_le[i] & 255;
    }
    nvme_pf_submit_batch(ms->pf_ring, pf_l, pf_e, n_cand);
}

static inline int expert_tier_of(const engine_5gb_t *eng, int l, int e) {
    if (eng->vram_slot[l][e] >= 0) return 0; // Tier-1 VRAM
    if (!eng->tiered_mode || eng->ram_slot[l][e] >= 0) return 1; // Tier-2 RAM
    return 2; // Tier-3 NVMe
}

// Protected-Core + Margin-Gated Tier-Aware Top-K Router (v14)
// Locks top `core_k` exact slots; allows tail slots to swap cold -> faster resident tier ONLY
// if raw logit gap (z_orig - z_cand) <= margin AND adjusted score beats cold candidate.
// Softmax weights are ALWAYS computed from original unbiased logits!
static int host_topk_softmax_tier_aware(
    engine_5gb_t *eng, int l, const float *logits, int E, int k_select, int *out_ids, float *out_w
) {
    const tier_routing_cfg_t *cfg = &eng->tier_cfg;
    if (!cfg->enabled) {
        host_topk_softmax(logits, E, k_select, out_ids, out_w, 1);
        return k_select;
    }

    float raw_v[16];
    int raw_i[16];
    for (int k = 0; k < k_select; k++) { raw_v[k] = -1e30f; raw_i[k] = -1; }
    for (int i = 0; i < E; i++) {
        float v = logits[i];
        if (v > raw_v[k_select - 1]) {
            int pos = k_select - 1;
            while (pos > 0 && v > raw_v[pos - 1]) {
                raw_v[pos] = raw_v[pos - 1];
                raw_i[pos] = raw_i[pos - 1];
                pos--;
            }
            raw_v[pos] = v;
            raw_i[pos] = i;
        }
    }

    int core_k = cfg->core_k;
    if (core_k < 0) core_k = 0;
    if (core_k > k_select) core_k = k_select;

    uint8_t picked[256];
    memset(picked, 0, sizeof(picked));
    for (int k = 0; k < core_k; k++) {
        out_ids[k] = raw_i[k];
        picked[raw_i[k]] = 1;
    }

    float b2 = cfg->bias_t2[l];
    float b3 = cfg->bias_t3[l];
    float m2 = cfg->margin_t2[l];
    float m3 = cfg->margin_t3[l];

    for (int k = core_k; k < k_select; k++) {
        int e_orig = raw_i[k];
        if (picked[e_orig]) {
            // Rare edge case if earlier tail swap already picked e_orig; find highest unpicked
            float bv = -1e30f;
            int bi = -1;
            for (int c = 0; c < E; c++) {
                if (!picked[c] && logits[c] > bv) { bv = logits[c]; bi = c; }
            }
            e_orig = bi;
        }
        float z_orig = logits[e_orig];
        int t_orig = expert_tier_of(eng, l, e_orig);
        int best_e = e_orig;

        if (t_orig > 0) {
            float pen_orig = (t_orig == 1) ? b2 : b3;
            float max_m    = (t_orig == 1) ? m2 : m3;
            float best_sc  = z_orig - pen_orig;
            if (max_m > 0.0f && pen_orig > 0.0f) {
                for (int c = 0; c < E; c++) {
                    if (picked[c]) continue;
                    int tc = expert_tier_of(eng, l, c);
                    if (tc >= t_orig) continue;
                    float zc = logits[c];
                    if (z_orig - zc > max_m) continue;
                    float pen_c = (tc == 0) ? 0.0f : b2;
                    float sc = zc - pen_c;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_e = c;
                    }
                }
            }
            if (best_e != e_orig) {
                if (t_orig == 2) eng->stat_t3_swaps++;
                else eng->stat_t2_swaps++;
                eng->stat_swap_logit_delta += (double)(z_orig - logits[best_e]);
            }
        }
        out_ids[k] = best_e;
        picked[best_e] = 1;
    }

    // Compute exact softmax weights from ORIGINAL unbiased logits
    float max_v = -1e30f;
    for (int k = 0; k < k_select; k++) {
        float zv = logits[out_ids[k]];
        if (zv > max_v) max_v = zv;
    }
    float sum = 0.0f;
    for (int k = 0; k < k_select; k++) {
        float ev = expf(logits[out_ids[k]] - max_v);
        out_w[k] = ev;
        sum += ev;
    }
    float inv = 1.0f / (sum + 1e-12f);
    for (int k = 0; k < k_select; k++) out_w[k] *= inv;

    // Optional tail Tier-3 drop if normalized weight < drop_t3_w_thresh[l]
    float drop_th = cfg->drop_t3_w_thresh[l];
    int k_actual = k_select;
    if (drop_th > 0.0f) {
        int out_k = 0;
        float kept_sum = 0.0f;
        for (int k = 0; k < k_select; k++) {
            if (k >= core_k && expert_tier_of(eng, l, out_ids[k]) == 2 && out_w[k] < drop_th) {
                eng->stat_t3_drops++;
                continue;
            }
            out_ids[out_k] = out_ids[k];
            out_w[out_k] = out_w[k];
            kept_sum += out_w[k];
            out_k++;
        }
        if (out_k < k_select && out_k > 0) {
            float rinv = 1.0f / (kept_sum + 1e-12f);
            for (int k = 0; k < out_k; k++) out_w[k] *= rinv;
        }
        k_actual = out_k;
    }
    return k_actual;
}

static inline const uint8_t *host_expert_ptr(const engine_5gb_t *eng, int l, int e) {
    if (!eng->tiered_mode) {
        return eng->host_all_experts + ((size_t)l * 256ULL + (size_t)e) * INT5_EXP_BYTES;
    }
    int rs = eng->ram_slot[l][e];
    if (rs >= 0 && rs < 100000) {
        return eng->host_ram_pool + (size_t)rs * INT5_EXP_BYTES;
    }
    return NULL;
}

// Resolve U cold CPU experts (in tiered_mode, supports mixed INT5 + Plane-A Tier-2 RAM
// and parallel-preads Tier-3 NVMe misses with Zero-Extra-I/O LFU admission + optional SSD BW/latency sim!)
static void resolve_cold_experts_tiered(
    engine_5gb_t *eng, int l, const int *eids, uint8_t *use_q4, int U,
    const int *pop_per_u, const uint8_t **out_ptrs, int allow_ram_admit
) {
    if (!eng->tiered_mode) {
        for (int u = 0; u < U; u++) {
            out_ptrs[u] = eng->host_all_experts + ((size_t)l * 256ULL + (size_t)eids[u]) * INT5_EXP_BYTES;
            eng->stat_ram_entries += (uint64_t)pop_per_u[u];
        }
        return;
    }
    layer_5gb_t *lp = &eng->layers[l];
    if (eng->mep.pf_ring) nvme_pf_begin_layer(eng->mep.pf_ring);
    uint8_t *pread_dsts[256];
    uint64_t pread_offs[256];
    size_t pread_lens[256];
    int n_pread = 0;
    int stage_idx = 0;
    uint8_t ram_busy[256], ram_q4_busy[256];
    memset(ram_busy, 0, sizeof(ram_busy));
    memset(ram_q4_busy, 0, sizeof(ram_q4_busy));
    for (int u = 0; u < U; u++) {
        int rs = eng->ram_slot[l][eids[u]];
        if (rs >= 0 && rs < 100000) ram_busy[rs - lp->ram_slot_base] = 1;
        else if (rs >= 100000) ram_q4_busy[(rs - 100000) - lp->ram_q4_slot_base] = 1;
    }

    for (int u = 0; u < U; u++) {
        int e = eids[u];
        int rs = eng->ram_slot[l][e];
        // Fast ES virtual-tier mirror: zero duplicate RAM, 100% identical quantized math & tier stats!
        if (eng->es_fast_backing) {
            const uint8_t *mp = eng->es_fast_backing + ((size_t)l * 256ULL + (size_t)e) * INT5_EXP_BYTES;
            out_ptrs[u] = mp;
            if (rs >= 0 && rs < 100000) {
                eng->stat_ram_entries += (uint64_t)pop_per_u[u];
            } else if (rs >= 100000) {
                if (use_q4) use_q4[u] = 1;
                eng->stat_ram_entries += (uint64_t)pop_per_u[u];
            } else {
                eng->stat_nvme_entries += (uint64_t)pop_per_u[u];
                eng->stat_nvme_bytes += (uint64_t)((use_q4 && use_q4[u]) ? PROG_PLANE_A_BYTES : INT5_EXP_BYTES);
            }
            continue;
        }
        if (rs >= 0 && rs < 100000) {
            out_ptrs[u] = eng->host_ram_pool + (size_t)rs * INT5_EXP_BYTES;
            eng->stat_ram_entries += (uint64_t)pop_per_u[u];
            continue;
        }
        if (rs >= 100000) {
            out_ptrs[u] = eng->host_ram_q4hi_pool + (size_t)(rs - 100000) * PROG_PLANE_A_BYTES;
            if (use_q4) use_q4[u] = 1; // Plane-A only resident in RAM!
            eng->stat_ram_entries += (uint64_t)pop_per_u[u];
            continue;
        }
        eng->stat_nvme_entries += (uint64_t)pop_per_u[u];

        // Phase 2B: Check Async NVMe Prefetch Ring before issuing synchronous pread!
        if (eng->mep.pf_ring) {
            int need_full = (use_q4 && use_q4[u]) ? 0 : 1;
            // If Tier-2 is Plane-A only (Mac Mini M4 mode), allow Plane-A prefetch hit for all cold misses
            if (eng->mep.pf_plane_a_only) need_full = 0;
            int is_pa = 0;
            uint64_t wait_ns = 0;
            const uint8_t *pf_ptr = nvme_pf_lookup_or_wait(eng->mep.pf_ring, l, e, need_full, &is_pa, &wait_ns);
            if (pf_ptr != NULL) {
                eng->stat_pf_hits += (uint64_t)pop_per_u[u];
                eng->stat_nvme_ms += (double)wait_ns / 1e6;
                if (is_pa && use_q4) use_q4[u] = 1;
                // Zero-Extra-NVMe-I/O LFU admission into Tier-2 RAM via fast DDR4 memcpy!
                int admit_loc = -1, admit_is_q4 = 0;
                if (allow_ram_admit && (lp->ram_slot_count > 0 || lp->ram_q4_slot_count > 0)) {
                    uint32_t cand_sc = eng->exp_score[l][e];
                    uint32_t min_sc = cand_sc;
                    if (!is_pa) {
                        for (int s = 0; s < lp->ram_slot_count; s++) {
                            if (ram_busy[s]) continue;
                            int oe = lp->ram_slot_owner[s];
                            uint32_t osc = (oe >= 0) ? eng->exp_score[l][oe] : 0;
                            if (osc < min_sc) { min_sc = osc; admit_loc = s; admit_is_q4 = 0; }
                        }
                    }
                    for (int s = 0; s < lp->ram_q4_slot_count; s++) {
                        if (ram_q4_busy[s]) continue;
                        int oe = lp->ram_q4_slot_owner[s];
                        uint32_t osc = (oe >= 0) ? eng->exp_score[l][oe] : 0;
                        if (osc < min_sc) { min_sc = osc; admit_loc = s; admit_is_q4 = 1; }
                    }
                    if (admit_loc >= 0 && cand_sc < min_sc + 1) admit_loc = -1;
                }
                if (admit_loc >= 0 && !admit_is_q4) {
                    int vic_e = lp->ram_slot_owner[admit_loc];
                    int gslot = lp->ram_slot_base + admit_loc;
                    if (vic_e >= 0) eng->ram_slot[l][vic_e] = -1;
                    lp->ram_slot_owner[admit_loc] = e;
                    eng->ram_slot[l][e] = gslot;
                    ram_busy[admit_loc] = 1;
                    uint8_t *dst = eng->host_ram_pool + (size_t)gslot * INT5_EXP_BYTES;
                    memcpy(dst, pf_ptr, INT5_EXP_BYTES);
                    out_ptrs[u] = dst;
                } else if (admit_loc >= 0 && admit_is_q4) {
                    int vic_e = lp->ram_q4_slot_owner[admit_loc];
                    int gslot = lp->ram_q4_slot_base + admit_loc;
                    if (vic_e >= 0) eng->ram_slot[l][vic_e] = -1;
                    lp->ram_q4_slot_owner[admit_loc] = e;
                    eng->ram_slot[l][e] = 100000 + gslot;
                    ram_q4_busy[admit_loc] = 1;
                    uint8_t *dst = eng->host_ram_q4hi_pool + (size_t)gslot * PROG_PLANE_A_BYTES;
                    memcpy(dst, pf_ptr, PROG_PLANE_A_BYTES);
                    if (use_q4) use_q4[u] = 1;
                    out_ptrs[u] = dst;
                } else {
                    out_ptrs[u] = pf_ptr;
                }
                continue;
            }
            eng->stat_pf_misses += (uint64_t)pop_per_u[u];
        }

        uint64_t file_off = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)INT5_EXP_BYTES;

        // Zero-Extra-I/O Online LFU Admission into Tier-2 RAM (INT5 or Plane-A Q4)
        int admit_loc = -1;
        int admit_is_q4 = 0;
        if (allow_ram_admit && (lp->ram_slot_count > 0 || lp->ram_q4_slot_count > 0)) {
            uint32_t cand_sc = eng->exp_score[l][e];
            uint32_t min_sc = cand_sc;
            for (int s = 0; s < lp->ram_slot_count; s++) {
                if (ram_busy[s]) continue;
                int oe = lp->ram_slot_owner[s];
                uint32_t osc = (oe >= 0) ? eng->exp_score[l][oe] : 0;
                if (osc < min_sc) { min_sc = osc; admit_loc = s; admit_is_q4 = 0; }
            }
            for (int s = 0; s < lp->ram_q4_slot_count; s++) {
                if (ram_q4_busy[s]) continue;
                int oe = lp->ram_q4_slot_owner[s];
                uint32_t osc = (oe >= 0) ? eng->exp_score[l][oe] : 0;
                if (osc < min_sc) { min_sc = osc; admit_loc = s; admit_is_q4 = 1; }
            }
            if (admit_loc >= 0 && cand_sc < min_sc + 1) admit_loc = -1;
        }

        if (admit_loc >= 0 && !admit_is_q4) {
            int vic_e = lp->ram_slot_owner[admit_loc];
            int gslot = lp->ram_slot_base + admit_loc;
            if (vic_e >= 0) eng->ram_slot[l][vic_e] = -1;
            lp->ram_slot_owner[admit_loc] = e;
            eng->ram_slot[l][e] = gslot;
            ram_busy[admit_loc] = 1;
            uint8_t *dst = eng->host_ram_pool + (size_t)gslot * INT5_EXP_BYTES;
            out_ptrs[u] = dst;
            pread_dsts[n_pread] = dst;
            pread_offs[n_pread] = file_off;
            pread_lens[n_pread] = INT5_EXP_BYTES;
            n_pread++;
        } else if (admit_loc >= 0 && admit_is_q4) {
            int vic_e = lp->ram_q4_slot_owner[admit_loc];
            int gslot = lp->ram_q4_slot_base + admit_loc;
            if (vic_e >= 0) eng->ram_slot[l][vic_e] = -1;
            lp->ram_q4_slot_owner[admit_loc] = e;
            eng->ram_slot[l][e] = 100000 + gslot;
            ram_q4_busy[admit_loc] = 1;
            uint8_t *dst = eng->host_ram_q4hi_pool + (size_t)gslot * PROG_PLANE_A_BYTES;
            out_ptrs[u] = dst;
            if (use_q4) use_q4[u] = 1;
            pread_dsts[n_pread] = dst;
            pread_offs[n_pread] = file_off;
            pread_lens[n_pread] = PROG_PLANE_A_BYTES; // Plane-A only SSD read!
            n_pread++;
        } else {
            uint8_t *dst = eng->nvme_stage_pool + (size_t)(stage_idx++) * INT5_EXP_BYTES;
            out_ptrs[u] = dst;
            pread_dsts[n_pread] = dst;
            pread_offs[n_pread] = file_off;
            pread_lens[n_pread] = (use_q4 && use_q4[u]) ? PROG_PLANE_A_BYTES : INT5_EXP_BYTES;
            n_pread++;
        }
    }
    if (n_pread > 0) {
        uint64_t total_bytes = 0;
        for (int i = 0; i < n_pread; i++) total_bytes += (uint64_t)pread_lens[i];
        eng->stat_nvme_bytes += total_bytes;
        uint64_t tn0 = now_ns();
        cpu_moe_pool_pread_batch(eng->cpu_pool, eng->nvme_fd, pread_dsts, pread_offs, pread_lens, n_pread);
        uint64_t tn1 = now_ns();
        if (eng->sim_nvme_bw_gbps > 0.0) {
            if (eng->mep.pf_ring) {
                // Share single-SSD simulated bus token bucket between fg sync & bg async prefetch!
                nvme_pf_pace_fg(eng->mep.pf_ring, total_bytes, tn0);
                tn1 = now_ns();
            } else {
                double target_ns = eng->sim_nvme_lat_us * 1e3 + (double)total_bytes / eng->sim_nvme_bw_gbps;
                uint64_t end_ns = tn0 + (uint64_t)target_ns;
                if (tn1 < end_ns) {
                    while (now_ns() < end_ns) { /* precise sub-ms pacing */ }
                    tn1 = now_ns();
                }
            }
        }
        eng->stat_nvme_ms += (double)(tn1 - tn0) / 1e6;
    }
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
        if (eng->mep.fast_warmup_steps > 0) {
            max_swaps = 6;
            min_cand = 2;
            min_margin = 1;
        } else {
            max_swaps = is_warm ? 1 : 2;
            min_cand = is_warm ? 5 : 2;
            min_margin = is_warm ? 4 : 2;
        }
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
        const uint8_t *src_ptr = host_expert_ptr(eng, l, cold_e);
        if (!src_ptr) return; // only promote from Tier-2 DDR4 RAM (Tier-3 admits to Tier-2 first)
        cpu_repack_prog_hi4_to_soa_q4_parallel(eng->cpu_pool, src_ptr, eng->h_promo_stage);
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
    const uint8_t *src_ptr = host_expert_ptr(eng, l, cold_e);
    if (!src_ptr && eng->tiered_mode && eng->nvme_fd >= 0) {
        // v14: Support Tier-1 VRAM promotion even when Tier-2 is Plane-A Q4 or 0-DDR4 NVMe!
        uint8_t *tmp = eng->nvme_stage_pool;
        int rs = eng->ram_slot[l][cold_e];
        uint64_t foff = ((uint64_t)l * 256ULL + (uint64_t)cold_e) * (uint64_t)INT5_EXP_BYTES;
        if (rs >= 100000) {
            // Already have Plane A in RAM; only pread the 384 KiB Plane B tail!
            memcpy(tmp, eng->host_ram_q4hi_pool + (size_t)(rs - 100000) * PROG_PLANE_A_BYTES, PROG_PLANE_A_BYTES);
            size_t b_len = INT5_EXP_BYTES - PROG_PLANE_A_BYTES;
            if (pread(eng->nvme_fd, tmp + PROG_PLANE_A_BYTES, b_len, (off_t)(foff + PROG_PLANE_A_BYTES)) == (ssize_t)b_len) {
                src_ptr = tmp;
            }
        } else {
            if (pread(eng->nvme_fd, tmp, INT5_EXP_BYTES, (off_t)foff) == (ssize_t)INT5_EXP_BYTES) {
                src_ptr = tmp;
            }
        }
    }
    if (!src_ptr) return;
    cpu_repack_prog_to_soa_parallel(eng->cpu_pool, src_ptr, eng->h_promo_stage);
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
    uint64_t step_tot0 = eng->stat_total_entries;
    uint64_t step_nvme0 = eng->stat_nvme_entries;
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

        if (eng->mep.loaded && eng->mep.enable_micro) {
            for (int e = 0; e < 256; e++) eng->mep.recent_score[l][e] *= 0.5f;
        }
        for (int b = 0; b < B; b++) {
            int ids[8]; float wts[8];
            int k_act = host_topk_softmax_tier_aware(eng, l, eng->h_rlogits + b * 256, 256, 8, ids, wts);
            for (int k = 0; k < k_act; k++) {
                int e = ids[k];
                eng->exp_score[l][e]++;
                eng->stat_total_entries++;
                exp_mask[e] |= (uint8_t)(1u << b);
                exp_w[e][b] = wts[k];
                if (eng->mep.loaded && eng->mep.enable_micro) eng->mep.recent_score[l][e] = 1.0f;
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
        int cpu_pop[MAX_U];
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
                cpu_ptrs[u] = NULL;
                cpu_mask[u] = m;
                float max_w = 0.0f;
                for (int b = 0; b < MAX_B; b++) {
                    float wb = (b < B) ? exp_w[e][b] : 0.0f;
                    cpu_w[u * MAX_B + b] = wb;
                    if (wb > max_w) max_w = wb;
                }
                float q4_th = eng->tier_cfg.cold_q4_thresh[l];
                cpu_use_q4[u] = (max_w < q4_th) ? 1 : 0;
                cpu_eids[u] = e;
                cpu_pop[u] = pop;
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
            resolve_cold_experts_tiered(eng, l, cpu_eids, cpu_use_q4, cpu_U, cpu_pop, cpu_ptrs, eng->dynamic_cache_enabled);
            uint64_t tc0 = now_ns();
            cpu_moe_pool_run_prog(eng->cpu_pool, cpu_ptrs, cpu_mask, cpu_w, cpu_use_q4, cpu_U, B, eng->h_x_mn, eng->h_cpu_out);
            eng->stat_cpu_ms += (double)(now_ns() - tc0) / 1e6;
        }
        combine_moe_and_shared_kernel<<<dim3((D + 255) / 256, B), 256, 0, cs>>>(
            eng->d_x, eng->d_sh_out, eng->d_sh_logit, (cpu_U > 0) ? eng->d_cpu_out_mapped : NULL, B, D
        );

        int swap_cap = (eng->mep.fast_warmup_steps > 0) ? 6 : 3;
        if (cpu_U > 0 && eng->dynamic_cache_enabled && !eng->promo_pending && step_swaps < swap_cap) {
            int best_e = cpu_eids[0];
            uint32_t best_sc = eng->exp_score[l][best_e];
            for (int u = 1; u < cpu_U; u++) {
                uint32_t sc = eng->exp_score[l][cpu_eids[u]];
                if (sc > best_sc) { best_sc = sc; best_e = cpu_eids[u]; }
            }
            maybe_promote_async(eng, l, best_e, gpu_active_e, &step_swaps, is_eval);
        }
    }

    if (eng->mep.fast_warmup_steps > 0) eng->mep.fast_warmup_steps--;
    {
        uint64_t dtot = eng->stat_total_entries - step_tot0;
        uint64_t dnvme = eng->stat_nvme_entries - step_nvme0;
        if (dtot > 0) {
            float rate = (float)dnvme / (float)dtot;
            eng->mep.rolling_miss_rate = 0.65f * eng->mep.rolling_miss_rate + 0.35f * rate;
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

    eng->nvme_fd = -1;
    for (int l = 0; l < 48; l++)
        for (int e = 0; e < 256; e++) { eng->vram_slot[l][e] = -1; eng->ram_slot[l][e] = -1; }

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
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->cold_q4_thresh = thresh;
    for (int l = 0; l < 48; l++) eng->tier_cfg.cold_q4_thresh[l] = thresh;
}

void engine5g_set_tier_policy(
    void *handle, int enabled, int core_k,
    const float *bias_t2, const float *bias_t3,
    const float *margin_t2, const float *margin_t3,
    const float *drop_t3_w_thresh, const float *cold_q4_thresh
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->tier_cfg.enabled = enabled ? 1 : 0;
    eng->tier_cfg.core_k = core_k;
    for (int l = 0; l < eng->n_layers; l++) {
        if (bias_t2) eng->tier_cfg.bias_t2[l] = bias_t2[l];
        if (bias_t3) eng->tier_cfg.bias_t3[l] = bias_t3[l];
        if (margin_t2) eng->tier_cfg.margin_t2[l] = margin_t2[l];
        if (margin_t3) eng->tier_cfg.margin_t3[l] = margin_t3[l];
        if (drop_t3_w_thresh) eng->tier_cfg.drop_t3_w_thresh[l] = drop_t3_w_thresh[l];
        if (cold_q4_thresh) eng->tier_cfg.cold_q4_thresh[l] = cold_q4_thresh[l];
    }
}

void engine5g_set_tier_policy_uniform(
    void *handle, int enabled, int core_k,
    float bias_t2, float bias_t3,
    float margin_t2, float margin_t3,
    float drop_t3_w_thresh
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->tier_cfg.enabled = enabled ? 1 : 0;
    eng->tier_cfg.core_k = core_k;
    for (int l = 0; l < 48; l++) {
        eng->tier_cfg.bias_t2[l] = bias_t2;
        eng->tier_cfg.bias_t3[l] = bias_t3;
        eng->tier_cfg.margin_t2[l] = margin_t2;
        eng->tier_cfg.margin_t3[l] = margin_t3;
        eng->tier_cfg.drop_t3_w_thresh[l] = drop_t3_w_thresh;
    }
}

void engine5g_set_nvme_sim(void *handle, float bw_gbps, float lat_us) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->sim_nvme_bw_gbps = (double)bw_gbps;
    eng->sim_nvme_lat_us  = (double)lat_us;
    if (eng->mep.pf_ring) nvme_pf_set_sim(eng->mep.pf_ring, eng->sim_nvme_bw_gbps, eng->sim_nvme_lat_us);
}

static void bind_mep_head_ptrs(mep_head_t *hd, __half *base) {
    hd->d_blob = base;
    size_t off = 0;
    auto next = [&](size_t n) -> const __half * { const __half *p = base + off; off += n; return p; };
    hd->norm1  = next(2048);
    hd->norm2  = next(2048);
    hd->w1     = next(512ULL * 2048ULL);
    hd->b1     = next(512);
    hd->w2     = next(512ULL * 2048ULL);
    hd->norm_r = next(512);
    hd->w_up   = next(1024ULL * 512ULL);
    hd->b_up   = next(1024);
    hd->w_dn   = next(512ULL * 1024ULL);
    hd->b_dn   = next(512);
    hd->norm_o = next(512);
    hd->w_out  = next(10240ULL * 512ULL);
    hd->b_out  = next(10240);
}

int engine5g_load_mep_sidecar(
    void *handle, const char *bin_path, int pf_ring_slots, int pf_threads, int pf_plane_a_only
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    mep_state_t *ms = &eng->mep;
    if (ms->pf_ring) { nvme_pf_destroy(ms->pf_ring); ms->pf_ring = NULL; }
    if (ms->micro.d_blob) { cudaFree(ms->micro.d_blob); ms->micro.d_blob = NULL; }
    if (ms->macro.d_blob) { cudaFree(ms->macro.d_blob); ms->macro.d_blob = NULL; }

    FILE *fp = fopen(bin_path, "rb");
    if (!fp) { perror("open mep_sidecar_fp16.bin"); return -1; }
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, fp) != 6 || hdr[0] != 0x4D455031U) {
        fprintf(stderr, "invalid MEP sidecar header\n");
        fclose(fp);
        return -1;
    }
    const size_t head_elems = 2048 + 2048 + 512ULL*2048 + 512 + 512ULL*2048 + 512 +
                              1024ULL*512 + 1024 + 512ULL*1024 + 512 + 512 + 10240ULL*512 + 10240;
    const size_t head_bytes = head_elems * sizeof(__half);
    void *h_tmp = malloc(head_bytes);
    if (!h_tmp) { fclose(fp); return -1; }

    __half *d_micro = NULL, *d_macro = NULL;
    CUDA_CHECK(cudaMalloc(&d_micro, head_bytes));
    if (fread(h_tmp, 1, head_bytes, fp) != head_bytes) { free(h_tmp); fclose(fp); return -1; }
    CUDA_CHECK(cudaMemcpy(d_micro, h_tmp, head_bytes, cudaMemcpyHostToDevice));
    bind_mep_head_ptrs(&ms->micro, d_micro);

    CUDA_CHECK(cudaMalloc(&d_macro, head_bytes));
    if (fread(h_tmp, 1, head_bytes, fp) != head_bytes) { free(h_tmp); fclose(fp); return -1; }
    CUDA_CHECK(cudaMemcpy(d_macro, h_tmp, head_bytes, cudaMemcpyHostToDevice));
    bind_mep_head_ptrs(&ms->macro, d_macro);

    free(h_tmp);
    fclose(fp);

    if (!ms->d_x1) {
        CUDA_CHECK(cudaMalloc(&ms->d_x1, 2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ms->d_x2, 2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ms->d_z0, 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ms->d_zn, 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ms->d_h_up, 1024 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ms->d_pre_mean, 2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ms->d_pre_max,  2048 * sizeof(float)));
        CUDA_CHECK(cudaHostAlloc(&ms->h_x2, 2048 * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&ms->h_logits, 10240 * sizeof(float), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&ms->d_logits_mapped, ms->h_logits, 0));
    }

    if (eng->tiered_mode && eng->nvme_fd >= 0 && pf_ring_slots > 0) {
        ms->pf_ring = nvme_pf_create(eng->nvme_fd, pf_ring_slots, pf_threads > 0 ? pf_threads : 2, pf_plane_a_only);
        nvme_pf_set_sim(ms->pf_ring, eng->sim_nvme_bw_gbps, eng->sim_nvme_lat_us);
    }
    ms->pf_plane_a_only = pf_plane_a_only ? 1 : 0;
    ms->loaded = 1;
    ms->enable_micro = 1;
    ms->enable_macro = 1;
    ms->prefetch_k = 32;
    ms->recent_alpha = 0.15f;
    ms->min_prob = 0.45f;
    ms->pre_count = 0;
    memset(ms->recent_score, 0, sizeof(ms->recent_score));
    fprintf(stderr, "[maxmod_5gb v14 MEP] Sidecar loaded (%.2f MiB VRAM) | pf_ring=%d slots (%s, %d bg I/O threads)\n",
            2.0 * (double)head_bytes / (1024.0 * 1024.0), pf_ring_slots,
            pf_plane_a_only ? "Plane-A" : "INT5", pf_threads > 0 ? pf_threads : 2);
    return 0;
}

void engine5g_set_mep_config(void *handle, int enable_micro, int prefetch_k, float recent_alpha, float min_prob, int enable_macro) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->mep.enable_micro = enable_micro ? 1 : 0;
    eng->mep.prefetch_k = prefetch_k;
    eng->mep.recent_alpha = recent_alpha;
    eng->mep.min_prob = min_prob;
    eng->mep.enable_macro = enable_macro ? 1 : 0;
}

void engine5g_set_mep_auto_thresh(void *handle, float auto_miss_thresh) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->mep.auto_miss_thresh = auto_miss_thresh;
    eng->mep.rolling_miss_rate = 0.15f; // Always start cold turns active!
}

// Fast ES virtual-tier backing: preloads all 10,240 experts into RAM mirror once (~6s) so
// virtual Tier-3 NVMe misses compute exact quantized math & exact NVMe byte counts at 170 tok/s!
int engine5g_enable_es_fast_backing(void *handle) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    if (!eng->tiered_mode || eng->nvme_fd < 0) return -1;
    if (eng->es_fast_backing) return 0;
    // Free Tier-2 pools BEFORE allocating single 20.6 GiB mirror (keeps ram_slot[l][e] metadata intact, zero OOM!)
    if (eng->host_ram_pool) { free(eng->host_ram_pool); eng->host_ram_pool = NULL; }
    if (eng->host_ram_q4hi_pool) { free(eng->host_ram_q4hi_pool); eng->host_ram_q4hi_pool = NULL; }
    size_t total_b = (size_t)eng->n_layers * 256ULL * INT5_EXP_BYTES;
    if (posix_memalign((void **)&eng->es_fast_backing, 64, total_b) != 0) {
        fprintf(stderr, "es_fast_backing alloc failed (%.2f GiB)\n", (double)total_b / (1024.0*1024.0*1024.0));
        return -1;
    }
    uint64_t t0 = now_ns();
    for (int l = 0; l < eng->n_layers; l++) {
        uint8_t *dsts[256]; uint64_t offs[256]; size_t lens[256];
        for (int e = 0; e < 256; e++) {
            size_t idx = (size_t)l * 256ULL + (size_t)e;
            dsts[e] = eng->es_fast_backing + idx * INT5_EXP_BYTES;
            offs[e] = (uint64_t)idx * (uint64_t)INT5_EXP_BYTES;
            lens[e] = INT5_EXP_BYTES;
        }
        cpu_moe_pool_pread_batch(eng->cpu_pool, eng->nvme_fd, dsts, offs, lens, 256);
    }
    fprintf(stderr, "[maxmod_5gb v14 ES] Loaded fast RAM backing mirror (%.2f GiB) in %.2fs\n",
            (double)total_b / (1024.0*1024.0*1024.0), (double)(now_ns() - t0) / 1e9);
    return 0;
}

// Phase 2B Hook B: Macro Working-Set Warmup right after prompt prefill!
// Predicts upcoming turn working-set via MEP-Macro (<0.05 ms), bulk-stages cold experts
// into Tier-2 RAM and promotes top predicted experts into Tier-1 VRAM to crush cold-start lag!
int engine5g_mep_prewarm(void *handle, int n_vram_prewarm, int n_ram_prewarm) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    mep_state_t *ms = &eng->mep;
    if (!ms->loaded || !ms->enable_macro || ms->pre_count <= 0 || !eng->tiered_mode) return 0;

    if (eng->promo_pending) {
        CUDA_CHECK(cudaEventSynchronize(eng->promo_done));
        finish_pending_promo(eng);
    }
    cudaStream_t cs = eng->compute_stream;
    run_mep_head_gpu(eng, &ms->macro, ms->d_pre_mean, ms->d_pre_max, cs);
    CUDA_CHECK(cudaStreamSynchronize(cs));

    int promoted_ram = 0, promoted_vram = 0;
    // 1. Bulk-stage top non-resident cold experts into Tier-2 RAM (per-layer budget)
    if (n_ram_prewarm > 0 && (eng->n_ram_slots > 0 || eng->n_ram_q4_slots > 0)) {
        int per_l = (n_ram_prewarm + eng->n_layers - 1) / eng->n_layers;
        if (per_l > 8) per_l = 8;
        uint8_t *dsts[256]; uint64_t offs[256]; size_t lens[256];
        int np = 0;
        for (int l = 0; l < eng->n_layers && promoted_ram < n_ram_prewarm; l++) {
            layer_5gb_t *lp = &eng->layers[l];
            if (lp->ram_slot_count == 0 && lp->ram_q4_slot_count == 0) continue;
            const float *lg = ms->h_logits + (size_t)l * 256;
            for (int k = 0; k < per_l && promoted_ram < n_ram_prewarm && np < 256; k++) {
                int best_e = -1; float best_v = -2.0f; // sigmoid(-2) ~ 0.12
                for (int e = 0; e < 256; e++) {
                    if (eng->vram_slot[l][e] >= 0 || eng->ram_slot[l][e] >= 0) continue;
                    if (lg[e] > best_v) { best_v = lg[e]; best_e = e; }
                }
                if (best_e < 0) break;
                // Evict lowest-predicted current Tier-2 resident in this layer
                int vic_loc = -1, vic_is_q4 = 0;
                float min_v = best_v - 0.5f;
                for (int s = 0; s < lp->ram_slot_count; s++) {
                    int oe = lp->ram_slot_owner[s];
                    if (oe >= 0 && lg[oe] < min_v) { min_v = lg[oe]; vic_loc = s; vic_is_q4 = 0; }
                }
                for (int s = 0; s < lp->ram_q4_slot_count; s++) {
                    int oe = lp->ram_q4_slot_owner[s];
                    if (oe >= 0 && lg[oe] < min_v) { min_v = lg[oe]; vic_loc = s; vic_is_q4 = 1; }
                }
                if (vic_loc < 0) break;
                uint64_t foff = ((uint64_t)l * 256ULL + (uint64_t)best_e) * (uint64_t)INT5_EXP_BYTES;
                if (!vic_is_q4) {
                    int ve = lp->ram_slot_owner[vic_loc];
                    int gs = lp->ram_slot_base + vic_loc;
                    if (ve >= 0) eng->ram_slot[l][ve] = -1;
                    lp->ram_slot_owner[vic_loc] = best_e;
                    eng->ram_slot[l][best_e] = gs;
                    eng->exp_score[l][best_e] += 3;
                    dsts[np] = eng->host_ram_pool + (size_t)gs * INT5_EXP_BYTES;
                    offs[np] = foff;
                    lens[np] = INT5_EXP_BYTES;
                } else {
                    int ve = lp->ram_q4_slot_owner[vic_loc];
                    int gs = lp->ram_q4_slot_base + vic_loc;
                    if (ve >= 0) eng->ram_slot[l][ve] = -1;
                    lp->ram_q4_slot_owner[vic_loc] = best_e;
                    eng->ram_slot[l][best_e] = 100000 + gs;
                    eng->exp_score[l][best_e] += 3;
                    dsts[np] = eng->host_ram_q4hi_pool + (size_t)gs * PROG_PLANE_A_BYTES;
                    offs[np] = foff;
                    lens[np] = PROG_PLANE_A_BYTES;
                }
                np++;
                promoted_ram++;
            }
        }
        if (np > 0) {
            uint64_t tot_b = 0;
            for (int i = 0; i < np; i++) tot_b += lens[i];
            uint64_t t0 = now_ns();
            cpu_moe_pool_pread_batch(eng->cpu_pool, eng->nvme_fd, dsts, offs, lens, np);
            if (eng->sim_nvme_bw_gbps > 0.0 && ms->pf_ring) nvme_pf_pace_fg(ms->pf_ring, tot_b, t0);
        }
    }

    // 2. Bulk-promote top predicted experts into Tier-1 VRAM (from Tier-2 RAM or NVMe)
    if (n_vram_prewarm > 0 && eng->n_vram_slots > 0) {
        int per_l = (n_vram_prewarm + eng->n_layers - 1) / eng->n_layers;
        if (per_l > 4) per_l = 4;
        for (int l = 0; l < eng->n_layers && promoted_vram < n_vram_prewarm; l++) {
            layer_5gb_t *lp = &eng->layers[l];
            if (lp->slot_count <= 0) continue;
            const float *lg = ms->h_logits + (size_t)l * 256;
            for (int k = 0; k < per_l && promoted_vram < n_vram_prewarm; k++) {
                int best_e = -1; float best_v = -1.0f;
                for (int e = 0; e < 256; e++) {
                    if (eng->vram_slot[l][e] >= 0) continue;
                    if (lg[e] > best_v) { best_v = lg[e]; best_e = e; }
                }
                if (best_e < 0) break;
                int vic_loc = -1; float min_v = best_v - 0.5f;
                for (int s = 0; s < lp->slot_count; s++) {
                    int oe = lp->slot_owner[s];
                    if (oe >= 0 && lg[oe] < min_v) { min_v = lg[oe]; vic_loc = s; }
                }
                if (vic_loc < 0) break;
                const uint8_t *src_ptr = host_expert_ptr(eng, l, best_e);
                if (!src_ptr && eng->nvme_fd >= 0) {
                    uint8_t *tmp = eng->nvme_stage_pool;
                    uint64_t foff = ((uint64_t)l * 256ULL + (uint64_t)best_e) * (uint64_t)INT5_EXP_BYTES;
                    uint64_t t0 = now_ns();
                    if (pread(eng->nvme_fd, tmp, INT5_EXP_BYTES, (off_t)foff) == (ssize_t)INT5_EXP_BYTES) {
                        if (eng->sim_nvme_bw_gbps > 0.0 && ms->pf_ring) nvme_pf_pace_fg(ms->pf_ring, INT5_EXP_BYTES, t0);
                        src_ptr = tmp;
                    }
                }
                if (!src_ptr) break;
                int ve = lp->slot_owner[vic_loc];
                int gs = lp->slot_base + vic_loc;
                if (ve >= 0) eng->vram_slot[l][ve] = -1;
                lp->slot_owner[vic_loc] = best_e;
                eng->vram_slot[l][best_e] = gs;
                eng->exp_score[l][best_e] += 5;
                cpu_repack_prog_to_soa_parallel(eng->cpu_pool, src_ptr, eng->h_promo_stage);
                CUDA_CHECK(cudaMemcpyAsync(
                    eng->vram_cache_pool + (size_t)gs * INT5_EXP_BYTES,
                    eng->h_promo_stage, INT5_EXP_BYTES, cudaMemcpyHostToDevice, eng->h2d_stream
                ));
                CUDA_CHECK(cudaStreamSynchronize(eng->h2d_stream));
                promoted_vram++;
            }
        }
    }
    ms->fast_warmup_steps = 32;
    return promoted_ram + promoted_vram;
}

void engine5g_set_trace_capture(void *handle, uint8_t *out_eids, uint16_t *out_h_last_f16, int cap_toks) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->trace_eids = out_eids;
    eng->trace_h_last_f16 = out_h_last_f16;
    eng->trace_cap_toks = (out_eids || out_h_last_f16) ? cap_toks : 0;
    eng->trace_pos = 0;
    if (eng->trace_h_last_f16 && !eng->d_trace_h_f16) {
        CUDA_CHECK(cudaMalloc(&eng->d_trace_h_f16, (size_t)PREFILL_B * eng->D * sizeof(__half)));
    }
}

int engine5g_get_trace_count(void *handle) {
    return ((engine_5gb_t *)handle)->trace_pos;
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
            CUDA_CHECK(cudaMemsetAsync(lp->conv_state, 0, 8192 * 4 * sizeof(float), eng->compute_stream));
            CUDA_CHECK(cudaMemsetAsync(lp->rec_state,  0, 32 * 128 * 128 * sizeof(float), eng->compute_stream));
        }
    }
    eng->pos = 0;
    eng->n_fix = 0;
    eng->mep.pre_count = 0;
    eng->mep.rolling_miss_rate = 0.15f;
    memset(eng->mep.recent_score, 0, sizeof(eng->mep.recent_score));
}

void engine5g_reset_stats(void *handle) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    eng->stat_total_entries = 0; eng->stat_gpu_entries = 0;
    eng->stat_cpu_entries = 0; eng->stat_swaps = 0;
    eng->stat_ram_entries = 0; eng->stat_nvme_entries = 0;
    eng->stat_nvme_bytes = 0; eng->stat_t2_swaps = 0;
    eng->stat_t3_swaps = 0; eng->stat_t3_drops = 0;
    eng->stat_pf_hits = 0; eng->stat_pf_misses = 0;
    eng->stat_swap_logit_delta = 0.0;
    eng->stat_cpu_ms = 0.0; eng->stat_attn_ms = 0.0;
    eng->stat_mtp_ms = 0.0; eng->stat_lm_ms = 0.0; eng->stat_nvme_ms = 0.0;
}

void engine5g_get_tier_stats(void *handle, uint64_t *out4) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    out4[0] = eng->stat_gpu_entries;
    out4[1] = eng->stat_ram_entries;
    out4[2] = eng->stat_nvme_entries;
    out4[3] = (uint64_t)(eng->stat_nvme_ms * 1000.0);
}

void engine5g_get_tier_stats_v14(void *handle, uint64_t *out10) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    out10[0] = eng->stat_ram_entries;
    out10[1] = eng->stat_nvme_entries;
    out10[2] = (uint64_t)(eng->stat_nvme_ms * 1000.0);
    out10[3] = eng->stat_nvme_bytes;
    out10[4] = eng->stat_t2_swaps;
    out10[5] = eng->stat_t3_swaps;
    out10[6] = eng->stat_t3_drops;
    out10[7] = (uint64_t)(eng->stat_swap_logit_delta * 1e6);
    out10[8] = eng->stat_pf_hits;
    out10[9] = eng->stat_pf_misses;
}

// Mixed-Precision Low-RAM 3-Tier Expert Loader (v14):
// Tier 1 (VRAM INT5) + Tier 2A (RAM INT5) + Tier 2B (RAM Plane-A Q4) + Tier 3 (NVMe pread)
int engine5g_load_experts_tiered_v14(
    void *handle, const char *prog_nvme_path,
    const int *hot_layers, const int *hot_eids, int n_hot,
    int max_ram_int5_slots, int max_ram_q4hi_slots
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    if (eng->host_all_experts) { free(eng->host_all_experts); eng->host_all_experts = NULL; }
    if (eng->host_ram_pool) { free(eng->host_ram_pool); eng->host_ram_pool = NULL; }
    if (eng->host_ram_q4hi_pool) { free(eng->host_ram_q4hi_pool); eng->host_ram_q4hi_pool = NULL; }
    if (eng->nvme_stage_pool) { free(eng->nvme_stage_pool); eng->nvme_stage_pool = NULL; }
    if (eng->nvme_fd >= 0) { close(eng->nvme_fd); eng->nvme_fd = -1; }

    eng->nvme_fd = open(prog_nvme_path, O_RDONLY);
    if (eng->nvme_fd < 0) { perror("open prog_nvme_path"); return -1; }
    eng->tiered_mode = 1;

    int per_l_ram5 = max_ram_int5_slots / eng->n_layers;
    int per_l_ram4 = max_ram_q4hi_slots / eng->n_layers;
    if (per_l_ram5 < 0) per_l_ram5 = 0;
    if (per_l_ram4 < 0) per_l_ram4 = 0;
    if (per_l_ram5 > 256) per_l_ram5 = 256;
    if (per_l_ram5 + per_l_ram4 > 256) per_l_ram4 = 256 - per_l_ram5;
    eng->n_ram_slots = per_l_ram5 * eng->n_layers;
    eng->n_ram_q4_slots = per_l_ram4 * eng->n_layers;

    if (eng->n_ram_slots > 0) {
        size_t ram_bytes = (size_t)eng->n_ram_slots * INT5_EXP_BYTES;
        if (posix_memalign((void **)&eng->host_ram_pool, 64, ram_bytes) != 0) {
            fprintf(stderr, "posix_memalign host_ram_pool failed (%.2f GiB)\n", (double)ram_bytes / (1024.0*1024.0*1024.0));
            return -1;
        }
    }
    if (eng->n_ram_q4_slots > 0) {
        size_t ram4_bytes = (size_t)eng->n_ram_q4_slots * PROG_PLANE_A_BYTES;
        if (posix_memalign((void **)&eng->host_ram_q4hi_pool, 64, ram4_bytes) != 0) {
            fprintf(stderr, "posix_memalign host_ram_q4hi_pool failed (%.2f GiB)\n", (double)ram4_bytes / (1024.0*1024.0*1024.0));
            return -1;
        }
    }
    eng->nvme_stage_cap = 256;
    if (posix_memalign((void **)&eng->nvme_stage_pool, 64, (size_t)eng->nvme_stage_cap * INT5_EXP_BYTES) != 0) {
        fprintf(stderr, "posix_memalign nvme_stage_pool failed\n");
        return -1;
    }

    uint64_t t0 = now_ns();
    int per_l_vram_cnt[48], per_l_vram_eids[48][256];
    int per_l_ram5_cnt[48], per_l_ram5_eids[48][256];
    int per_l_ram4_cnt[48], per_l_ram4_eids[48][256];
    memset(per_l_vram_cnt, 0, sizeof(per_l_vram_cnt));
    memset(per_l_ram5_cnt, 0, sizeof(per_l_ram5_cnt));
    memset(per_l_ram4_cnt, 0, sizeof(per_l_ram4_cnt));
    for (int l = 0; l < eng->n_layers; l++)
        for (int e = 0; e < 256; e++) { eng->vram_slot[l][e] = -1; eng->ram_slot[l][e] = -1; eng->exp_score[l][e] = 0; }

    // 1. Pick Tier-1 VRAM slots from hot_pairs
    int used_vram = 0;
    for (int i = 0; i < n_hot && used_vram < eng->n_vram_slots; i++) {
        int l = hot_layers[i], e = hot_eids[i];
        if (l >= 0 && l < eng->n_layers && e >= 0 && e < 256 && eng->vram_slot[l][e] < 0) {
            eng->vram_slot[l][e] = 999999;
            per_l_vram_eids[l][per_l_vram_cnt[l]++] = e;
            used_vram++;
        }
    }
    // 2. Pick Tier-2A (INT5) and Tier-2B (Plane-A Q4) RAM slots
    if (per_l_ram5 == 256) {
        for (int l = 0; l < eng->n_layers; l++)
            for (int e = 0; e < 256; e++) {
                eng->ram_slot[l][e] = 999999;
                per_l_ram5_eids[l][per_l_ram5_cnt[l]++] = e;
            }
    } else {
        for (int i = 0; i < n_hot; i++) {
            int l = hot_layers[i], e = hot_eids[i];
            if (l < 0 || l >= eng->n_layers || e < 0 || e >= 256) continue;
            if (eng->vram_slot[l][e] >= 0 || eng->ram_slot[l][e] >= 0) continue;
            if (per_l_ram5_cnt[l] < per_l_ram5) {
                eng->ram_slot[l][e] = 999999;
                per_l_ram5_eids[l][per_l_ram5_cnt[l]++] = e;
            } else if (per_l_ram4_cnt[l] < per_l_ram4) {
                eng->ram_slot[l][e] = 999999;
                per_l_ram4_eids[l][per_l_ram4_cnt[l]++] = e;
            }
        }
        for (int l = 0; l < eng->n_layers; l++) {
            for (int e = 0; e < 256; e++) {
                if (eng->vram_slot[l][e] >= 0 || eng->ram_slot[l][e] >= 0) continue;
                if (per_l_ram5_cnt[l] < per_l_ram5) {
                    eng->ram_slot[l][e] = 999999;
                    per_l_ram5_eids[l][per_l_ram5_cnt[l]++] = e;
                } else if (per_l_ram4_cnt[l] < per_l_ram4) {
                    eng->ram_slot[l][e] = 999999;
                    per_l_ram4_eids[l][per_l_ram4_cnt[l]++] = e;
                }
            }
        }
    }

    // 3. Populate Tier-1 VRAM directly from NVMe2
    int gslot = 0;
    for (int l = 0; l < eng->n_layers; l++) {
        layer_5gb_t *lp = &eng->layers[l];
        lp->slot_base = gslot;
        lp->slot_count = per_l_vram_cnt[l];
        if (lp->slot_count > 0) {
            uint8_t *dsts[256]; uint64_t offs[256]; size_t lens[256];
            for (int s = 0; s < lp->slot_count; s++) {
                int e = per_l_vram_eids[l][s];
                dsts[s] = eng->nvme_stage_pool + (size_t)s * INT5_EXP_BYTES;
                offs[s] = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)INT5_EXP_BYTES;
                lens[s] = INT5_EXP_BYTES;
            }
            cpu_moe_pool_pread_batch(eng->cpu_pool, eng->nvme_fd, dsts, offs, lens, lp->slot_count);
            for (int s = 0; s < lp->slot_count; s++) {
                int e = per_l_vram_eids[l][s];
                lp->slot_owner[s] = e;
                eng->vram_slot[l][e] = gslot;
                eng->exp_score[l][e] = 4;
                cpu_repack_prog_to_soa_parallel(eng->cpu_pool, dsts[s], eng->h_promo_stage);
                CUDA_CHECK(cudaMemcpy(
                    eng->vram_cache_pool + (size_t)gslot * INT5_EXP_BYTES,
                    eng->h_promo_stage, INT5_EXP_BYTES, cudaMemcpyHostToDevice
                ));
                gslot++;
            }
        }
    }

    // 4. Populate Tier-2A (INT5) and Tier-2B (Plane-A Q4) RAM directly from NVMe2
    int r5slot = 0, r4slot = 0;
    for (int l = 0; l < eng->n_layers; l++) {
        layer_5gb_t *lp = &eng->layers[l];
        lp->ram_slot_base = r5slot;
        lp->ram_slot_count = per_l_ram5_cnt[l];
        lp->ram_q4_slot_base = r4slot;
        lp->ram_q4_slot_count = per_l_ram4_cnt[l];
        uint8_t *dsts[256]; uint64_t offs[256]; size_t lens[256];
        int np = 0;
        for (int s = 0; s < lp->ram_slot_count; s++) {
            int e = per_l_ram5_eids[l][s];
            lp->ram_slot_owner[s] = e;
            eng->ram_slot[l][e] = r5slot;
            eng->exp_score[l][e] = 2;
            dsts[np] = eng->host_ram_pool + (size_t)r5slot * INT5_EXP_BYTES;
            offs[np] = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)INT5_EXP_BYTES;
            lens[np] = INT5_EXP_BYTES;
            r5slot++; np++;
        }
        for (int s = 0; s < lp->ram_q4_slot_count; s++) {
            int e = per_l_ram4_eids[l][s];
            lp->ram_q4_slot_owner[s] = e;
            eng->ram_slot[l][e] = 100000 + r4slot;
            eng->exp_score[l][e] = 2;
            dsts[np] = eng->host_ram_q4hi_pool + (size_t)r4slot * PROG_PLANE_A_BYTES;
            offs[np] = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)INT5_EXP_BYTES;
            lens[np] = PROG_PLANE_A_BYTES;
            r4slot++; np++;
        }
        if (np > 0) {
            cpu_moe_pool_pread_batch(eng->cpu_pool, eng->nvme_fd, dsts, offs, lens, np);
        }
    }
    int n_nvme = eng->n_layers * 256 - gslot - r5slot - r4slot;
    if (per_l_ram5 == 256) n_nvme = 0;
    fprintf(stderr, "[maxmod_5gb v14 TIERED] Loaded in %.2fs | T1 VRAM: %d INT5 (%.2f GiB) | T2 RAM: %d INT5 (%.2f GiB) + %d Q4 (%.2f GiB) | T3 NVMe: %d cold\n",
            (double)(now_ns() - t0) / 1e9,
            gslot, (double)gslot * INT5_EXP_BYTES / (1024.0*1024.0*1024.0),
            r5slot, (double)r5slot * INT5_EXP_BYTES / (1024.0*1024.0*1024.0),
            r4slot, (double)r4slot * PROG_PLANE_A_BYTES / (1024.0*1024.0*1024.0),
            n_nvme);
    return 0;
}

// Backward-compatible v13 tiered loader wrapper
int engine5g_load_experts_tiered(
    void *handle, const char *prog_nvme_path,
    const int *hot_layers, const int *hot_eids, int n_hot,
    int max_host_ram_slots
) {
    return engine5g_load_experts_tiered_v14(handle, prog_nvme_path, hot_layers, hot_eids, n_hot, max_host_ram_slots, 0);
}

static void ensure_prefill_buffers(engine_5gb_t *eng) {
    if (eng->pf_alloc) return;
    int D = eng->D;
    CUDA_CHECK(cudaHostAlloc(&eng->h_pf_embed, (size_t)PREFILL_B * D * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_embed, (size_t)PREFILL_B * D * 2));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_x,         (size_t)PREFILL_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_xn,        (size_t)PREFILL_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_x_mn,      (size_t)PREFILL_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_qkv,       (size_t)PREFILL_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_qkv_conv,  (size_t)PREFILL_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_z,         (size_t)PREFILL_B * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_a,         (size_t)PREFILL_B * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_b,         (size_t)PREFILL_B * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_fa_q,      (size_t)PREFILL_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_fa_k,      (size_t)PREFILL_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_fa_v,      (size_t)PREFILL_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_attn_core, (size_t)PREFILL_B * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_sh_h,      (size_t)PREFILL_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_sh_out,    (size_t)PREFILL_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_sh_logit,  (size_t)PREFILL_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_h_moe,     (size_t)PREFILL_MAX_PAIRS * 512 * sizeof(float)));

    alloc_q8_gpu(eng->pf_q8_xn,    PREFILL_B, 4096);
    alloc_q8_gpu(eng->pf_q8_x_mn,  PREFILL_B, 2048);
    alloc_q8_gpu(eng->pf_q8_sh_h,  PREFILL_B, 512);
    alloc_q8_gpu(eng->pf_q8_h_moe, PREFILL_MAX_PAIRS, 512);

    CUDA_CHECK(cudaHostAlloc(&eng->h_pf_rlogits, (size_t)PREFILL_B * 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_pf_rlogits, eng->h_pf_rlogits, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_pf_x_mn, (size_t)PREFILL_B * D * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_pf_x_mn_mapped, eng->h_pf_x_mn, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_pf_cpu_out, (size_t)PREFILL_B * D * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_pf_cpu_out_mapped, eng->h_pf_cpu_out, 0));

    CUDA_CHECK(cudaMalloc(&eng->d_pf_gpu_ptrs, 256 * sizeof(uint8_t *)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_gpu_offs, 256 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_gpu_cnts, 256 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_pair_toks, PREFILL_MAX_PAIRS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_pf_pair_w,    PREFILL_MAX_PAIRS * sizeof(float)));
    eng->pf_alloc = 1;
}

// High-Throughput Batched Prefill (chunks of P <= 64 tokens; compute_logits_mode: 0=none, 1=last token argmax, 2=all P logits)
int engine5g_prefill_batch(
    void *handle, const int *toks, int n_toks, int compute_logits_mode, float *host_logits_out
) {
    engine_5gb_t *eng = (engine_5gb_t *)handle;
    ensure_prefill_buffers(eng);
    cudaStream_t cs = eng->compute_stream;
    int D = eng->D;
    int last_pick = -1;

    if (eng->promo_pending) {
        CUDA_CHECK(cudaEventSynchronize(eng->promo_done));
        finish_pending_promo(eng);
    }

    int offset = 0;
    while (offset < n_toks) {
        int P = (n_toks - offset > PREFILL_B) ? PREFILL_B : (n_toks - offset);
        int is_last_chunk = (offset + P >= n_toks);
        *(eng->h_pos0) = eng->pos;
        eng->step_counter += (uint64_t)P;
        // Age exp_score every chunk so long prefills never lock out online LFU VRAM promotions!
        for (int al = 0; al < eng->n_layers; al++)
            for (int ae = 0; ae < 256; ae++) eng->exp_score[al][ae] >>= 1;

        for (int b = 0; b < P; b++) {
            off_t off = (off_t)toks[offset + b] * (off_t)(D * 2);
            if (pread(eng->embed_fd, eng->h_pf_embed + (size_t)b * D, D * 2, off) != D * 2) {
                perror("pread pf embed"); exit(1);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_pf_embed, eng->h_pf_embed, (size_t)P * D * 2, cudaMemcpyHostToDevice, cs));
        bf16_to_f32_batch_kernel<<<(P * D + 255) / 256, 256, 0, cs>>>(eng->d_pf_embed, eng->d_pf_x, P * D);

        for (int l = 0; l < eng->n_layers; l++) {
            layer_5gb_t *lp = &eng->layers[l];
            rms_norm_batch_kernel<<<P, 256, 0, cs>>>(eng->d_pf_x, lp->in_ln, eng->d_pf_xn, D, D, 0, eng->eps);
            launch_quant_q8(eng->d_pf_xn, P, D, eng->pf_q8_xn, cs);

            if (!lp->is_full_attn) {
                if (lp->is_int5_dense) {
                    launch_int5_gemm<false>(P, lp->la_qkv_i5_q4, lp->la_qkv_i5_qh, lp->la_qkv_i5_sc, eng->pf_q8_xn, eng->d_pf_qkv, 8192, D, cs);
                    launch_int5_gemm<false>(P, lp->la_z_i5_q4,   lp->la_z_i5_qh,   lp->la_z_i5_sc,   eng->pf_q8_xn, eng->d_pf_z,   4096, D, cs);
                } else {
                    launch_int8_gemm<false>(P, lp->la_qkv_q, lp->la_qkv_s, eng->pf_q8_xn, eng->d_pf_qkv, 8192, D, cs);
                    launch_int8_gemm<false>(P, lp->la_z_q,   lp->la_z_s,   eng->pf_q8_xn, eng->d_pf_z,   4096, D, cs);
                }
                launch_bf16_gemm(P, lp->la_a_w, eng->d_pf_xn, eng->d_pf_a, 32, D, cs);
                launch_bf16_gemm(P, lp->la_b_w, eng->d_pf_xn, eng->d_pf_b, 32, D, cs);
                causal_conv1d_silu_batch_kernel<<<8192 / 256, 256, 0, cs>>>(lp->conv_state, lp->la_conv_w, eng->d_pf_qkv, eng->d_pf_qkv_conv, P);
                deltanet_batch_fast_kernel<<<dim3(32, 4), 128, 0, cs>>>(
                    eng->d_pf_qkv_conv, eng->d_pf_a, eng->d_pf_b,
                    lp->la_A_log, lp->la_dt_bias,
                    lp->rec_state, NULL, eng->d_pf_attn_core, P
                );
                deltanet_post_norm_silu_kernel<<<dim3(32, P), 128, 0, cs>>>(
                    eng->d_pf_attn_core, eng->d_pf_z, lp->la_norm_w, eng->eps
                );
                launch_quant_q8(eng->d_pf_attn_core, P, 4096, eng->pf_q8_xn, cs);
                if (lp->is_int5_dense && !lp->out_is_int8)
                    launch_int5_gemm<true>(P, lp->la_out_i5_q4, lp->la_out_i5_qh, lp->la_out_i5_sc, eng->pf_q8_xn, eng->d_pf_x, D, 4096, cs);
                else
                    launch_int8_gemm<true>(P, lp->la_out_q, lp->la_out_s, eng->pf_q8_xn, eng->d_pf_x, D, 4096, cs);
            } else {
                if (lp->is_int5_dense)
                    launch_int5_gemm<false>(P, lp->fa_q_i5_q4, lp->fa_q_i5_qh, lp->fa_q_i5_sc, eng->pf_q8_xn, eng->d_pf_fa_q, 8192, D, cs);
                else
                    launch_int8_gemm<false>(P, lp->fa_q_q, lp->fa_q_s, eng->pf_q8_xn, eng->d_pf_fa_q, 8192, D, cs);
                launch_int8_gemm<false>(P, lp->fa_k_q, lp->fa_k_s, eng->pf_q8_xn, eng->d_pf_fa_k, 512, D, cs);
                launch_int8_gemm<false>(P, lp->fa_v_q, lp->fa_v_s, eng->pf_q8_xn, eng->d_pf_fa_v, 512, D, cs);
                update_kv_cache_batch_kernel<<<dim3(2, P), 256, 0, cs>>>(
                    eng->d_pf_fa_k, eng->d_pf_fa_v, lp->fa_k_norm, eng->cos_all_gpu, eng->sin_all_gpu,
                    lp->kv_k, lp->kv_v, eng->d_pos0, eng->max_seq, eng->eps
                );
                full_attn_batch_kernel<<<dim3(16, P), 256, 0, cs>>>(
                    eng->d_pf_fa_q, lp->fa_q_norm, eng->cos_all_gpu, eng->sin_all_gpu,
                    lp->kv_k, lp->kv_v, eng->d_pf_attn_core, eng->d_pos0, eng->max_seq, eng->eps
                );
                launch_quant_q8(eng->d_pf_attn_core, P, 4096, eng->pf_q8_xn, cs);
                if (lp->is_int5_dense)
                    launch_int5_gemm<true>(P, lp->fa_o_i5_q4, lp->fa_o_i5_qh, lp->fa_o_i5_sc, eng->pf_q8_xn, eng->d_pf_x, D, 4096, cs);
                else
                    launch_int8_gemm<true>(P, lp->fa_o_q, lp->fa_o_s, eng->pf_q8_xn, eng->d_pf_x, D, 4096, cs);
            }

            rms_norm_dual_out_kernel<<<P, 256, 0, cs>>>(eng->d_pf_x, lp->post_ln, eng->d_pf_x_mn, eng->d_pf_x_mn_mapped, D, eng->eps);
            launch_bf16_gemm(P, lp->router_w, eng->d_pf_x_mn, eng->d_pf_rlogits, 256, D, cs);
            CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));

            // Shared expert + input Q8 quantization overlapped with router sync!
            launch_quant_q8(eng->d_pf_x_mn, P, D, eng->pf_q8_x_mn, cs);
            if (lp->sh_is_int5) {
                launch_int5_swiglu(P, lp->sh_g_i5_q4, lp->sh_g_i5_qh, lp->sh_g_i5_sc,
                                   lp->sh_u_i5_q4, lp->sh_u_i5_qh, lp->sh_u_i5_sc,
                                   eng->pf_q8_x_mn, eng->d_pf_sh_h, 512, D, cs);
                launch_quant_q8(eng->d_pf_sh_h, P, 512, eng->pf_q8_sh_h, cs);
                launch_int5_gemm<false>(P, lp->sh_d_i5_q4, lp->sh_d_i5_qh, lp->sh_d_i5_sc,
                                        eng->pf_q8_sh_h, eng->d_pf_sh_out, D, 512, cs);
            } else {
                launch_int8_swiglu(P, lp->sh_g_q, lp->sh_g_s, lp->sh_u_q, lp->sh_u_s, eng->pf_q8_x_mn, eng->d_pf_sh_h, 512, D, cs);
                launch_quant_q8(eng->d_pf_sh_h, P, 512, eng->pf_q8_sh_h, cs);
                launch_int8_gemm<false>(P, lp->sh_d_q, lp->sh_d_s, eng->pf_q8_sh_h, eng->d_pf_sh_out, D, 512, cs);
            }
            launch_bf16_gemm(P, lp->sh_gate_w, eng->d_pf_x_mn, eng->d_pf_sh_logit, 1, D, cs);

            CUDA_CHECK(cudaEventSynchronize(eng->router_ready));

            // Group P * k_actual routing pairs by expert e = 0..255
            int e_cnt[256]; memset(e_cnt, 0, sizeof(e_cnt));
            int tok_eids[PREFILL_B][8];
            float tok_ewts[PREFILL_B][8];
            int tok_kact[PREFILL_B];
            for (int b = 0; b < P; b++) {
                int ka = host_topk_softmax_tier_aware(eng, l, eng->h_pf_rlogits + b * 256, 256, 8, tok_eids[b], tok_ewts[b]);
                tok_kact[b] = ka;
                if (eng->trace_eids && (eng->trace_pos + b) < eng->trace_cap_toks) {
                    uint8_t *dst_e = eng->trace_eids + ((size_t)(eng->trace_pos + b) * (size_t)eng->n_layers + (size_t)l) * 8ULL;
                    for (int k = 0; k < 8; k++) dst_e[k] = (uint8_t)((k < ka) ? tok_eids[b][k] : 255);
                }
                for (int k = 0; k < ka; k++) {
                    int e = tok_eids[b][k];
                    eng->exp_score[l][e]++;
                    eng->stat_total_entries++;
                    e_cnt[e]++;
                }
            }
            int e_off[256], e_cur[256];
            int total_pairs = 0;
            for (int e = 0; e < 256; e++) { e_off[e] = total_pairs; e_cur[e] = total_pairs; total_pairs += e_cnt[e]; }
            int all_toks[PREFILL_MAX_PAIRS];
            float all_w[PREFILL_MAX_PAIRS];
            for (int b = 0; b < P; b++) {
                for (int k = 0; k < tok_kact[b]; k++) {
                    int e = tok_eids[b][k];
                    int idx = e_cur[e]++;
                    all_toks[idx] = b;
                    all_w[idx] = tok_ewts[b][k];
                }
            }

            // Partition active experts into GPU (Tier-1 VRAM) vs CPU (Tier-2 RAM / Tier-3 NVMe)
            const uint8_t *gpu_ptrs[256], *cpu_ptrs[256];
            int gpu_offs[256], gpu_cnts[256], gpu_pair_toks[PREFILL_MAX_PAIRS];
            float gpu_pair_w[PREFILL_MAX_PAIRS];
            int cpu_offs[256], cpu_cnts[256], cpu_eids[256], cpu_pop[256], cpu_pair_toks[PREFILL_MAX_PAIRS];
            float cpu_pair_w[PREFILL_MAX_PAIRS];
            uint8_t cpu_use_q4[256];
            int gpu_U = 0, gpu_pairs = 0, cpu_U = 0, cpu_pairs = 0;

            for (int e = 0; e < 256; e++) {
                int c = e_cnt[e];
                if (c == 0) continue;
                int vs = eng->vram_slot[l][e];
                if (vs >= 0 && vs < 100000) {
                    eng->stat_gpu_entries += (uint64_t)c;
                    gpu_ptrs[gpu_U] = eng->vram_cache_pool + (size_t)vs * INT5_EXP_BYTES;
                    gpu_offs[gpu_U] = gpu_pairs;
                    gpu_cnts[gpu_U] = c;
                    for (int k = 0; k < c; k++) {
                        gpu_pair_toks[gpu_pairs] = all_toks[e_off[e] + k];
                        gpu_pair_w[gpu_pairs] = all_w[e_off[e] + k];
                        gpu_pairs++;
                    }
                    gpu_U++;
                } else {
                    eng->stat_cpu_entries += (uint64_t)c;
                    cpu_eids[cpu_U] = e;
                    cpu_pop[cpu_U] = c;
                    cpu_offs[cpu_U] = cpu_pairs;
                    cpu_cnts[cpu_U] = c;
                    float max_w = 0.0f;
                    for (int k = 0; k < c; k++) {
                        float wv = all_w[e_off[e] + k];
                        cpu_pair_toks[cpu_pairs] = all_toks[e_off[e] + k];
                        cpu_pair_w[cpu_pairs] = wv;
                        if (wv > max_w) max_w = wv;
                        cpu_pairs++;
                    }
                    cpu_use_q4[cpu_U] = (max_w < eng->tier_cfg.cold_q4_thresh[l]) ? 1 : 0;
                    cpu_U++;
                }
            }

            if (gpu_U > 0) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_pf_gpu_ptrs, gpu_ptrs, (size_t)gpu_U * sizeof(uint8_t *), cudaMemcpyHostToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_pf_gpu_offs, gpu_offs, (size_t)gpu_U * sizeof(int), cudaMemcpyHostToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_pf_gpu_cnts, gpu_cnts, (size_t)gpu_U * sizeof(int), cudaMemcpyHostToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_pf_pair_toks, gpu_pair_toks, (size_t)gpu_pairs * sizeof(int), cudaMemcpyHostToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_pf_pair_w, gpu_pair_w, (size_t)gpu_pairs * sizeof(float), cudaMemcpyHostToDevice, cs));

                int5_moe_prefill_gate_up_kernel<<<dim3(128, gpu_U), 128, 0, cs>>>(
                    eng->d_pf_gpu_ptrs, eng->d_pf_gpu_offs, eng->d_pf_gpu_cnts, eng->d_pf_pair_toks,
                    eng->pf_q8_x_mn.q, eng->pf_q8_x_mn.sc, eng->pf_q8_x_mn.sum15, eng->d_pf_h_moe, gpu_U
                );
                launch_quant_q8(eng->d_pf_h_moe, gpu_pairs, 512, eng->pf_q8_h_moe, cs);
                int5_moe_prefill_down_kernel<<<dim3(256, gpu_U), 128, 0, cs>>>(
                    eng->d_pf_gpu_ptrs, eng->d_pf_gpu_offs, eng->d_pf_gpu_cnts,
                    eng->d_pf_pair_toks, eng->d_pf_pair_w,
                    eng->pf_q8_h_moe.q, eng->pf_q8_h_moe.sc, eng->pf_q8_h_moe.sum15,
                    eng->d_pf_x, gpu_U
                );
            }
            if (cpu_U > 0) {
                resolve_cold_experts_tiered(eng, l, cpu_eids, cpu_use_q4, cpu_U, cpu_pop, cpu_ptrs, eng->dynamic_cache_enabled);
                uint64_t tc0 = now_ns();
                cpu_moe_pool_run_prefill(
                    eng->cpu_pool, cpu_ptrs, cpu_offs, cpu_cnts, cpu_use_q4,
                    cpu_U, cpu_pair_toks, cpu_pair_w, P, eng->h_pf_x_mn, eng->h_pf_cpu_out
                );
                eng->stat_cpu_ms += (double)(now_ns() - tc0) / 1e6;
            }
            combine_moe_and_shared_kernel<<<dim3((D + 255) / 256, P), 256, 0, cs>>>(
                eng->d_pf_x, eng->d_pf_sh_out, eng->d_pf_sh_logit, (cpu_U > 0) ? eng->d_pf_cpu_out_mapped : NULL, P, D
            );
        }

        // Save last hidden state for subsequent decode/MTP
        CUDA_CHECK(cudaMemcpyAsync(eng->d_h_last, eng->d_pf_x + (size_t)(P - 1) * D, (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        if (eng->mep.loaded && eng->mep.enable_macro && eng->mep.d_pre_mean) {
            mep_accum_prefix_kernel<<<(D + 255) / 256, 256, 0, cs>>>(
                eng->d_pf_x, P, D, eng->mep.d_pre_mean, eng->mep.d_pre_max, eng->mep.pre_count
            );
            eng->mep.pre_count += P;
        }

        // Optional MEP trace capture of per-token final hidden state (FP16)
        if (eng->trace_cap_toks > 0 && eng->trace_pos < eng->trace_cap_toks) {
            int n_rec = (eng->trace_pos + P <= eng->trace_cap_toks) ? P : (eng->trace_cap_toks - eng->trace_pos);
            if (eng->trace_h_last_f16 && eng->d_trace_h_f16 && n_rec > 0) {
                f32_to_f16_batch_kernel<<<(n_rec * D + 255) / 256, 256, 0, cs>>>(eng->d_pf_x, eng->d_trace_h_f16, n_rec * D);
                CUDA_CHECK(cudaMemcpyAsync(
                    eng->trace_h_last_f16 + (size_t)eng->trace_pos * (size_t)D,
                    eng->d_trace_h_f16, (size_t)n_rec * (size_t)D * sizeof(__half),
                    cudaMemcpyDeviceToHost, cs
                ));
            }
            eng->trace_pos += n_rec;
        }

        if (compute_logits_mode == 2 && host_logits_out != NULL) {
            // Compute logits for all P tokens in mini-batches of 4 (reuses eng->d_logits [4, V] = zero extra VRAM!)
            rms_norm_batch_kernel<<<P, 256, 0, cs>>>(eng->d_pf_x, eng->final_norm, eng->d_pf_xn, D, D, 0, eng->eps);
            for (int b0 = 0; b0 < P; b0 += MAX_B) {
                int nb = (P - b0 > MAX_B) ? MAX_B : (P - b0);
                launch_quant_q8(eng->d_pf_xn + (size_t)b0 * D, nb, D, eng->q8_xn, cs);
                if (eng->lm_head_is_int5) {
                    launch_int5_gemm<false>(nb, eng->lm_head_i5_q4, eng->lm_head_i5_qh, eng->lm_head_i5_sc,
                                            eng->q8_xn, eng->d_logits, eng->V, D, cs);
                } else {
                    launch_int8_gemm<false>(nb, eng->lm_head_q, eng->lm_head_s, eng->q8_xn, eng->d_logits, eng->V, D, cs);
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    host_logits_out + (size_t)(offset + b0) * eng->V, eng->d_logits,
                    (size_t)nb * eng->V * sizeof(float), cudaMemcpyDeviceToHost, cs
                ));
            }
        } else if (compute_logits_mode == 1 && is_last_chunk) {
            rms_norm_batch_kernel<<<1, 256, 0, cs>>>(eng->d_pf_x + (size_t)(P - 1) * D, eng->final_norm, eng->d_xn, D, D, 0, eng->eps);
            launch_quant_q8(eng->d_xn, 1, D, eng->q8_xn, cs);
            if (eng->lm_head_is_int5) {
                launch_int5_gemm<false>(1, eng->lm_head_i5_q4, eng->lm_head_i5_qh, eng->lm_head_i5_sc,
                                        eng->q8_xn, eng->d_logits, eng->V, D, cs);
            } else {
                launch_int8_gemm<false>(1, eng->lm_head_q, eng->lm_head_s, eng->q8_xn, eng->d_logits, eng->V, D, cs);
            }
            argmax_batch_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, NULL, eng->d_argmax);
            CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, cs));
        }

        CUDA_CHECK(cudaStreamSynchronize(cs));
        if (compute_logits_mode == 1 && is_last_chunk) last_pick = eng->h_argmax[0];
        eng->pos += P;
        offset += P;
    }
    return last_pick;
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
    if (eng->pos > 0 && eng->mep.loaded && eng->mep.enable_micro) {
        run_mep_micro_prefetch(eng, &token_id, 1);
    }
    if (eng->mtp.loaded && eng->pos > 0) {
        run_mtp_forward(eng, &token_id, 1, eng->pos, eng->d_h_last, 1, 0);
    }
    run_main_forward_batch(eng, &token_id, 1, eng->pos, compute_logits, 0, 0, &pick);
    CUDA_CHECK(cudaMemcpyAsync(eng->d_h_last, eng->d_x, (size_t)eng->D * sizeof(float), cudaMemcpyDeviceToDevice, eng->compute_stream));
    if (eng->mep.loaded && eng->mep.enable_macro && eng->mep.d_pre_mean && eng->pos < 256) {
        mep_accum_prefix_kernel<<<(eng->D + 255) / 256, 256, 0, eng->compute_stream>>>(
            eng->d_x, 1, eng->D, eng->mep.d_pre_mean, eng->mep.d_pre_max, eng->mep.pre_count
        );
        eng->mep.pre_count++;
    }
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
    // Phase 2B Hook A: Submit async NVMe prefetches for ver_toks[0..B-1] across layers 0..39
    // right before Layer 0 starts (~0.10 ms GPU MLP -> 25-35 ms overlapped NVMe I/O!)
    if (eng->mep.loaded && eng->mep.enable_micro) {
        run_mep_micro_prefetch(eng, ver_toks, B);
    }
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
    if (eng->mep.pf_ring) nvme_pf_destroy(eng->mep.pf_ring);
    if (eng->mep.micro.d_blob) cudaFree(eng->mep.micro.d_blob);
    if (eng->mep.macro.d_blob) cudaFree(eng->mep.macro.d_blob);
    if (eng->mep.d_x1) {
        cudaFree(eng->mep.d_x1); cudaFree(eng->mep.d_x2);
        cudaFree(eng->mep.d_z0); cudaFree(eng->mep.d_zn); cudaFree(eng->mep.d_h_up);
        cudaFree(eng->mep.d_pre_mean); cudaFree(eng->mep.d_pre_max);
        cudaFreeHost(eng->mep.h_x2); cudaFreeHost(eng->mep.h_logits);
    }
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
    if (eng->host_ram_pool) free(eng->host_ram_pool);
    if (eng->host_ram_q4hi_pool) free(eng->host_ram_q4hi_pool);
    if (eng->es_fast_backing) free(eng->es_fast_backing);
    if (eng->nvme_stage_pool) free(eng->nvme_stage_pool);
    if (eng->d_trace_h_f16) cudaFree(eng->d_trace_h_f16);
    if (eng->nvme_fd >= 0) close(eng->nvme_fd);
    if (eng->pf_alloc) {
        cudaFreeHost(eng->h_pf_embed); cudaFree(eng->d_pf_embed);
        cudaFree(eng->d_pf_x); cudaFree(eng->d_pf_xn); cudaFree(eng->d_pf_x_mn);
        cudaFree(eng->d_pf_qkv); cudaFree(eng->d_pf_qkv_conv); cudaFree(eng->d_pf_z); cudaFree(eng->d_pf_a); cudaFree(eng->d_pf_b);
        cudaFree(eng->d_pf_fa_q); cudaFree(eng->d_pf_fa_k); cudaFree(eng->d_pf_fa_v); cudaFree(eng->d_pf_attn_core);
        cudaFree(eng->d_pf_sh_h); cudaFree(eng->d_pf_sh_out); cudaFree(eng->d_pf_sh_logit); cudaFree(eng->d_pf_h_moe);
        free_q8_gpu(eng->pf_q8_xn); free_q8_gpu(eng->pf_q8_x_mn); free_q8_gpu(eng->pf_q8_sh_h); free_q8_gpu(eng->pf_q8_h_moe);
        cudaFreeHost(eng->h_pf_rlogits); cudaFreeHost(eng->h_pf_x_mn); cudaFreeHost(eng->h_pf_cpu_out);
        cudaFree(eng->d_pf_gpu_ptrs); cudaFree(eng->d_pf_gpu_offs); cudaFree(eng->d_pf_gpu_cnts);
        cudaFree(eng->d_pf_pair_toks); cudaFree(eng->d_pf_pair_w);
    }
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
