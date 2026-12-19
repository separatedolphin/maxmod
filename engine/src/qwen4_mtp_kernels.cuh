#pragma once
// Batched (B=1..4) Qwen4 + Native 31-Key MTP-2 CUDA Kernels
// Includes all base kernels from maxmod_qwen4_v14_kernels.cuh plus batched GEMM,
// INT4-g32 MTP MoE, Qwen4 4-stream HC MTP fusion, and GDN/PLE rollback helpers.

#include "/home/ruti/dev/maxmod/maxmod_qwen4_v14_kernels.cuh"

// ============================================================================
// Batched Hyper-Connection, RMSNorm, & MTP Fusion Kernels (B = 1..4)
// ============================================================================

__global__ void init_hyper_state_batch_kernel(
    const __nv_bfloat16 *__restrict__ emb, float *__restrict__ hi, int B, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || i >= D) return;
    float v = __bfloat162float(emb[(size_t)b * D + i]);
    float *hb = hi + (size_t)b * 4 * D;
    hb[i] = v;
    hb[i + D] = v;
    hb[i + 2 * D] = v;
    hb[i + 3 * D] = v;
}

__global__ void grouped_rms_norm_8192_batch_kernel(
    const float *__restrict__ x,          // (B, 8192)
    const __nv_bfloat16 *__restrict__ w,  // (8192,)
    float *__restrict__ out,              // (B, 8192)
    int B, float eps
) {
    __shared__ float s_sum[8];
    int s = blockIdx.x;  // 0..3
    int b = blockIdx.y;  // 0..B-1
    if (b >= B) return;
    int tid = threadIdx.x;
    const float *xs = x + ((size_t)b * 4 + s) * 2048;
    const __nv_bfloat16 *ws = w + s * 2048;
    float *os = out + ((size_t)b * 4 + s) * 2048;

    float sum = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float v = xs[i];
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < 2048; i += 256) {
        os[i] = xs[i] * inv * (1.0f + __bfloat162float(ws[i]));
    }
}

// Single-vector GemmaRMSNorm over dim N (e.g. N=2048 for pre_fc_norm_embedding or N=8192 for pre_fc_norm_hidden)
// Grid=(B), Block=256
__global__ void gemma_rmsnorm_nd_batch_kernel(
    const float *__restrict__ x,          // (B, N)
    const __nv_bfloat16 *__restrict__ w,  // (N,)
    float *__restrict__ out,              // (B, N)
    int N, float eps
) {
    __shared__ float s_sum[8];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float *xb = x + (size_t)b * N;
    float *ob = out + (size_t)b * N;

    float sum = 0.0f;
    for (int i = tid; i < N; i += 256) {
        float v = xb[i];
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)N + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < N; i += 256) {
        ob[i] = xb[i] * inv * (1.0f + __bfloat162float(w[i]));
    }
}

// Convert BF16 embeddings [B, D] -> FP32 [B, D]
__global__ void bf16_to_f32_kernel(const __nv_bfloat16 *__restrict__ src, float *__restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __bfloat162float(src[i]);
}

// Qwen4 MTP fusion add: out_hi[b, s, d] = e_proj[b, d] + h_proj[b, s, d]
__global__ void mtp_qwen4_add_streams_kernel(
    const float *__restrict__ e_proj,  // (B, D)
    const float *__restrict__ h_proj,  // (B, 4, D)
    float *__restrict__ out_hi,        // (B, 4, D)
    int B, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || i >= D) return;
    float ev = e_proj[(size_t)b * D + i];
    const float *hp = h_proj + (size_t)b * 4 * D;
    float *op = out_hi + (size_t)b * 4 * D;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        op[s * D + i] = ev + hp[s * D + i];
    }
}

__global__ void hc_silu_div4_batch_kernel(float *__restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = silu_f(x[i] * 0.25f);
}

__global__ void hc_mix_reduce_batch_kernel(
    const float *__restrict__ mix_up,   // (B, 8192)
    const float *__restrict__ hi_norm,  // (B, 8192)
    float *__restrict__ mixed_out,      // (B, 2048)
    int B, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || i >= D) return;
    const float *mu = mix_up + (size_t)b * 4 * D;
    const float *hn = hi_norm + (size_t)b * 4 * D;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        int idx = s * D + i;
        acc += sigmoid_f(mu[idx]) * hn[idx];
    }
    mixed_out[(size_t)b * D + i] = acc * 0.25f;
}

__global__ void hc_inject_add_batch_kernel(
    float *__restrict__ hi,               // (B, 8192)
    const float *__restrict__ block_out,  // (B, 2048)
    const float *__restrict__ inj_logits, // (B, 4)
    int B, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || i >= D) return;
    float bo = block_out[(size_t)b * D + i];
    float *hb = hi + (size_t)b * 4 * D;
    const float *il = inj_logits + (size_t)b * 4;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        float iw = 2.0f * sigmoid_f(il[s] * 0.25f);
        hb[s * D + i] += iw * bo;
    }
}

__global__ void gated_add_to_mlp_out_batch_kernel(
    float *__restrict__ mlp_out,      // (B, D)
    const float *__restrict__ sh_out, // (B, D)
    const float *__restrict__ gate_logit, // (B,)
    int B, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || i >= D) return;
    mlp_out[(size_t)b * D + i] += sigmoid_f(gate_logit[b]) * sh_out[(size_t)b * D + i];
}

__global__ void vec_add_inplace_batch_kernel(float *__restrict__ dst, const float *__restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += src[i];
}

// ============================================================================
// Batched Hardware __dp4a INT8 GEMM & SwiGLU (16x fewer instructions at B=3!)
// ============================================================================

template <int NB, bool ADD_TO_OUT>
__global__ void int8_gemm_dp4a_batch_kernel(
    const int8_t *__restrict__ W,
    const __half *__restrict__ scales,
    const int32_t *__restrict__ xq,   // (NB, G, 8) packed int8 activations (from quantize_f32_to_q8_g32_kernel)
    const float *__restrict__ xsc,    // (NB, G)
    float *__restrict__ y,            // (NB, M)
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    int G = K >> 5;
    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    float acc[NB];
    #pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;

    for (int g = lane; g < G; g += 32) {
        int4 w0 = w_row[g * 2 + 0];
        int4 w1 = w_row[g * 2 + 1];
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            size_t gi = (size_t)b * G + g;
            const int4 *xb = (const int4 *)(xq + gi * 8);
            int4 x0 = xb[0];
            int4 x1 = xb[1];
            int s = 0;
            s = __dp4a(w0.x, x0.x, s);
            s = __dp4a(w0.y, x0.y, s);
            s = __dp4a(w0.z, x0.z, s);
            s = __dp4a(w0.w, x0.w, s);
            s = __dp4a(w1.x, x1.x, s);
            s = __dp4a(w1.y, x1.y, s);
            s = __dp4a(w1.z, x1.z, s);
            s = __dp4a(w1.w, x1.w, s);
            acc[b] = fmaf((float)s, xsc[gi], acc[b]);
        }
    }
    float sc = __half2float(scales[row]);
    #pragma unroll
    for (int b = 0; b < NB; b++) {
        float v = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            float val = v * sc;
            if (ADD_TO_OUT) y[(size_t)b * M + row] += val;
            else y[(size_t)b * M + row] = val;
        }
    }
}

template <bool ADD_TO_OUT>
static inline void launch_int8_gemm_dp4a_b(
    int B, const int8_t *W, const __half *s, const ActQ8Gpu &xq, float *y, int M, int K, cudaStream_t cs
) {
    int grid = (M + 3) / 4;
    if (B == 1) int8_gemm_dp4a_batch_kernel<1, ADD_TO_OUT><<<grid, 128, 0, cs>>>(W, s, xq.q, xq.sc, y, M, K);
    else if (B == 2) int8_gemm_dp4a_batch_kernel<2, ADD_TO_OUT><<<grid, 128, 0, cs>>>(W, s, xq.q, xq.sc, y, M, K);
    else if (B == 3) int8_gemm_dp4a_batch_kernel<3, ADD_TO_OUT><<<grid, 128, 0, cs>>>(W, s, xq.q, xq.sc, y, M, K);
    else if (B == 4) int8_gemm_dp4a_batch_kernel<4, ADD_TO_OUT><<<grid, 128, 0, cs>>>(W, s, xq.q, xq.sc, y, M, K);
    else {
        int G = K >> 5;
        for (int b0 = 0; b0 < B; b0 += 4) {
            int rem = (B - b0 >= 4) ? 4 : (B - b0);
            ActQ8Gpu sub = xq;
            sub.q = xq.q + (size_t)b0 * G * 8;
            sub.sc = xq.sc + (size_t)b0 * G;
            launch_int8_gemm_dp4a_b<ADD_TO_OUT>(rem, W, s, sub, y + (size_t)b0 * M, M, K, cs);
        }
    }
}

template <bool ADD_TO_OUT>
static inline void launch_int8_gemm_b(
    int B, const int8_t *W, const __half *s, const float *x, float *y, int M, int K,
    const ActQ8Gpu &q8_tmp, cudaStream_t cs
) {
    launch_quant_q8(x, B, K, q8_tmp, cs);
    launch_int8_gemm_dp4a_b<ADD_TO_OUT>(B, W, s, q8_tmp, y, M, K, cs);
}

template <int NB>
__global__ void bf16_gemm_batch_kernel(
    const __nv_bfloat16 *__restrict__ W,
    const float *__restrict__ x,
    float *__restrict__ y,
    int M, int K
) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x;
    if (row >= M) return;
    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    int k_vec = K >> 3;
    float acc[NB];
    #pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        int4 wv = w_row[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        #pragma unroll
        for (int b = 0; b < NB; b++) {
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
    for (int b = 0; b < NB; b++) {
        float v = warp_reduce_sum(acc[b]);
        if (lane == 0) y[(size_t)b * M + row] = v;
    }
}

static inline void launch_bf16_gemm_b(
    int B, const __nv_bfloat16 *W, const float *x, float *y, int M, int K, cudaStream_t cs
) {
    if (B == 1) bf16_gemm_batch_kernel<1><<<M, 32, 0, cs>>>(W, x, y, M, K);
    else if (B == 2) bf16_gemm_batch_kernel<2><<<M, 32, 0, cs>>>(W, x, y, M, K);
    else if (B == 3) bf16_gemm_batch_kernel<3><<<M, 32, 0, cs>>>(W, x, y, M, K);
    else bf16_gemm_batch_kernel<4><<<M, 32, 0, cs>>>(W, x, y, M, K);
}

template <int NB>
__global__ void int8_swiglu_dp4a_batch_kernel(
    const int8_t *__restrict__ Wg, const __half *__restrict__ sg,
    const int8_t *__restrict__ Wu, const __half *__restrict__ su,
    const int32_t *__restrict__ xq, const float *__restrict__ xsc,
    float *__restrict__ h, int M, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 2 + warp_id;
    if (row >= M) return;
    int G = K >> 5;
    const int4 *wg_row = (const int4 *)(Wg + (size_t)row * (size_t)K);
    const int4 *wu_row = (const int4 *)(Wu + (size_t)row * (size_t)K);
    float ag[NB], au[NB];
    #pragma unroll
    for (int b = 0; b < NB; b++) { ag[b] = 0.0f; au[b] = 0.0f; }

    for (int g = lane; g < G; g += 32) {
        int4 g0 = wg_row[g * 2 + 0], g1 = wg_row[g * 2 + 1];
        int4 u0 = wu_row[g * 2 + 0], u1 = wu_row[g * 2 + 1];
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            size_t gi = (size_t)b * G + g;
            const int4 *xb = (const int4 *)(xq + gi * 8);
            int4 x0 = xb[0], x1 = xb[1];
            int sg_i = 0, su_i = 0;
            sg_i = __dp4a(g0.x, x0.x, sg_i); sg_i = __dp4a(g0.y, x0.y, sg_i);
            sg_i = __dp4a(g0.z, x0.z, sg_i); sg_i = __dp4a(g0.w, x0.w, sg_i);
            sg_i = __dp4a(g1.x, x1.x, sg_i); sg_i = __dp4a(g1.y, x1.y, sg_i);
            sg_i = __dp4a(g1.z, x1.z, sg_i); sg_i = __dp4a(g1.w, x1.w, sg_i);

            su_i = __dp4a(u0.x, x0.x, su_i); su_i = __dp4a(u0.y, x0.y, su_i);
            su_i = __dp4a(u0.z, x0.z, su_i); su_i = __dp4a(u0.w, x0.w, su_i);
            su_i = __dp4a(u1.x, x1.x, su_i); su_i = __dp4a(u1.y, x1.y, su_i);
            su_i = __dp4a(u1.z, x1.z, su_i); su_i = __dp4a(u1.w, x1.w, su_i);
            float xs = xsc[gi];
            ag[b] = fmaf((float)sg_i, xs, ag[b]);
            au[b] = fmaf((float)su_i, xs, au[b]);
        }
    }
    float s_g = __half2float(sg[row]);
    float s_u = __half2float(su[row]);
    #pragma unroll
    for (int b = 0; b < NB; b++) {
        float vg = warp_reduce_sum(ag[b]);
        float vu = warp_reduce_sum(au[b]);
        if (lane == 0) h[(size_t)b * M + row] = silu_f(vg * s_g) * (vu * s_u);
    }
}

static inline void launch_int8_swiglu_dp4a_b(
    int B, const int8_t *Wg, const __half *sg, const int8_t *Wu, const __half *su,
    const ActQ8Gpu &xq, float *h, int M, int K, cudaStream_t cs
) {
    int grid = (M + 1) / 2;
    if (B == 1) int8_swiglu_dp4a_batch_kernel<1><<<grid, 64, 0, cs>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
    else if (B == 2) int8_swiglu_dp4a_batch_kernel<2><<<grid, 64, 0, cs>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
    else if (B == 3) int8_swiglu_dp4a_batch_kernel<3><<<grid, 64, 0, cs>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
    else int8_swiglu_dp4a_batch_kernel<4><<<grid, 64, 0, cs>>>(Wg, sg, Wu, su, xq.q, xq.sc, h, M, K);
}

// ============================================================================
// INT4-g32 MoE Kernels (for Qwen4 MTP-2 VRAM slots!)
// ============================================================================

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

// Batched argmax: Grid=(B), Block=256, optional short_ids mapping
__global__ void argmax_batch_mapped_kernel(
    const float *__restrict__ logits, int V, const int *__restrict__ short_ids, int *__restrict__ out_idx
) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float *lb = logits + (size_t)b * V;
    float bv = -1e30f;
    int bi = 0;
    for (int i = tid; i < V; i += 256) {
        float v = lb[i];
        if (v > bv) { bv = v; bi = i; }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && s_val[tid + st] > s_val[tid]) {
            s_val[tid] = s_val[tid + st];
            s_idx[tid] = s_idx[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        int raw = s_idx[0];
        out_idx[b] = short_ids ? short_ids[raw] : raw;
    }
}

// Fast GPU cross-entropy NLL per batch item (copies only B floats instead of B*V logits!)
// Grid=(B), Block=256
__global__ void nll_from_logits_batch_kernel(
    const float *__restrict__ logits, int V, const int *__restrict__ targets, float *__restrict__ out_nll
) {
    __shared__ float s_buf[256];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float *lb = logits + (size_t)b * V;

    float mx = -1e30f;
    for (int i = tid; i < V; i += 256) {
        float v = lb[i];
        if (v > mx) mx = v;
    }
    s_buf[tid] = mx;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && s_buf[tid + st] > s_buf[tid]) s_buf[tid] = s_buf[tid + st];
        __syncthreads();
    }
    float max_v = s_buf[0];
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < V; i += 256) {
        sum += __expf(lb[i] - max_v);
    }
    s_buf[tid] = sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_buf[tid] += s_buf[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        int tgt = targets[b];
        float lse = max_v + logf(fmaxf(s_buf[0], 1e-30f));
        out_nll[b] = lse - lb[tgt];
    }
}
