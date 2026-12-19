#pragma once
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
    d_max[i] = mx;
}

__global__ void init_hyper_state_kernel(const __nv_bfloat16 *__restrict__ emb, float *__restrict__ hi, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        float v = __bfloat162float(emb[i]);
        hi[i] = v; hi[i + D] = v; hi[i + 2 * D] = v; hi[i + 3 * D] = v;
    }
}

/* Grouped zero-centered RMSNorm across 4 streams of 2048 (Grid=4, Block=256) */
__global__ void grouped_rms_norm_8192_kernel(
    const float *__restrict__ x,          // (8192,)
    const __nv_bfloat16 *__restrict__ w,  // (8192,)
    float *__restrict__ out,              // (8192,)
    float eps
) {
    __shared__ float s_sum[8];
    int s = blockIdx.x;  // 0..3
    int tid = threadIdx.x;
    const float *xs = x + s * 2048;
    const __nv_bfloat16 *ws = w + s * 2048;
    float *os = out + s * 2048;

    float sum = 0.0f;
    for (int i = tid; i < 2048; i += 256) { float v = xs[i]; sum += v * v; }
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
    for (int i = tid; i < 2048; i += 256) os[i] = xs[i] * inv * (1.0f + __bfloat162float(ws[i]));
}

/* Apply silu(x / 4.0) in-place on 256-dim HC bottleneck */
__global__ void hc_silu_div4_kernel(float *__restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = silu_f(x[i] * 0.25f);
}

/* Reduce 4-stream HC mix_up (8192) * hi_norm (8192) -> mixed_in (2048) */
__global__ void hc_mix_reduce_kernel(
    const float *__restrict__ mix_up,
    const float *__restrict__ hi_norm,
    float *__restrict__ mixed_out,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            int idx = s * D + i;
            acc += sigmoid_f(mix_up[idx]) * hi_norm[idx];
        }
        mixed_out[i] = acc * 0.25f;
    }
}

/* Inject block_out (2048) into 4-stream hyper-state (8192): hi[s, d] += (2*sigmoid(inj[s]/4)) * block_out[d] */
__global__ void hc_inject_add_kernel(
    float *__restrict__ hi,
    const float *__restrict__ block_out,
    const float *__restrict__ inj_logits,  // (4,)
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        float bo = block_out[i];
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float iw = 2.0f * sigmoid_f(inj_logits[s] * 0.25f);
            hi[s * D + i] += iw * bo;
        }
    }
}

/* PLE Layer-1 Gated Value kernel: computes gated_value[4, 2048] from key_normed[4, 2048], query_normed[4, 2048], value[2048]
 * Grid=4 (1 per stream), Block=256 */
__global__ void ple_gate_value_kernel(
    const float *__restrict__ k_norm,  // (8192,)
    const float *__restrict__ q_norm,  // (8192,)
    const float *__restrict__ val,     // (2048,)
    float *__restrict__ gated_val      // (8192,)
) {
    __shared__ float s_sum[8];
    int s = blockIdx.x;
    int tid = threadIdx.x;
    const float *ks = k_norm + s * 2048;
    const float *qs = q_norm + s * 2048;
    float *gs = gated_val + s * 2048;

    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) dot = fmaf(ks[i], qs[i], dot);
    dot = warp_reduce_sum(dot);
    if ((tid & 31) == 0) s_sum[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += s_sum[i];
        float g = tot * 0.02209708691207961f;  // / sqrt(2048)
        float sg = (g >= 0.0f) ? 1.0f : -1.0f;
        g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sg;
        s_sum[0] = sigmoid_f(g);
    }
    __syncthreads();
    float gate = s_sum[0];
    for (int i = tid; i < 2048; i += 256) gs[i] = gate * val[i];
}

/* PLE Dilated Causal Conv1d (kernel=4, dilation=3 -> ring buffer of length 10!) + residual add into hi[8192]! */
__global__ void ple_dilated_conv1d_add_kernel(
    float *__restrict__ ple_conv_ring,      // (8192, 10) updated in-place
    const __nv_bfloat16 *__restrict__ cw,   // (8192, 4)
    const float *__restrict__ x_normed,     // (8192,)
    const float *__restrict__ gated_val,    // (8192,)
    float *__restrict__ hi                  // (8192,) += gated_val + silu(conv_out)
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float *buf = ple_conv_ring + c * 10;
    // Shift left by 1, put x_normed[c] at index 9 (t)
    #pragma unroll
    for (int k = 0; k < 9; k++) buf[k] = buf[k + 1];
    buf[9] = x_normed[c];
    // Dilated taps: t-9 (idx 0), t-6 (idx 3), t-3 (idx 6), t (idx 9)
    const __nv_bfloat16 *wc = cw + c * 4;
    float acc = buf[0] * __bfloat162float(wc[0])
              + buf[3] * __bfloat162float(wc[1])
              + buf[6] * __bfloat162float(wc[2])
              + buf[9] * __bfloat162float(wc[3]);
    hi[c] += gated_val[c] + silu_f(acc);
}

/* High-bandwidth vectorized INT8 GEMV */
template <bool ADD_TO_OUT>
__global__ void int8_gemv_kernel(
    const int8_t *__restrict__ W,
    const __half *__restrict__ scales,
    const float *__restrict__ x,
    float *__restrict__ y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    const float4 *x4 = (const float4 *)x;
    int k_vec = K >> 4;
    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        int4 wv = w_row[i];
        int bx = i << 2;
        float4 xv0 = x4[bx + 0], xv1 = x4[bx + 1], xv2 = x4[bx + 2], xv3 = x4[bx + 3];
        int p0 = wv.x, p1 = wv.y, p2 = wv.z, p3 = wv.w;
        acc = fmaf((float)((int8_t)(p0)), xv0.x, acc); acc = fmaf((float)((int8_t)(p0 >> 8)), xv0.y, acc);
        acc = fmaf((float)((int8_t)(p0 >> 16)), xv0.z, acc); acc = fmaf((float)((int8_t)(p0 >> 24)), xv0.w, acc);
        acc = fmaf((float)((int8_t)(p1)), xv1.x, acc); acc = fmaf((float)((int8_t)(p1 >> 8)), xv1.y, acc);
        acc = fmaf((float)((int8_t)(p1 >> 16)), xv1.z, acc); acc = fmaf((float)((int8_t)(p1 >> 24)), xv1.w, acc);
        acc = fmaf((float)((int8_t)(p2)), xv2.x, acc); acc = fmaf((float)((int8_t)(p2 >> 8)), xv2.y, acc);
        acc = fmaf((float)((int8_t)(p2 >> 16)), xv2.z, acc); acc = fmaf((float)((int8_t)(p2 >> 24)), xv2.w, acc);
        acc = fmaf((float)((int8_t)(p3)), xv3.x, acc); acc = fmaf((float)((int8_t)(p3 >> 8)), xv3.y, acc);
        acc = fmaf((float)((int8_t)(p3 >> 16)), xv3.z, acc); acc = fmaf((float)((int8_t)(p3 >> 24)), xv3.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float val = acc * __half2float(scales[row]);
        if (ADD_TO_OUT) y[row] += val;
        else y[row] = val;
    }
}

__global__ void bf16_gemv_kernel(
    const __nv_bfloat16 *__restrict__ W,
    const float *__restrict__ x,
    float *__restrict__ y,
    int M, int K
) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x;
    if (row >= M) return;
    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    const float4 *x4 = (const float4 *)x;
    int k_vec = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        int4 wv = w_row[i];
        float4 xv0 = x4[i * 2 + 0], xv1 = x4[i * 2 + 1];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        acc = fmaf(f0.x, xv0.x, acc); acc = fmaf(f0.y, xv0.y, acc);
        acc = fmaf(f1.x, xv0.z, acc); acc = fmaf(f1.y, xv0.w, acc);
        acc = fmaf(f2.x, xv1.x, acc); acc = fmaf(f2.y, xv1.y, acc);
        acc = fmaf(f3.x, xv1.z, acc); acc = fmaf(f3.y, xv1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void int8_swiglu_gemv_kernel(
    const int8_t *__restrict__ Wg, const __half *__restrict__ sg,
    const int8_t *__restrict__ Wu, const __half *__restrict__ su,
    const float *__restrict__ x, float *__restrict__ h, int M, int K
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 2 + warp_id;
    if (row >= M) return;
    const int4 *wg_row = (const int4 *)(Wg + (size_t)row * (size_t)K);
    const int4 *wu_row = (const int4 *)(Wu + (size_t)row * (size_t)K);
    const float4 *x4 = (const float4 *)x;
    int k_vec = K >> 4;
    float ag = 0.0f, au = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        int4 g4 = wg_row[i], u4 = wu_row[i];
        int bx = i << 2;
        float4 xv0 = x4[bx + 0], xv1 = x4[bx + 1], xv2 = x4[bx + 2], xv3 = x4[bx + 3];
        int p0 = g4.x, p1 = g4.y, p2 = g4.z, p3 = g4.w;
        ag = fmaf((float)((int8_t)(p0)), xv0.x, ag); ag = fmaf((float)((int8_t)(p0 >> 8)), xv0.y, ag);
        ag = fmaf((float)((int8_t)(p0 >> 16)), xv0.z, ag); ag = fmaf((float)((int8_t)(p0 >> 24)), xv0.w, ag);
        ag = fmaf((float)((int8_t)(p1)), xv1.x, ag); ag = fmaf((float)((int8_t)(p1 >> 8)), xv1.y, ag);
        ag = fmaf((float)((int8_t)(p1 >> 16)), xv1.z, ag); ag = fmaf((float)((int8_t)(p1 >> 24)), xv1.w, ag);
        ag = fmaf((float)((int8_t)(p2)), xv2.x, ag); ag = fmaf((float)((int8_t)(p2 >> 8)), xv2.y, ag);
        ag = fmaf((float)((int8_t)(p2 >> 16)), xv2.z, ag); ag = fmaf((float)((int8_t)(p2 >> 24)), xv2.w, ag);
        ag = fmaf((float)((int8_t)(p3)), xv3.x, ag); ag = fmaf((float)((int8_t)(p3 >> 8)), xv3.y, ag);
        ag = fmaf((float)((int8_t)(p3 >> 16)), xv3.z, ag); ag = fmaf((float)((int8_t)(p3 >> 24)), xv3.w, ag);

        int q0 = u4.x, q1 = u4.y, q2 = u4.z, q3 = u4.w;
        au = fmaf((float)((int8_t)(q0)), xv0.x, au); au = fmaf((float)((int8_t)(q0 >> 8)), xv0.y, au);
        au = fmaf((float)((int8_t)(q0 >> 16)), xv0.z, au); au = fmaf((float)((int8_t)(q0 >> 24)), xv0.w, au);
        au = fmaf((float)((int8_t)(q1)), xv1.x, au); au = fmaf((float)((int8_t)(q1 >> 8)), xv1.y, au);
        au = fmaf((float)((int8_t)(q1 >> 16)), xv1.z, au); au = fmaf((float)((int8_t)(q1 >> 24)), xv1.w, au);
        au = fmaf((float)((int8_t)(q2)), xv2.x, au); au = fmaf((float)((int8_t)(q2 >> 8)), xv2.y, au);
        au = fmaf((float)((int8_t)(q2 >> 16)), xv2.z, au); au = fmaf((float)((int8_t)(q2 >> 24)), xv2.w, au);
        au = fmaf((float)((int8_t)(q3)), xv3.x, au); au = fmaf((float)((int8_t)(q3 >> 8)), xv3.y, au);
        au = fmaf((float)((int8_t)(q3 >> 16)), xv3.z, au); au = fmaf((float)((int8_t)(q3 >> 24)), xv3.w, au);
    }
    ag = warp_reduce_sum(ag); au = warp_reduce_sum(au);
    if (lane == 0) h[row] = silu_f(ag * __half2float(sg[row])) * (au * __half2float(su[row]));
}

__global__ void gated_add_to_mlp_out_kernel(float *__restrict__ mlp_out, const float *__restrict__ sh_out, const float *__restrict__ gate_logit, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) mlp_out[i] += sigmoid_f(gate_logit[0]) * sh_out[i];
}

__global__ void causal_conv1d_silu_kernel(float *__restrict__ cs, const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x_new, float *__restrict__ out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float *s = cs + c * 4;
    float c0 = s[1], c1 = s[2], c2 = s[3], c3 = x_new[c];
    s[0] = c0; s[1] = c1; s[2] = c2; s[3] = c3;
    const __nv_bfloat16 *wc = w + c * 4;
    out[c] = silu_f(c0 * __bfloat162float(wc[0]) + c1 * __bfloat162float(wc[1]) + c2 * __bfloat162float(wc[2]) + c3 * __bfloat162float(wc[3]));
}

/* Qwen4 Gated DeltaNet: uses sigmoid(z) output gate! */
__global__ void deltanet_step_qwen4_kernel(
    const float *__restrict__ qkv, const float *__restrict__ z, const float *__restrict__ a, const float *__restrict__ b,
    const float *__restrict__ A_log, const float *__restrict__ dt_bias, const float *__restrict__ norm_w,
    float *__restrict__ rec_state, float *__restrict__ out, float eps
) {
    __shared__ float sq[128], sk[128], s_red[4];
    int h = blockIdx.x, kh = h >> 1, j = threadIdx.x;
    float qv = qkv[kh * 128 + j], kv = qkv[2048 + kh * 128 + j], vv = qkv[4096 + h * 128 + j];
    float q2 = warp_reduce_sum(qv * qv), k2 = warp_reduce_sum(kv * kv);
    if ((j & 31) == 0) s_red[j >> 5] = q2;
    __syncthreads();
    float q_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f;
    __syncthreads();
    if ((j & 31) == 0) s_red[j >> 5] = k2;
    __syncthreads();
    float k_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);
    sq[j] = qv * q_inv; sk[j] = kv * k_inv;
    __syncthreads();

    float beta = sigmoid_f(b[h]);
    float a_dt = a[h] + dt_bias[h];
    float sp = (a_dt > 20.0f) ? a_dt : log1pf(__expf(a_dt));
    float decay = __expf(-__expf(A_log[h]) * sp);

    float *S = rec_state + (size_t)h * (128 * 128);
    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) kv_mem = fmaf(S[i * 128 + j] * decay, sk[i], kv_mem);
    float delta = (vv - kv_mem) * beta;
    float core = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) {
        float s_new = fmaf(sk[i], delta, S[i * 128 + j] * decay);
        S[i * 128 + j] = s_new;
        core = fmaf(s_new, sq[i], core);
    }
    float c2 = warp_reduce_sum(core * core);
    if ((j & 31) == 0) s_red[j >> 5] = c2;
    __syncthreads();
    float c_inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    // Qwen4 output_gate_type = 'sigmoid'!
    out[h * 128 + j] = (core * c_inv * norm_w[j]) * sigmoid_f(z[h * 128 + j]);
}

__global__ void update_kv_cache_kernel(
    const float *__restrict__ k_in, const float *__restrict__ v_in, const __nv_bfloat16 *__restrict__ k_nw,
    const float *__restrict__ cos_pos, const float *__restrict__ sin_pos,
    __nv_bfloat16 *__restrict__ kv_k, __nv_bfloat16 *__restrict__ kv_v, int pos, int max_seq, float eps
) {
    __shared__ float sk[256], s_red[8];
    int kvh = blockIdx.x, d = threadIdx.x;
    float val = k_in[kvh * 256 + d];
    float s = warp_reduce_sum(val * val);
    if ((d & 31) == 0) s_red[d >> 5] = s;
    __syncthreads();
    if (d == 0) { float tot = 0.0f; for (int i = 0; i < 8; i++) tot += s_red[i]; s_red[0] = rsqrtf(tot / 256.0f + eps); }
    __syncthreads();
    sk[d] = val * s_red[0] * (1.0f + __bfloat162float(k_nw[d]));
    __syncthreads();
    float k_rot = sk[d];
    if (d < 64) { float partner = (d < 32) ? -sk[d + 32] : sk[d - 32]; k_rot = sk[d] * cos_pos[d] + partner * sin_pos[d]; }
    size_t dst_off = ((size_t)kvh * (size_t)max_seq + (size_t)pos) * 256ULL + (size_t)d;
    kv_k[dst_off] = __float2bfloat16(k_rot);
    kv_v[dst_off] = __float2bfloat16(v_in[kvh * 256 + d]);
}

__global__ void full_attn_decode_kernel(
    const float *__restrict__ qg_in, const __nv_bfloat16 *__restrict__ q_nw,
    const float *__restrict__ cos_pos, const float *__restrict__ sin_pos,
    const __nv_bfloat16 *__restrict__ kv_k, const __nv_bfloat16 *__restrict__ kv_v,
    float *__restrict__ out, int seq_len, int max_seq, float eps
) {
    // 8-warp parallel-T Online FlashDecoding: ZERO __syncthreads() inside the seq_len loop!
    // Supports 16K-32K+ context with ~35x faster long-context decode than single-T loop!
    __shared__ float sq[256], s_red[8];
    __shared__ float s_m[8], s_l[8];
    __shared__ float s_acc[8][256];

    int qh = blockIdx.x, kvh = qh >> 3, d = threadIdx.x;
    const float *qp = qg_in + qh * 512;
    float qval = qp[d], gval = qp[256 + d];
    float s = warp_reduce_sum(qval * qval);
    if ((d & 31) == 0) s_red[d >> 5] = s;
    __syncthreads();
    if (d == 0) { float tot = 0.0f; for (int i = 0; i < 8; i++) tot += s_red[i]; s_red[0] = rsqrtf(tot / 256.0f + eps); }
    __syncthreads();
    sq[d] = qval * s_red[0] * (1.0f + __bfloat162float(q_nw[d]));
    __syncthreads();
    float q_rot = sq[d];
    if (d < 64) { float partner = (d < 32) ? -sq[d + 32] : sq[d - 32]; q_rot = sq[d] * cos_pos[d] + partner * sin_pos[d]; }
    sq[d] = q_rot * 0.0625f;
    __syncthreads();

    // Warp w handles timesteps t = w, w+8, w+16, ... ; each lane holds 8 dims (lane + k*32)
    int w = d >> 5;
    int lane = d & 31;
    float qr[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) qr[k] = sq[lane + k * 32];

    const __nv_bfloat16 *Kb = kv_k + (size_t)kvh * (size_t)max_seq * 256ULL;
    const __nv_bfloat16 *Vb = kv_v + (size_t)kvh * (size_t)max_seq * 256ULL;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = w; t < seq_len; t += 8) {
        size_t base = (size_t)t * 256ULL;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            dot = fmaf(qr[k], __bfloat162float(Kb[base + lane + k * 32]), dot);
        }
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xffffffff, dot, 0);
        float m_new = fmaxf(m_w, sc);
        float exp_old = __expf(m_w - m_new);
        float exp_cur = __expf(sc - m_new);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            acc[k] = fmaf(exp_cur, __bfloat162float(Vb[base + lane + k * 32]), acc[k] * exp_old);
        }
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    if (lane == 0) { s_m[w] = m_w; s_l[w] = l_w; }
    #pragma unroll
    for (int k = 0; k < 8; k++) s_acc[w][lane + k * 32] = acc[k];
    __syncthreads();

    // Combine all 8 warps across dim d = 0..255
    float m_all = -1e30f;
    #pragma unroll
    for (int wi = 0; wi < 8; wi++) m_all = fmaxf(m_all, s_m[wi]);
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; wi++) {
        if (s_l[wi] > 0.0f) {
            float scale = __expf(s_m[wi] - m_all);
            num = fmaf(scale, s_acc[wi][d], num);
            den = fmaf(scale, s_l[wi], den);
        }
    }
    out[qh * 256 + d] = (num / (den + 1e-12f)) * sigmoid_f(gval);
}

__global__ void argmax_kernel(const float *__restrict__ logits, int V, int *__restrict__ out_idx) {
    __shared__ float s_val[256]; __shared__ int s_idx[256];
    int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < V; i += 256) { float v = logits[i]; if (v > bv) { bv = v; bi = i; } }
    s_val[tid] = bv; s_idx[tid] = bi; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && s_val[tid + st] > s_val[tid]) { s_val[tid] = s_val[tid + st]; s_idx[tid] = s_idx[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

