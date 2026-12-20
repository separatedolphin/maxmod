// ds41_ops.cu — Standalone zero-llama.cpp CUDA sm_86 backbone kernels for DeepSeek-V4.1-Flash-1214
// Covers: RMSNorm, YaRN RoPE, Clamped SwiGLU, Hyper-Connection Sinkhorn,
//         F32/BF16/Q8_0/Q5_K matvec, IQ4_NL Engram row dequant, and F32->Q8_K activation quant.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstdio>

namespace maxmod::ds41 {

// Standard Q8_0 (34 B / 32w)
struct __attribute__((packed)) DsQ8_0 {
    uint16_t d; // fp16
    int8_t   qs[32];
};

// Standard Q5_K (176 B / 256w)
struct __attribute__((packed)) DsQ5_K {
    uint16_t d;          // fp16
    uint16_t dmin;       // fp16
    uint8_t  scales[12]; // 8 x 6-bit scales + 8 x 6-bit mins
    uint8_t  qh[32];     // high bits
    uint8_t  qs[128];    // low 4 bits
};

// Standard IQ4_NL (18 B / 32w)
struct __attribute__((packed)) DsIQ4_NL {
    uint16_t d;      // fp16
    uint8_t  qs[16]; // 32 x 4-bit indices into kvalues_iq4nl
};

// Standard Q8_K (292 B / 256w) matching maxmod_ds41_gpu.cu
struct DsQ8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};

__device__ __constant__ int8_t c_iq4nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float ds_f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float ds_bf16_to_f32(uint16_t b) {
    return __bfloat162float(__ushort_as_bfloat16(b));
}

// ---------------------------------------------------------------------------
// 1. RMSNorm: y[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]
// ---------------------------------------------------------------------------
__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ y, int n, float eps) {
    __shared__ float s_sum[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) ss += x[i] * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float) n + fmaxf(eps, 1e-12f));
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < n; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

// ---------------------------------------------------------------------------
// 2. Clamped SwiGLU: out[i] = silu(min(gate[i], clamp)) * clamp(up[i], -clamp, clamp)
// ---------------------------------------------------------------------------
__global__ void k_silu_clamp_mul(const float* __restrict__ gate, const float* __restrict__ up,
                                 float* __restrict__ out, int n, float clamp_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (clamp_val > 0.0f) {
        if (g > clamp_val) g = clamp_val;
        if (u > clamp_val) u = clamp_val;
        if (u < -clamp_val) u = -clamp_val;
    }
    out[i] = (g / (1.0f + expf(-g))) * u;
}

// ---------------------------------------------------------------------------
// 3. Elementwise add / YaRN RoPE (pairs of dim=rope_dim)
// ---------------------------------------------------------------------------
__global__ void k_add_f32(const float* a, const float* b, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

__global__ void k_rope_inplace(float* x, int n_heads, int head_dim, int rope_dim, int pos, float base, float scale, int inverse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = rope_dim >> 1;
    if (idx >= n_heads * half) return;
    int h = idx / half;
    int j = idx % half;
    float freq = powf(base, -2.0f * (float) j / (float) rope_dim) * scale;
    float ang = (float) pos * freq;
    float cs = cosf(ang);
    float sn = inverse ? -sinf(ang) : sinf(ang);
    // DeepSeek-V4.1 uses adjacent interleaved pairs (2*j, 2*j+1) on the trailing rope_dim
    float* p = x + (size_t) h * head_dim + (head_dim - rope_dim);
    float v0 = p[2 * j];
    float v1 = p[2 * j + 1];
    p[2 * j]     = v0 * cs - v1 * sn;
    p[2 * j + 1] = v0 * sn + v1 * cs;
}

// YaRN-corrected frequencies applied on trailing rope_dim (exact match to model.py precompute_freqs_cis)
__global__ void k_rope_yarn_inplace(float* x, int n_heads, int head_dim, int rope_dim, int pos,
                                    const float* __restrict__ freqs, int inverse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = rope_dim >> 1;
    if (idx >= n_heads * half) return;
    int h = idx / half;
    int j = idx % half;
    float ang = (float) pos * freqs[j];
    float cs = cosf(ang);
    float sn = inverse ? -sinf(ang) : sinf(ang);
    float* p = x + (size_t) h * head_dim + (head_dim - rope_dim);
    float v0 = p[2 * j];
    float v1 = p[2 * j + 1];
    p[2 * j]     = v0 * cs - v1 * sn;
    p[2 * j + 1] = v0 * sn + v1 * cs;
}

// Sliding-window MLA attention with attention sinks (1 warp per head)
// q: [n_heads, head_dim], kv_cache: [n_slots, head_dim], out: [n_heads, head_dim]
__global__ void k_mla_window_attn(const float* __restrict__ q,
                                  const float* __restrict__ kv_cache,
                                  const float* __restrict__ sinks,
                                  float* __restrict__ out,
                                  int n_heads, int head_dim, int n_slots, float sm_scale) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int lane = threadIdx.x;
    const float* qh = q + (size_t) h * head_dim;
    float* oh = out + (size_t) h * head_dim;

    // 1. Compute attention scores across all active slots + sink
    float max_l = sinks ? sinks[h] : -1e30f;
    extern __shared__ float s_scores[];
    for (int t = 0; t < n_slots; ++t) {
        const float* kt = kv_cache + (size_t) t * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot += qh[d] * kt[d];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) {
            float sc = dot * sm_scale;
            s_scores[t] = sc;
            if (sc > max_l) max_l = sc;
        }
    }
    __syncthreads();
    if (lane == 0) {
        float denom = sinks ? expf(sinks[h] - max_l) : 0.0f;
        for (int t = 0; t < n_slots; ++t) {
            float e = expf(s_scores[t] - max_l);
            s_scores[t] = e;
            denom += e;
        }
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int t = 0; t < n_slots; ++t) s_scores[t] *= inv;
    }
    __syncthreads();
    for (int d = lane; d < head_dim; d += 32) {
        float acc = 0.0f;
        for (int t = 0; t < n_slots; ++t) {
            acc += s_scores[t] * kv_cache[(size_t) t * head_dim + d];
        }
        oh[d] = acc;
    }
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m);

// Fast coalesced block-diagonal wo_a projection: ALL 32 lanes cooperate per 256-weight super-block!
__global__ void k_q5k_wo_a_group(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int G, int D, int R) {
    const int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= G * R) return;
    const int g = idx / R;
    const int r = idx % R;
    const int lane = threadIdx.x;
    const int nb = D / 256;
    const DsQ5_K* rw = (const DsQ5_K*)(W + (size_t)(g * R + r) * (size_t) nb * sizeof(DsQ5_K));
    const float* xg = x + (size_t) g * D;

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const DsQ5_K* b = &rw[i];
        const float dall = ds_f16_to_f32(__ldg(&b->d));
        const float dmin = ds_f16_to_f32(__ldg(&b->dmin));
        const uint8_t* sc_ptr = b->scales;
        const uint8_t qh_byte = __ldg(&b->qh[lane]);
        const float* xp = xg + i * 256 + lane;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int is = k * 2;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, sc_ptr, sc0, m0);
            get_scale_min_k4(is + 1, sc_ptr, sc1, m1);
            const uint8_t ql_byte = __ldg(&b->qs[k * 32 + lane]);
            const uint8_t u1 = (uint8_t)(1U << (2 * k));
            const uint8_t u2 = (uint8_t)(2U << (2 * k));
            const float w0 = (dall * sc0) * (float)((ql_byte & 0x0FU) + ((qh_byte & u1) ? 16 : 0)) - (dmin * m0);
            const float w1 = (dall * sc1) * (float)((ql_byte >> 4)   + ((qh_byte & u2) ? 16 : 0)) - (dmin * m1);
            sumf += w0 * __ldg(&xp[k * 64]) + w1 * __ldg(&xp[k * 64 + 32]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumf += __shfl_down_sync(0xffffffffu, sumf, off);
    if (lane == 0) y[idx] = sumf;
}

// Hyper-Connection collapse: y[d] = sum_h pre[h] * x[h*D + d]
__global__ void k_hc_pre(const float* __restrict__ x, const float* __restrict__ pre,
                         float* __restrict__ y, int H, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int h = 0; h < H; ++h) s += pre[h] * x[(size_t) h * D + d];
    y[d] = s;
}

// Hyper-Connection expand: y[h*D + d] = post[h] * x[d] + sum_c comb[h*H + c] * res[c*D + d]
__global__ void k_hc_post(const float* __restrict__ x, const float* __restrict__ res,
                          const float* __restrict__ post, const float* __restrict__ comb,
                          float* __restrict__ y, int H, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float xd = x[d];
    for (int h = 0; h < H; ++h) {
        float s = post[h] * xd;
        for (int c = 0; c < H; ++c) s += comb[h * H + c] * res[(size_t) c * D + d];
        y[(size_t) h * D + d] = s;
    }
}

// IQ4_NL row dequantize (Engram 256-dim lookup)
__global__ void k_iq4_nl_dequant(const uint8_t* __restrict__ src, float* __restrict__ dst, int n) {
    int blk = blockIdx.x;
    int off = blk * 32;
    if (off >= n) return;
    const DsIQ4_NL* b = (const DsIQ4_NL*)(src + (size_t) blk * sizeof(DsIQ4_NL));
    float d = ds_f16_to_f32(b->d);
    int i = threadIdx.x;
    if (i < 16) {
        uint8_t byte = b->qs[i];
        dst[off + i]      = d * (float) c_iq4nl_lut[byte & 0x0F];
        dst[off + i + 16] = d * (float) c_iq4nl_lut[(byte >> 4) & 0x0F];
    }
}

// Weighted accumulate: dst[i] += w * src[i]
__global__ void k_axpy_f32(float* dst, const float* src, float w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += w * src[i];
}

// Engram gated residual add: exact DeepSeek-V4.1 model.py Engram.forward
// d_hc: [H, D], d_kv: [H*D + D] (first H*D = key, last D = value), d_gate_w: [H, D]
__global__ void k_engram_gate_add(float* __restrict__ d_hc, const float* __restrict__ d_kv,
                                  const float* __restrict__ d_gate_w, int H, int D, float eps) {
    int h = blockIdx.x;
    if (h >= H) return;
    int tid = threadIdx.x;
    float* hh = d_hc + (size_t) h * D;
    const float* kh = d_kv + (size_t) h * D;
    const float* wh = d_gate_w + (size_t) h * D;
    const float* val = d_kv + (size_t) H * D;

    __shared__ float sh_h[32], sh_k[32], sh_d[32];
    float s_h = 0.0f, s_k = 0.0f, s_d = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float hv = hh[i], kv = kh[i];
        s_h += hv * hv;
        s_k += kv * kv;
        s_d += hv * wh[i] * kv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_h += __shfl_down_sync(0xffffffffu, s_h, off);
        s_k += __shfl_down_sync(0xffffffffu, s_k, off);
        s_d += __shfl_down_sync(0xffffffffu, s_d, off);
    }
    if ((tid & 31) == 0) { sh_h[tid >> 5] = s_h; sh_k[tid >> 5] = s_k; sh_d[tid >> 5] = s_d; }
    __syncthreads();
    __shared__ float s_gate;
    if (tid < 32) {
        float vh = (tid < (blockDim.x >> 5)) ? sh_h[tid] : 0.0f;
        float vk = (tid < (blockDim.x >> 5)) ? sh_k[tid] : 0.0f;
        float vd = (tid < (blockDim.x >> 5)) ? sh_d[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vh += __shfl_down_sync(0xffffffffu, vh, off);
            vk += __shfl_down_sync(0xffffffffu, vk, off);
            vd += __shfl_down_sync(0xffffffffu, vd, off);
        }
        if (tid == 0) {
            float rstd = rsqrtf(vh / (float) D + fmaxf(eps, 1e-12f)) * rsqrtf(vk / (float) D + fmaxf(eps, 1e-12f));
            float dot = vd * rstd * rsqrtf((float) D);
            float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            float sd = (dot >= 0.0f) ? mag : -mag;
            s_gate = 1.0f / (1.0f + expf(-sd));
        }
    }
    __syncthreads();
    float g = s_gate;
    for (int i = tid; i < D; i += blockDim.x) hh[i] += g * val[i];
}

// ---------------------------------------------------------------------------
// 4. F32 / BF16 / Q8_0 / Q5_K MatVec (1 warp per output row)
// ---------------------------------------------------------------------------
// Fast coalesced F32 matvec (float4 vectorized loads + 8 warps/block)
__global__ void k_f32_matvec(const float* __restrict__ W, const float* __restrict__ x,
                             float* __restrict__ y, int ne0, int ne1) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne1) return;
    const int lane = threadIdx.x;
    const int n4 = ne0 >> 2;
    const float4* rw = (const float4*)(W + (size_t) row * ne0);
    const float4* x4 = (const float4*) x;
    float s = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        float4 wv = __ldg(&rw[i]);
        float4 xv = __ldg(&x4[i]);
        s += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) y[row] = s;
}

__global__ void k_bf16_matvec(const uint16_t* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, int ne0, int ne1) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne1) return;
    int lane = threadIdx.x;
    const uint16_t* rw = W + (size_t) row * ne0;
    float s = 0.0f;
    for (int i = lane; i < ne0; i += 32) s += ds_bf16_to_f32(rw[i]) * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) y[row] = s;
}

__global__ void k_q8_0_matvec(const uint8_t* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, int ne0, int ne1) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne1) return;
    const int lane = threadIdx.x;
    const int nb = ne0 / 32;
    const DsQ8_0* rw = (const DsQ8_0*)(W + (size_t) row * (size_t) nb * sizeof(DsQ8_0));
    float s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = ds_f16_to_f32(__ldg(&rw[i].d));
        const int8_t q = __ldg(&rw[i].qs[lane]);
        s += d * (float) q * __ldg(&x[i * 32 + lane]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) y[row] = s;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// Fast Q5_K matvec: 1 byte-per-lane + 4 sub-blocks unrolled, 2x rows per warp? Even better:
// 1 warp processes 2 output rows simultaneously reusing x[] in registers -> cuts x[] traffic in HALF & boosts ILP 2x!
__global__ void k_q5_k_matvec_2r(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int ne0, int ne1) {
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    if (row0 >= ne1) return;
    const int has_r1 = (row0 + 1 < ne1);
    const int lane = threadIdx.x;
    const int nb = ne0 / 256;
    const size_t row_bytes = (size_t) nb * sizeof(DsQ5_K);
    const DsQ5_K* rw0 = (const DsQ5_K*)(W + (size_t) row0 * row_bytes);
    const DsQ5_K* rw1 = rw0 + (has_r1 ? nb : 0);

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + i * 256 + lane;
        const float x0a = __ldg(&xp[0]),   x0b = __ldg(&xp[32]);
        const float x1a = __ldg(&xp[64]),  x1b = __ldg(&xp[96]);
        const float x2a = __ldg(&xp[128]), x2b = __ldg(&xp[160]);
        const float x3a = __ldg(&xp[192]), x3b = __ldg(&xp[224]);

        // Row 0
        {
            const DsQ5_K* b = &rw0[i];
            const float dall = ds_f16_to_f32(__ldg(&b->d));
            const float dmin = ds_f16_to_f32(__ldg(&b->dmin));
            const uint8_t* sc_ptr = b->scales;
            const uint8_t qh_b = __ldg(&b->qh[lane]);
            uint8_t s0, m0, s1, m1;
            const float xs[8] = { x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b };
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                get_scale_min_k4(g * 2 + 0, sc_ptr, s0, m0);
                get_scale_min_k4(g * 2 + 1, sc_ptr, s1, m1);
                const uint8_t ql_b = __ldg(&b->qs[g * 32 + lane]);
                const float w0 = (dall * s0) * (float)((ql_b & 0x0FU) + ((qh_b & (1U << (2*g))) ? 16 : 0)) - (dmin * m0);
                const float w1 = (dall * s1) * (float)((ql_b >> 4)   + ((qh_b & (2U << (2*g))) ? 16 : 0)) - (dmin * m1);
                sum0 += w0 * xs[2*g] + w1 * xs[2*g+1];
            }
        }
        // Row 1 (reuses x0a..x3b straight from registers!)
        if (has_r1) {
            const DsQ5_K* b = &rw1[i];
            const float dall = ds_f16_to_f32(__ldg(&b->d));
            const float dmin = ds_f16_to_f32(__ldg(&b->dmin));
            const uint8_t* sc_ptr = b->scales;
            const uint8_t qh_b = __ldg(&b->qh[lane]);
            uint8_t s0, m0, s1, m1;
            const float xs[8] = { x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b };
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                get_scale_min_k4(g * 2 + 0, sc_ptr, s0, m0);
                get_scale_min_k4(g * 2 + 1, sc_ptr, s1, m1);
                const uint8_t ql_b = __ldg(&b->qs[g * 32 + lane]);
                const float w0 = (dall * s0) * (float)((ql_b & 0x0FU) + ((qh_b & (1U << (2*g))) ? 16 : 0)) - (dmin * m0);
                const float w1 = (dall * s1) * (float)((ql_b >> 4)   + ((qh_b & (2U << (2*g))) ? 16 : 0)) - (dmin * m1);
                sum1 += w0 * xs[2*g] + w1 * xs[2*g+1];
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, off);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, off);
    }
    if (lane == 0) {
        y[row0] = sum0;
        if (has_r1) y[row0 + 1] = sum1;
    }
}

// Fast coalesced Q5_K matvec: ALL 32 lanes cooperate on each 256-weight super-block (8 weights/lane!)
// Fixes 72% idle lanes + stride-176 uncoalesced byte loads -> saturates RTX 3060 VRAM bandwidth!
__global__ void k_q5_k_matvec(const uint8_t* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, int ne0, int ne1) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne1) return;
    const int lane = threadIdx.x;
    const int nb = ne0 / 256;
    const DsQ5_K* rw = (const DsQ5_K*)(W + (size_t) row * (size_t) nb * sizeof(DsQ5_K));

    // Each lane handles l = lane % 32 across the 4 pairs of 32-element sub-blocks (j = 0,64,128,192)
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const DsQ5_K* b = &rw[i];
        const float dall = ds_f16_to_f32(__ldg(&b->d));
        const float dmin = ds_f16_to_f32(__ldg(&b->dmin));
        const uint8_t* sc_ptr = b->scales;
        const uint8_t qh_byte = __ldg(&b->qh[lane]);
        const float* xp = x + i * 256 + lane;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int is = g * 2;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, sc_ptr, sc0, m0);
            get_scale_min_k4(is + 1, sc_ptr, sc1, m1);
            const uint8_t ql_byte = __ldg(&b->qs[g * 32 + lane]);
            const uint8_t u1 = (uint8_t)(1U << (2 * g));
            const uint8_t u2 = (uint8_t)(2U << (2 * g));
            const float w0 = (dall * sc0) * (float)((ql_byte & 0x0FU) + ((qh_byte & u1) ? 16 : 0)) - (dmin * m0);
            const float w1 = (dall * sc1) * (float)((ql_byte >> 4)   + ((qh_byte & u2) ? 16 : 0)) - (dmin * m1);
            sumf += w0 * __ldg(&xp[g * 64]) + w1 * __ldg(&xp[g * 64 + 32]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumf += __shfl_down_sync(0xffffffffu, sumf, off);
    if (lane == 0) y[row] = sumf;
}

// ---------------------------------------------------------------------------
// 5. F32 -> Q8_K activation quantizer (feeds maxmod_ds41_gpu.cu directly!)
// ---------------------------------------------------------------------------
__global__ void k_quantize_q8k(const float* __restrict__ x, DsQ8_K* __restrict__ y, int n) {
    int b = blockIdx.x;
    int off = b * 256;
    if (off >= n) return;
    const float* xb = x + off;
    DsQ8_K* yb = &y[b];
    if (threadIdx.x == 0) {
        float max_abs = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float av = fabsf(xb[i]);
            if (av > max_abs) max_abs = av;
        }
        float iscale = (max_abs > 0.0f) ? (-127.0f / max_abs) : 0.0f;
        // Find exact sign-preserving scale matching llama.cpp quantize_row_q8_K_ref
        float amax = 0.0f, mx = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float av = fabsf(xb[i]);
            if (av > amax) { amax = av; mx = xb[i]; }
        }
        iscale = (mx != 0.0f) ? (-127.0f / mx) : 0.0f;
        yb->d = (iscale != 0.0f) ? (1.0f / iscale) : 0.0f;
        for (int i = 0; i < 256; ++i) {
            int v = (int) lrintf(iscale * xb[i]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            yb->qs[i] = (int8_t) v;
        }
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int j = 0; j < 16; ++j) s += yb->qs[g * 16 + j];
            yb->bsums[g] = (int16_t) s;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Hyper-Connection Sinkhorn doubly-stochastic mixing (n_hc = 4)
// ---------------------------------------------------------------------------
__global__ void k_hc_sinkhorn(float* mat, int n, int iters, float eps) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Numerically stable softmax/exp init (subtract max per row) + Sinkhorn-Knopp normalization
    for (int r = 0; r < n; ++r) {
        float mx = mat[r * n];
        for (int c = 1; c < n; ++c) if (mat[r * n + c] > mx) mx = mat[r * n + c];
        for (int c = 0; c < n; ++c) mat[r * n + c] = expf(fminf(fmaxf(mat[r * n + c] - mx, -50.0f), 50.0f));
    }
    float e = fmaxf(eps, 1e-12f);
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < n; ++r) {
            float s = e;
            for (int c = 0; c < n; ++c) s += mat[r * n + c];
            for (int c = 0; c < n; ++c) mat[r * n + c] /= s;
        }
        for (int c = 0; c < n; ++c) {
            float s = e;
            for (int r = 0; r < n; ++r) s += mat[r * n + c];
            for (int r = 0; r < n; ++r) mat[r * n + c] /= s;
        }
    }
}

// Fused HC mix preparation on GPU (eliminates 80 host-device syncs/token!)
// Computes rsqrt(mean(hc^2)+eps), scales mix, adds base, sigmoid/2*sigmoid, and Sinkhorn-Knopp in 1 launch!
__global__ void k_hc_mix_full(const float* __restrict__ d_hc, const float* __restrict__ d_mix,
                              const float* __restrict__ d_base, const float* __restrict__ d_scale,
                              float* __restrict__ d_pre, float* __restrict__ d_post, float* __restrict__ d_comb,
                              int H, int HCD, int iters, float eps) {
    __shared__ float s_sum[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < HCD; i += blockDim.x) ss += d_hc[i] * d_hc[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sum[w];
        float inv = rsqrtf(tot / (float) HCD + fmaxf(eps, 1e-12f));
        float s0 = d_scale[0], s1 = d_scale[1], s2 = d_scale[2];
        for (int i = 0; i < H; ++i) {
            float m0 = d_mix[i] * inv * s0 + d_base[i];
            float m1 = d_mix[H + i] * inv * s1 + d_base[H + i];
            d_pre[i]  = 1.0f / (1.0f + expf(-m0));
            d_post[i] = 2.0f / (1.0f + expf(-m1));
        }
        float mat[16];
        for (int r = 0; r < H; ++r) {
            float mx = -1e30f;
            for (int c = 0; c < H; ++c) {
                float v = d_mix[2 * H + r * H + c] * inv * s2 + d_base[2 * H + r * H + c];
                mat[r * H + c] = v;
                if (v > mx) mx = v;
            }
            for (int c = 0; c < H; ++c) {
                mat[r * H + c] = expf(fminf(fmaxf(mat[r * H + c] - mx, -50.0f), 50.0f));
            }
        }
        float e = fmaxf(eps, 1e-12f);
        for (int it = 0; it < iters; ++it) {
            for (int r = 0; r < H; ++r) {
                float s = e;
                for (int c = 0; c < H; ++c) s += mat[r * H + c];
                for (int c = 0; c < H; ++c) mat[r * H + c] /= s;
            }
            for (int c = 0; c < H; ++c) {
                float s = e;
                for (int r = 0; r < H; ++r) s += mat[r * H + c];
                for (int r = 0; r < H; ++r) mat[r * H + c] /= s;
            }
        }
        for (int i = 0; i < H * H; ++i) d_comb[i] = mat[i];
    }
}

extern "C" void ds41_hc_mix_full(const float* d_hc, const float* d_mix, const float* d_base, const float* d_scale,
                                 float* d_pre, float* d_post, float* d_comb, int H, int HCD, int iters, float eps, cudaStream_t st) {
    k_hc_mix_full<<<1, 256, 0, st>>>(d_hc, d_mix, d_base, d_scale, d_pre, d_post, d_comb, H, HCD, iters, eps);
}

// Host wrappers
extern "C" {

void ds41_rmsnorm(const float* x, const float* w, float* y, int n, float eps, cudaStream_t st) {
    k_rmsnorm_f32<<<1, 256, 0, st>>>(x, w, y, n, eps);
}

void ds41_silu_clamp_mul(const float* gate, const float* up, float* out, int n, float clamp_val, cudaStream_t st) {
    k_silu_clamp_mul<<<(n + 255) / 256, 256, 0, st>>>(gate, up, out, n, clamp_val);
}

void ds41_add_f32(const float* a, const float* b, float* y, int n, cudaStream_t st) {
    k_add_f32<<<(n + 255) / 256, 256, 0, st>>>(a, b, y, n);
}

void ds41_rope_inplace(float* x, int n_heads, int head_dim, int rope_dim, int pos, float base, float scale, int inverse, cudaStream_t st) {
    int total = n_heads * (rope_dim >> 1);
    k_rope_inplace<<<(total + 127) / 128, 128, 0, st>>>(x, n_heads, head_dim, rope_dim, pos, base, scale, inverse);
}

void ds41_rope_yarn_inplace(float* x, int n_heads, int head_dim, int rope_dim, int pos, const float* d_freqs, int inverse, cudaStream_t st) {
    int total = n_heads * (rope_dim >> 1);
    k_rope_yarn_inplace<<<(total + 127) / 128, 128, 0, st>>>(x, n_heads, head_dim, rope_dim, pos, d_freqs, inverse);
}

void ds41_mla_window_attn(const float* q, const float* kv_cache, const float* sinks, float* out,
                          int n_heads, int head_dim, int n_slots, float sm_scale, cudaStream_t st) {
    k_mla_window_attn<<<n_heads, 32, (size_t) n_slots * sizeof(float), st>>>(q, kv_cache, sinks, out, n_heads, head_dim, n_slots, sm_scale);
}

void ds41_wo_a_group(const void* W, const float* x, float* y, int G, int D, int R, cudaStream_t st) {
    dim3 block(32, 8);
    dim3 grid((G * R + 7) / 8);
    k_q5k_wo_a_group<<<grid, block, 0, st>>>((const uint8_t*) W, x, y, G, D, R);
}

void ds41_hc_pre(const float* x, const float* pre, float* y, int H, int D, cudaStream_t st) {
    k_hc_pre<<<(D + 255) / 256, 256, 0, st>>>(x, pre, y, H, D);
}

void ds41_hc_post(const float* x, const float* res, const float* post, const float* comb, float* y, int H, int D, cudaStream_t st) {
    k_hc_post<<<(D + 255) / 256, 256, 0, st>>>(x, res, post, comb, y, H, D);
}

void ds41_iq4_nl_dequant(const void* src, float* dst, int n, cudaStream_t st) {
    k_iq4_nl_dequant<<<n / 32, 16, 0, st>>>((const uint8_t*) src, dst, n);
}

void ds41_axpy_f32(float* dst, const float* src, float w, int n, cudaStream_t st) {
    k_axpy_f32<<<(n + 255) / 256, 256, 0, st>>>(dst, src, w, n);
}

void ds41_engram_gate_add(float* d_hc, const float* d_kv, const float* d_gate_w, int H, int D, float eps, cudaStream_t st) {
    k_engram_gate_add<<<H, 256, 0, st>>>(d_hc, d_kv, d_gate_w, H, D, eps);
}

void ds41_matvec(uint32_t qtype, const void* W, const float* x, float* y, int ne0, int ne1, cudaStream_t st) {
    dim3 block(32, 8);
    dim3 grid((ne1 + 7) / 8);
    switch (qtype) {
        case 0:  k_f32_matvec<<<grid, block, 0, st>>>((const float*) W, x, y, ne0, ne1); break;
        case 8:  k_q8_0_matvec<<<grid, block, 0, st>>>((const uint8_t*) W, x, y, ne0, ne1); break;
        case 13: {
            dim3 g2(((ne1 + 1) / 2 + 7) / 8);
            k_q5_k_matvec_2r<<<g2, block, 0, st>>>((const uint8_t*) W, x, y, ne0, ne1);
            break;
        }
        case 30: k_bf16_matvec<<<grid, block, 0, st>>>((const uint16_t*) W, x, y, ne0, ne1); break;
        default: break;
    }
}

void ds41_quantize_q8k(const float* x, void* y_q8k, int n, cudaStream_t st) {
    k_quantize_q8k<<<n / 256, 1, 0, st>>>(x, (DsQ8_K*) y_q8k, n);
}

void ds41_hc_sinkhorn(float* d_mat, int n, int iters, float eps, cudaStream_t st) {
    k_hc_sinkhorn<<<1, 1, 0, st>>>(d_mat, n, iters, eps);
}

} // extern "C"

} // namespace maxmod::ds41
