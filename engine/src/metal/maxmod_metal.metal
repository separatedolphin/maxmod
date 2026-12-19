// ============================================================================
// MaxMod-Serve M3: Apple Silicon Metal Compute Shaders
// Zero-Copy Unified Memory (LPDDR5X) for 35B–55B Frontier MoE Models
//   - 2-Plane Progressive INT5 (Plane-A BlockQ4 + Plane-B lo1) MoE GEMV
//   - Plane-A Q4 Direct GPU MoE GEMV (Zero H2D/D2H copy on Unified Memory!)
//   - Per-Row INT8 Dense GEMV & SwiGLU GEMV
//   - Qwen4 4-Stream Hyper-Connections (Grouped RMSNorm, Mix, Inject)
//   - Qwen4 & Qwen3.6 Gated DeltaNet (GDN) Recurrence + Causal Conv1d
//   - Full GQA Attention (RoPE + Q/K Norm + Sigmoid Output Gate)
//   - Qwen4 Layer-1 N-gram PLE Gate + Dilated Causal Conv1d
//   - MEP FP16 Sidecar Predictor
// ============================================================================

#include <metal_stdlib>
using namespace metal;

constant uint PROG_GU_HI4_OFF = 0;
constant uint PROG_DN_HI4_OFF = 1179648;
constant uint PROG_GU_LO1_OFF = 1769472;
constant uint PROG_DN_LO1_OFF = 2031616;

struct BlockQ4 {
    uchar q4[16];
    half  sc;
};

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// ============================================================================
// 1. Progressive INT5 & Plane-A Q4 MoE GEMV (Directly over Unified Memory!)
// ============================================================================

// Gate+Up SwiGLU for 1 expert (M = 512 rows, K = 2048 = 64 groups of 32)
// Grid: (512, 1, 1), ThreadsPerThreadgroup: (32, 1, 1) -> 1 SIMD-group per row
kernel void prog_moe_gate_up_kernel(
    device const uchar*   expert_buf   [[buffer(0)]],
    device const float*   x            [[buffer(1)]],
    device float*         h_out        [[buffer(2)]],
    constant uint&        use_plane_a  [[buffer(3)]],
    uint                  row          [[threadgroup_position_in_grid]],
    uint                  lane         [[thread_index_in_simdgroup]]
) {
    if (row >= 512) return;

    device const BlockQ4* hi4 = reinterpret_cast<device const BlockQ4*>(expert_buf + PROG_GU_HI4_OFF);
    device const uint*    lo1 = reinterpret_cast<device const uint*>(expert_buf + PROG_GU_LO1_OFF);

    uint g_base = row * 64u;
    uint u_base = (row + 512u) * 64u;

    float ag = 0.0f;
    float au = 0.0f;

    // 64 groups of 32 -> 2 iterations per 32-lane SIMD group
    for (uint iter = 0; iter < 2; ++iter) {
        uint grp = lane + iter * 32u;
        uint k0 = grp * 32u;

        BlockQ4 bg = hi4[g_base + grp];
        BlockQ4 bu = hi4[u_base + grp];
        float sg = float(bg.sc);
        float su = float(bu.sc);

        if (use_plane_a != 0u) {
            // Plane-A Q4_hi: w = (2 * hi4 - 14.5) * sc
            float dg = 0.0f, du = 0.0f;
            for (uint j = 0; j < 16; ++j) {
                float x0 = x[k0 + j * 2u];
                float x1 = x[k0 + j * 2u + 1u];
                uchar pg = bg.q4[j];
                uchar pu = bu.q4[j];
                dg = fma(float(pg & 0x0Fu) * 2.0f - 14.5f, x0, dg);
                dg = fma(float(pg >> 4u)   * 2.0f - 14.5f, x1, dg);
                du = fma(float(pu & 0x0Fu) * 2.0f - 14.5f, x0, du);
                du = fma(float(pu >> 4u)   * 2.0f - 14.5f, x1, du);
            }
            ag = fma(dg, sg, ag);
            au = fma(du, su, au);
        } else {
            // Full 2-Plane Progressive INT5: u5 = (hi4 << 1) | lo1_bit, w = (u5 - 15) * sc
            uint lg = lo1[g_base + grp];
            uint lu = lo1[u_base + grp];
            float dg = 0.0f, du = 0.0f;
            for (uint j = 0; j < 16; ++j) {
                uint i0 = j * 2u, i1 = j * 2u + 1u;
                float x0 = x[k0 + i0];
                float x1 = x[k0 + i1];
                uchar pg = bg.q4[j];
                uchar pu = bu.q4[j];
                int qg0 = int(((pg & 0x0Fu) << 1u) | ((lg >> i0) & 1u)) - 15;
                int qg1 = int(((pg >> 4u)   << 1u) | ((lg >> i1) & 1u)) - 15;
                int qu0 = int(((pu & 0x0Fu) << 1u) | ((lu >> i0) & 1u)) - 15;
                int qu1 = int(((pu >> 4u)   << 1u) | ((lu >> i1) & 1u)) - 15;
                dg = fma(float(qg0), x0, dg);
                dg = fma(float(qg1), x1, dg);
                du = fma(float(qu0), x0, du);
                du = fma(float(qu1), x1, du);
            }
            ag = fma(dg, sg, ag);
            au = fma(du, su, au);
        }
    }

    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0) {
        h_out[row] = silu_f(ag) * au;
    }
}

// Down projection for 1 expert (M = 2048 rows, K = 512 = 16 groups of 32)
// Accumulates weighted output into y_out[2048]
kernel void prog_moe_down_accum_kernel(
    device const uchar*   expert_buf   [[buffer(0)]],
    device const float*   h_in         [[buffer(1)]],
    device float*         y_out        [[buffer(2)]],
    constant uint&        use_plane_a  [[buffer(3)]],
    constant float&       weight       [[buffer(4)]],
    uint                  row          [[threadgroup_position_in_grid]],
    uint                  lane         [[thread_index_in_simdgroup]]
) {
    if (row >= 2048) return;
    device const BlockQ4* hi4 = reinterpret_cast<device const BlockQ4*>(expert_buf + PROG_DN_HI4_OFF);
    device const uint*    lo1 = reinterpret_cast<device const uint*>(expert_buf + PROG_DN_LO1_OFF);

    float acc = 0.0f;
    if (lane < 16u) {
        uint idx = row * 16u + lane;
        uint k0 = lane * 32u;
        BlockQ4 bd = hi4[idx];
        float sd = float(bd.sc);
        float d = 0.0f;
        if (use_plane_a != 0u) {
            for (uint j = 0; j < 16; ++j) {
                uchar pd = bd.q4[j];
                d = fma(float(pd & 0x0Fu) * 2.0f - 14.5f, h_in[k0 + j * 2u], d);
                d = fma(float(pd >> 4u)   * 2.0f - 14.5f, h_in[k0 + j * 2u + 1u], d);
            }
        } else {
            uint ld = lo1[idx];
            for (uint j = 0; j < 16; ++j) {
                uint i0 = j * 2u, i1 = j * 2u + 1u;
                uchar pd = bd.q4[j];
                int q0 = int(((pd & 0x0Fu) << 1u) | ((ld >> i0) & 1u)) - 15;
                int q1 = int(((pd >> 4u)   << 1u) | ((ld >> i1) & 1u)) - 15;
                d = fma(float(q0), h_in[k0 + i0], d);
                d = fma(float(q1), h_in[k0 + i1], d);
            }
        }
        acc = d * sd;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y_out[row] += acc * weight;
    }
}

// ============================================================================
// 2. Dense Per-Row INT8 GEMV & BF16 Router GEMV
// ============================================================================

kernel void int8_gemv_metal(
    device const char*    W        [[buffer(0)]],
    device const half*    scales   [[buffer(1)]],
    device const float*   x        [[buffer(2)]],
    device float*         y        [[buffer(3)]],
    constant uint2&       dims     [[buffer(4)]], // x=M, y=K
    uint                  row      [[threadgroup_position_in_grid]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    uint M = dims.x, K = dims.y;
    if (row >= M) return;
    device const char4* w4 = reinterpret_cast<device const char4*>(W + ulong(row) * K);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    uint k4 = K >> 2u;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        char4 wv = w4[i];
        float4 xv = x4[i];
        acc = fma(float(wv.x), xv.x, acc);
        acc = fma(float(wv.y), xv.y, acc);
        acc = fma(float(wv.z), xv.z, acc);
        acc = fma(float(wv.w), xv.w, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc * float(scales[row]);
}

// ============================================================================
// 3. Qwen4 4-Stream Hyper-Connections (Grouped GemmaRMSNorm, Mix, Inject)
// ============================================================================

kernel void grouped_rms_norm_8192_metal(
    device const float*   x        [[buffer(0)]],
    device const bfloat*  w        [[buffer(1)]],
    device float*         out      [[buffer(2)]],
    constant float&       eps      [[buffer(3)]],
    uint                  stream   [[threadgroup_position_in_grid]],
    uint                  tid      [[thread_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    uint base = stream * 2048u;
    float sum = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) {
        float v = x[base + i];
        sum += v * v;
    }
    float wsum = simd_sum(sum);
    if ((tid & 31u) == 0u) s_red[tid >> 5u] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_red[i];
        s_red[0] = rsqrt(tot / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];
    for (uint i = tid; i < 2048u; i += 256u) {
        out[base + i] = x[base + i] * inv * (1.0f + float(w[base + i]));
    }
}

kernel void hc_mix_reduce_metal(
    device const float*   mix_up   [[buffer(0)]],
    device const float*   hi_norm  [[buffer(1)]],
    device float*         out      [[buffer(2)]],
    uint                  i        [[thread_position_in_grid]]
) {
    if (i >= 2048u) return;
    float acc = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        uint idx = s * 2048u + i;
        acc += sigmoid_f(mix_up[idx]) * hi_norm[idx];
    }
    out[i] = acc * 0.25f;
}

kernel void hc_inject_add_metal(
    device float*         hi        [[buffer(0)]],
    device const float*   block_out [[buffer(1)]],
    device const float*   inj       [[buffer(2)]],
    uint                  i         [[thread_position_in_grid]]
) {
    if (i >= 2048u) return;
    float bo = block_out[i];
    for (uint s = 0; s < 4u; ++s) {
        float iw = 2.0f * sigmoid_f(inj[s] * 0.25f);
        hi[s * 2048u + i] += iw * bo;
    }
}

// ============================================================================
// 4. Gated DeltaNet (GDN) Recurrence (Qwen4 Sigmoid / Qwen3.6 SiLU Gate)
// ============================================================================

kernel void deltanet_step_metal(
    device const float*   qkv       [[buffer(0)]],
    device const float*   z         [[buffer(1)]],
    device const float*   a         [[buffer(2)]],
    device const float*   b         [[buffer(3)]],
    device const float*   A_log     [[buffer(4)]],
    device const float*   dt_bias   [[buffer(5)]],
    device const float*   norm_w    [[buffer(6)]],
    device float*         rec_state [[buffer(7)]],
    device float*         out       [[buffer(8)]],
    constant float&       eps       [[buffer(9)]],
    constant uint&        use_sigmoid_gate [[buffer(10)]],
    uint                  h         [[threadgroup_position_in_grid]],
    uint                  j         [[thread_index_in_threadgroup]]
) {
    threadgroup float sq[128], sk[128], s_red[4];
    uint kh = h >> 1u;
    float qv = qkv[kh * 128u + j];
    float kv = qkv[2048u + kh * 128u + j];
    float vv = qkv[4096u + h * 128u + j];

    float q2 = simd_sum(qv * qv);
    float k2 = simd_sum(kv * kv);
    if ((j & 31u) == 0u) s_red[j >> 5u] = q2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_inv = rsqrt(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((j & 31u) == 0u) s_red[j >> 5u] = k2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k_inv = rsqrt(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);
    sq[j] = qv * q_inv;
    sk[j] = kv * k_inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float beta = sigmoid_f(b[h]);
    float a_dt = a[h] + dt_bias[h];
    float sp = (a_dt > 20.0f) ? a_dt : log(1.0f + exp(a_dt));
    float decay = exp(-exp(A_log[h]) * sp);

    device float* S = rec_state + ulong(h) * (128u * 128u);
    float kv_mem = 0.0f;
    for (uint i = 0; i < 128u; ++i) kv_mem = fma(S[i * 128u + j] * decay, sk[i], kv_mem);
    float delta = (vv - kv_mem) * beta;

    float core = 0.0f;
    for (uint i = 0; i < 128u; ++i) {
        float s_new = fma(sk[i], delta, S[i * 128u + j] * decay);
        S[i * 128u + j] = s_new;
        core = fma(s_new, sq[i], core);
    }

    float c2 = simd_sum(core * core);
    if ((j & 31u) == 0u) s_red[j >> 5u] = c2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c_inv = rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    float zv = z[h * 128u + j];
    float gate = (use_sigmoid_gate != 0u) ? sigmoid_f(zv) : silu_f(zv);
    out[h * 128u + j] = (core * c_inv * norm_w[j]) * gate;
}

// ============================================================================
// 5. Full GQA Attention (Online Softmax + RoPE + Q/K Norm + Sigmoid Gate)
// ============================================================================

kernel void full_attn_decode_metal(
    device const float*   qg_in     [[buffer(0)]],
    device const bfloat*  q_nw      [[buffer(1)]],
    device const float*   cos_pos   [[buffer(2)]],
    device const float*   sin_pos   [[buffer(3)]],
    device const bfloat*  kv_k      [[buffer(4)]],
    device const bfloat*  kv_v      [[buffer(5)]],
    device float*         out       [[buffer(6)]],
    constant uint2&       seq_info  [[buffer(7)]], // x=seq_len, y=max_seq
    constant float&       eps       [[buffer(8)]],
    uint                  qh        [[threadgroup_position_in_grid]],
    uint                  d         [[thread_index_in_threadgroup]]
) {
    threadgroup float sq[256], s_red[8], s_m[8], s_l[8], s_acc[8][256];
    uint kvh = qh >> 3u;
    uint seq_len = seq_info.x, max_seq = seq_info.y;

    float qval = qg_in[qh * 512u + d];
    float gval = qg_in[qh * 512u + 256u + d];
    float q2 = simd_sum(qval * qval);
    if ((d & 31u) == 0u) s_red[d >> 5u] = q2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_red[i];
        s_red[0] = rsqrt(tot / 256.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq[d] = qval * s_red[0] * (1.0f + float(q_nw[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_rot = sq[d];
    if (d < 64u) {
        float partner = (d < 32u) ? -sq[d + 32u] : sq[d - 32u];
        q_rot = sq[d] * cos_pos[d] + partner * sin_pos[d];
    }
    sq[d] = q_rot * 0.0625f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint w = d >> 5u;
    uint lane = d & 31u;
    float qr[8];
    for (uint k = 0; k < 8u; ++k) qr[k] = sq[lane + k * 32u];

    device const bfloat* Kb = kv_k + ulong(kvh) * ulong(max_seq) * 256ul;
    device const bfloat* Vb = kv_v + ulong(kvh) * ulong(max_seq) * 256ul;

    float m_w = -1e30f, l_w = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint t = w; t < seq_len; t += 8u) {
        ulong base = ulong(t) * 256ul;
        float dot = 0.0f;
        for (uint k = 0; k < 8u; ++k) dot = fma(qr[k], float(Kb[base + lane + k * 32u]), dot);
        float sc = simd_sum(dot);
        float m_new = max(m_w, sc);
        float exp_old = exp(m_w - m_new);
        float exp_cur = exp(sc - m_new);
        for (uint k = 0; k < 8u; ++k) acc[k] = fma(exp_cur, float(Vb[base + lane + k * 32u]), acc[k] * exp_old);
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    if (lane == 0u) { s_m[w] = m_w; s_l[w] = l_w; }
    for (uint k = 0; k < 8u; ++k) s_acc[w][lane + k * 32u] = acc[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_all = -1e30f;
    for (uint wi = 0; wi < 8u; ++wi) m_all = max(m_all, s_m[wi]);
    float num = 0.0f, den = 0.0f;
    for (uint wi = 0; wi < 8u; ++wi) {
        if (s_l[wi] > 0.0f) {
            float sc = exp(s_m[wi] - m_all);
            num = fma(sc, s_acc[wi][d], num);
            den = fma(sc, s_l[wi], den);
        }
    }
    out[qh * 256u + d] = (num / (den + 1e-12f)) * sigmoid_f(gval);
}

// ============================================================================
// 6. Qwen4 Layer-1 PLE Dilated Causal Conv1d + MEP FP16 Predictor
// ============================================================================

kernel void ple_dilated_conv1d_add_metal(
    device float*         ple_conv_ring [[buffer(0)]],
    device const bfloat*  cw            [[buffer(1)]],
    device const float*   x_normed      [[buffer(2)]],
    device const float*   gated_val     [[buffer(3)]],
    device float*         hi            [[buffer(4)]],
    uint                  c             [[thread_position_in_grid]]
) {
    if (c >= 8192u) return;
    device float* buf = ple_conv_ring + c * 10u;
    for (uint k = 0; k < 9u; ++k) buf[k] = buf[k + 1u];
    buf[9] = x_normed[c];
    device const bfloat* wc = cw + c * 4u;
    float acc = buf[0] * float(wc[0]) + buf[3] * float(wc[1]) + buf[6] * float(wc[2]) + buf[9] * float(wc[3]);
    hi[c] += gated_val[c] + silu_f(acc);
}

kernel void mep_linear_f16_metal(
    device const float*   x        [[buffer(0)]],
    device const half*    w        [[buffer(1)]],
    device const half*    b        [[buffer(2)]],
    device float*         out      [[buffer(3)]],
    constant uint3&       params   [[buffer(4)]], // x=R, y=K, z=mode(0=lin,1=silu,2=res_add)
    uint                  r        [[threadgroup_position_in_grid]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    uint R = params.x, K = params.y, mode = params.z;
    if (r >= R) return;
    device const half* rw = w + ulong(r) * K;
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32u) acc = fma(float(rw[k]), x[k], acc);
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = acc + float(b[r]);
        if (mode == 1u) out[r] = silu_f(v);
        else if (mode == 2u) out[r] += v;
        else out[r] = v;
    }
}
