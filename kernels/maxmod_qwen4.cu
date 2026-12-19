/*
 * libmaxmod_qwen4.so: Zero-Python Fused CUDA + io_uring Dual-NVMe Decode Engine
 * for Qwen4-35B-A3B (55B Total Params: 34.7B MoE + 20.5B NVMe N-gram PLE Table!).
 *
 * Differences from Qwen3.6 (maxmod_fast.cu):
 *   1. Gated DeltaNet uses sigmoid(z) output gate (not silu(z)).
 *   2. 4-stream Hyper-Connections (hc_count=4, 8192-dim residual stream) around Attention & MoE
 *      + final hyper_connection_mixer (8192 -> 2048) before lm_head.
 *   3. 20.5B-parameter N-gram PLE conditional memory stored as 20.8 GB INT8 across Dual NVMe
 *      (part0 on /, part1 on /nvme2): reads only 16 x 130B = 2.08 KB per token via pread()
 *      and injects at Layer 1 via gated dot-product + dilated causal conv1d (kernel=4, dilation=3).
 *
 * Compile:
 *   /home/ruti/miniconda3/envs/cosmos-predict2/bin/nvcc -ccbin /usr/bin/g++ -O3 -arch=sm_86 \
 *       -shared -Xcompiler -fPIC -lpthread -o libmaxmod_qwen4.so maxmod_qwen4.cu
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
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

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ============================================================================
 * 1. Lock-Free Threaded Linux io_uring + O_DIRECT Dual-NVMe Reader
 * ============================================================================ */
static int io_uring_setup_sys(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static int io_uring_enter_sys(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

typedef struct {
    int tag, layer_idx, top_k;
    int eids[8];
    size_t exp_bytes;
    uint8_t *dst;
} nvme_job_t;

typedef struct {
    int ring_fd;
    unsigned *sq_head, *sq_tail, *sq_ring_mask, *sq_array;
    struct io_uring_sqe *sqes;
    unsigned *cq_head, *cq_tail, *cq_ring_mask;
    struct io_uring_cqe *cqes;
    void *sq_ptr, *cq_ptr;
    size_t sq_sz, cq_sz, sqes_sz;
    int fds[2];
    int pending[64];
    int total_in_flight;
    nvme_job_t jobs[64];
    unsigned job_head, job_tail;
    int tag_ready[64];
    int stop_flag;
    pthread_t worker;
} nvme_ring_t;

static void nvme_ring_drain_worker(nvme_ring_t *r) {
    unsigned cq_head = *r->cq_head;
    unsigned cq_tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
    unsigned cq_mask = *r->cq_ring_mask;
    while (cq_head != cq_tail) {
        struct io_uring_cqe *cqe = &r->cqes[cq_head & cq_mask];
        int t = (int)(cqe->user_data & 63);
        r->pending[t]--;
        r->total_in_flight--;
        if (r->pending[t] == 0) __atomic_store_n(&r->tag_ready[t], 1, __ATOMIC_RELEASE);
        cq_head++;
    }
    __atomic_store_n(r->cq_head, cq_head, __ATOMIC_RELEASE);
}

static void *nvme_worker_main(void *arg) {
    nvme_ring_t *r = (nvme_ring_t *)arg;
    uint64_t last_active = now_ns();
    while (1) {
        int did_work = 0;
        unsigned jh = r->job_head;
        unsigned jt = __atomic_load_n(&r->job_tail, __ATOMIC_ACQUIRE);
        if (jh != jt) {
            unsigned sq_tail = *r->sq_tail;
            unsigned sq_mask = *r->sq_ring_mask;
            unsigned total_sqes = 0;
            while (jh != jt) {
                nvme_job_t *jb = &r->jobs[jh & 63];
                int t = jb->tag & 63;
                for (int i = 0; i < jb->top_k; i++) {
                    int e = jb->eids[i];
                    unsigned idx = sq_tail & sq_mask;
                    struct io_uring_sqe *sqe = &r->sqes[idx];
                    memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode = IORING_OP_READ;
                    sqe->fd = r->fds[e & 1];
                    sqe->addr = (uint64_t)(uintptr_t)(jb->dst + (size_t)i * jb->exp_bytes);
                    sqe->len = (unsigned)jb->exp_bytes;
                    sqe->off = ((uint64_t)jb->layer_idx * 128ULL + (uint64_t)(e >> 1)) * (uint64_t)jb->exp_bytes;
                    sqe->user_data = (uint64_t)t;
                    r->sq_array[idx] = idx;
                    sq_tail++;
                    r->pending[t]++;
                    r->total_in_flight++;
                    total_sqes++;
                }
                jh++;
            }
            r->job_head = jh;
            __atomic_store_n(r->sq_tail, sq_tail, __ATOMIC_RELEASE);
            io_uring_enter_sys(r->ring_fd, total_sqes, 0, 0);
            did_work = 1;
        }
        if (r->total_in_flight > 0) {
            int before = r->total_in_flight;
            nvme_ring_drain_worker(r);
            if (r->total_in_flight != before) did_work = 1;
        }
        if (did_work) {
            last_active = now_ns();
        } else {
            if (__atomic_load_n(&r->stop_flag, __ATOMIC_ACQUIRE) && r->total_in_flight == 0 && r->job_head == __atomic_load_n(&r->job_tail, __ATOMIC_ACQUIRE)) break;
            if (r->total_in_flight == 0 && (now_ns() - last_active) > 2000000ULL) usleep(200);
            else {
                #if defined(__x86_64__)
                __builtin_ia32_pause();
                #endif
            }
        }
    }
    return NULL;
}

static int nvme_ring_open(nvme_ring_t *r, const char *p0, const char *p1) {
    memset(r, 0, sizeof(*r));
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    r->ring_fd = io_uring_setup_sys(256, &p);
    if (r->ring_fd < 0) { perror("io_uring_setup"); return -1; }
    r->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    r->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    r->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sq_ptr = mmap(0, r->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->ring_fd, IORING_OFF_SQ_RING);
    r->cq_ptr = mmap(0, r->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->ring_fd, IORING_OFF_CQ_RING);
    r->sqes = (struct io_uring_sqe *)mmap(0, r->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->ring_fd, IORING_OFF_SQES);
    r->sq_head = (unsigned *)((char *)r->sq_ptr + p.sq_off.head);
    r->sq_tail = (unsigned *)((char *)r->sq_ptr + p.sq_off.tail);
    r->sq_ring_mask = (unsigned *)((char *)r->sq_ptr + p.sq_off.ring_mask);
    r->sq_array = (unsigned *)((char *)r->sq_ptr + p.sq_off.array);
    r->cq_head = (unsigned *)((char *)r->cq_ptr + p.cq_off.head);
    r->cq_tail = (unsigned *)((char *)r->cq_ptr + p.cq_off.tail);
    r->cq_ring_mask = (unsigned *)((char *)r->cq_ptr + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)((char *)r->cq_ptr + p.cq_off.cqes);
    r->fds[0] = open(p0, O_RDONLY | O_DIRECT);
    r->fds[1] = open(p1, O_RDONLY | O_DIRECT);
    if (r->fds[0] < 0 || r->fds[1] < 0) { perror("open O_DIRECT"); return -1; }
    for (int i = 0; i < 64; i++) r->tag_ready[i] = 1;
    if (pthread_create(&r->worker, NULL, nvme_worker_main, r) != 0) { perror("pthread_create"); return -1; }
    return 0;
}

static inline void nvme_ring_submit(nvme_ring_t *r, int tag, int layer_idx, int top_k, const int *eids, size_t exp_bytes, uint8_t *dst) {
    int t = tag & 63;
    __atomic_store_n(&r->tag_ready[t], 0, __ATOMIC_RELAXED);
    unsigned jt = r->job_tail;
    nvme_job_t *jb = &r->jobs[jt & 63];
    jb->tag = t; jb->layer_idx = layer_idx; jb->top_k = top_k;
    for (int i = 0; i < top_k; i++) jb->eids[i] = eids[i];
    jb->exp_bytes = exp_bytes; jb->dst = dst;
    __atomic_store_n(&r->job_tail, jt + 1, __ATOMIC_RELEASE);
}
static inline int nvme_ring_is_ready(nvme_ring_t *r, int tag) {
    return __atomic_load_n(&r->tag_ready[tag & 63], __ATOMIC_ACQUIRE);
}
static inline void nvme_ring_wait(nvme_ring_t *r, int tag) {
    int t = tag & 63;
    while (!__atomic_load_n(&r->tag_ready[t], __ATOMIC_ACQUIRE)) {
        #if defined(__x86_64__)
        __builtin_ia32_pause();
        #endif
    }
}
static void nvme_ring_close(nvme_ring_t *r) {
    __atomic_store_n(&r->stop_flag, 1, __ATOMIC_RELEASE);
    pthread_join(r->worker, NULL);
    close(r->fds[0]); close(r->fds[1]);
    munmap(r->sqes, r->sqes_sz); munmap(r->cq_ptr, r->cq_sz); munmap(r->sq_ptr, r->sq_sz);
    close(r->ring_fd);
}

/* ============================================================================
 * 2. Fused CUDA Kernels (Qwen4 Hyper-Connections + PLE + Sigmoid DeltaNet + VQ-4D)
 * ============================================================================ */

struct Float8 { float v[8]; };

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o);
    return val;
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

/* Init 4-stream hyper-state [8192] by repeating 1 token embedding [2048] 4x */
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

template <int MODE>
__global__ void fwht_2048_kernel(const float *__restrict__ x, const __half *__restrict__ s2048, float *__restrict__ out) {
    __shared__ float buf[2048];
    int tid = threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int idx = tid + k * 512;
        float v = x[idx];
        if (MODE == 0) v *= __half2float(s2048[idx]);
        buf[idx] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride < 2048; stride <<= 1) {
        int step = stride << 1;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int pair = tid + p * 512;
            int i0 = (pair / stride) * step + (pair % stride);
            int i1 = i0 + stride;
            float a = buf[i0], b = buf[i1];
            buf[i0] = a + b; buf[i1] = a - b;
        }
        __syncthreads();
    }
    const float inv = 0.02209708691207961f;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int idx = tid + k * 512;
        float v = buf[idx] * inv;
        if (MODE == 0) out[idx] = v;
        else out[idx] = v * __half2float(s2048[idx]);
    }
}

__global__ void fwht_512_swiglu_kernel(const float *__restrict__ g_rot, const float *__restrict__ u_rot, const __half *__restrict__ s512, float *__restrict__ h_rot) {
    __shared__ float bg[512], bu[512];
    int e = blockIdx.x, tid = threadIdx.x;
    const float *gr = g_rot + e * 512, *ur = u_rot + e * 512;
    bg[tid] = gr[tid]; bg[tid + 256] = gr[tid + 256];
    bu[tid] = ur[tid]; bu[tid + 256] = ur[tid + 256];
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride < 512; stride <<= 1) {
        int step = stride << 1;
        int i0 = (tid / stride) * step + (tid % stride), i1 = i0 + stride;
        float ga = bg[i0], gb = bg[i1]; bg[i0] = ga + gb; bg[i1] = ga - gb;
        float ua = bu[i0], ub = bu[i1]; bu[i0] = ua + ub; bu[i1] = ua - ub;
        __syncthreads();
    }
    const float inv = 0.04419417382415922f;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int idx = tid + k * 256;
        float s = __half2float(s512[idx]);
        bg[idx] = silu_f(bg[idx] * inv * s) * (bu[idx] * inv * s) * s;
    }
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride < 512; stride <<= 1) {
        int step = stride << 1;
        int i0 = (tid / stride) * step + (tid % stride), i1 = i0 + stride;
        float a = bg[i0], b = bg[i1]; bg[i0] = a + b; bg[i1] = a - b;
        __syncthreads();
    }
    float *hr = h_rot + e * 512;
    hr[tid] = bg[tid] * inv; hr[tid + 256] = bg[tid + 256] * inv;
}

__global__ void vq4d_gate_up_kernel(
    const uint8_t *__restrict__ blobs, const float4 *__restrict__ codebook,
    const float *__restrict__ x_rot, float *__restrict__ g_rot_out, float *__restrict__ u_rot_out,
    int k_active, int expert_bytes
) {
    __shared__ float s_c0[256], s_c1[256], s_c2[256], s_c3[256];
    int tid = threadIdx.x;
    float4 c = codebook[tid];
    s_c0[tid] = c.x; s_c1[tid] = c.y; s_c2[tid] = c.z; s_c3[tid] = c.w;
    __syncthreads();
    int warp_id = tid >> 5, lane = tid & 31, row = blockIdx.x * 8 + warp_id;
    if (row >= 512) return;
    const float4 *x4 = (const float4 *)x_rot;
    int half_grp = lane >> 4;
    float acc_g[8], acc_u[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) { acc_g[e] = 0.0f; acc_u[e] = 0.0f; }
    #pragma unroll
    for (int it = 0; it < 4; it++) {
        int x_base = (it * 32 + lane) * 4;
        float4 x0 = x4[x_base + 0], x1 = x4[x_base + 1], x2 = x4[x_base + 2], x3 = x4[x_base + 3];
        int col_idx = it * 32 + lane, sc_idx = it * 2 + half_grp;
        for (int e = 0; e < k_active; e++) {
            const uint8_t *blob = blobs + (size_t)e * (size_t)expert_bytes;
            uint32_t gp = ((const uint32_t *)(blob + (size_t)row * 512))[col_idx];
            float gsc = __half2float(((const __half *)(blob + 786432) + row * 8)[sc_idx]);
            int g0 = gp & 0xFF, g1 = (gp >> 8) & 0xFF, g2 = (gp >> 16) & 0xFF, g3 = (gp >> 24) & 0xFF;
            float dg = fmaf(s_c0[g0], x0.x, fmaf(s_c1[g0], x0.y, fmaf(s_c2[g0], x0.z, s_c3[g0] * x0.w)))
                     + fmaf(s_c0[g1], x1.x, fmaf(s_c1[g1], x1.y, fmaf(s_c2[g1], x1.z, s_c3[g1] * x1.w)))
                     + fmaf(s_c0[g2], x2.x, fmaf(s_c1[g2], x2.y, fmaf(s_c2[g2], x2.z, s_c3[g2] * x2.w)))
                     + fmaf(s_c0[g3], x3.x, fmaf(s_c1[g3], x3.y, fmaf(s_c2[g3], x3.z, s_c3[g3] * x3.w)));
            acc_g[e] = fmaf(dg, gsc, acc_g[e]);

            uint32_t up = ((const uint32_t *)(blob + 262144 + (size_t)row * 512))[col_idx];
            float usc = __half2float(((const __half *)(blob + 794624) + row * 8)[sc_idx]);
            int u0 = up & 0xFF, u1 = (up >> 8) & 0xFF, u2 = (up >> 16) & 0xFF, u3 = (up >> 24) & 0xFF;
            float du = fmaf(s_c0[u0], x0.x, fmaf(s_c1[u0], x0.y, fmaf(s_c2[u0], x0.z, s_c3[u0] * x0.w)))
                     + fmaf(s_c0[u1], x1.x, fmaf(s_c1[u1], x1.y, fmaf(s_c2[u1], x1.z, s_c3[u1] * x1.w)))
                     + fmaf(s_c0[u2], x2.x, fmaf(s_c1[u2], x2.y, fmaf(s_c2[u2], x2.z, s_c3[u2] * x2.w)))
                     + fmaf(s_c0[u3], x3.x, fmaf(s_c1[u3], x3.y, fmaf(s_c2[u3], x3.z, s_c3[u3] * x3.w)));
            acc_u[e] = fmaf(du, usc, acc_u[e]);
        }
    }
    for (int e = 0; e < k_active; e++) {
        float fg = warp_reduce_sum(acc_g[e]), fu = warp_reduce_sum(acc_u[e]);
        if (lane == 0) { g_rot_out[e * 512 + row] = fg; u_rot_out[e * 512 + row] = fu; }
    }
}

__global__ void vq4d_down_acc_kernel(
    const uint8_t *__restrict__ blobs, const float4 *__restrict__ codebook,
    const float *__restrict__ h_rot, Float8 exp_weights, float *__restrict__ out_rot,
    int k_active, int expert_bytes
) {
    __shared__ float s_c0[256], s_c1[256], s_c2[256], s_c3[256];
    int tid = threadIdx.x;
    float4 c = codebook[tid];
    s_c0[tid] = c.x; s_c1[tid] = c.y; s_c2[tid] = c.z; s_c3[tid] = c.w;
    __syncthreads();
    int warp_id = tid >> 5, lane = tid & 31, row0 = blockIdx.x * 16 + warp_id * 2, row1 = row0 + 1;
    if (row0 >= 2048) return;
    int half_grp = lane >> 4;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (int e = 0; e < k_active; e++) {
        const uint8_t *blob = blobs + (size_t)e * (size_t)expert_bytes;
        const float4 *h4 = (const float4 *)(h_rot + e * 512);
        float ew = exp_weights.v[e];
        int hb = lane * 4;
        float4 x0 = h4[hb + 0], x1 = h4[hb + 1], x2 = h4[hb + 2], x3 = h4[hb + 3];

        uint32_t p0 = ((const uint32_t *)(blob + 524288 + (size_t)row0 * 128))[lane];
        float sc0 = __half2float(((const __half *)(blob + 802816) + row0 * 2)[half_grp]) * ew;
        int a0 = p0 & 0xFF, a1 = (p0 >> 8) & 0xFF, a2 = (p0 >> 16) & 0xFF, a3 = (p0 >> 24) & 0xFF;
        float d0 = fmaf(s_c0[a0], x0.x, fmaf(s_c1[a0], x0.y, fmaf(s_c2[a0], x0.z, s_c3[a0] * x0.w)))
                 + fmaf(s_c0[a1], x1.x, fmaf(s_c1[a1], x1.y, fmaf(s_c2[a1], x1.z, s_c3[a1] * x1.w)))
                 + fmaf(s_c0[a2], x2.x, fmaf(s_c1[a2], x2.y, fmaf(s_c2[a2], x2.z, s_c3[a2] * x2.w)))
                 + fmaf(s_c0[a3], x3.x, fmaf(s_c1[a3], x3.y, fmaf(s_c2[a3], x3.z, s_c3[a3] * x3.w)));
        tot0 = fmaf(d0, sc0, tot0);

        uint32_t p1 = ((const uint32_t *)(blob + 524288 + (size_t)row1 * 128))[lane];
        float sc1 = __half2float(((const __half *)(blob + 802816) + row1 * 2)[half_grp]) * ew;
        int b0 = p1 & 0xFF, b1 = (p1 >> 8) & 0xFF, b2 = (p1 >> 16) & 0xFF, b3 = (p1 >> 24) & 0xFF;
        float d1 = fmaf(s_c0[b0], x0.x, fmaf(s_c1[b0], x0.y, fmaf(s_c2[b0], x0.z, s_c3[b0] * x0.w)))
                 + fmaf(s_c0[b1], x1.x, fmaf(s_c1[b1], x1.y, fmaf(s_c2[b1], x1.z, s_c3[b1] * x1.w)))
                 + fmaf(s_c0[b2], x2.x, fmaf(s_c1[b2], x2.y, fmaf(s_c2[b2], x2.z, s_c3[b2] * x2.w)))
                 + fmaf(s_c0[b3], x3.x, fmaf(s_c1[b3], x3.y, fmaf(s_c2[b3], x3.z, s_c3[b3] * x3.w)));
        tot1 = fmaf(d1, sc1, tot1);
    }
    tot0 = warp_reduce_sum(tot0); tot1 = warp_reduce_sum(tot1);
    if (lane == 0) { out_rot[row0] = tot0; out_rot[row1] = tot1; }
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

/* ============================================================================
 * 3. Qwen4 Engine Struct + Exact 20.5B N-gram PLE NVMe Lookup + Orchestrator
 * ============================================================================ */

typedef struct {
    const __nv_bfloat16 *hc_norm;  // (8192,)
    const int8_t *down_q;          // (256, 8192)
    const __half *down_s;          // (256,)
    const int8_t *up_q;            // (8192, 256)
    const __half *up_s;            // (8192,)
    const __nv_bfloat16 *inj_w;    // (4, 8192) or NULL for final mixer
} hc_ptrs_t;

typedef struct {
    int is_full_attn;
    hc_ptrs_t attn_hc;
    hc_ptrs_t mlp_hc;
    // Linear attn
    const int8_t *la_qkv_q, *la_z_q, *la_out_q;
    const __half *la_qkv_s, *la_z_s, *la_out_s;
    const __nv_bfloat16 *la_a_w, *la_b_w, *la_conv_w;
    const float *la_A_log, *la_dt_bias, *la_norm_w;
    // Full attn
    const int8_t *fa_q_q, *fa_k_q, *fa_v_q, *fa_o_q;
    const __half *fa_q_s, *fa_k_s, *fa_v_s, *fa_o_s;
    const __nv_bfloat16 *fa_q_norm, *fa_k_norm;
    // Shared expert & routers
    const int8_t *sh_g_q, *sh_u_q, *sh_d_q;
    const __half *sh_g_s, *sh_u_s, *sh_d_s;
    const __nv_bfloat16 *sh_gate_w, *router_w, *la_router_w;
    const float4 *codebook_gpu;
    float out_scale;
    int top_k_override;
    const uint8_t *resident_experts_gpu;
    // Caches
    float *conv_state, *rec_state;
    __nv_bfloat16 *kv_k, *kv_v;
} q4_layer_t;

typedef struct {
    int n_layers, D, V, max_seq, pos;
    size_t expert_bytes;
    float eps;

    q4_layer_t layers[48];
    hc_ptrs_t final_mixer;
    const int8_t *lm_head_q;
    const __half *lm_head_s;
    const float4 *codebook_gpu;
    const __half *s512_gpu, *s2048_gpu;
    float *cos_all_gpu, *sin_all_gpu;

    // Layer 1 PLE weights & state
    const int8_t *ple_key_q, *ple_val_q;
    const __half *ple_key_s, *ple_val_s;
    const __nv_bfloat16 *ple_norm_k, *ple_norm_q, *ple_norm_conv, *ple_conv_w;
    float *ple_conv_ring;  // (8192, 10) fp32
    int ple_fds[2];        // dual-NVMe 20.5B INT8 PLE table (shards 0..63 on /, 64..127 on /nvme2)
    int64_t ple_mult[3];
    int64_t ple_offsets[16];
    int64_t ple_vocabs[16];
    int64_t ple_rows_per_shard;
    int64_t ple_eos_id;
    int64_t tok_hist[3];   // [t-2, t-1, t] respecting EOS segment reset
    int seg_len;           // tokens since last EOS

    // Scratchpads
    float *d_hi, *d_hi_norm, *d_hc_mid, *d_hc_up, *d_inj;
    float *d_xn, *d_block_out;
    float *d_qkv, *d_qkv_conv, *d_z, *d_a, *d_b, *d_attn_core;
    float *d_fa_q, *d_fa_k, *d_fa_v;
    float *d_sh_h, *d_sh_out, *d_sh_logit;
    float *d_x_rot, *d_g_rot, *d_u_rot, *d_h_rot, *d_out_rot;
    float *d_ple_emb, *d_ple_k, *d_ple_kn, *d_ple_qn, *d_ple_val, *d_ple_gv, *d_ple_gvn;
    float *d_logits;
    int *d_argmax;

    float *h_rlogits, *h_la_logits, *d_mapped_rlogits, *d_mapped_la_logits;
    float *h_ple_emb;
    int *h_argmax;
    __nv_bfloat16 *h_embed_row, *d_embed_row;

    uint8_t *host_ring[8], *gpu_ring[4];
    cudaStream_t compute_stream, h2d_stream;
    cudaEvent_t h2d_done[4], compute_done[4], router_ready;
    nvme_ring_t nvme;
    int embed_fd;
} q4_engine_t;

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

/* Exact Qwen4 20.5B N-gram PLE lookup off Dual NVMe (reads ONLY 16 x 130B = 2.08 KB/token!) */
static double ple_lookup_token(q4_engine_t *eng, int token_id, int disable_ple) {
    if (disable_ple || eng->ple_fds[0] < 0) {
        memset(eng->h_ple_emb, 0, eng->D * sizeof(float));
        return 0.0;
    }
    uint64_t t0 = now_ns();
    // Update rolling 3-token history respecting EOS boundaries (exact match to eval_qwen4_e2e.py!)
    int64_t prev0 = (eng->seg_len >= 1) ? eng->tok_hist[2] : eng->ple_eos_id;
    int64_t prev1 = (eng->seg_len >= 2) ? eng->tok_hist[1] : eng->ple_eos_id;
    int64_t cur = (int64_t)token_id;
    eng->tok_hist[0] = prev1;
    eng->tok_hist[1] = prev0;
    eng->tok_hist[2] = cur;
    if (cur == eng->ple_eos_id) eng->seg_len = 0;
    else eng->seg_len++;

    int64_t s0 = cur;
    int64_t s1 = prev0;
    int64_t s2 = prev1;

    uint8_t row_buf[130];  // 128 int8 + 2 bytes fp16 scale
    int64_t rps = eng->ple_rows_per_shard;
    int64_t part0_rows = 64LL * rps;

    for (int h = 0; h < 16; h++) {
        int64_t mixed = (h < 8)
            ? ((s0 * eng->ple_mult[0]) ^ (s1 * eng->ple_mult[1]))
            : (((s0 * eng->ple_mult[0]) ^ (s1 * eng->ple_mult[1])) ^ (s2 * eng->ple_mult[2]));
        int64_t vsz = eng->ple_vocabs[h];
        int64_t rem = mixed % vsz;
        if (rem < 0) rem += vsz;  // Python torch.remainder semantics!
        int64_t gid = rem + eng->ple_offsets[h];

        int fd_i = (gid >= part0_rows) ? 1 : 0;
        int64_t local_gid = (fd_i == 1) ? (gid - part0_rows) : gid;
        off_t off = (off_t)local_gid * 130LL;
        if (pread(eng->ple_fds[fd_i], row_buf, 130, off) != 130) {
            memset(row_buf, 0, 130);
        }
        uint16_t sc_bits;
        memcpy(&sc_bits, row_buf + 128, 2);
        float sc = fp16_bits_to_f32(sc_bits);
        const int8_t *q = (const int8_t *)row_buf;
        float *dst = eng->h_ple_emb + h * 128;
        for (int j = 0; j < 128; j++) dst[j] = (float)q[j] * sc;
    }
    return (double)(now_ns() - t0) / 1e6;
}

static void host_topk_softmax(const float *logits, int E, int k_select, int *out_ids, float *out_weights, int normalize_over_k) {
    float max_v = logits[0];
    for (int i = 1; i < E; i++) if (logits[i] > max_v) max_v = logits[i];
    float probs[256], sum = 0.0f;
    for (int i = 0; i < E; i++) { probs[i] = expf(logits[i] - max_v); sum += probs[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < E; i++) probs[i] *= inv;
    int top8_id[8]; float top8_p[8];
    for (int j = 0; j < 8; j++) { top8_id[j] = -1; top8_p[j] = -1.0f; }
    for (int i = 0; i < E; i++) {
        float p = probs[i];
        if (p > top8_p[7]) {
            int pos = 7;
            while (pos > 0 && p > top8_p[pos - 1]) { top8_p[pos] = top8_p[pos - 1]; top8_id[pos] = top8_id[pos - 1]; pos--; }
            top8_p[pos] = p; top8_id[pos] = i;
        }
    }
    float sum8 = 0.0f, sumk = 0.0f;
    for (int j = 0; j < 8; j++) sum8 += top8_p[j];
    for (int j = 0; j < k_select; j++) { out_ids[j] = top8_id[j]; sumk += top8_p[j]; }
    float denom = normalize_over_k ? (sumk + 1e-8f) : (sum8 + 1e-8f);
    for (int j = 0; j < k_select; j++) out_weights[j] = top8_p[j] / denom;
}

static void host_fresh_weights_for_ids(const float *logits, int E, int k_select, const int *eids, float *out_weights, int normalize_over_k) {
    float max_v = logits[0];
    for (int i = 1; i < E; i++) if (logits[i] > max_v) max_v = logits[i];
    float probs[256], sum = 0.0f;
    for (int i = 0; i < E; i++) { probs[i] = expf(logits[i] - max_v); sum += probs[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < E; i++) probs[i] *= inv;
    float top8_p[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    for (int i = 0; i < E; i++) {
        float p = probs[i];
        if (p > top8_p[7]) {
            int pos = 7;
            while (pos > 0 && p > top8_p[pos - 1]) { top8_p[pos] = top8_p[pos - 1]; pos--; }
            top8_p[pos] = p;
        }
    }
    float sum8 = 0.0f, sumk = 0.0f;
    for (int j = 0; j < 8; j++) sum8 += top8_p[j];
    for (int j = 0; j < k_select; j++) sumk += probs[eids[j]];
    float denom = normalize_over_k ? (sumk + 1e-8f) : (sum8 + 1e-8f);
    for (int j = 0; j < k_select; j++) out_weights[j] = probs[eids[j]] / denom;
}

static inline void run_hc_mix(q4_engine_t *eng, const hc_ptrs_t *hc, float *out_2048, int compute_inj) {
    cudaStream_t cs = eng->compute_stream;
    grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_hi, hc->hc_norm, eng->d_hi_norm, eng->eps);
    int8_gemv_kernel<false><<<256 / 4, 128, 0, cs>>>(hc->down_q, hc->down_s, eng->d_hi_norm, eng->d_hc_mid, 256, 8192);
    hc_silu_div4_kernel<<<256 / 256, 256, 0, cs>>>(eng->d_hc_mid, 256);
    int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(hc->up_q, hc->up_s, eng->d_hc_mid, eng->d_hc_up, 8192, 256);
    hc_mix_reduce_kernel<<<eng->D / 256, 256, 0, cs>>>(eng->d_hc_up, eng->d_hi_norm, out_2048, eng->D);
    if (compute_inj && hc->inj_w) {
        bf16_gemv_kernel<<<4, 32, 0, cs>>>(hc->inj_w, eng->d_hi_norm, eng->d_inj, 4, 8192);
    }
}

extern "C" {

void *q4_engine_create(
    int n_layers, int D, int V, int max_seq, size_t expert_bytes, float eps,
    const char *drive0, const char *drive1, const char *embed_path,
    const char *ple_part0, const char *ple_part1,
    int64_t ple_rows_per_shard, int64_t ple_eos_id,
    const int64_t *ple_mult, const int64_t *ple_offsets, const int64_t *ple_vocabs,
    const void *ple_key_q, const void *ple_key_s, const void *ple_val_q, const void *ple_val_s,
    const void *ple_norm_k, const void *ple_norm_q, const void *ple_norm_conv, const void *ple_conv_w,
    const void *fm_norm, const void *fm_down_q, const void *fm_down_s, const void *fm_up_q, const void *fm_up_s,
    const void *lm_head_q, const void *lm_head_s,
    const void *codebook_f32, const void *s512_f16, const void *s2048_f16,
    const void *cos_all_f32, const void *sin_all_f32
) {
    q4_engine_t *eng = (q4_engine_t *)calloc(1, sizeof(q4_engine_t));
    eng->n_layers = n_layers; eng->D = D; eng->V = V; eng->max_seq = max_seq;
    eng->expert_bytes = expert_bytes; eng->eps = eps;

    eng->ple_rows_per_shard = ple_rows_per_shard;
    eng->ple_eos_id = ple_eos_id;
    memcpy(eng->ple_mult, ple_mult, 3 * sizeof(int64_t));
    memcpy(eng->ple_offsets, ple_offsets, 16 * sizeof(int64_t));
    memcpy(eng->ple_vocabs, ple_vocabs, 16 * sizeof(int64_t));
    eng->ple_key_q = (const int8_t *)ple_key_q; eng->ple_key_s = (const __half *)ple_key_s;
    eng->ple_val_q = (const int8_t *)ple_val_q; eng->ple_val_s = (const __half *)ple_val_s;
    eng->ple_norm_k = (const __nv_bfloat16 *)ple_norm_k; eng->ple_norm_q = (const __nv_bfloat16 *)ple_norm_q;
    eng->ple_norm_conv = (const __nv_bfloat16 *)ple_norm_conv; eng->ple_conv_w = (const __nv_bfloat16 *)ple_conv_w;

    eng->final_mixer.hc_norm = (const __nv_bfloat16 *)fm_norm;
    eng->final_mixer.down_q = (const int8_t *)fm_down_q; eng->final_mixer.down_s = (const __half *)fm_down_s;
    eng->final_mixer.up_q = (const int8_t *)fm_up_q; eng->final_mixer.up_s = (const __half *)fm_up_s;
    eng->final_mixer.inj_w = NULL;

    eng->lm_head_q = (const int8_t *)lm_head_q; eng->lm_head_s = (const __half *)lm_head_s;
    eng->codebook_gpu = (const float4 *)codebook_f32;
    eng->s512_gpu = (const __half *)s512_f16; eng->s2048_gpu = (const __half *)s2048_f16;
    eng->cos_all_gpu = (float *)cos_all_f32; eng->sin_all_gpu = (float *)sin_all_f32;

    if (nvme_ring_open(&eng->nvme, drive0, drive1) < 0) return NULL;
    eng->embed_fd = open(embed_path, O_RDONLY);
    if (eng->embed_fd < 0) { perror("open embed"); return NULL; }
    eng->ple_fds[0] = (ple_part0 && ple_part0[0]) ? open(ple_part0, O_RDONLY) : -1;
    eng->ple_fds[1] = (ple_part1 && ple_part1[0]) ? open(ple_part1, O_RDONLY) : -1;

    CUDA_CHECK(cudaStreamCreate(&eng->compute_stream));
    CUDA_CHECK(cudaStreamCreate(&eng->h2d_stream));
    cudaFuncSetAttribute(deltanet_step_qwen4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    for (int i = 0; i < 4; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&eng->h2d_done[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&eng->compute_done[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->router_ready, cudaEventDisableTiming));

    CUDA_CHECK(cudaMalloc(&eng->d_hi, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hi_norm, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hc_mid, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hc_up, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_inj, 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_xn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_block_out, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv_conv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_z, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_a, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_b, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_attn_core, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_q, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_k, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_v, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_h, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_out, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_logit, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_x_rot, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_g_rot, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_u_rot, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_rot, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_out_rot, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_emb, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_k, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_kn, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_qn, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_val, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_gv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_gvn, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->ple_conv_ring, 8192 * 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_logits, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_argmax, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_embed_row, D * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaHostAlloc(&eng->h_rlogits, 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&eng->h_la_logits, 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_mapped_rlogits, eng->h_rlogits, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_mapped_la_logits, eng->h_la_logits, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_ple_emb, D * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_argmax, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_embed_row, D * sizeof(__nv_bfloat16), cudaHostAllocDefault));

    size_t slot_bytes = 8 * expert_bytes;
    for (int i = 0; i < 8; i++) CUDA_CHECK(cudaHostAlloc(&eng->host_ring[i], slot_bytes, cudaHostAllocDefault));
    for (int i = 0; i < 4; i++) CUDA_CHECK(cudaMalloc(&eng->gpu_ring[i], slot_bytes));
    return eng;
}

void q4_engine_set_layer(
    void *handle, int l, int is_full_attn,
    const void *ah_norm, const void *ah_dq, const void *ah_ds, const void *ah_uq, const void *ah_us, const void *ah_inj,
    const void *mh_norm, const void *mh_dq, const void *mh_ds, const void *mh_uq, const void *mh_us, const void *mh_inj,
    const void *p0, const void *p1, const void *p2, const void *p3,
    const void *p4, const void *p5, const void *p6, const void *p7,
    const void *p8, const void *p9, const void *p10, const void *p11,
    const void *sh_g_q, const void *sh_g_s, const void *sh_u_q, const void *sh_u_s,
    const void *sh_d_q, const void *sh_d_s, const void *sh_gate_w, const void *router_w,
    const void *la_router_w, float out_scale, int top_k_override,
    const void *resident_experts_gpu
) {
    q4_engine_t *eng = (q4_engine_t *)handle;
    q4_layer_t *lp = &eng->layers[l];
    lp->is_full_attn = is_full_attn;
    lp->attn_hc = {(const __nv_bfloat16 *)ah_norm, (const int8_t *)ah_dq, (const __half *)ah_ds, (const int8_t *)ah_uq, (const __half *)ah_us, (const __nv_bfloat16 *)ah_inj};
    lp->mlp_hc  = {(const __nv_bfloat16 *)mh_norm, (const int8_t *)mh_dq, (const __half *)mh_ds, (const int8_t *)mh_uq, (const __half *)mh_us, (const __nv_bfloat16 *)mh_inj};
    if (!is_full_attn) {
        lp->la_qkv_q = (const int8_t *)p0; lp->la_qkv_s = (const __half *)p1;
        lp->la_z_q = (const int8_t *)p2; lp->la_z_s = (const __half *)p3;
        lp->la_out_q = (const int8_t *)p4; lp->la_out_s = (const __half *)p5;
        lp->la_a_w = (const __nv_bfloat16 *)p6; lp->la_b_w = (const __nv_bfloat16 *)p7;
        lp->la_conv_w = (const __nv_bfloat16 *)p8; lp->la_A_log = (const float *)p9;
        lp->la_dt_bias = (const float *)p10; lp->la_norm_w = (const float *)p11;
        if (!lp->conv_state) {
            CUDA_CHECK(cudaMalloc(&lp->conv_state, 8192 * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lp->rec_state, 32 * 128 * 128 * sizeof(float)));
        }
    } else {
        lp->fa_q_q = (const int8_t *)p0; lp->fa_q_s = (const __half *)p1;
        lp->fa_k_q = (const int8_t *)p2; lp->fa_k_s = (const __half *)p3;
        lp->fa_v_q = (const int8_t *)p4; lp->fa_v_s = (const __half *)p5;
        lp->fa_o_q = (const int8_t *)p6; lp->fa_o_s = (const __half *)p7;
        lp->fa_q_norm = (const __nv_bfloat16 *)p8; lp->fa_k_norm = (const __nv_bfloat16 *)p9;
        if (!lp->kv_k) {
            CUDA_CHECK(cudaMalloc(&lp->kv_k, (size_t)2 * eng->max_seq * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&lp->kv_v, (size_t)2 * eng->max_seq * 256 * sizeof(__nv_bfloat16)));
        }
    }
    lp->sh_g_q = (const int8_t *)sh_g_q; lp->sh_g_s = (const __half *)sh_g_s;
    lp->sh_u_q = (const int8_t *)sh_u_q; lp->sh_u_s = (const __half *)sh_u_s;
    lp->sh_d_q = (const int8_t *)sh_d_q; lp->sh_d_s = (const __half *)sh_d_s;
    lp->sh_gate_w = (const __nv_bfloat16 *)sh_gate_w;
    lp->router_w = (const __nv_bfloat16 *)router_w;
    lp->la_router_w = la_router_w ? (const __nv_bfloat16 *)la_router_w : lp->router_w;
    lp->codebook_gpu = eng->codebook_gpu;
    lp->out_scale = out_scale;
    lp->top_k_override = top_k_override;
    lp->resident_experts_gpu = (const uint8_t *)resident_experts_gpu;
}

void q4_engine_reset(void *handle) {
    q4_engine_t *eng = (q4_engine_t *)handle;
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (!lp->is_full_attn) {
            CUDA_CHECK(cudaMemset(lp->conv_state, 0, 8192 * 4 * sizeof(float)));
            CUDA_CHECK(cudaMemset(lp->rec_state, 0, 32 * 128 * 128 * sizeof(float)));
        }
    }
    CUDA_CHECK(cudaMemset(eng->ple_conv_ring, 0, 8192 * 10 * sizeof(float)));
    eng->pos = 0;
    eng->seg_len = 0;
    eng->tok_hist[0] = eng->ple_eos_id; eng->tok_hist[1] = eng->ple_eos_id; eng->tok_hist[2] = eng->ple_eos_id;
}

int q4_engine_step_token(
    void *handle, int token_id, int top_k, int lookahead_k, int prologue_layers,
    int compute_logits, int disable_ple, double *out_nvme_wait_ms, double *out_ple_ms
) {
    q4_engine_t *eng = (q4_engine_t *)handle;
    cudaStream_t cs = eng->compute_stream, hs = eng->h2d_stream;
    int D = eng->D, pos = eng->pos;
    uint64_t wait_ns = 0;

    // 1. Read 4 KB token embedding + 2.08 KB from 20.5B N-gram PLE table on Dual NVMe!
    if (pread(eng->embed_fd, eng->h_embed_row, D * 2, (off_t)token_id * (off_t)(D * 2)) != D * 2) exit(1);
    double ple_ms = ple_lookup_token(eng, token_id, disable_ple);
    if (out_ple_ms) *out_ple_ms = ple_ms;

    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_row, eng->h_embed_row, D * 2, cudaMemcpyHostToDevice, cs));
    init_hyper_state_kernel<<<D / 256, 256, 0, cs>>>(eng->d_embed_row, eng->d_hi, D);
    if (!disable_ple && eng->ple_fds[0] >= 0) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb, D * sizeof(float), cudaMemcpyHostToDevice, cs));
    }

    int prefetched_flag[48] = {0}, h2d_started[48] = {0};
    int prefetched_ids[48][8];
    auto layer_topk = [&](int li) -> int {
        int ov = eng->layers[li].top_k_override;
        return (ov > 0 && top_k != 8) ? ov : top_k;
    };

    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        int cur_k = layer_topk(l);

        // 20.5B N-gram PLE injection ONCE at Layer 1 (ple_layer_ids=[2] -> l == 1)!
        if (l == 1 && !disable_ple && eng->ple_fds[0] >= 0) {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(eng->ple_key_q, eng->ple_key_s, eng->d_ple_emb, eng->d_ple_k, 8192, D);
            int8_gemv_kernel<false><<<D / 4,    128, 0, cs>>>(eng->ple_val_q, eng->ple_val_s, eng->d_ple_emb, eng->d_ple_val, D, D);
            grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_ple_k, eng->ple_norm_k, eng->d_ple_kn, eng->eps);
            grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_hi,    eng->ple_norm_q, eng->d_ple_qn, eng->eps);
            ple_gate_value_kernel<<<4, 256, 0, cs>>>(eng->d_ple_kn, eng->d_ple_qn, eng->d_ple_val, eng->d_ple_gv);
            grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_ple_gv, eng->ple_norm_conv, eng->d_ple_gvn, eng->eps);
            ple_dilated_conv1d_add_kernel<<<8192 / 256, 256, 0, cs>>>(eng->ple_conv_ring, eng->ple_conv_w, eng->d_ple_gvn, eng->d_ple_gv, eng->d_hi);
        }

        // A. Attention Hyper-Connection mix -> Token Mixer -> HC Inject
        run_hc_mix(eng, &lp->attn_hc, eng->d_xn, 1);
        if (!lp->is_full_attn) {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->la_qkv_q, lp->la_qkv_s, eng->d_xn, eng->d_qkv, 8192, D);
            int8_gemv_kernel<false><<<4096 / 4, 128, 0, cs>>>(lp->la_z_q,   lp->la_z_s,   eng->d_xn, eng->d_z,   4096, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_a_w, eng->d_xn, eng->d_a, 32, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_b_w, eng->d_xn, eng->d_b, 32, D);
            causal_conv1d_silu_kernel<<<8192 / 256, 256, 0, cs>>>(lp->conv_state, lp->la_conv_w, eng->d_qkv, eng->d_qkv_conv);
            deltanet_step_qwen4_kernel<<<32, 128, 0, cs>>>(eng->d_qkv_conv, eng->d_z, eng->d_a, eng->d_b, lp->la_A_log, lp->la_dt_bias, lp->la_norm_w, lp->rec_state, eng->d_attn_core, eng->eps);
            int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->la_out_q, lp->la_out_s, eng->d_attn_core, eng->d_block_out, D, 4096);
        } else {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->fa_q_q, lp->fa_q_s, eng->d_xn, eng->d_fa_q, 8192, D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_k_q, lp->fa_k_s, eng->d_xn, eng->d_fa_k, 512,  D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_v_q, lp->fa_v_s, eng->d_xn, eng->d_fa_v, 512,  D);
            const float *cos_p = eng->cos_all_gpu + pos * 64, *sin_p = eng->sin_all_gpu + pos * 64;
            update_kv_cache_kernel<<<2, 256, 0, cs>>>(eng->d_fa_k, eng->d_fa_v, lp->fa_k_norm, cos_p, sin_p, lp->kv_k, lp->kv_v, pos, eng->max_seq, eng->eps);
            full_attn_decode_kernel<<<16, 256, 0, cs>>>(eng->d_fa_q, lp->fa_q_norm, cos_p, sin_p, lp->kv_k, lp->kv_v, eng->d_attn_core, pos + 1, eng->max_seq, eng->eps);
            int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->fa_o_q, lp->fa_o_s, eng->d_attn_core, eng->d_block_out, D, 4096);
        }
        hc_inject_add_kernel<<<D / 256, 256, 0, cs>>>(eng->d_hi, eng->d_block_out, eng->d_inj, D);

        // B. MLP Hyper-Connection mix -> Fresh Router + Lookahead Router (using d_xn = mlp_in[l]!)
        run_hc_mix(eng, &lp->mlp_hc, eng->d_xn, 1);
        bf16_gemv_kernel<<<256, 32, 0, cs>>>(lp->router_w, eng->d_xn, eng->d_mapped_rlogits, 256, D);

        int tgt_l = l + lookahead_k;
        int do_la = (lookahead_k > 0 && tgt_l >= prologue_layers && tgt_l < eng->n_layers && !eng->layers[tgt_l].resident_experts_gpu);
        if (do_la) {
            bf16_gemv_kernel<<<256, 32, 0, cs>>>(eng->layers[tgt_l].la_router_w, eng->d_xn, eng->d_mapped_la_logits, 256, D);
        }
        CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));

        // Shared expert + input 1D FWHT overlap with CPU poll
        int8_swiglu_gemv_kernel<<<512 / 2, 64, 0, cs>>>(lp->sh_g_q, lp->sh_g_s, lp->sh_u_q, lp->sh_u_s, eng->d_xn, eng->d_sh_h, 512, D);
        int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->sh_d_q, lp->sh_d_s, eng->d_sh_h, eng->d_sh_out, D, 512);
        bf16_gemv_kernel<<<1, 32, 0, cs>>>(lp->sh_gate_w, eng->d_xn, eng->d_sh_logit, 1, D);
        fwht_2048_kernel<0><<<1, 512, 0, cs>>>(eng->d_xn, eng->s2048_gpu, eng->d_x_rot);

        auto pump_h2d = [&]() {
            for (int f = l; f < eng->n_layers && f <= l + 2; f++) {
                if (prefetched_flag[f] && !h2d_started[f] && nvme_ring_is_ready(&eng->nvme, f)) {
                    int fg = f & 3, fh = f & 7;
                    size_t fb = (size_t)layer_topk(f) * eng->expert_bytes;
                    CUDA_CHECK(cudaStreamWaitEvent(hs, eng->compute_done[fg], 0));
                    CUDA_CHECK(cudaMemcpyAsync(eng->gpu_ring[fg], eng->host_ring[fh], fb, cudaMemcpyHostToDevice, hs));
                    CUDA_CHECK(cudaEventRecord(eng->h2d_done[fg], hs));
                    h2d_started[f] = 1;
                }
            }
        };
        pump_h2d();
        while (cudaEventQuery(eng->router_ready) == cudaErrorNotReady) pump_h2d();
        pump_h2d();

        if (do_la) {
            float dw[8]; int tk = layer_topk(tgt_l);
            host_topk_softmax(eng->h_la_logits, 256, tk, prefetched_ids[tgt_l], dw, 0);
            prefetched_flag[tgt_l] = 1;
            nvme_ring_submit(&eng->nvme, tgt_l, tgt_l, tk, prefetched_ids[tgt_l], eng->expert_bytes, eng->host_ring[tgt_l & 7]);
        }

        int cur_ids[8]; Float8 exp_w_val; memset(&exp_w_val, 0, sizeof(exp_w_val));
        int norm_over_k = (cur_k == 8) ? 1 : 0;
        if (prefetched_flag[l]) {
            memcpy(cur_ids, prefetched_ids[l], cur_k * sizeof(int));
            host_fresh_weights_for_ids(eng->h_rlogits, 256, cur_k, cur_ids, exp_w_val.v, norm_over_k);
        } else {
            host_topk_softmax(eng->h_rlogits, 256, cur_k, cur_ids, exp_w_val.v, norm_over_k);
        }
        if (lp->out_scale != 1.0f && cur_k != 8) for (int i = 0; i < cur_k; i++) exp_w_val.v[i] *= lp->out_scale;

        int g_slot = l & 3;
        size_t cur_bytes = (size_t)cur_k * eng->expert_bytes;
        if (lp->resident_experts_gpu != NULL) {
            for (int i = 0; i < cur_k; i++) {
                CUDA_CHECK(cudaMemcpyAsync(eng->gpu_ring[g_slot] + (size_t)i * eng->expert_bytes, lp->resident_experts_gpu + (size_t)cur_ids[i] * eng->expert_bytes, eng->expert_bytes, cudaMemcpyDeviceToDevice, cs));
            }
        } else {
            int h_slot = l & 7;
            if (!prefetched_flag[l]) nvme_ring_submit(&eng->nvme, l, l, cur_k, cur_ids, eng->expert_bytes, eng->host_ring[h_slot]);
            if (!h2d_started[l]) {
                uint64_t tw0 = now_ns(); nvme_ring_wait(&eng->nvme, l); wait_ns += now_ns() - tw0;
                CUDA_CHECK(cudaStreamWaitEvent(hs, eng->compute_done[g_slot], 0));
                CUDA_CHECK(cudaMemcpyAsync(eng->gpu_ring[g_slot], eng->host_ring[h_slot], cur_bytes, cudaMemcpyHostToDevice, hs));
                CUDA_CHECK(cudaEventRecord(eng->h2d_done[g_slot], hs));
                h2d_started[l] = 1;
            }
            CUDA_CHECK(cudaStreamWaitEvent(cs, eng->h2d_done[g_slot], 0));
        }

        vq4d_gate_up_kernel<<<512 / 8, 256, 0, cs>>>(eng->gpu_ring[g_slot], lp->codebook_gpu, eng->d_x_rot, eng->d_g_rot, eng->d_u_rot, cur_k, (int)eng->expert_bytes);
        fwht_512_swiglu_kernel<<<cur_k, 256, 0, cs>>>(eng->d_g_rot, eng->d_u_rot, eng->s512_gpu, eng->d_h_rot);
        vq4d_down_acc_kernel<<<2048 / 16, 256, 0, cs>>>(eng->gpu_ring[g_slot], lp->codebook_gpu, eng->d_h_rot, exp_w_val, eng->d_out_rot, cur_k, (int)eng->expert_bytes);
        CUDA_CHECK(cudaEventRecord(eng->compute_done[g_slot], cs));

        // Un-rotate routed output -> d_block_out, add gated shared_expert -> inject into 4-stream d_hi!
        fwht_2048_kernel<1><<<1, 512, 0, cs>>>(eng->d_out_rot, eng->s2048_gpu, eng->d_block_out);
        gated_add_to_mlp_out_kernel<<<D / 256, 256, 0, cs>>>(eng->d_block_out, eng->d_sh_out, eng->d_sh_logit, D);
        hc_inject_add_kernel<<<D / 256, 256, 0, cs>>>(eng->d_hi, eng->d_block_out, eng->d_inj, D);
    }

    eng->pos++;
    if (out_nvme_wait_ms) *out_nvme_wait_ms = (double)wait_ns / 1e6;
    if (!compute_logits) { CUDA_CHECK(cudaStreamSynchronize(cs)); return -1; }

    // Final Hyper-Connection Mixer (8192 -> 2048) + INT8 lm_head + Argmax!
    run_hc_mix(eng, &eng->final_mixer, eng->d_xn, 0);
    int8_gemv_kernel<false><<<(eng->V + 3) / 4, 128, 0, cs>>>(eng->lm_head_q, eng->lm_head_s, eng->d_xn, eng->d_logits, eng->V, D);
    argmax_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, eng->d_argmax);
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    return *eng->h_argmax;
}

void q4_engine_copy_logits(void *handle, float *host_dst) {
    q4_engine_t *eng = (q4_engine_t *)handle;
    CUDA_CHECK(cudaMemcpy(host_dst, eng->d_logits, (size_t)eng->V * sizeof(float), cudaMemcpyDeviceToHost));
}

void q4_engine_destroy(void *handle) {
    q4_engine_t *eng = (q4_engine_t *)handle;
    if (!eng) return;
    nvme_ring_close(&eng->nvme);
    close(eng->embed_fd);
    if (eng->ple_fds[0] >= 0) close(eng->ple_fds[0]);
    if (eng->ple_fds[1] >= 0) close(eng->ple_fds[1]);
    for (int l = 0; l < eng->n_layers; l++) {
        if (eng->layers[l].conv_state) cudaFree(eng->layers[l].conv_state);
        if (eng->layers[l].rec_state) cudaFree(eng->layers[l].rec_state);
        if (eng->layers[l].kv_k) cudaFree(eng->layers[l].kv_k);
        if (eng->layers[l].kv_v) cudaFree(eng->layers[l].kv_v);
    }
    for (int i = 0; i < 8; i++) cudaFreeHost(eng->host_ring[i]);
    for (int i = 0; i < 4; i++) { cudaFree(eng->gpu_ring[i]); cudaEventDestroy(eng->h2d_done[i]); cudaEventDestroy(eng->compute_done[i]); }
    cudaEventDestroy(eng->router_ready);
    cudaStreamDestroy(eng->compute_stream); cudaStreamDestroy(eng->h2d_stream);
    free(eng);
}

}  // extern "C"
