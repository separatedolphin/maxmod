/*
 * libmaxmod_fast.so: Zero-Python Fused CUDA + io_uring Dual-NVMe Decode Engine
 * for Qwen3.6-35B-A3B (2.0-bit Hadamard VQ-4D NVMe Experts + 1.98 GB INT8 Resident Core).
 *
 * Key fused CUDA kernels (sm_86 / Ampere optimized):
 *   1. int8_gemv_kernel      : Vectorized 16-byte (int4) coalesced INT8 GEMV (>290 GB/s on RTX 3060)
 *   2. bf16_gemv_kernel      : Fast BF16 GEMV for tiny routers/gates
 *   3. vq4d_gate_up_kernel   : Fused 4KB shared-mem codebook lookup + group-256 scale + GEMV (zero BF16 buffer!)
 *   4. vq4d_down_acc_kernel  : Fused VQ-4D down_proj + weighted expert sum in rotated space
 *   5. fwht_512_swiglu_kernel: In-shared-mem 512-pt Butterfly FWHT -> SiLU*up -> 512-pt FWHT (~4 us!)
 *   6. fwht_2048_kernel      : In-shared-mem 2048-pt Butterfly FWHT with sign vector (~5 us!)
 *   7. deltanet_step_kernel  : Single-launch 32-head Gated DeltaNet recurrent update + Gated RMSNorm (~15 us!)
 *   8. full_attn_step_kernel : Single-launch GQA Full Attention + Q/K RMSNorm + partial RoPE + sigmoid gate
 *   9. rms_norm_kernel       : Zero-centered (1 + w) RMSNorm
 *  10. argmax_kernel         : Single-launch GPU argmax over 248,320 logits
 *
 * Plus native Linux io_uring + O_DIRECT dual-NVMe pipelining overlapped with async cudaMemcpyAsync!
 *
 * Compile:
 *   /home/ruti/miniconda3/envs/cosmos-predict2/bin/nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC \
 *       -o libmaxmod_fast.so maxmod_fast.cu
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

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err = (call);                                                        \
        if (err != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ============================================================================
 * 1. Minimal Linux io_uring + O_DIRECT Dual-NVMe Reader
 * ============================================================================ */
static int io_uring_setup_sys(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static int io_uring_enter_sys(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

typedef struct {
    int tag;
    int layer_idx;
    int top_k;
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

    // Lock-free SPSC queue to dedicated NVMe I/O worker thread (zero io_uring_enter stall on GPU thread!)
    nvme_job_t jobs[64];
    unsigned job_head;
    unsigned job_tail;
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
        if (r->pending[t] == 0) {
            __atomic_store_n(&r->tag_ready[t], 1, __ATOMIC_RELEASE);
        }
        cq_head++;
    }
    __atomic_store_n(r->cq_head, cq_head, __ATOMIC_RELEASE);
}

static void *nvme_worker_main(void *arg) {
    nvme_ring_t *r = (nvme_ring_t *)arg;
    uint64_t last_active = now_ns();
    while (1) {
        int did_work = 0;
        // 1. Submit any newly enqueued jobs from GPU thread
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
                    uint64_t slot = (uint64_t)jb->layer_idx * 128ULL + (uint64_t)(e >> 1);
                    sqe->off = slot * (uint64_t)jb->exp_bytes;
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

        // 2. Drain any completed CQEs (posted directly by NVMe IRQ -> zero syscall!)
        if (r->total_in_flight > 0) {
            unsigned before = r->total_in_flight;
            nvme_ring_drain_worker(r);
            if ((unsigned)r->total_in_flight != before) did_work = 1;
        }

        if (did_work) {
            last_active = now_ns();
        } else {
            if (__atomic_load_n(&r->stop_flag, __ATOMIC_ACQUIRE) && r->total_in_flight == 0 && r->job_head == __atomic_load_n(&r->job_tail, __ATOMIC_ACQUIRE)) {
                break;
            }
            if (r->total_in_flight == 0 && (now_ns() - last_active) > 2000000ULL) {
                usleep(200);
            } else {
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

/* Lock-free 20ns submit to dedicated NVMe worker thread! */
static inline void nvme_ring_submit(nvme_ring_t *r, int tag, int layer_idx, int top_k, const int *eids, size_t exp_bytes, uint8_t *dst) {
    int t = tag & 63;
    __atomic_store_n(&r->tag_ready[t], 0, __ATOMIC_RELAXED);
    unsigned jt = r->job_tail;
    nvme_job_t *jb = &r->jobs[jt & 63];
    jb->tag = t;
    jb->layer_idx = layer_idx;
    jb->top_k = top_k;
    for (int i = 0; i < top_k; i++) jb->eids[i] = eids[i];
    jb->exp_bytes = exp_bytes;
    jb->dst = dst;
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
    close(r->fds[0]);
    close(r->fds[1]);
    munmap(r->sqes, r->sqes_sz);
    munmap(r->cq_ptr, r->cq_sz);
    munmap(r->sq_ptr, r->sq_sz);
    close(r->ring_fd);
}

/* ============================================================================
 * 2. Fused CUDA Kernels (Ampere sm_86 Optimized)
 * ============================================================================ */

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

/* Zero-centered RMSNorm: out[i] = (x[i] * rsqrt(mean(x^2) + eps)) * (1 + w[i]) */
__global__ void rms_norm_zero_centered_kernel(
    const float *__restrict__ x,
    const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ out,
    int D,
    float eps
) {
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
        int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; i++) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < D; i += blockDim.x) {
        out[i] = x[i] * inv * (1.0f + __bfloat162float(w[i]));
    }
}

/* High-bandwidth vectorized INT8 GEMV: y[m] = (add ? y[m] : 0) + scale[m] * dot(W_i8[m,:], x[:])
 * 4 warps/block = 128 threads -> 4 output rows per block; 16-byte int4 loads = 512B coalesced/warp! */
template <bool ADD_TO_OUT>
__global__ void int8_gemv_kernel(
    const int8_t *__restrict__ W,
    const __half *__restrict__ scales,
    const float *__restrict__ x,
    float *__restrict__ y,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    const float4 *x4 = (const float4 *)x;
    int k_vec = K >> 4;  // K / 16

    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        int4 wv = w_row[i];
        int base_x = i << 2;
        float4 xv0 = x4[base_x + 0];
        float4 xv1 = x4[base_x + 1];
        float4 xv2 = x4[base_x + 2];
        float4 xv3 = x4[base_x + 3];

        int p0 = wv.x, p1 = wv.y, p2 = wv.z, p3 = wv.w;
        acc = fmaf((float)((int8_t)(p0)),       xv0.x, acc);
        acc = fmaf((float)((int8_t)(p0 >> 8)),  xv0.y, acc);
        acc = fmaf((float)((int8_t)(p0 >> 16)), xv0.z, acc);
        acc = fmaf((float)((int8_t)(p0 >> 24)), xv0.w, acc);

        acc = fmaf((float)((int8_t)(p1)),       xv1.x, acc);
        acc = fmaf((float)((int8_t)(p1 >> 8)),  xv1.y, acc);
        acc = fmaf((float)((int8_t)(p1 >> 16)), xv1.z, acc);
        acc = fmaf((float)((int8_t)(p1 >> 24)), xv1.w, acc);

        acc = fmaf((float)((int8_t)(p2)),       xv2.x, acc);
        acc = fmaf((float)((int8_t)(p2 >> 8)),  xv2.y, acc);
        acc = fmaf((float)((int8_t)(p2 >> 16)), xv2.z, acc);
        acc = fmaf((float)((int8_t)(p2 >> 24)), xv2.w, acc);

        acc = fmaf((float)((int8_t)(p3)),       xv3.x, acc);
        acc = fmaf((float)((int8_t)(p3 >> 8)),  xv3.y, acc);
        acc = fmaf((float)((int8_t)(p3 >> 16)), xv3.z, acc);
        acc = fmaf((float)((int8_t)(p3 >> 24)), xv3.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float val = acc * __half2float(scales[row]);
        if (ADD_TO_OUT) y[row] += val;
        else y[row] = val;
    }
}

struct Float8 {
    float v[8];
};

/* High-bandwidth vectorized BF16 GEMV (int4 = 8 BF16s = 16B coalesced per lane!)
 * 1 warp (32 threads) per block = 1 output row -> full SM occupancy even for small M (32, 256)! */
__global__ void bf16_gemv_kernel(
    const __nv_bfloat16 *__restrict__ W,
    const float *__restrict__ x,
    float *__restrict__ y,
    int M,
    int K
) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x;
    if (row >= M) return;

    const int4 *w_row = (const int4 *)(W + (size_t)row * (size_t)K);
    const float4 *x4 = (const float4 *)x;
    int k_vec = K >> 3;  // K / 8

    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        int4 wv = w_row[i];
        float4 xv0 = x4[i * 2 + 0];
        float4 xv1 = x4[i * 2 + 1];

        __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162 *>(&wv.x);
        __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162 *>(&wv.y);
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162 *>(&wv.z);
        __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162 *>(&wv.w);

        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        float2 f2 = __bfloat1622float2(b2);
        float2 f3 = __bfloat1622float2(b3);

        acc = fmaf(f0.x, xv0.x, acc);
        acc = fmaf(f0.y, xv0.y, acc);
        acc = fmaf(f1.x, xv0.z, acc);
        acc = fmaf(f1.y, xv0.w, acc);
        acc = fmaf(f2.x, xv1.x, acc);
        acc = fmaf(f2.y, xv1.y, acc);
        acc = fmaf(f3.x, xv1.z, acc);
        acc = fmaf(f3.y, xv1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

/* Fused INT8 Gate + Up + SiLU*Up GEMV for shared expert (reads x once, 2 warps/block = 256 blocks for M=512!) */
__global__ void int8_swiglu_gemv_kernel(
    const int8_t *__restrict__ Wg,
    const __half *__restrict__ sg,
    const int8_t *__restrict__ Wu,
    const __half *__restrict__ su,
    const float *__restrict__ x,
    float *__restrict__ h,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 2 + warp_id;
    if (row >= M) return;

    const int4 *wg_row = (const int4 *)(Wg + (size_t)row * (size_t)K);
    const int4 *wu_row = (const int4 *)(Wu + (size_t)row * (size_t)K);
    const float4 *x4 = (const float4 *)x;
    int k_vec = K >> 4;  // K / 16

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        int4 g4 = wg_row[i];
        int4 u4 = wu_row[i];
        int bx = i << 2;
        float4 xv0 = x4[bx + 0];
        float4 xv1 = x4[bx + 1];
        float4 xv2 = x4[bx + 2];
        float4 xv3 = x4[bx + 3];

        int p0 = g4.x, p1 = g4.y, p2 = g4.z, p3 = g4.w;
        acc_g = fmaf((float)((int8_t)(p0)),       xv0.x, acc_g);
        acc_g = fmaf((float)((int8_t)(p0 >> 8)),  xv0.y, acc_g);
        acc_g = fmaf((float)((int8_t)(p0 >> 16)), xv0.z, acc_g);
        acc_g = fmaf((float)((int8_t)(p0 >> 24)), xv0.w, acc_g);
        acc_g = fmaf((float)((int8_t)(p1)),       xv1.x, acc_g);
        acc_g = fmaf((float)((int8_t)(p1 >> 8)),  xv1.y, acc_g);
        acc_g = fmaf((float)((int8_t)(p1 >> 16)), xv1.z, acc_g);
        acc_g = fmaf((float)((int8_t)(p1 >> 24)), xv1.w, acc_g);
        acc_g = fmaf((float)((int8_t)(p2)),       xv2.x, acc_g);
        acc_g = fmaf((float)((int8_t)(p2 >> 8)),  xv2.y, acc_g);
        acc_g = fmaf((float)((int8_t)(p2 >> 16)), xv2.z, acc_g);
        acc_g = fmaf((float)((int8_t)(p2 >> 24)), xv2.w, acc_g);
        acc_g = fmaf((float)((int8_t)(p3)),       xv3.x, acc_g);
        acc_g = fmaf((float)((int8_t)(p3 >> 8)),  xv3.y, acc_g);
        acc_g = fmaf((float)((int8_t)(p3 >> 16)), xv3.z, acc_g);
        acc_g = fmaf((float)((int8_t)(p3 >> 24)), xv3.w, acc_g);

        int q0 = u4.x, q1 = u4.y, q2 = u4.z, q3 = u4.w;
        acc_u = fmaf((float)((int8_t)(q0)),       xv0.x, acc_u);
        acc_u = fmaf((float)((int8_t)(q0 >> 8)),  xv0.y, acc_u);
        acc_u = fmaf((float)((int8_t)(q0 >> 16)), xv0.z, acc_u);
        acc_u = fmaf((float)((int8_t)(q0 >> 24)), xv0.w, acc_u);
        acc_u = fmaf((float)((int8_t)(q1)),       xv1.x, acc_u);
        acc_u = fmaf((float)((int8_t)(q1 >> 8)),  xv1.y, acc_u);
        acc_u = fmaf((float)((int8_t)(q1 >> 16)), xv1.z, acc_u);
        acc_u = fmaf((float)((int8_t)(q1 >> 24)), xv1.w, acc_u);
        acc_u = fmaf((float)((int8_t)(q2)),       xv2.x, acc_u);
        acc_u = fmaf((float)((int8_t)(q2 >> 8)),  xv2.y, acc_u);
        acc_u = fmaf((float)((int8_t)(q2 >> 16)), xv2.z, acc_u);
        acc_u = fmaf((float)((int8_t)(q2 >> 24)), xv2.w, acc_u);
        acc_u = fmaf((float)((int8_t)(q3)),       xv3.x, acc_u);
        acc_u = fmaf((float)((int8_t)(q3 >> 8)),  xv3.y, acc_u);
        acc_u = fmaf((float)((int8_t)(q3 >> 16)), xv3.z, acc_u);
        acc_u = fmaf((float)((int8_t)(q3 >> 24)), xv3.w, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float gv = acc_g * __half2float(sg[row]);
        float uv = acc_u * __half2float(su[row]);
        h[row] = silu_f(gv) * uv;
    }
}

/* Shared-expert SwiGLU activation: h[i] = silu(g[i]) * u[i] */
__global__ void swiglu_kernel(const float *__restrict__ g, const float *__restrict__ u, float *__restrict__ h, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) h[i] = silu_f(g[i]) * u[i];
}

/* Residual add with optional scalar sigmoid gate: dst[i] += sigmoid(g_logit[0]) * src[i] */
__global__ void gated_residual_add_kernel(
    float *__restrict__ dst,
    const float *__restrict__ src,
    const float *__restrict__ gate_logit,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) dst[i] += sigmoid_f(gate_logit[0]) * src[i];
}

__global__ void vec_add_kernel(float *__restrict__ dst, const float *__restrict__ src, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) dst[i] += src[i];
}

/* Fast in-shared-memory 2048-point Sylvester Butterfly FWHT (1 block x 512 threads, ~5 us!):
 * mode 0 (forward):  out = H2048 @ (x * s2048)
 * mode 1 (inverse):  out = (H2048 @ x) * s2048  (optionally += dst) */
template <int MODE>
__global__ void fwht_2048_kernel(
    const float *__restrict__ x,
    const __half *__restrict__ s2048,
    float *__restrict__ out
) {
    __shared__ float buf[2048];
    int tid = threadIdx.x;  // 0..511, each handles 4 elements
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int idx = tid + k * 512;
        float v = x[idx];
        if (MODE == 0) v *= __half2float(s2048[idx]);
        buf[idx] = v;
    }
    __syncthreads();

    // 11 butterfly stages for N=2048
    #pragma unroll
    for (int stride = 1; stride < 2048; stride <<= 1) {
        int step = stride << 1;
        // 1024 butterfly pairs -> 2 pairs per thread
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int pair = tid + p * 512;
            int block_i = pair / stride;
            int off_i = pair % stride;
            int i0 = block_i * step + off_i;
            int i1 = i0 + stride;
            float a = buf[i0];
            float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        __syncthreads();
    }

    const float inv_sqrt_2048 = 0.02209708691207961f;  // 1 / sqrt(2048)
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int idx = tid + k * 512;
        float v = buf[idx] * inv_sqrt_2048;
        if (MODE == 0) {
            out[idx] = v;
        } else if (MODE == 1) {
            out[idx] += v * __half2float(s2048[idx]);
        }
    }
}

/* Fused 512-pt FWHT un-rotate g_rot & u_rot -> SiLU(g)*u -> 512-pt FWHT re-rotate -> h_rot!
 * Grid: (k_active), Block: 256 threads -> handles all active experts in ~4 us! */
__global__ void fwht_512_swiglu_kernel(
    const float *__restrict__ g_rot,  // (k, 512)
    const float *__restrict__ u_rot,  // (k, 512)
    const __half *__restrict__ s512,  // (512,)
    float *__restrict__ h_rot         // (k, 512)
) {
    __shared__ float bg[512];
    __shared__ float bu[512];
    int e = blockIdx.x;
    int tid = threadIdx.x;  // 0..255

    const float *gr = g_rot + e * 512;
    const float *ur = u_rot + e * 512;
    bg[tid] = gr[tid];
    bg[tid + 256] = gr[tid + 256];
    bu[tid] = ur[tid];
    bu[tid + 256] = ur[tid + 256];
    __syncthreads();

    // Un-rotate g_rot & u_rot via 9-stage 512-pt FWHT
    #pragma unroll
    for (int stride = 1; stride < 512; stride <<= 1) {
        int step = stride << 1;
        int bi = tid / stride;
        int oi = tid % stride;
        int i0 = bi * step + oi;
        int i1 = i0 + stride;
        float ga = bg[i0], gb = bg[i1];
        bg[i0] = ga + gb; bg[i1] = ga - gb;
        float ua = bu[i0], ub = bu[i1];
        bu[i0] = ua + ub; bu[i1] = ua - ub;
        __syncthreads();
    }

    const float inv_sqrt_512 = 0.04419417382415922f;  // 1 / sqrt(512)
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int idx = tid + k * 256;
        float s = __half2float(s512[idx]);
        float g_act = bg[idx] * inv_sqrt_512 * s;
        float u_act = bu[idx] * inv_sqrt_512 * s;
        // Apply silu(g)*u and immediately multiply by s512 for re-rotation!
        bg[idx] = silu_f(g_act) * u_act * s;
    }
    __syncthreads();

    // Re-rotate h -> h_rot via 9-stage 512-pt FWHT
    #pragma unroll
    for (int stride = 1; stride < 512; stride <<= 1) {
        int step = stride << 1;
        int bi = tid / stride;
        int oi = tid % stride;
        int i0 = bi * step + oi;
        int i1 = i0 + stride;
        float a = bg[i0], b = bg[i1];
        bg[i0] = a + b; bg[i1] = a - b;
        __syncthreads();
    }

    float *hr = h_rot + e * 512;
    hr[tid] = bg[tid] * inv_sqrt_512;
    hr[tid + 256] = bg[tid + 256] * inv_sqrt_512;
}

/* Fused VQ-4D Gate + Up GEMV directly on raw 800 KiB NVMe expert blobs!
 * 1 block = 8 warps (256 threads) = 8 rows across ALL k_active experts!
 * Loads 4 KB SoA codebook ONCE per 8 rows (6x fewer loads!) and loads x_rot ONCE across all experts!
 * Grid: (512 / 8) = 64 blocks, Block: 256 threads. */
__global__ void vq4d_gate_up_kernel(
    const uint8_t *__restrict__ blobs,      // (k_active, 819200)
    const float4 *__restrict__ codebook,    // (256,) fp32
    const float *__restrict__ x_rot,        // (2048,) fp32
    float *__restrict__ g_rot_out,          // (k_active, 512)
    float *__restrict__ u_rot_out,          // (k_active, 512)
    int k_active,
    int expert_bytes
) {
    __shared__ float s_c0[256], s_c1[256], s_c2[256], s_c3[256];
    int tid = threadIdx.x;
    float4 c = codebook[tid];
    s_c0[tid] = c.x; s_c1[tid] = c.y; s_c2[tid] = c.z; s_c3[tid] = c.w;
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id;  // 0..511
    if (row >= 512) return;

    const float4 *x4 = (const float4 *)x_rot;
    int half_grp = lane >> 4;  // 0 or 1

    float acc_g[8], acc_u[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) { acc_g[e] = 0.0f; acc_u[e] = 0.0f; }

    #pragma unroll
    for (int it = 0; it < 4; it++) {
        int x_base = (it * 32 + lane) * 4;
        float4 x0 = x4[x_base + 0];
        float4 x1 = x4[x_base + 1];
        float4 x2 = x4[x_base + 2];
        float4 x3 = x4[x_base + 3];
        int col_idx = it * 32 + lane;
        int sc_idx = it * 2 + half_grp;

        for (int e = 0; e < k_active; e++) {
            const uint8_t *blob = blobs + (size_t)e * (size_t)expert_bytes;
            const uint32_t *g_idx_row = (const uint32_t *)(blob + (size_t)row * 512);
            const uint32_t *u_idx_row = (const uint32_t *)(blob + 262144 + (size_t)row * 512);
            const __half *g_sc_row = (const __half *)(blob + 786432) + row * 8;
            const __half *u_sc_row = (const __half *)(blob + 794624) + row * 8;

            uint32_t gp = g_idx_row[col_idx];
            float gsc = __half2float(g_sc_row[sc_idx]);
            int g0 = gp & 0xFF, g1 = (gp >> 8) & 0xFF, g2 = (gp >> 16) & 0xFF, g3 = (gp >> 24) & 0xFF;
            float dg = fmaf(s_c0[g0], x0.x, fmaf(s_c1[g0], x0.y, fmaf(s_c2[g0], x0.z, s_c3[g0] * x0.w)))
                     + fmaf(s_c0[g1], x1.x, fmaf(s_c1[g1], x1.y, fmaf(s_c2[g1], x1.z, s_c3[g1] * x1.w)))
                     + fmaf(s_c0[g2], x2.x, fmaf(s_c1[g2], x2.y, fmaf(s_c2[g2], x2.z, s_c3[g2] * x2.w)))
                     + fmaf(s_c0[g3], x3.x, fmaf(s_c1[g3], x3.y, fmaf(s_c2[g3], x3.z, s_c3[g3] * x3.w)));
            acc_g[e] = fmaf(dg, gsc, acc_g[e]);

            uint32_t up = u_idx_row[col_idx];
            float usc = __half2float(u_sc_row[sc_idx]);
            int u0 = up & 0xFF, u1 = (up >> 8) & 0xFF, u2 = (up >> 16) & 0xFF, u3 = (up >> 24) & 0xFF;
            float du = fmaf(s_c0[u0], x0.x, fmaf(s_c1[u0], x0.y, fmaf(s_c2[u0], x0.z, s_c3[u0] * x0.w)))
                     + fmaf(s_c0[u1], x1.x, fmaf(s_c1[u1], x1.y, fmaf(s_c2[u1], x1.z, s_c3[u1] * x1.w)))
                     + fmaf(s_c0[u2], x2.x, fmaf(s_c1[u2], x2.y, fmaf(s_c2[u2], x2.z, s_c3[u2] * x2.w)))
                     + fmaf(s_c0[u3], x3.x, fmaf(s_c1[u3], x3.y, fmaf(s_c2[u3], x3.z, s_c3[u3] * x3.w)));
            acc_u[e] = fmaf(du, usc, acc_u[e]);
        }
    }
    for (int e = 0; e < k_active; e++) {
        float fg = warp_reduce_sum(acc_g[e]);
        float fu = warp_reduce_sum(acc_u[e]);
        if (lane == 0) {
            g_rot_out[e * 512 + row] = fg;
            u_rot_out[e * 512 + row] = fu;
        }
    }
}

/* Fused VQ-4D Down GEMV + Weighted Accumulation across all k_active experts in ONE launch!
 * 1 block = 8 warps (256 threads) = 16 output rows (2 rows/warp -> reuses h_rot 2x, 4x fewer codebook loads!).
 * Grid: (2048 / 16) = 128 blocks, Block: 256 threads. */
__global__ void vq4d_down_acc_kernel(
    const uint8_t *__restrict__ blobs,      // (k_active, 819200)
    const float4 *__restrict__ codebook,    // (256,) fp32
    const float *__restrict__ h_rot,        // (k_active, 512)
    Float8 exp_weights,                     // passed BY VALUE!
    float *__restrict__ out_rot,            // (2048,)
    int k_active,
    int expert_bytes
) {
    __shared__ float s_c0[256], s_c1[256], s_c2[256], s_c3[256];
    int tid = threadIdx.x;
    float4 c = codebook[tid];
    s_c0[tid] = c.x; s_c1[tid] = c.y; s_c2[tid] = c.z; s_c3[tid] = c.w;
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row0 = blockIdx.x * 16 + warp_id * 2;  // 0..2046
    int row1 = row0 + 1;
    if (row0 >= 2048) return;

    int half_grp = lane >> 4;  // 0 or 1
    float tot0 = 0.0f, tot1 = 0.0f;

    for (int e = 0; e < k_active; e++) {
        const uint8_t *blob = blobs + (size_t)e * (size_t)expert_bytes;
        const float4 *h4 = (const float4 *)(h_rot + e * 512);
        float ew = exp_weights.v[e];

        int h_base = lane * 4;
        float4 x0 = h4[h_base + 0];
        float4 x1 = h4[h_base + 1];
        float4 x2 = h4[h_base + 2];
        float4 x3 = h4[h_base + 3];

        // Row 0
        const uint32_t *idx_r0 = (const uint32_t *)(blob + 524288 + (size_t)row0 * 128);
        const __half *sc_r0 = (const __half *)(blob + 802816) + row0 * 2;
        uint32_t p0 = idx_r0[lane];
        float sc0 = __half2float(sc_r0[half_grp]) * ew;
        int a0 = p0 & 0xFF, a1 = (p0 >> 8) & 0xFF, a2 = (p0 >> 16) & 0xFF, a3 = (p0 >> 24) & 0xFF;
        float d0 = fmaf(s_c0[a0], x0.x, fmaf(s_c1[a0], x0.y, fmaf(s_c2[a0], x0.z, s_c3[a0] * x0.w)))
                 + fmaf(s_c0[a1], x1.x, fmaf(s_c1[a1], x1.y, fmaf(s_c2[a1], x1.z, s_c3[a1] * x1.w)))
                 + fmaf(s_c0[a2], x2.x, fmaf(s_c1[a2], x2.y, fmaf(s_c2[a2], x2.z, s_c3[a2] * x2.w)))
                 + fmaf(s_c0[a3], x3.x, fmaf(s_c1[a3], x3.y, fmaf(s_c2[a3], x3.z, s_c3[a3] * x3.w)));
        tot0 = fmaf(d0, sc0, tot0);

        // Row 1 (reuses x0..x3 in registers!)
        const uint32_t *idx_r1 = (const uint32_t *)(blob + 524288 + (size_t)row1 * 128);
        const __half *sc_r1 = (const __half *)(blob + 802816) + row1 * 2;
        uint32_t p1 = idx_r1[lane];
        float sc1 = __half2float(sc_r1[half_grp]) * ew;
        int b0 = p1 & 0xFF, b1 = (p1 >> 8) & 0xFF, b2 = (p1 >> 16) & 0xFF, b3 = (p1 >> 24) & 0xFF;
        float d1 = fmaf(s_c0[b0], x0.x, fmaf(s_c1[b0], x0.y, fmaf(s_c2[b0], x0.z, s_c3[b0] * x0.w)))
                 + fmaf(s_c0[b1], x1.x, fmaf(s_c1[b1], x1.y, fmaf(s_c2[b1], x1.z, s_c3[b1] * x1.w)))
                 + fmaf(s_c0[b2], x2.x, fmaf(s_c1[b2], x2.y, fmaf(s_c2[b2], x2.z, s_c3[b2] * x2.w)))
                 + fmaf(s_c0[b3], x3.x, fmaf(s_c1[b3], x3.y, fmaf(s_c2[b3], x3.z, s_c3[b3] * x3.w)));
        tot1 = fmaf(d1, sc1, tot1);
    }
    tot0 = warp_reduce_sum(tot0);
    tot1 = warp_reduce_sum(tot1);
    if (lane == 0) {
        out_rot[row0] = tot0;
        out_rot[row1] = tot1;
    }
}

/* Fused Causal Conv1d (kernel=4, groups=8192) + SiLU for Gated DeltaNet */
__global__ void causal_conv1d_silu_kernel(
    float *__restrict__ conv_state,          // (8192, 4) updated in-place
    const __nv_bfloat16 *__restrict__ w,     // (8192, 4)
    const float *__restrict__ x_new,         // (8192,)
    float *__restrict__ out                  // (8192,)
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float *cs = conv_state + c * 4;
    float c0 = cs[1], c1 = cs[2], c2 = cs[3], c3 = x_new[c];
    cs[0] = c0; cs[1] = c1; cs[2] = c2; cs[3] = c3;
    const __nv_bfloat16 *wc = w + c * 4;
    float acc = c0 * __bfloat162float(wc[0])
              + c1 * __bfloat162float(wc[1])
              + c2 * __bfloat162float(wc[2])
              + c3 * __bfloat162float(wc[3]);
    out[c] = silu_f(acc);
}

/* Single-launch 32-Head Gated DeltaNet Recurrent Step + Gated RMSNorm!
 * Grid: 32 blocks (1 per V-head), Block: 128 threads (1 per v_head_dim column j). */
__global__ void deltanet_step_kernel(
    const float *__restrict__ qkv,          // (8192,) = [q:2048, k:2048, v:4096]
    const float *__restrict__ z,            // (4096,)
    const float *__restrict__ a,            // (32,)
    const float *__restrict__ b,            // (32,)
    const float *__restrict__ A_log,        // (32,) fp32
    const float *__restrict__ dt_bias,      // (32,) fp32
    const float *__restrict__ norm_w,       // (128,) fp32
    float *__restrict__ rec_state,          // (32, 128, 128) fp32 updated in-place
    float *__restrict__ out,                // (4096,)
    float eps
) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_red[4];

    int h = blockIdx.x;    // 0..31 V-head
    int kh = h >> 1;       // 0..15 K-head (GVA 2:1)
    int j = threadIdx.x;   // 0..127

    float qv = qkv[kh * 128 + j];
    float kv = qkv[2048 + kh * 128 + j];
    float vv = qkv[4096 + h * 128 + j];

    // L2-norm q & k across 128 dims
    float q2 = warp_reduce_sum(qv * qv);
    float k2 = warp_reduce_sum(kv * kv);
    if ((j & 31) == 0) {
        s_red[j >> 5] = q2;
    }
    __syncthreads();
    float q_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f; // * 1/sqrt(128)
    __syncthreads();
    if ((j & 31) == 0) {
        s_red[j >> 5] = k2;
    }
    __syncthreads();
    float k_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);

    sq[j] = qv * q_inv;
    sk[j] = kv * k_inv;
    __syncthreads();

    // Decay & beta for head h
    float beta = sigmoid_f(b[h]);
    float a_dt = a[h] + dt_bias[h];
    float sp = (a_dt > 20.0f) ? a_dt : log1pf(__expf(a_dt));
    float g = -__expf(A_log[h]) * sp;
    float decay = __expf(g);

    // Column j of S[h, :, j] (128 floats, stride 128 -> 100% coalesced across j=0..127!)
    float *S = rec_state + (size_t)h * (128 * 128);
    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) {
        float s_val = S[i * 128 + j] * decay;
        kv_mem = fmaf(s_val, sk[i], kv_mem);
    }
    float delta = (vv - kv_mem) * beta;
    float core = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) {
        float s_new = fmaf(sk[i], delta, S[i * 128 + j] * decay);
        S[i * 128 + j] = s_new;
        core = fmaf(s_new, sq[i], core);
    }

    // RMSNormGated: norm(core) * norm_w * silu(z)
    float c2 = warp_reduce_sum(core * core);
    if ((j & 31) == 0) s_red[j >> 5] = c2;
    __syncthreads();
    float c_inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    float normed = core * c_inv * norm_w[j];
    out[h * 128 + j] = normed * silu_f(z[h * 128 + j]);
}

/* Fused Full Attention (16 Q heads, 2 KV heads, head_dim=256, partial RoPE=64, output gate):
 * Kernel A: Update KV cache at `pos` with K RMSNorm + partial RoPE (Grid=2 KV heads, Block=256) */
__global__ void update_kv_cache_kernel(
    const float *__restrict__ k_in,          // (512,)
    const float *__restrict__ v_in,          // (512,)
    const __nv_bfloat16 *__restrict__ k_nw,  // (256,)
    const float *__restrict__ cos_pos,       // (64,)
    const float *__restrict__ sin_pos,       // (64,)
    __nv_bfloat16 *__restrict__ kv_k,        // (2, max_seq, 256)
    __nv_bfloat16 *__restrict__ kv_v,        // (2, max_seq, 256)
    int pos,
    int max_seq,
    float eps
) {
    __shared__ float sk[256];
    __shared__ float s_red[8];
    int kvh = blockIdx.x;  // 0..1
    int d = threadIdx.x;   // 0..255
    float val = k_in[kvh * 256 + d];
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
        k_rot = sk[d] * cos_pos[d] + partner * sin_pos[d];
    }
    size_t dst_off = ((size_t)kvh * (size_t)max_seq + (size_t)pos) * 256ULL + (size_t)d;
    kv_k[dst_off] = __float2bfloat16(k_rot);
    kv_v[dst_off] = __float2bfloat16(v_in[kvh * 256 + d]);
}

/* Kernel B: 16-Head Full GQA Attention with Q RMSNorm + partial RoPE + sigmoid gate
 * Grid: 16 Q heads, Block: 256 threads (1 per head_dim d=0..255). */
__global__ void full_attn_decode_kernel(
    const float *__restrict__ qg_in,         // (8192,) = 16 x (256 q + 256 gate)
    const __nv_bfloat16 *__restrict__ q_nw,  // (256,)
    const float *__restrict__ cos_pos,       // (64,)
    const float *__restrict__ sin_pos,       // (64,)
    const __nv_bfloat16 *__restrict__ kv_k,  // (2, max_seq, 256)
    const __nv_bfloat16 *__restrict__ kv_v,  // (2, max_seq, 256)
    float *__restrict__ out,                 // (4096,)
    int seq_len,                             // pos + 1
    int max_seq,
    float eps
) {
    __shared__ float sq[256];
    __shared__ float s_red[8];
    __shared__ float s_scores[2048];  // supports up to 2048 context cleanly

    int qh = blockIdx.x;    // 0..15
    int kvh = qh >> 3;      // 0..1 (GQA 8:1)
    int d = threadIdx.x;    // 0..255

    const float *qh_ptr = qg_in + qh * 512;
    float qval = qh_ptr[d];
    float gval = qh_ptr[256 + d];

    // Q RMSNorm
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
        q_rot = sq[d] * cos_pos[d] + partner * sin_pos[d];
    }
    sq[d] = q_rot * 0.0625f;  // * 1/sqrt(256)
    __syncthreads();

    // Compute attention scores for t = 0 .. seq_len-1
    const __nv_bfloat16 *K_base = kv_k + (size_t)kvh * (size_t)max_seq * 256ULL;
    const __nv_bfloat16 *V_base = kv_v + (size_t)kvh * (size_t)max_seq * 256ULL;
    float max_sc = -1e30f;
    for (int t = 0; t < seq_len; t++) {
        float prod = sq[d] * __bfloat162float(K_base[(size_t)t * 256ULL + d]);
        float wsum = warp_reduce_sum(prod);
        if ((d & 31) == 0) s_red[d >> 5] = wsum;
        __syncthreads();
        if (d == 0) {
            float sc = 0.0f;
            for (int i = 0; i < 8; i++) sc += s_red[i];
            s_scores[t] = sc;
            if (sc > max_sc) max_sc = sc;
        }
        __syncthreads();
    }
    // Broadcast max_sc and compute softmax
    if (d == 0) {
        float sum_e = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            float ev = __expf(s_scores[t] - max_sc);
            s_scores[t] = ev;
            sum_e += ev;
        }
        float inv_e = 1.0f / (sum_e + 1e-12f);
        for (int t = 0; t < seq_len; t++) s_scores[t] *= inv_e;
    }
    __syncthreads();

    // Weighted sum of V
    float acc = 0.0f;
    for (int t = 0; t < seq_len; t++) {
        acc = fmaf(s_scores[t], __bfloat162float(V_base[(size_t)t * 256ULL + d]), acc);
    }
    out[qh * 256 + d] = acc * sigmoid_f(gval);
}

/* Fast single-block argmax over V=248,320 logits */
__global__ void argmax_kernel(const float *__restrict__ logits, int V, int *__restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

/* ============================================================================
 * 3. Zero-Python 40-Layer C++/CUDA Engine State & Orchestrator
 * ============================================================================ */

typedef struct {
    int is_full_attn;
    // Norms (bf16)
    const __nv_bfloat16 *in_ln, *post_ln;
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
    const __nv_bfloat16 *sh_gate_w, *router_w;
    const __nv_bfloat16 *la_router_w;   // optional trained lookahead router (falls back to router_w)
    const float4 *codebook_gpu;         // optional per-layer 4 KB VQ-4D codebook (falls back to eng->codebook_gpu)
    float out_scale;                    // optional learned MoE output scale (default 1.0f)
    int top_k_override;                 // optional per-layer top_k (0 = use global top_k)
    // Optional resident prologue experts (all 256 experts x 800 KiB in GPU VRAM, NULL if on NVMe!)
    const uint8_t *resident_experts_gpu;
    // Recurrent / KV cache pointers
    float *conv_state;      // (8192, 4)
    float *rec_state;       // (32, 128, 128)
    __nv_bfloat16 *kv_k;    // (2, max_seq, 256)
    __nv_bfloat16 *kv_v;    // (2, max_seq, 256)
} layer_ptrs_t;

typedef struct {
    int n_layers;
    int D;
    int V;
    int max_seq;
    int pos;
    size_t expert_bytes;
    float eps;

    layer_ptrs_t layers[48];
    const __nv_bfloat16 *final_norm;
    const int8_t *lm_head_q;
    const __half *lm_head_s;
    const float4 *codebook_gpu;  // (256,) fp32
    const __half *s512_gpu;
    const __half *s2048_gpu;
    float *cos_all_gpu;          // (max_seq, 64)
    float *sin_all_gpu;          // (max_seq, 64)

    // Pre-allocated GPU scratchpads (zero malloc during decode!)
    float *d_x, *d_xn, *d_h_pa, *d_x_mn, *d_x_la;
    float *d_qkv, *d_qkv_conv, *d_z, *d_a, *d_b, *d_attn_core;
    float *d_fa_q, *d_fa_k, *d_fa_v;
    float *d_sh_g, *d_sh_u, *d_sh_h, *d_sh_out, *d_sh_logit;
    float *d_rlogits, *d_la_logits;
    float *d_x_rot, *d_g_rot, *d_u_rot, *d_h_rot, *d_out_rot, *d_exp_w;
    float *d_logits;
    int *d_argmax;

    // Pinned MAPPED host buffers for tiny router logits (zero D2H memcpy on compute_stream!)
    float *h_rlogits;
    float *h_la_logits;
    float *d_mapped_rlogits;
    float *d_mapped_la_logits;
    float *h_exp_w;
    int *h_argmax;

    uint8_t *host_ring[8];   // 8 x (8 * 800 KiB) page-aligned pinned host buffers
    uint8_t *gpu_ring[4];    // 4 x (8 * 800 KiB) GPU staging slots
    cudaStream_t compute_stream;
    cudaStream_t h2d_stream;
    cudaEvent_t h2d_done[4];
    cudaEvent_t compute_done[4];
    cudaEvent_t router_ready;

    nvme_ring_t nvme;
    int embed_fd;
    __nv_bfloat16 *h_embed_row;
    __nv_bfloat16 *d_embed_row;
} engine_t;

__global__ void bf16_to_f32_kernel(const __nv_bfloat16 *src, float *dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __bfloat162float(src[i]);
}

static void host_topk_softmax(const float *logits, int E, int k_select, int *out_ids, float *out_weights, int normalize_over_k) {
    float max_v = logits[0];
    for (int i = 1; i < E; i++) if (logits[i] > max_v) max_v = logits[i];
    float probs[256];
    float sum = 0.0f;
    for (int i = 0; i < E; i++) {
        probs[i] = expf(logits[i] - max_v);
        sum += probs[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < E; i++) probs[i] *= inv;

    // Find top-8 (for exact raw sum) and top-k_select
    int top8_id[8];
    float top8_p[8];
    for (int j = 0; j < 8; j++) { top8_id[j] = -1; top8_p[j] = -1.0f; }
    for (int i = 0; i < E; i++) {
        float p = probs[i];
        if (p > top8_p[7]) {
            int pos = 7;
            while (pos > 0 && p > top8_p[pos - 1]) {
                top8_p[pos] = top8_p[pos - 1];
                top8_id[pos] = top8_id[pos - 1];
                pos--;
            }
            top8_p[pos] = p;
            top8_id[pos] = i;
        }
    }
    float sum8 = 0.0f;
    for (int j = 0; j < 8; j++) sum8 += top8_p[j];
    float sumk = 0.0f;
    for (int j = 0; j < k_select; j++) {
        out_ids[j] = top8_id[j];
        sumk += top8_p[j];
    }
    float denom = normalize_over_k ? (sumk + 1e-8f) : (sum8 + 1e-8f);
    for (int j = 0; j < k_select; j++) out_weights[j] = top8_p[j] / denom;
}

static void host_fresh_weights_for_ids(const float *logits, int E, int k_select, const int *eids, float *out_weights, int normalize_over_k) {
    float max_v = logits[0];
    for (int i = 1; i < E; i++) if (logits[i] > max_v) max_v = logits[i];
    float probs[256];
    float sum = 0.0f;
    for (int i = 0; i < E; i++) {
        probs[i] = expf(logits[i] - max_v);
        sum += probs[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < E; i++) probs[i] *= inv;

    // Top-8 sum for raw un-renormalized scaling
    float top8_p[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    for (int i = 0; i < E; i++) {
        float p = probs[i];
        if (p > top8_p[7]) {
            int pos = 7;
            while (pos > 0 && p > top8_p[pos - 1]) { top8_p[pos] = top8_p[pos - 1]; pos--; }
            top8_p[pos] = p;
        }
    }
    float sum8 = 0.0f;
    for (int j = 0; j < 8; j++) sum8 += top8_p[j];
    float sumk = 0.0f;
    for (int j = 0; j < k_select; j++) sumk += probs[eids[j]];
    float denom = normalize_over_k ? (sumk + 1e-8f) : (sum8 + 1e-8f);
    for (int j = 0; j < k_select; j++) out_weights[j] = probs[eids[j]] / denom;
}

extern "C" {

void *engine_create(
    int n_layers, int D, int V, int max_seq, size_t expert_bytes, float eps,
    const char *drive0, const char *drive1, const char *embed_path,
    const void *final_norm, const void *lm_head_q, const void *lm_head_s,
    const void *codebook_f32, const void *s512_f16, const void *s2048_f16,
    const void *cos_all_f32, const void *sin_all_f32
) {
    engine_t *eng = (engine_t *)calloc(1, sizeof(engine_t));
    eng->n_layers = n_layers;
    eng->D = D;
    eng->V = V;
    eng->max_seq = max_seq;
    eng->expert_bytes = expert_bytes;
    eng->eps = eps;
    eng->final_norm = (const __nv_bfloat16 *)final_norm;
    eng->lm_head_q = (const int8_t *)lm_head_q;
    eng->lm_head_s = (const __half *)lm_head_s;
    eng->codebook_gpu = (const float4 *)codebook_f32;
    eng->s512_gpu = (const __half *)s512_f16;
    eng->s2048_gpu = (const __half *)s2048_f16;
    eng->cos_all_gpu = (float *)cos_all_f32;
    eng->sin_all_gpu = (float *)sin_all_f32;

    if (nvme_ring_open(&eng->nvme, drive0, drive1) < 0) return NULL;
    eng->embed_fd = open(embed_path, O_RDONLY);
    if (eng->embed_fd < 0) { perror("open embed"); return NULL; }

    CUDA_CHECK(cudaStreamCreate(&eng->compute_stream));
    CUDA_CHECK(cudaStreamCreate(&eng->h2d_stream));
    cudaFuncSetAttribute(deltanet_step_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    for (int i = 0; i < 4; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&eng->h2d_done[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&eng->compute_done[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->router_ready, cudaEventDisableTiming));

    // Allocate device scratchpads
    CUDA_CHECK(cudaMalloc(&eng->d_x, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_xn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_pa, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_x_mn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_x_la, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv_conv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_z, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_a, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_b, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_attn_core, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_q, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_k, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_v, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_g, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_u, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_h, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_out, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_logit, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_rlogits, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_la_logits, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_x_rot, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_g_rot, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_u_rot, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_rot, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_out_rot, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_exp_w, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_logits, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_argmax, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_embed_row, D * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaHostAlloc(&eng->h_rlogits, 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&eng->h_la_logits, 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_mapped_rlogits, eng->h_rlogits, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_mapped_la_logits, eng->h_la_logits, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_exp_w, 8 * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_argmax, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_embed_row, D * sizeof(__nv_bfloat16), cudaHostAllocDefault));

    size_t slot_bytes = 8 * expert_bytes;
    for (int i = 0; i < 8; i++) {
        CUDA_CHECK(cudaHostAlloc(&eng->host_ring[i], slot_bytes, cudaHostAllocDefault));
    }
    for (int i = 0; i < 4; i++) {
        CUDA_CHECK(cudaMalloc(&eng->gpu_ring[i], slot_bytes));
    }
    return eng;
}

void engine_set_layer(
    void *handle, int l, int is_full_attn,
    const void *in_ln, const void *post_ln,
    const void *p0, const void *p1, const void *p2, const void *p3,
    const void *p4, const void *p5, const void *p6, const void *p7,
    const void *p8, const void *p9, const void *p10, const void *p11,
    const void *sh_g_q, const void *sh_g_s, const void *sh_u_q, const void *sh_u_s,
    const void *sh_d_q, const void *sh_d_s, const void *sh_gate_w, const void *router_w,
    const void *resident_experts_gpu
) {
    engine_t *eng = (engine_t *)handle;
    layer_ptrs_t *lp = &eng->layers[l];
    lp->is_full_attn = is_full_attn;
    lp->in_ln = (const __nv_bfloat16 *)in_ln;
    lp->post_ln = (const __nv_bfloat16 *)post_ln;
    if (!is_full_attn) {
        lp->la_qkv_q = (const int8_t *)p0;   lp->la_qkv_s = (const __half *)p1;
        lp->la_z_q   = (const int8_t *)p2;   lp->la_z_s   = (const __half *)p3;
        lp->la_out_q = (const int8_t *)p4;   lp->la_out_s = (const __half *)p5;
        lp->la_a_w   = (const __nv_bfloat16 *)p6;  lp->la_b_w = (const __nv_bfloat16 *)p7;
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
    lp->la_router_w = lp->router_w;
    lp->codebook_gpu = eng->codebook_gpu;
    lp->out_scale = 1.0f;
    lp->top_k_override = 0;
    lp->resident_experts_gpu = (const uint8_t *)resident_experts_gpu;
}

void engine_set_layer_distilled(
    void *handle, int l,
    const void *la_router_w,
    const void *layer_codebook_f32,
    float out_scale,
    int top_k_override
) {
    engine_t *eng = (engine_t *)handle;
    layer_ptrs_t *lp = &eng->layers[l];
    if (la_router_w) lp->la_router_w = (const __nv_bfloat16 *)la_router_w;
    if (layer_codebook_f32) lp->codebook_gpu = (const float4 *)layer_codebook_f32;
    lp->out_scale = out_scale;
    lp->top_k_override = top_k_override;
}

void engine_reset_caches(void *handle) {
    engine_t *eng = (engine_t *)handle;
    for (int l = 0; l < eng->n_layers; l++) {
        layer_ptrs_t *lp = &eng->layers[l];
        if (!lp->is_full_attn) {
            CUDA_CHECK(cudaMemset(lp->conv_state, 0, 8192 * 4 * sizeof(float)));
            CUDA_CHECK(cudaMemset(lp->rec_state, 0, 32 * 128 * 128 * sizeof(float)));
        }
    }
    eng->pos = 0;
}

/* Execute ONE full 40-layer token step inside C++/CUDA with ZERO Python overhead!
 * Returns next greedy token id (or -1 if compute_logits==0 during prompt prefill). */
int engine_step_token(
    void *handle,
    int token_id,
    int top_k,
    int lookahead_k,
    int prologue_layers,
    int compute_logits,
    double *out_nvme_wait_ms
) {
    engine_t *eng = (engine_t *)handle;
    cudaStream_t cs = eng->compute_stream;
    cudaStream_t hs = eng->h2d_stream;
    int D = eng->D;
    int pos = eng->pos;
    uint64_t wait_ns = 0;

    // 1. Read 1 embedding row (4 KB) from embed_tokens_bf16.bin
    off_t emb_off = (off_t)token_id * (off_t)(D * 2);
    if (pread(eng->embed_fd, eng->h_embed_row, D * 2, emb_off) != D * 2) {
        perror("pread embed"); exit(1);
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_row, eng->h_embed_row, D * 2, cudaMemcpyHostToDevice, cs));
    bf16_to_f32_kernel<<<(D + 255) / 256, 256, 0, cs>>>(eng->d_embed_row, eng->d_x, D);

    int prefetched_flag[48];
    int h2d_started[48];
    int prefetched_ids[48][8];
    memset(prefetched_flag, 0, sizeof(prefetched_flag));
    memset(h2d_started, 0, sizeof(h2d_started));

    auto layer_topk = [&](int li) -> int {
        int ov = eng->layers[li].top_k_override;
        return (ov > 0 && top_k != 8) ? ov : top_k;
    };

    for (int l = 0; l < eng->n_layers; l++) {
        layer_ptrs_t *lp = &eng->layers[l];
        int cur_k = layer_topk(l);

        // A. Input RMSNorm + Attention (accumulates directly into d_x -> zero D2D copy!)
        rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, lp->in_ln, eng->d_xn, D, eng->eps);

        if (!lp->is_full_attn) {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->la_qkv_q, lp->la_qkv_s, eng->d_xn, eng->d_qkv, 8192, D);
            int8_gemv_kernel<false><<<4096 / 4, 128, 0, cs>>>(lp->la_z_q,   lp->la_z_s,   eng->d_xn, eng->d_z,   4096, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_a_w, eng->d_xn, eng->d_a, 32, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_b_w, eng->d_xn, eng->d_b, 32, D);
            causal_conv1d_silu_kernel<<<8192 / 256, 256, 0, cs>>>(lp->conv_state, lp->la_conv_w, eng->d_qkv, eng->d_qkv_conv);
            deltanet_step_kernel<<<32, 128, 0, cs>>>(
                eng->d_qkv_conv, eng->d_z, eng->d_a, eng->d_b,
                lp->la_A_log, lp->la_dt_bias, lp->la_norm_w,
                lp->rec_state, eng->d_attn_core, eng->eps
            );
            int8_gemv_kernel<true><<<D / 4, 128, 0, cs>>>(lp->la_out_q, lp->la_out_s, eng->d_attn_core, eng->d_x, D, 4096);
        } else {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->fa_q_q, lp->fa_q_s, eng->d_xn, eng->d_fa_q, 8192, D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_k_q, lp->fa_k_s, eng->d_xn, eng->d_fa_k, 512,  D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_v_q, lp->fa_v_s, eng->d_xn, eng->d_fa_v, 512,  D);
            const float *cos_p = eng->cos_all_gpu + pos * 64;
            const float *sin_p = eng->sin_all_gpu + pos * 64;
            update_kv_cache_kernel<<<2, 256, 0, cs>>>(
                eng->d_fa_k, eng->d_fa_v, lp->fa_k_norm, cos_p, sin_p,
                lp->kv_k, lp->kv_v, pos, eng->max_seq, eng->eps
            );
            full_attn_decode_kernel<<<16, 256, 0, cs>>>(
                eng->d_fa_q, lp->fa_q_norm, cos_p, sin_p,
                lp->kv_k, lp->kv_v, eng->d_attn_core, pos + 1, eng->max_seq, eng->eps
            );
            int8_gemv_kernel<true><<<D / 4, 128, 0, cs>>>(lp->fa_o_q, lp->fa_o_s, eng->d_attn_core, eng->d_x, D, 4096);
        }

        // B. Post-attention RMSNorm + Fresh Router + Optional Lookahead Router (writes directly to mapped host RAM -> ZERO D2H memcpy!)
        rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, lp->post_ln, eng->d_x_mn, D, eng->eps);
        bf16_gemv_kernel<<<256, 32, 0, cs>>>(lp->router_w, eng->d_x_mn, eng->d_mapped_rlogits, 256, D);

        int tgt_l = l + lookahead_k;
        int do_la = (lookahead_k > 0 && tgt_l >= prologue_layers && tgt_l < eng->n_layers && !eng->layers[tgt_l].resident_experts_gpu);
        if (do_la) {
            layer_ptrs_t *lt = &eng->layers[tgt_l];
            rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, lt->post_ln, eng->d_x_la, D, eng->eps);
            bf16_gemv_kernel<<<256, 32, 0, cs>>>(lt->la_router_w, eng->d_x_la, eng->d_mapped_la_logits, 256, D);
        }
        // Signal router_ready BEFORE shared_expert + FWHT so CPU overlaps io_uring & H2D with GPU!
        CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));

        // Queue fused shared expert + input 1D FWHT on compute_stream while CPU polls NVMe & router!
        int8_swiglu_gemv_kernel<<<512 / 2, 64, 0, cs>>>(lp->sh_g_q, lp->sh_g_s, lp->sh_u_q, lp->sh_u_s, eng->d_x_mn, eng->d_sh_h, 512, D);
        int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->sh_d_q, lp->sh_d_s, eng->d_sh_h, eng->d_sh_out, D, 512);
        bf16_gemv_kernel<<<1, 32, 0, cs>>>(lp->sh_gate_w, eng->d_x_mn, eng->d_sh_logit, 1, D);
        fwht_2048_kernel<0><<<1, 512, 0, cs>>>(eng->d_x_mn, eng->s2048_gpu, eng->d_x_rot);

        // WHILE GPU runs attention + router (~0.17 ms), proactively kick off H2D for l..l+2 as soon as worker marks ready!
        auto pump_h2d = [&]() {
            for (int f = l; f < eng->n_layers && f <= l + 2; f++) {
                if (prefetched_flag[f] && !h2d_started[f] && nvme_ring_is_ready(&eng->nvme, f)) {
                    int fg = f & 3;
                    int fh = f & 7;
                    size_t f_bytes = (size_t)layer_topk(f) * eng->expert_bytes;
                    CUDA_CHECK(cudaStreamWaitEvent(hs, eng->compute_done[fg], 0));
                    CUDA_CHECK(cudaMemcpyAsync(eng->gpu_ring[fg], eng->host_ring[fh], f_bytes, cudaMemcpyHostToDevice, hs));
                    CUDA_CHECK(cudaEventRecord(eng->h2d_done[fg], hs));
                    h2d_started[f] = 1;
                }
            }
        };
        pump_h2d();
        while (cudaEventQuery(eng->router_ready) == cudaErrorNotReady) {
            pump_h2d();
        }
        pump_h2d();

        // Dispatch lookahead NVMe read for layer tgt_l RIGHT NOW!
        if (do_la) {
            float dummy_w[8];
            int tgt_k = layer_topk(tgt_l);
            host_topk_softmax(eng->h_la_logits, 256, tgt_k, prefetched_ids[tgt_l], dummy_w, 0);
            prefetched_flag[tgt_l] = 1;
            nvme_ring_submit(&eng->nvme, tgt_l, tgt_l, tgt_k, prefetched_ids[tgt_l], eng->expert_bytes, eng->host_ring[tgt_l & 7]);
        }

        // Determine layer l's experts & weights
        int cur_ids[8];
        Float8 exp_w_val;
        memset(&exp_w_val, 0, sizeof(exp_w_val));
        int norm_over_k = (cur_k == 8) ? 1 : 0;
        if (prefetched_flag[l]) {
            memcpy(cur_ids, prefetched_ids[l], cur_k * sizeof(int));
            host_fresh_weights_for_ids(eng->h_rlogits, 256, cur_k, cur_ids, exp_w_val.v, norm_over_k);
        } else {
            host_topk_softmax(eng->h_rlogits, 256, cur_k, cur_ids, exp_w_val.v, norm_over_k);
        }
        if (lp->out_scale != 1.0f && cur_k != 8) {
            for (int i = 0; i < cur_k; i++) exp_w_val.v[i] *= lp->out_scale;
        }

        // Fetch layer l's experts into GPU staging slot (from resident VRAM prologue OR dual NVMe!)
        int g_slot = l & 3;
        size_t cur_bytes = (size_t)cur_k * eng->expert_bytes;
        if (lp->resident_experts_gpu != NULL) {
            for (int i = 0; i < cur_k; i++) {
                CUDA_CHECK(cudaMemcpyAsync(
                    eng->gpu_ring[g_slot] + (size_t)i * eng->expert_bytes,
                    lp->resident_experts_gpu + (size_t)cur_ids[i] * eng->expert_bytes,
                    eng->expert_bytes, cudaMemcpyDeviceToDevice, cs
                ));
            }
        } else {
            int h_slot = l & 7;
            if (!prefetched_flag[l]) {
                nvme_ring_submit(&eng->nvme, l, l, cur_k, cur_ids, eng->expert_bytes, eng->host_ring[h_slot]);
            }
            if (!h2d_started[l]) {
                uint64_t tw0 = now_ns();
                nvme_ring_wait(&eng->nvme, l);
                wait_ns += now_ns() - tw0;
                CUDA_CHECK(cudaStreamWaitEvent(hs, eng->compute_done[g_slot], 0));
                CUDA_CHECK(cudaMemcpyAsync(eng->gpu_ring[g_slot], eng->host_ring[h_slot], cur_bytes, cudaMemcpyHostToDevice, hs));
                CUDA_CHECK(cudaEventRecord(eng->h2d_done[g_slot], hs));
                h2d_started[l] = 1;
            }
            CUDA_CHECK(cudaStreamWaitEvent(cs, eng->h2d_done[g_slot], 0));
        }

        // Execute fused VQ-4D SwiGLU + 1D Butterfly FWHT + residual add directly into d_x! (ZERO H2D/D2H on cs!)
        vq4d_gate_up_kernel<<<512 / 8, 256, 0, cs>>>(
            eng->gpu_ring[g_slot], lp->codebook_gpu, eng->d_x_rot,
            eng->d_g_rot, eng->d_u_rot, cur_k, (int)eng->expert_bytes
        );
        fwht_512_swiglu_kernel<<<cur_k, 256, 0, cs>>>(eng->d_g_rot, eng->d_u_rot, eng->s512_gpu, eng->d_h_rot);
        vq4d_down_acc_kernel<<<2048 / 16, 256, 0, cs>>>(
            eng->gpu_ring[g_slot], lp->codebook_gpu, eng->d_h_rot, exp_w_val,
            eng->d_out_rot, cur_k, (int)eng->expert_bytes
        );
        CUDA_CHECK(cudaEventRecord(eng->compute_done[g_slot], cs));

        // Add routed output (un-rotated via FWHT_2048) + gated shared_expert directly into d_x!
        fwht_2048_kernel<1><<<1, 512, 0, cs>>>(eng->d_out_rot, eng->s2048_gpu, eng->d_x);
        gated_residual_add_kernel<<<D / 256, 256, 0, cs>>>(eng->d_x, eng->d_sh_out, eng->d_sh_logit, D);
    }

    eng->pos++;
    if (out_nvme_wait_ms) *out_nvme_wait_ms = (double)wait_ns / 1e6;

    if (!compute_logits) {
        CUDA_CHECK(cudaStreamSynchronize(cs));
        return -1;
    }

    // Final RMSNorm + Fused INT8 lm_head (248,320 x 2048) + GPU Argmax!
    rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, eng->final_norm, eng->d_xn, D, eng->eps);
    int8_gemv_kernel<false><<<(eng->V + 3) / 4, 128, 0, cs>>>(eng->lm_head_q, eng->lm_head_s, eng->d_xn, eng->d_logits, eng->V, D);
    argmax_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, eng->d_argmax);
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    return *eng->h_argmax;
}

void engine_copy_logits(void *handle, float *host_dst) {
    engine_t *eng = (engine_t *)handle;
    CUDA_CHECK(cudaMemcpy(host_dst, eng->d_logits, (size_t)eng->V * sizeof(float), cudaMemcpyDeviceToHost));
}

/* Detailed per-component profiler for 1 token step (synchronizes between phases for exact attribution) */
void engine_profile_token(
    void *handle,
    int token_id,
    int top_k,
    int lookahead_k,
    int prologue_layers,
    double *out_ms  // [8]: attn_lin, attn_full, router_d2h, shared_fwht, nvme_wait, h2d_copy, vq4d_moe, lm_head
) {
    engine_t *eng = (engine_t *)handle;
    cudaStream_t cs = eng->compute_stream;
    int D = eng->D;
    int pos = eng->pos;
    for (int i = 0; i < 8; i++) out_ms[i] = 0.0;

    off_t emb_off = (off_t)token_id * (off_t)(D * 2);
    if (pread(eng->embed_fd, eng->h_embed_row, D * 2, emb_off) != D * 2) exit(1);
    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_row, eng->h_embed_row, D * 2, cudaMemcpyHostToDevice, cs));
    bf16_to_f32_kernel<<<(D + 255) / 256, 256, 0, cs>>>(eng->d_embed_row, eng->d_x, D);
    CUDA_CHECK(cudaStreamSynchronize(cs));

    int prefetched_flag[48] = {0};
    int prefetched_ids[48][8];
    size_t n_bytes = (size_t)top_k * eng->expert_bytes;

    for (int l = 0; l < eng->n_layers; l++) {
        layer_ptrs_t *lp = &eng->layers[l];
        uint64_t t0 = now_ns();
        rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, lp->in_ln, eng->d_xn, D, eng->eps);
        if (!lp->is_full_attn) {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->la_qkv_q, lp->la_qkv_s, eng->d_xn, eng->d_qkv, 8192, D);
            int8_gemv_kernel<false><<<4096 / 4, 128, 0, cs>>>(lp->la_z_q,   lp->la_z_s,   eng->d_xn, eng->d_z,   4096, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_a_w, eng->d_xn, eng->d_a, 32, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_b_w, eng->d_xn, eng->d_b, 32, D);
            causal_conv1d_silu_kernel<<<8192 / 256, 256, 0, cs>>>(lp->conv_state, lp->la_conv_w, eng->d_qkv, eng->d_qkv_conv);
            deltanet_step_kernel<<<32, 128, 0, cs>>>(
                eng->d_qkv_conv, eng->d_z, eng->d_a, eng->d_b,
                lp->la_A_log, lp->la_dt_bias, lp->la_norm_w,
                lp->rec_state, eng->d_attn_core, eng->eps
            );
            int8_gemv_kernel<true><<<D / 4, 128, 0, cs>>>(lp->la_out_q, lp->la_out_s, eng->d_attn_core, eng->d_x, D, 4096);
            CUDA_CHECK(cudaStreamSynchronize(cs));
            out_ms[0] += (double)(now_ns() - t0) / 1e6;
        } else {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->fa_q_q, lp->fa_q_s, eng->d_xn, eng->d_fa_q, 8192, D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_k_q, lp->fa_k_s, eng->d_xn, eng->d_fa_k, 512,  D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_v_q, lp->fa_v_s, eng->d_xn, eng->d_fa_v, 512,  D);
            const float *cos_p = eng->cos_all_gpu + pos * 64;
            const float *sin_p = eng->sin_all_gpu + pos * 64;
            update_kv_cache_kernel<<<2, 256, 0, cs>>>(
                eng->d_fa_k, eng->d_fa_v, lp->fa_k_norm, cos_p, sin_p,
                lp->kv_k, lp->kv_v, pos, eng->max_seq, eng->eps
            );
            full_attn_decode_kernel<<<16, 256, 0, cs>>>(
                eng->d_fa_q, lp->fa_q_norm, cos_p, sin_p,
                lp->kv_k, lp->kv_v, eng->d_attn_core, pos + 1, eng->max_seq, eng->eps
            );
            int8_gemv_kernel<true><<<D / 4, 128, 0, cs>>>(lp->fa_o_q, lp->fa_o_s, eng->d_attn_core, eng->d_x, D, 4096);
            CUDA_CHECK(cudaStreamSynchronize(cs));
            out_ms[1] += (double)(now_ns() - t0) / 1e6;
        }

        t0 = now_ns();
        rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, lp->post_ln, eng->d_x_mn, D, eng->eps);
        bf16_gemv_kernel<<<256, 32, 0, cs>>>(lp->router_w, eng->d_x_mn, eng->d_rlogits, 256, D);
        CUDA_CHECK(cudaMemcpyAsync(eng->h_rlogits, eng->d_rlogits, 256 * sizeof(float), cudaMemcpyDeviceToHost, cs));
        int tgt_l = l + lookahead_k;
        int do_la = (lookahead_k > 0 && tgt_l >= prologue_layers && tgt_l < eng->n_layers && !eng->layers[tgt_l].resident_experts_gpu);
        if (do_la) {
            layer_ptrs_t *lt = &eng->layers[tgt_l];
            rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, lt->post_ln, eng->d_x_la, D, eng->eps);
            bf16_gemv_kernel<<<256, 32, 0, cs>>>(lt->router_w, eng->d_x_la, eng->d_la_logits, 256, D);
            CUDA_CHECK(cudaMemcpyAsync(eng->h_la_logits, eng->d_la_logits, 256 * sizeof(float), cudaMemcpyDeviceToHost, cs));
        }
        CUDA_CHECK(cudaStreamSynchronize(cs));
        out_ms[2] += (double)(now_ns() - t0) / 1e6;

        if (do_la) {
            float dummy_w[8];
            host_topk_softmax(eng->h_la_logits, 256, top_k, prefetched_ids[tgt_l], dummy_w, 0);
            prefetched_flag[tgt_l] = 1;
            nvme_ring_submit(&eng->nvme, tgt_l, tgt_l, top_k, prefetched_ids[tgt_l], eng->expert_bytes, eng->host_ring[tgt_l & 7]);
        }

        t0 = now_ns();
        int8_swiglu_gemv_kernel<<<512 / 2, 64, 0, cs>>>(lp->sh_g_q, lp->sh_g_s, lp->sh_u_q, lp->sh_u_s, eng->d_x_mn, eng->d_sh_h, 512, D);
        int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->sh_d_q, lp->sh_d_s, eng->d_sh_h, eng->d_sh_out, D, 512);
        bf16_gemv_kernel<<<1, 32, 0, cs>>>(lp->sh_gate_w, eng->d_x_mn, eng->d_sh_logit, 1, D);
        fwht_2048_kernel<0><<<1, 512, 0, cs>>>(eng->d_x_mn, eng->s2048_gpu, eng->d_x_rot);
        CUDA_CHECK(cudaStreamSynchronize(cs));
        out_ms[3] += (double)(now_ns() - t0) / 1e6;

        int cur_ids[8];
        Float8 exp_w_val;
        memset(&exp_w_val, 0, sizeof(exp_w_val));
        int norm_over_k = (top_k == 8) ? 1 : 0;
        if (prefetched_flag[l]) {
            memcpy(cur_ids, prefetched_ids[l], top_k * sizeof(int));
            host_fresh_weights_for_ids(eng->h_rlogits, 256, top_k, cur_ids, exp_w_val.v, norm_over_k);
        } else {
            host_topk_softmax(eng->h_rlogits, 256, top_k, cur_ids, exp_w_val.v, norm_over_k);
        }
        if (lp->out_scale != 1.0f) {
            for (int i = 0; i < top_k; i++) exp_w_val.v[i] *= lp->out_scale;
        }

        int g_slot = l & 3;
        if (lp->resident_experts_gpu != NULL) {
            t0 = now_ns();
            for (int i = 0; i < top_k; i++) {
                CUDA_CHECK(cudaMemcpyAsync(
                    eng->gpu_ring[g_slot] + (size_t)i * eng->expert_bytes,
                    lp->resident_experts_gpu + (size_t)cur_ids[i] * eng->expert_bytes,
                    eng->expert_bytes, cudaMemcpyDeviceToDevice, cs
                ));
            }
            CUDA_CHECK(cudaStreamSynchronize(cs));
            out_ms[5] += (double)(now_ns() - t0) / 1e6;
        } else {
            int h_slot = l & 7;
            if (!prefetched_flag[l]) nvme_ring_submit(&eng->nvme, l, l, top_k, cur_ids, eng->expert_bytes, eng->host_ring[h_slot]);
            t0 = now_ns();
            nvme_ring_wait(&eng->nvme, l);
            out_ms[4] += (double)(now_ns() - t0) / 1e6;
            t0 = now_ns();
            CUDA_CHECK(cudaMemcpyAsync(eng->gpu_ring[g_slot], eng->host_ring[h_slot], n_bytes, cudaMemcpyHostToDevice, cs));
            CUDA_CHECK(cudaStreamSynchronize(cs));
            out_ms[5] += (double)(now_ns() - t0) / 1e6;
        }

        t0 = now_ns();
        vq4d_gate_up_kernel<<<512 / 8, 256, 0, cs>>>(
            eng->gpu_ring[g_slot], eng->codebook_gpu, eng->d_x_rot,
            eng->d_g_rot, eng->d_u_rot, top_k, (int)eng->expert_bytes
        );
        fwht_512_swiglu_kernel<<<top_k, 256, 0, cs>>>(eng->d_g_rot, eng->d_u_rot, eng->s512_gpu, eng->d_h_rot);
        vq4d_down_acc_kernel<<<2048 / 16, 256, 0, cs>>>(
            eng->gpu_ring[g_slot], eng->codebook_gpu, eng->d_h_rot, exp_w_val,
            eng->d_out_rot, top_k, (int)eng->expert_bytes
        );
        fwht_2048_kernel<1><<<1, 512, 0, cs>>>(eng->d_out_rot, eng->s2048_gpu, eng->d_x);
        gated_residual_add_kernel<<<D / 256, 256, 0, cs>>>(eng->d_x, eng->d_sh_out, eng->d_sh_logit, D);
        CUDA_CHECK(cudaStreamSynchronize(cs));
        out_ms[6] += (double)(now_ns() - t0) / 1e6;
    }

    uint64_t t0 = now_ns();
    rms_norm_zero_centered_kernel<<<1, 256, 0, cs>>>(eng->d_x, eng->final_norm, eng->d_xn, D, eng->eps);
    int8_gemv_kernel<false><<<(eng->V + 3) / 4, 128, 0, cs>>>(eng->lm_head_q, eng->lm_head_s, eng->d_xn, eng->d_logits, eng->V, D);
    argmax_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, eng->d_argmax);
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    out_ms[7] += (double)(now_ns() - t0) / 1e6;
    eng->pos++;
}

void engine_destroy(void *handle) {
    engine_t *eng = (engine_t *)handle;
    if (!eng) return;
    nvme_ring_close(&eng->nvme);
    close(eng->embed_fd);
    for (int l = 0; l < eng->n_layers; l++) {
        if (eng->layers[l].conv_state) cudaFree(eng->layers[l].conv_state);
        if (eng->layers[l].rec_state) cudaFree(eng->layers[l].rec_state);
        if (eng->layers[l].kv_k) cudaFree(eng->layers[l].kv_k);
        if (eng->layers[l].kv_v) cudaFree(eng->layers[l].kv_v);
    }
    for (int i = 0; i < 8; i++) cudaFreeHost(eng->host_ring[i]);
    for (int i = 0; i < 4; i++) {
        cudaFree(eng->gpu_ring[i]);
        cudaEventDestroy(eng->h2d_done[i]);
        cudaEventDestroy(eng->compute_done[i]);
    }
    cudaEventDestroy(eng->router_ready);
    cudaStreamDestroy(eng->compute_stream);
    cudaStreamDestroy(eng->h2d_stream);
    free(eng);
}

}  // extern "C"
