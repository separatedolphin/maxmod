/*
 * libnvme_ring.so: Async io_uring + O_DIRECT striped NVMe expert loader for Python/PyTorch.
 *
 * Allows a Python/CUDA decode loop to submit layer (l + k)'s expert reads into pinned CUDA
 * host buffers asynchronously and wait specifically for layer l's completion tag!
 *
 * Compile:
 *   gcc -O3 -shared -fPIC -Wall -o libnvme_ring.so nvme_ring.c
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int io_uring_setup_sys(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int io_uring_enter_sys(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

typedef struct {
    int ring_fd;
    unsigned *sq_head, *sq_tail, *sq_ring_mask, *sq_array;
    struct io_uring_sqe *sqes;
    unsigned *cq_head, *cq_tail, *cq_ring_mask;
    struct io_uring_cqe *cqes;
    void *sq_ptr, *cq_ptr;
    size_t sq_sz, cq_sz, sqes_sz;

    int nfds;
    int fds[4];
    char paths[4][512];
    size_t file_size;
    int pending_per_tag[256];
    int total_in_flight;
} nvme_ctx_t;

static int create_backing_file(const char *path, size_t size_bytes) {
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
    if (fd < 0) {
        perror("open backing file O_DIRECT");
        return -1;
    }
    size_t chunk = 4 * 1024 * 1024;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, chunk) != 0) {
        close(fd);
        return -1;
    }
    uint64_t *p = (uint64_t *)buf;
    uint64_t seed = 0xfeedfacecafebeefULL;
    for (size_t i = 0; i < chunk / 8; i++) p[i] = xorshift64(&seed);
    for (size_t off = 0; off < size_bytes; off += chunk) {
        p[0] = off ^ 0x13579bdfULL;
        if (pwrite(fd, buf, chunk, (off_t)off) != (ssize_t)chunk) {
            perror("pwrite backing file");
            free(buf);
            close(fd);
            return -1;
        }
    }
    fsync(fd);
    free(buf);
    return fd;
}

void *nvme_init(int nfds, const char **paths, size_t file_size_bytes) {
    nvme_ctx_t *ctx = calloc(1, sizeof(nvme_ctx_t));
    if (!ctx) return NULL;
    ctx->nfds = nfds;
    ctx->file_size = file_size_bytes;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    ctx->ring_fd = io_uring_setup_sys(256, &p);
    if (ctx->ring_fd < 0) {
        perror("io_uring_setup");
        free(ctx);
        return NULL;
    }
    ctx->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    ctx->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    ctx->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);

    ctx->sq_ptr = mmap(0, ctx->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ctx->ring_fd, IORING_OFF_SQ_RING);
    ctx->cq_ptr = mmap(0, ctx->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ctx->ring_fd, IORING_OFF_CQ_RING);
    ctx->sqes = mmap(0, ctx->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ctx->ring_fd, IORING_OFF_SQES);
    if (ctx->sq_ptr == MAP_FAILED || ctx->cq_ptr == MAP_FAILED || ctx->sqes == MAP_FAILED) {
        perror("mmap io_uring");
        close(ctx->ring_fd);
        free(ctx);
        return NULL;
    }
    ctx->sq_head = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.head);
    ctx->sq_tail = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.tail);
    ctx->sq_ring_mask = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.ring_mask);
    ctx->sq_array = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.array);

    ctx->cq_head = (unsigned *)((char *)ctx->cq_ptr + p.cq_off.head);
    ctx->cq_tail = (unsigned *)((char *)ctx->cq_ptr + p.cq_off.tail);
    ctx->cq_ring_mask = (unsigned *)((char *)ctx->cq_ptr + p.cq_off.ring_mask);
    ctx->cqes = (struct io_uring_cqe *)((char *)ctx->cq_ptr + p.cq_off.cqes);

    for (int i = 0; i < nfds; i++) {
        strncpy(ctx->paths[i], paths[i], sizeof(ctx->paths[i]) - 1);
        ctx->fds[i] = create_backing_file(paths[i], file_size_bytes);
        if (ctx->fds[i] < 0) return NULL;
    }
    return ctx;
}

void *nvme_open_existing(int nfds, const char **paths) {
    nvme_ctx_t *ctx = calloc(1, sizeof(nvme_ctx_t));
    if (!ctx) return NULL;
    ctx->nfds = nfds;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    ctx->ring_fd = io_uring_setup_sys(256, &p);
    if (ctx->ring_fd < 0) {
        perror("io_uring_setup");
        free(ctx);
        return NULL;
    }
    ctx->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    ctx->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    ctx->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);

    ctx->sq_ptr = mmap(0, ctx->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ctx->ring_fd, IORING_OFF_SQ_RING);
    ctx->cq_ptr = mmap(0, ctx->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ctx->ring_fd, IORING_OFF_CQ_RING);
    ctx->sqes = mmap(0, ctx->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ctx->ring_fd, IORING_OFF_SQES);
    if (ctx->sq_ptr == MAP_FAILED || ctx->cq_ptr == MAP_FAILED || ctx->sqes == MAP_FAILED) {
        perror("mmap io_uring");
        close(ctx->ring_fd);
        free(ctx);
        return NULL;
    }
    ctx->sq_head = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.head);
    ctx->sq_tail = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.tail);
    ctx->sq_ring_mask = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.ring_mask);
    ctx->sq_array = (unsigned *)((char *)ctx->sq_ptr + p.sq_off.array);

    ctx->cq_head = (unsigned *)((char *)ctx->cq_ptr + p.cq_off.head);
    ctx->cq_tail = (unsigned *)((char *)ctx->cq_ptr + p.cq_off.tail);
    ctx->cq_ring_mask = (unsigned *)((char *)ctx->cq_ptr + p.cq_off.ring_mask);
    ctx->cqes = (struct io_uring_cqe *)((char *)ctx->cq_ptr + p.cq_off.cqes);

    for (int i = 0; i < nfds; i++) {
        strncpy(ctx->paths[i], paths[i], sizeof(ctx->paths[i]) - 1);
        ctx->fds[i] = open(paths[i], O_RDONLY | O_DIRECT);
        if (ctx->fds[i] < 0) {
            perror("open existing O_RDONLY|O_DIRECT");
            return NULL;
        }
    }
    return ctx;
}

/*
 * Submit n_reads asynchronous O_DIRECT reads tagged with `tag` (0..255).
 * Each read splits an expert blob into `sub_bs` chunks (e.g. 256 KB) striped across drives
 * for optimal dual-NVMe bandwidth!
 */
int nvme_submit_batch(
    void *handle,
    int tag,
    int n_reads,
    const int *drive_ids,
    const uint64_t *offsets,
    const uint32_t *lengths,
    const uint64_t *dst_addrs
) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)handle;
    int t = tag & 255;
    unsigned sq_tail = *ctx->sq_tail;
    unsigned sq_mask = *ctx->sq_ring_mask;

    for (int i = 0; i < n_reads; i++) {
        unsigned idx = sq_tail & sq_mask;
        struct io_uring_sqe *sqe = &ctx->sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = ctx->fds[drive_ids[i] % ctx->nfds];
        sqe->addr = dst_addrs[i];
        sqe->len = lengths[i];
        sqe->off = offsets[i];
        sqe->user_data = (uint64_t)t;
        ctx->sq_array[idx] = idx;
        sq_tail++;
        ctx->pending_per_tag[t]++;
        ctx->total_in_flight++;
    }
    __atomic_store_n(ctx->sq_tail, sq_tail, __ATOMIC_RELEASE);
    int ret = io_uring_enter_sys(ctx->ring_fd, (unsigned)n_reads, 0, 0);
    return ret;
}

static void drain_cqes(nvme_ctx_t *ctx) {
    unsigned cq_head = *ctx->cq_head;
    unsigned cq_tail = __atomic_load_n(ctx->cq_tail, __ATOMIC_ACQUIRE);
    unsigned cq_mask = *ctx->cq_ring_mask;
    while (cq_head != cq_tail) {
        struct io_uring_cqe *cqe = &ctx->cqes[cq_head & cq_mask];
        if (cqe->res < 0) {
            fprintf(stderr, "nvme_ring CQE error: %d\n", cqe->res);
        }
        int t = (int)(cqe->user_data & 255);
        ctx->pending_per_tag[t]--;
        ctx->total_in_flight--;
        cq_head++;
    }
    __atomic_store_n(ctx->cq_head, cq_head, __ATOMIC_RELEASE);
}

int nvme_wait_tag(void *handle, int tag) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)handle;
    int t = tag & 255;
    drain_cqes(ctx);
    while (ctx->pending_per_tag[t] > 0) {
        io_uring_enter_sys(ctx->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
        drain_cqes(ctx);
    }
    return 0;
}

void nvme_close(void *handle, int unlink_files) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)handle;
    if (!ctx) return;
    while (ctx->total_in_flight > 0) {
        io_uring_enter_sys(ctx->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
        drain_cqes(ctx);
    }
    for (int i = 0; i < ctx->nfds; i++) {
        close(ctx->fds[i]);
        if (unlink_files) unlink(ctx->paths[i]);
    }
    munmap(ctx->sqes, ctx->sqes_sz);
    munmap(ctx->cq_ptr, ctx->cq_sz);
    munmap(ctx->sq_ptr, ctx->sq_sz);
    close(ctx->ring_fd);
    free(ctx);
}
