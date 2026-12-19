/*
 * Direct io_uring + O_DIRECT NVMe knee-curve benchmark (zero external deps).
 * Measures honest NAND random-read bandwidth (GB/s), IOPS, p50 and p99 latency
 * across (block_size x queue_depth), bypassing OS page cache and sparse-extent tricks.
 *
 * Usage:
 *   gcc -O3 -o bench_nvme bench_nvme.c -lpthread
 *   ./bench_nvme /path/to/tmpfile1 [optional_path_to_tmpfile2_for_dual_nvme]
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
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int io_uring_setup_sys(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int io_uring_enter_sys(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

typedef struct {
    int ring_fd;
    unsigned *sq_head, *sq_tail, *sq_ring_mask, *sq_array;
    struct io_uring_sqe *sqes;
    unsigned *cq_head, *cq_tail, *cq_ring_mask;
    struct io_uring_cqe *cqes;
    void *sq_ptr, *cq_ptr;
    size_t sq_sz, cq_sz, sqes_sz;
} ring_t;

static int ring_init(ring_t *r, unsigned entries) {
    memset(r, 0, sizeof(*r));
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    r->ring_fd = io_uring_setup_sys(entries, &p);
    if (r->ring_fd < 0) {
        perror("io_uring_setup");
        return -1;
    }
    r->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    r->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    r->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);

    r->sq_ptr = mmap(0, r->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->ring_fd, IORING_OFF_SQ_RING);
    r->cq_ptr = mmap(0, r->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->ring_fd, IORING_OFF_CQ_RING);
    r->sqes = mmap(0, r->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->ring_fd, IORING_OFF_SQES);
    if (r->sq_ptr == MAP_FAILED || r->cq_ptr == MAP_FAILED || r->sqes == MAP_FAILED) {
        perror("mmap io_uring");
        return -1;
    }
    r->sq_head = (unsigned *)((char *)r->sq_ptr + p.sq_off.head);
    r->sq_tail = (unsigned *)((char *)r->sq_ptr + p.sq_off.tail);
    r->sq_ring_mask = (unsigned *)((char *)r->sq_ptr + p.sq_off.ring_mask);
    r->sq_array = (unsigned *)((char *)r->sq_ptr + p.sq_off.array);

    r->cq_head = (unsigned *)((char *)r->cq_ptr + p.cq_off.head);
    r->cq_tail = (unsigned *)((char *)r->cq_ptr + p.cq_off.tail);
    r->cq_ring_mask = (unsigned *)((char *)r->cq_ptr + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)((char *)r->cq_ptr + p.cq_off.cqes);
    return 0;
}

static void ring_close(ring_t *r) {
    munmap(r->sqes, r->sqes_sz);
    munmap(r->cq_ptr, r->cq_sz);
    munmap(r->sq_ptr, r->sq_sz);
    close(r->ring_fd);
}

static int create_filled_file(const char *path, size_t size_bytes) {
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
    if (fd < 0) {
        perror("open write O_DIRECT");
        return -1;
    }
    size_t chunk = 4 * 1024 * 1024;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, chunk) != 0) {
        close(fd);
        return -1;
    }
    uint64_t *p = (uint64_t *)buf;
    uint64_t seed = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < chunk / 8; i++) p[i] = xorshift64(&seed);

    for (size_t off = 0; off < size_bytes; off += chunk) {
        /* Vary first word per chunk so dedup/compression can't cheat */
        p[0] = off ^ 0xdeadbeefcafeULL;
        ssize_t w = pwrite(fd, buf, chunk, (off_t)off);
        if (w != (ssize_t)chunk) {
            perror("pwrite");
            free(buf);
            close(fd);
            return -1;
        }
    }
    fsync(fd);
    free(buf);
    return fd;
}

static void run_cell(int *fds, int nfds, size_t file_size, size_t bs, int qd, double duration_s) {
    ring_t ring;
    unsigned entries = 256;
    if (ring_init(&ring, entries) < 0) exit(1);

    void **bufs = calloc((size_t)qd, sizeof(void *));
    uint64_t *submit_ts = calloc((size_t)qd, sizeof(uint64_t));
    for (int i = 0; i < qd; i++) {
        if (posix_memalign(&bufs[i], 4096, bs) != 0) exit(1);
        memset(bufs[i], 0, bs);
    }

    size_t max_lats = 250000;
    uint64_t *lats = malloc(max_lats * sizeof(uint64_t));
    size_t n_lats = 0;

    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (bs * 31 + (uint64_t)qd * 17);
    size_t n_blocks = file_size / bs;

    uint64_t t_start = now_ns();
    uint64_t t_end_target = t_start + (uint64_t)(duration_s * 1e9);
    int in_flight = 0;
    uint64_t completed = 0;

    /* Submit initial QD reads */
    unsigned sq_tail = *ring.sq_tail;
    unsigned sq_mask = *ring.sq_ring_mask;
    for (int slot = 0; slot < qd; slot++) {
        unsigned idx = sq_tail & sq_mask;
        struct io_uring_sqe *sqe = &ring.sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = fds[slot % nfds];
        sqe->addr = (uint64_t)(uintptr_t)bufs[slot];
        sqe->len = (unsigned)bs;
        sqe->off = (xorshift64(&rng) % n_blocks) * bs;
        sqe->user_data = (uint64_t)slot;
        ring.sq_array[idx] = idx;
        submit_ts[slot] = now_ns();
        sq_tail++;
        in_flight++;
    }
    __atomic_store_n(ring.sq_tail, sq_tail, __ATOMIC_RELEASE);
    io_uring_enter_sys(ring.ring_fd, (unsigned)qd, 1, IORING_ENTER_GETEVENTS);

    int stopping = 0;
    while (in_flight > 0) {
        unsigned cq_head = *ring.cq_head;
        unsigned cq_tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
        unsigned cq_mask = *ring.cq_ring_mask;
        unsigned to_submit = 0;
        uint64_t now = now_ns();
        if (now >= t_end_target) stopping = 1;

        while (cq_head != cq_tail) {
            struct io_uring_cqe *cqe = &ring.cqes[cq_head & cq_mask];
            if (cqe->res != (int)bs) {
                fprintf(stderr, "Read error: res=%d (expected %zu)\n", cqe->res, bs);
                exit(1);
            }
            int slot = (int)cqe->user_data;
            uint64_t lat = now - submit_ts[slot];
            if (n_lats < max_lats) lats[n_lats++] = lat;
            completed++;
            in_flight--;
            cq_head++;

            if (!stopping) {
                unsigned idx = sq_tail & sq_mask;
                struct io_uring_sqe *sqe = &ring.sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = IORING_OP_READ;
                sqe->fd = fds[(completed + (uint64_t)slot) % (uint64_t)nfds];
                sqe->addr = (uint64_t)(uintptr_t)bufs[slot];
                sqe->len = (unsigned)bs;
                sqe->off = (xorshift64(&rng) % n_blocks) * bs;
                sqe->user_data = (uint64_t)slot;
                ring.sq_array[idx] = idx;
                submit_ts[slot] = now;
                sq_tail++;
                to_submit++;
                in_flight++;
            }
        }
        __atomic_store_n(ring.cq_head, cq_head, __ATOMIC_RELEASE);
        if (to_submit > 0) {
            __atomic_store_n(ring.sq_tail, sq_tail, __ATOMIC_RELEASE);
            io_uring_enter_sys(ring.ring_fd, to_submit, 1, IORING_ENTER_GETEVENTS);
        } else if (in_flight > 0) {
            io_uring_enter_sys(ring.ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
        }
    }

    double elapsed = (double)(now_ns() - t_start) / 1e9;
    double gbps = ((double)completed * (double)bs) / (elapsed * 1e9);
    double kiops = ((double)completed / elapsed) / 1e3;

    qsort(lats, n_lats, sizeof(uint64_t), cmp_u64);
    double p50 = n_lats ? (double)lats[n_lats / 2] / 1e3 : 0.0;
    double p99 = n_lats ? (double)lats[(size_t)((double)n_lats * 0.99)] / 1e3 : 0.0;
    double ms_per_100mb = 100.0 / (gbps); /* 100 MB / (GB/s) = 100 / gbps ms */

    printf("bs=%3zuKB | QD=%2d | BW=%5.2f GB/s | IOPS=%6.1fk | p50=%6.1f us | p99=%7.1f us | 100MB=%.2f ms\n",
           bs / 1024, qd, gbps, kiops, p50, p99, ms_per_100mb);
    fflush(stdout);

    free(lats);
    for (int i = 0; i < qd; i++) free(bufs[i]);
    free(bufs);
    free(submit_ts);
    ring_close(&ring);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <tmpfile1> [tmpfile2]\n", argv[0]);
        return 1;
    }
    int nfds = argc - 1;
    if (nfds > 2) nfds = 2;
    size_t file_size = 4ULL * 1024 * 1024 * 1024; /* 4 GiB per drive (> 1 GiB SSD DRAM cache) */
    int fds[2];
    for (int i = 0; i < nfds; i++) {
        printf("Preparing 4 GiB O_DIRECT test file on %s...\n", argv[i + 1]);
        fflush(stdout);
        fds[i] = create_filled_file(argv[i + 1], file_size);
        if (fds[i] < 0) return 1;
    }

    size_t bss[] = {16 * 1024, 32 * 1024, 64 * 1024, 128 * 1024, 256 * 1024, 512 * 1024};
    int qds[] = {1, 4, 8, 16, 32, 64};

    printf("\n=== io_uring + O_DIRECT Random Read Knee Curve (%d NVMe drive%s, 4 GiB/drive) ===\n",
           nfds, nfds > 1 ? "s striped" : "");
    for (size_t bi = 0; bi < sizeof(bss) / sizeof(bss[0]); bi++) {
        for (size_t qi = 0; qi < sizeof(qds) / sizeof(qds[0]); qi++) {
            run_cell(fds, nfds, file_size, bss[bi], qds[qi], 0.8);
        }
        printf("-------------------------------------------------------------------------------------\n");
    }

    for (int i = 0; i < nfds; i++) {
        close(fds[i]);
        unlink(argv[i + 1]);
    }
    return 0;
}
