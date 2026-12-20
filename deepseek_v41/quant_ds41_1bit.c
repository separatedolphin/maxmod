// quant_ds41_1bit.c — Fast 12-thread DeepSeek-V4.1-Flash-1214 1-bit sign g128 quantizer
// Packs every 128 weights -> 16 B sign bits + 2 B FP16 scale (mean|w|) = 18 B (1.125 bpw)
// Matrix size: 5120*2304/128*18 = 1,658,880 B (1.582 MiB), 4K-aligned stride = 1,662,976 B (1.586 MiB)
// Total 120 tensors x 384 experts = 46,080 matrices -> 71.35 GiB (vs 113.3 GiB!)

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

extern void dequantize_row_iq1_s(const void * x, float * y, int64_t k);
extern void dequantize_row_iq2_xxs(const void * x, float * y, int64_t k);
extern void ggml_cpu_init(void);

#define MAX_TENSORS 256
#define N_THREADS   12
#define GROUP_SZ    128
#define GROUP_BYTES 18
#define N_ELEMS     (5120 * 2304)
#define RAW_1B_SZ   ((N_ELEMS / GROUP_SZ) * GROUP_BYTES)            // 1,658,880 B
#define ALIGN_1B_SZ (((RAW_1B_SZ + 4095) / 4096) * 4096)          // 1,662,976 B

typedef struct {
    int      shard_idx;   // 2, 3, 4
    int      type;        // 19 = IQ1_S, 16 = IQ2_XXS
    uint64_t data_off;    // absolute byte offset in shard file
    uint64_t nb02;        // bytes per expert in source shard
    int      n_exps;      // 384
    int      out_base;    // starting slot index in ds41_1bit.bin
    char     name[128];
} exp_tensor_t;

// Compact index entry saved to ds41_1bit_index.bin
typedef struct {
    int32_t  shard_idx;
    int32_t  n_exps;
    uint64_t data_off;
    uint64_t nb02;
    int32_t  out_base;
    int32_t  pad;
} idx_entry_t;

static exp_tensor_t g_tensors[MAX_TENSORS];
static int g_n_tensors = 0;
static const char * g_shards[5] = {
    NULL, NULL,
    "/nvme2/models/ds41_iq1s/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf",
    "/home/ruti/ds41_nvme0/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00005.gguf",
    "/home/ruti/ds41_nvme0/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00004-of-00005.gguf"
};
static int g_in_fd[5] = { -1, -1, -1, -1, -1 };
static int g_out_fd = -1;
static volatile int g_next_job = 0;
static volatile uint64_t g_done_exps = 0;
static int g_total_exps = 0;
static int g_cur_tensor = 0;
static int g_only_verify = 0;

static uint64_t read_u64(FILE * f) { uint64_t v = 0; (void) fread(&v, 8, 1, f); return v; }
static uint32_t read_u32(FILE * f) { uint32_t v = 0; (void) fread(&v, 4, 1, f); return v; }
static void read_str(FILE * f, char * out, size_t cap) {
    uint64_t n = read_u64(f);
    if (n < cap) {
        (void) fread(out, 1, n, f);
        out[n] = '\0';
    } else {
        (void) fread(out, 1, cap - 1, f);
        out[cap - 1] = '\0';
        fseek(f, (long)(n - (cap - 1)), SEEK_CUR);
    }
}
static void skip_val(FILE * f, uint32_t t) {
    if (t == 0 || t == 1 || t == 7) fseek(f, 1, SEEK_CUR);
    else if (t == 2 || t == 3) fseek(f, 2, SEEK_CUR);
    else if (t == 4 || t == 5 || t == 6) fseek(f, 4, SEEK_CUR);
    else if (t == 10 || t == 11 || t == 12) fseek(f, 8, SEEK_CUR);
    else if (t == 8) { uint64_t n = read_u64(f); fseek(f, (long) n, SEEK_CUR); }
    else if (t == 9) {
        uint32_t at = read_u32(f);
        uint64_t ln = read_u64(f);
        for (uint64_t i = 0; i < ln; ++i) skip_val(f, at);
    }
}

static void parse_shard(int si) {
    FILE * f = fopen(g_shards[si], "rb");
    if (!f) { perror(g_shards[si]); exit(1); }
    fseek(f, 4, SEEK_SET);
    (void) read_u32(f); // ver
    uint64_t nt = read_u64(f);
    uint64_t nkv = read_u64(f);
    char key[256];
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        read_str(f, key, sizeof(key));
        uint32_t vt = read_u32(f);
        if (strcmp(key, "general.alignment") == 0 && vt == 4) {
            align = read_u32(f);
        } else {
            skip_val(f, vt);
        }
    }
    typedef struct { char name[128]; uint64_t d0, d1, d2, off; uint32_t tt; } tmp_t;
    tmp_t * ts = (tmp_t *) calloc(nt, sizeof(tmp_t));
    for (uint64_t i = 0; i < nt; ++i) {
        read_str(f, ts[i].name, sizeof(ts[i].name));
        uint32_t nd = read_u32(f);
        uint64_t ds[4] = {1,1,1,1};
        for (uint32_t d = 0; d < nd && d < 4; ++d) ds[d] = read_u64(f);
        ts[i].d0 = ds[0]; ts[i].d1 = ds[1]; ts[i].d2 = ds[2];
        ts[i].tt = read_u32(f);
        ts[i].off = read_u64(f);
    }
    long pos = ftell(f);
    uint64_t data_start = ((uint64_t) pos + align - 1ULL) & ~(align - 1ULL);
    fclose(f);

    for (uint64_t i = 0; i < nt; ++i) {
        if (strstr(ts[i].name, "_exps.weight") && (ts[i].tt == 19 || ts[i].tt == 16)) {
            uint64_t bsz = (ts[i].tt == 19) ? 50ULL : 66ULL;
            uint64_t nb02 = (ts[i].d0 * ts[i].d1 / 256ULL) * bsz;
            exp_tensor_t * e = &g_tensors[g_n_tensors++];
            e->shard_idx = si;
            e->type = (int) ts[i].tt;
            e->data_off = data_start + ts[i].off;
            e->nb02 = nb02;
            e->n_exps = (int) ts[i].d2;
            e->out_base = g_total_exps;
            snprintf(e->name, sizeof(e->name), "%s", ts[i].name);
            g_total_exps += e->n_exps;
        }
    }
    free(ts);
}

static inline uint16_t f32_to_f16(float f) {
    _Float16 h = (_Float16) f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static void pack_1bit_g128(const float * w, uint8_t * dst, int n_elems) {
    const int n_groups = n_elems / GROUP_SZ;
    for (int g = 0; g < n_groups; ++g) {
        const float * wg = w + (size_t) g * GROUP_SZ;
        float sum_abs = 0.0f;
        uint32_t mask[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            uint32_t m = 0;
            const float * wk = wg + k * 32;
            for (int b = 0; b < 32; ++b) {
                float v = wk[b];
                if (v >= 0.0f) { m |= (1u << b); sum_abs += v; }
                else           { sum_abs -= v; }
            }
            mask[k] = m;
        }
        uint16_t sc = f32_to_f16(sum_abs * (1.0f / 128.0f));
        uint8_t * out = dst + (size_t) g * GROUP_BYTES;
        memcpy(out, mask, 16);
        memcpy(out + 16, &sc, 2);
    }
}

static void * worker_fn(void * arg) {
    (void) arg;
    uint8_t * raw_buf = (uint8_t *) malloc(4ULL * 1024ULL * 1024ULL);
    float   * f32_buf = (float *)   malloc((size_t) N_ELEMS * sizeof(float));
    uint8_t * out_buf = (uint8_t *) calloc(1, ALIGN_1B_SZ);

    for (;;) {
        int job = __sync_fetch_and_add(&g_next_job, 1);
        exp_tensor_t * t = &g_tensors[g_cur_tensor];
        if (job >= t->n_exps) break;

        uint64_t in_off = t->data_off + (uint64_t) job * t->nb02;
        int fd = g_in_fd[t->shard_idx];
        size_t done = 0;
        while (done < t->nb02) {
            ssize_t n = pread(fd, raw_buf + done, t->nb02 - done, (off_t)(in_off + done));
            if (n <= 0) { if (n < 0 && errno == EINTR) continue; perror("pread"); exit(1); }
            done += (size_t) n;
        }

        if (t->type == 19) dequantize_row_iq1_s(raw_buf, f32_buf, N_ELEMS);
        else               dequantize_row_iq2_xxs(raw_buf, f32_buf, N_ELEMS);

        pack_1bit_g128(f32_buf, out_buf, N_ELEMS);

        if (!g_only_verify) {
            uint64_t out_off = (uint64_t)(t->out_base + job) * ALIGN_1B_SZ;
            size_t wd = 0;
            while (wd < ALIGN_1B_SZ) {
                ssize_t n = pwrite(g_out_fd, out_buf + wd, ALIGN_1B_SZ - wd, (off_t)(out_off + wd));
                if (n <= 0) { if (n < 0 && errno == EINTR) continue; perror("pwrite"); exit(1); }
                wd += (size_t) n;
            }
        }
        __sync_fetch_and_add(&g_done_exps, 1);
    }

    free(raw_buf);
    free(f32_buf);
    free(out_buf);
    return NULL;
}

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    const char * out_path = "/nvme2/ds41_1bit_nvme1.bin";
    const char * idx_path = "/nvme2/ds41_1bit_index.bin";
    if (argc > 1 && strcmp(argv[1], "--verify") == 0) g_only_verify = 1;

    for (int si = 2; si <= 4; ++si) {
        parse_shard(si);
        g_in_fd[si] = open(g_shards[si], O_RDONLY);
        if (g_in_fd[si] < 0) { perror("open shard"); return 1; }
    }
    fprintf(stderr, "[quant-1bit] found %d expert tensors, %d total experts (out=%.2f GiB, slot=%u B)\n",
            g_n_tensors, g_total_exps,
            (double) g_total_exps * (double) ALIGN_1B_SZ / (1024.0 * 1024.0 * 1024.0),
            (unsigned) ALIGN_1B_SZ);

    if (!g_only_verify) {
        g_out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (g_out_fd < 0) { perror("open out"); return 1; }
        // Save index table
        FILE * fi = fopen(idx_path, "wb");
        fwrite(&g_n_tensors, 4, 1, fi);
        for (int i = 0; i < g_n_tensors; ++i) {
            idx_entry_t ie = { g_tensors[i].shard_idx, g_tensors[i].n_exps, g_tensors[i].data_off, g_tensors[i].nb02, g_tensors[i].out_base, 0 };
            fwrite(&ie, sizeof(ie), 1, fi);
        }
        fclose(fi);
    }

    double t0 = now_s();
    for (int i = 0; i < g_n_tensors; ++i) {
        g_cur_tensor = i;
        g_next_job = 0;
        pthread_t th[N_THREADS];
        for (int t = 0; t < N_THREADS; ++t) pthread_create(&th[t], NULL, worker_fn, NULL);
        for (int t = 0; t < N_THREADS; ++t) pthread_join(th[t], NULL);
        if ((i + 1) % 10 == 0 || i == g_n_tensors - 1) {
            double dt = now_s() - t0;
            double rate = (double) g_done_exps / (dt + 1e-9);
            fprintf(stderr, "[quant-1bit] %3d/%d tensors (%5llu/%d experts) | %.1f exp/s | elapsed=%.1fs ETA=%.0fs\n",
                    i + 1, g_n_tensors, (unsigned long long) g_done_exps, g_total_exps,
                    rate, dt, (g_total_exps - (double) g_done_exps) / (rate + 1e-9));
        }
    }

    if (g_out_fd >= 0) close(g_out_fd);
    fprintf(stderr, "[quant-1bit] DONE in %.1fs!\n", now_s() - t0);
    return 0;
}
