// ds41_engine.cpp — Standalone zero-llama.cpp DeepSeek-V4.1-Flash-1214 (748B) inference engine
// Runs tiered VRAM (backbone) + DDR4 RAM (exact-fit packed LRU cache) + Dual-NVMe O_DIRECT.
// Reuses verified sm_86 dp4a kernels from maxmod_ds41_gpu.cu (IQ1_S, IQ1_M, IQ2_XXS, IQ2_S).

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../include/maxmod_ds41.h"
#include "../include/ds41_tokenizer.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
#include <vector>

using namespace maxmod::ds41;

// From ds41_ops.cu
extern "C" {
void ds41_rmsnorm(const float* x, const float* w, float* y, int n, float eps, cudaStream_t st);
void ds41_silu_clamp_mul(const float* gate, const float* up, float* out, int n, float clamp_val, cudaStream_t st);
void ds41_add_f32(const float* a, const float* b, float* y, int n, cudaStream_t st);
void ds41_rope_yarn_inplace(float* x, int n_heads, int head_dim, int rope_dim, int pos, const float* d_freqs, int inverse, cudaStream_t st);
void ds41_mla_window_attn(const float* q, const float* kv_cache, const float* sinks, float* out,
                          int n_heads, int head_dim, int n_slots, float sm_scale, cudaStream_t st);
void ds41_wo_a_group(const void* W, const float* x, float* y, int G, int D, int R, cudaStream_t st);
void ds41_hc_pre(const float* x, const float* pre, float* y, int H, int D, cudaStream_t st);
void ds41_hc_post(const float* x, const float* res, const float* post, const float* comb, float* y, int H, int D, cudaStream_t st);
void ds41_matvec(uint32_t qtype, const void* W, const float* x, float* y, int ne0, int ne1, cudaStream_t st);
void ds41_quantize_q8k(const float* x, void* y_q8k, int n, cudaStream_t st);
void ds41_hc_sinkhorn(float* d_mat, int n, int iters, float eps, cudaStream_t st);
void ds41_axpy_f32(float* dst, const float* src, float w, int n, cudaStream_t st);
void ds41_iq4_nl_dequant(const void* src, float* dst, int n, cudaStream_t st);
void ds41_engram_gate_add(float* d_hc, const float* d_kv, const float* d_gate_w, int H, int D, float eps, cudaStream_t st);
}

// From maxmod_ds41_gpu.cu
extern "C" {
int  maxmod_ds41_register_host(void* ptr, size_t bytes);
int  maxmod_ds41_gpu_moe_submit_batch(
    int slot, int type, int ne00, int ne01, size_t nb01, size_t nb02,
    int cne1, const void* exp_ptr, const void* const* x_q8ks, float* const* y_outs,
    int zero_copy, uint64_t key);
void maxmod_ds41_gpu_moe_finish(int n_exps);
}

// Host Q5_K single-row dequantize for token_embd lookup
static inline float h_f16_to_f32(uint16_t h) {
    _Float16 f; memcpy(&f, &h, 2); return (float) f;
}
static inline void h_get_sc_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else       { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void dequant_q5_k_row(const uint8_t* src, float* dst, int n) {
    int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 176;
        uint16_t du, mu; memcpy(&du, b, 2); memcpy(&mu, b + 2, 2);
        float dall = h_f16_to_f32(du), dmin = h_f16_to_f32(mu);
        const uint8_t* sc = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48;
        uint8_t u1 = 1, u2 = 2; int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s, m;
            h_get_sc_min_k4(is + 0, sc, s, m); float d1 = dall * s, m1 = dmin * m;
            h_get_sc_min_k4(is + 1, sc, s, m); float d2 = dall * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) {
                dst[i*256 + j + l]      = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                dst[i*256 + j + 32 + l] = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

// ---------------------------------------------------------------------------
// Exact-fit dual-pool RAM cache (2.25 MiB + 3.00 MiB, 64-stripe LRU)
// ---------------------------------------------------------------------------
struct CacheSlot {
    uint64_t key;
    uint64_t last_use;
    size_t   len;
    uint8_t* buf;
    int      busy;
};

struct PackedPool {
    int n_slots = 0;
    size_t slot_bytes = 0;
    uint8_t* pool = nullptr;
    std::vector<CacheSlot> meta;
};

class ExpertCache {
public:
    PackedPool small_p, large_p;
    bool registered = false;
    uint64_t tick = 0, hits = 0, misses = 0;
    pthread_mutex_t locks[64];

    ExpertCache() { for (int i = 0; i < 64; ++i) pthread_mutex_init(&locks[i], nullptr); }

    bool init(size_t cache_mb) {
        size_t tot = cache_mb * 1024ULL * 1024ULL;
        auto alloc_pool = [](PackedPool& p, size_t bytes, size_t sb) {
            int n = (int)(bytes / sb);
            n = (n / 4) * 4;
            if (n < 4) return false;
            void* ptr = nullptr;
            if (posix_memalign(&ptr, 4096, (size_t) n * sb) != 0) return false;
            p.n_slots = n; p.slot_bytes = sb; p.pool = (uint8_t*) ptr;
            p.meta.resize(n);
            for (int i = 0; i < n; ++i) {
                p.meta[i] = {0, 0, 0, p.pool + (size_t) i * sb, 0};
            }
            return true;
        };
        if (!alloc_pool(small_p, (tot * 72ULL) / 100ULL, 2304ULL * 1024ULL)) return false;
        if (!alloc_pool(large_p, (tot * 28ULL) / 100ULL, 3072ULL * 1024ULL)) return false;
        int r1 = maxmod_ds41_register_host(small_p.pool, (size_t) small_p.n_slots * small_p.slot_bytes);
        int r2 = maxmod_ds41_register_host(large_p.pool, (size_t) large_p.n_slots * large_p.slot_bytes);
        registered = (r1 && r2);
        fprintf(stderr, "[maxmod-ds41] Packed RAM cache: %d x 2.25MiB + %d x 3.00MiB = %d slots (zero_copy=%d)\n",
                small_p.n_slots, large_p.n_slots, small_p.n_slots + large_p.n_slots, (int) registered);
        return true;
    }

    static inline int way_idx(uint64_t key, int w, int n) {
        uint64_t h = (key * 11400714819323198485ULL) >> 32;
        return (int)(((h & ~3ULL) + (uint64_t) w) % (uint64_t) n);
    }

    const uint8_t* fetch(const GgufModelLoader& loader, const TensorInfo& t, int expert_id,
                         uint8_t* scratch, size_t scratch_cap, int* out_ci) {
        *out_ci = -1;
        size_t alen = ((size_t) t.nb02 + 4095ULL) & ~4095ULL;
        PackedPool* p = (alen <= small_p.slot_bytes) ? &small_p :
                        ((alen <= large_p.slot_bytes) ? &large_p : nullptr);
        int is_large = (p == &large_p) ? 1 : 0;
        uint64_t key = ((uint64_t) t.shard_idx << 56) ^ (t.abs_offset + (uint64_t) expert_id * t.nb02);
        size_t head = 0;

        if (p && p->n_slots >= 4) {
            int bci = way_idx(key, 0, p->n_slots);
            pthread_mutex_t* lk = &locks[((bci >> 2) + (is_large ? 32 : 0)) & 63];
            pthread_mutex_lock(lk);
            for (int w = 0; w < 4; ++w) {
                int ci = way_idx(key, w, p->n_slots);
                if (p->meta[ci].key == key && p->meta[ci].len == t.nb02) {
                    p->meta[ci].last_use = __sync_fetch_and_add(&tick, 1);
                    p->meta[ci].busy = 1;
                    *out_ci = ci | (is_large << 30);
                    __sync_fetch_and_add(&hits, 1);
                    pthread_mutex_unlock(lk);
                    return p->meta[ci].buf;
                }
            }
            int vic = -1; uint64_t best_lu = ~0ULL;
            for (int w = 0; w < 4; ++w) {
                int ci = way_idx(key, w, p->n_slots);
                if (!p->meta[ci].busy && p->meta[ci].last_use <= best_lu) {
                    best_lu = p->meta[ci].last_use; vic = ci;
                }
            }
            if (vic >= 0) {
                p->meta[vic].key = 0;
                p->meta[vic].busy = 1;
                *out_ci = vic | (is_large << 30);
                pthread_mutex_unlock(lk);
                if (loader.read_expert_odirect(t, expert_id, p->meta[vic].buf, p->slot_bytes, &head)) {
                    if (head != 0) memmove(p->meta[vic].buf, p->meta[vic].buf + head, t.nb02);
                    pthread_mutex_lock(lk);
                    p->meta[vic].len = t.nb02;
                    p->meta[vic].last_use = __sync_fetch_and_add(&tick, 1);
                    p->meta[vic].key = key;
                    pthread_mutex_unlock(lk);
                    __sync_fetch_and_add(&misses, 1);
                    return p->meta[vic].buf;
                }
                pthread_mutex_lock(lk); p->meta[vic].busy = 0; pthread_mutex_unlock(lk);
                *out_ci = -1;
            } else {
                pthread_mutex_unlock(lk);
            }
        }
        if (loader.read_expert_odirect(t, expert_id, scratch, scratch_cap, &head)) {
            __sync_fetch_and_add(&misses, 1);
            return scratch + head;
        }
        return nullptr;
    }

    void unpin(int enc_ci) {
        if (enc_ci < 0) return;
        int is_large = (enc_ci >> 30) & 1;
        int ci = enc_ci & 0x3FFFFFFF;
        PackedPool* p = is_large ? &large_p : &small_p;
        pthread_mutex_t* lk = &locks[((ci >> 2) + (is_large ? 32 : 0)) & 63];
        pthread_mutex_lock(lk);
        if (ci < p->n_slots) p->meta[ci].busy = 0;
        pthread_mutex_unlock(lk);
    }
};

// ---------------------------------------------------------------------------
// GPU-resident backbone layer pointers
// ---------------------------------------------------------------------------
struct GpuTensor { void* ptr = nullptr; uint32_t type = 0; int ne0 = 0, ne1 = 0; };

static GpuTensor upload_tensor(const GgufModelLoader& loader, const std::string& name) {
    GpuTensor g;
    const TensorInfo* t = loader.find(name);
    if (!t) return g;
    std::vector<uint8_t> host(t->nbytes);
    if (!loader.read_tensor_buffered(*t, host.data())) {
        fprintf(stderr, "[maxmod-ds41] failed reading %s\n", name.c_str());
        return g;
    }
    if (cudaMalloc(&g.ptr, t->nbytes) != cudaSuccess) {
        fprintf(stderr, "[maxmod-ds41] cudaMalloc failed for %s (%.2f MiB)\n", name.c_str(), (double) t->nbytes / 1048576.0);
        g.ptr = nullptr;
        return g;
    }
    cudaMemcpy(g.ptr, host.data(), t->nbytes, cudaMemcpyHostToDevice);
    g.type = static_cast<uint32_t>(t->type);
    g.ne0 = t->dims.empty() ? 0 : (int) t->dims[0];
    g.ne1 = (t->dims.size() < 2) ? 1 : (int) t->dims[1];
    return g;
}

struct LayerWeights {
    GpuTensor attn_norm, q_a, q_a_norm, q_b, kv, kv_a_norm, sinks, wo_a, wo_b;
    GpuTensor ffn_norm, gate_inp, exp_bias;
    GpuTensor sh_gate, sh_up, sh_down;
    GpuTensor hc_attn_fn, hc_attn_base, hc_attn_scale;
    GpuTensor hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    GpuTensor engram_kv, engram_gate;
    int ple_idx = -1;
    const TensorInfo *exp_gate = nullptr, *exp_up = nullptr, *exp_down = nullptr;
    float* d_kv_cache = nullptr;
    int kv_len = 0;
};

static std::vector<float> make_yarn_freqs(const ModelConfig& cfg) {
    int half = cfg.rope_dim / 2;
    std::vector<float> freqs(half);
    auto corr_dim = [&](float rot) {
        return cfg.rope_dim * std::log(cfg.rope_orig_ctx / (rot * 2.0 * M_PI)) / (2.0 * std::log(cfg.rope_freq_base));
    };
    float low = std::max((float) std::floor(corr_dim(cfg.yarn_beta_fast)), 0.0f);
    float high = std::min((float) std::ceil(corr_dim(cfg.yarn_beta_slow)), (float)(cfg.rope_dim - 1));
    for (int j = 0; j < half; ++j) {
        float f = std::pow(cfg.rope_freq_base, -2.0f * (float) j / (float) cfg.rope_dim);
        float ramp = std::clamp(((float) j - low) / std::max(high - low, 1e-3f), 0.0f, 1.0f);
        float smooth = 1.0f - ramp;
        freqs[j] = f / cfg.rope_factor * (1.0f - smooth) + f * smooth;
    }
    return freqs;
}

static inline float hc_mix_apply_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int main(int argc, char** argv) {
    std::string model_dir  = (argc > 1) ? argv[1] : "/nvme2/ac_iq1m/IQ1_M";
    std::string mirror_dir = (argc > 2) ? argv[2] : "/home/ruti/ac_iq1m_nvme0";
    int n_gen = (argc > 3) ? atoi(argv[3]) : 8;
    std::string prompt_text = (argc > 4) ? argv[4] : "";
    int cache_mb = getenv("MAXMOD_CACHE_MB") ? atoi(getenv("MAXMOD_CACHE_MB")) : 14336;

    GgufModelLoader loader;
    auto t0 = std::chrono::steady_clock::now();
    if (!loader.open_dir(model_dir, mirror_dir)) return 1;
    const auto& cfg = loader.cfg;
    printf("[maxmod-ds41] Standalone engine loaded %zu shards (%zu tensors) in %.1f ms\n",
           loader.shard_paths.size(), loader.tensors.size(),
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

    // 1. Allocate exact-fit packed dual-pool RAM cache + zero-copy DMA registration
    ExpertCache cache;
    if (!cache.init((size_t) cache_mb)) {
        fprintf(stderr, "[maxmod-ds41] cache init failed\n");
        return 1;
    }

    // 2. Upload non-MoE backbone weights to RTX 3060 VRAM
    auto t1 = std::chrono::steady_clock::now();
    std::vector<LayerWeights> lw(cfg.n_layers);
    for (int l = 0; l < cfg.n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        lw[l].attn_norm     = upload_tensor(loader, p + "attn_norm.weight");
        lw[l].q_a           = upload_tensor(loader, p + "attn_q_a.weight");
        lw[l].q_a_norm      = upload_tensor(loader, p + "attn_q_a_norm.weight");
        lw[l].q_b           = upload_tensor(loader, p + "attn_q_b.weight");
        lw[l].kv            = upload_tensor(loader, p + "attn_kv.weight");
        lw[l].kv_a_norm     = upload_tensor(loader, p + "attn_kv_a_norm.weight");
        lw[l].sinks         = upload_tensor(loader, p + "attn_sinks.weight");
        lw[l].wo_a          = upload_tensor(loader, p + "attn_output_a.weight");
        lw[l].wo_b          = upload_tensor(loader, p + "attn_output_b.weight");
        lw[l].ffn_norm      = upload_tensor(loader, p + "ffn_norm.weight");
        lw[l].gate_inp      = upload_tensor(loader, p + "ffn_gate_inp.weight");
        lw[l].exp_bias      = upload_tensor(loader, p + "exp_probs_b.bias");
        lw[l].sh_gate       = upload_tensor(loader, p + "ffn_gate_shexp.weight");
        lw[l].sh_up         = upload_tensor(loader, p + "ffn_up_shexp.weight");
        lw[l].sh_down       = upload_tensor(loader, p + "ffn_down_shexp.weight");
        lw[l].hc_attn_fn    = upload_tensor(loader, p + "hc_attn_fn.weight");
        lw[l].hc_attn_base  = upload_tensor(loader, p + "hc_attn_base.weight");
        lw[l].hc_attn_scale = upload_tensor(loader, p + "hc_attn_scale.weight");
        lw[l].hc_ffn_fn     = upload_tensor(loader, p + "hc_ffn_fn.weight");
        lw[l].hc_ffn_base   = upload_tensor(loader, p + "hc_ffn_base.weight");
        lw[l].hc_ffn_scale  = upload_tensor(loader, p + "hc_ffn_scale.weight");
        lw[l].engram_kv     = upload_tensor(loader, p + "engram_kv.weight");
        lw[l].engram_gate   = upload_tensor(loader, p + "engram_gate.weight");
        for (size_t pi = 0; pi < cfg.ple_layers.size(); ++pi) {
            if (cfg.ple_layers[pi] == l) lw[l].ple_idx = (int) pi;
        }
        lw[l].exp_gate      = loader.find(p + "ffn_gate_exps.weight");
        lw[l].exp_up        = loader.find(p + "ffn_up_exps.weight");
        lw[l].exp_down      = loader.find(p + "ffn_down_exps.weight");
        cudaMalloc(&lw[l].d_kv_cache, (size_t) cfg.sliding_window * cfg.head_dim * sizeof(float));
    }
    GpuTensor out_norm = upload_tensor(loader, "output_norm.weight");
    GpuTensor out_head = upload_tensor(loader, "output.weight");
    const TensorInfo* tok_embd = loader.find("token_embd.weight");
    const TensorInfo* engram_tbl = loader.find("per_layer_token_embd.weight");

    BpeTokenizer tokenizer;
    tokenizer.init(cfg.vocab_tokens, cfg.vocab_merges);
    std::vector<int> prompt_ids;
    if (!prompt_text.empty()) {
        prompt_ids = tokenizer.encode(prompt_text, true, cfg.bos_token_id);
        printf("[maxmod-ds41] Tokenizer loaded (%zu tokens, %zu merges) | prompt \"%s\" -> %zu ids\n",
               cfg.vocab_tokens.size(), cfg.vocab_merges.size(), prompt_text.c_str(), prompt_ids.size());
    } else {
        prompt_ids.push_back(cfg.bos_token_id);
    }
    const int n_eng_cols = (cfg.ple_ngram - 1) * cfg.ple_heads; // 24
    const int eng_in_dim = n_eng_cols * cfg.ple_dim;            // 6144
    void* d_eng_raw = nullptr; float* d_eng_emb = nullptr; float* d_eng_kv = nullptr;
    cudaMalloc(&d_eng_raw, (size_t) eng_in_dim / 32 * 18);
    cudaMalloc(&d_eng_emb, (size_t) eng_in_dim * sizeof(float));
    cudaMalloc(&d_eng_kv,  (size_t)(cfg.hc_count + 1) * cfg.n_embd * sizeof(float));
    std::vector<uint8_t> h_eng_raw((size_t) eng_in_dim / 32 * 18);
    std::vector<int> tok_history;

    size_t v_free = 0, v_tot = 0;
    cudaMemGetInfo(&v_free, &v_tot);
    printf("[maxmod-ds41] Uploaded 40-layer backbone to VRAM in %.2fs (free VRAM: %.2f GiB / %.2f GiB)\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count(),
           (double) v_free / 1073741824.0, (double) v_tot / 1073741824.0);

    // 3. Allocate activation & scratch buffers
    const int D = cfg.n_embd;           // 5120
    const int HC = cfg.hc_count;        // 4
    const int HCD = HC * D;             // 20480
    const int QDIM = cfg.n_heads * cfg.head_dim; // 32768
    const int FF = cfg.expert_ff;       // 2304
    const int TOPK = cfg.n_experts_used;// 6
    const int MIX_N = (2 + HC) * HC;    // 24
    const float sm_scale = 1.0f / std::sqrt((float) cfg.head_dim);

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    float *d_hc, *d_hc_res, *d_x, *d_xn, *d_qr, *d_q, *d_kv, *d_ao, *d_ar, *d_ao_proj;
    float *d_sh_g, *d_sh_u, *d_sh_o, *d_moe_sum, *d_router, *d_mix;
    float *d_pre, *d_post, *d_comb, *d_logits, *d_freqs;
    void  *d_q8k_x, *d_q8k_mid;
    cudaMalloc(&d_hc, HCD * sizeof(float));
    cudaMalloc(&d_hc_res, HCD * sizeof(float));
    cudaMalloc(&d_x, D * sizeof(float));
    cudaMalloc(&d_xn, D * sizeof(float));
    cudaMalloc(&d_qr, cfg.q_lora_rank * sizeof(float));
    cudaMalloc(&d_q, QDIM * sizeof(float));
    cudaMalloc(&d_kv, cfg.head_dim * sizeof(float));
    cudaMalloc(&d_ao, QDIM * sizeof(float));
    cudaMalloc(&d_ar, cfg.o_groups * cfg.o_lora_rank * sizeof(float));
    cudaMalloc(&d_ao_proj, D * sizeof(float));
    cudaMalloc(&d_sh_g, FF * sizeof(float));
    cudaMalloc(&d_sh_u, FF * sizeof(float));
    cudaMalloc(&d_sh_o, D * sizeof(float));
    cudaMalloc(&d_moe_sum, D * sizeof(float));
    cudaMalloc(&d_router, cfg.n_experts * sizeof(float));
    cudaMalloc(&d_mix, MIX_N * sizeof(float));
    cudaMalloc(&d_pre, HC * sizeof(float));
    cudaMalloc(&d_post, HC * sizeof(float));
    cudaMalloc(&d_comb, HC * HC * sizeof(float));
    cudaMalloc(&d_logits, cfg.n_vocab * sizeof(float));
    cudaMalloc(&d_q8k_x, (D / 256) * 292);
    cudaMalloc(&d_q8k_mid, (FF / 256) * 292);

    auto h_freqs = make_yarn_freqs(cfg);
    cudaMalloc(&d_freqs, h_freqs.size() * sizeof(float));
    cudaMemcpy(d_freqs, h_freqs.data(), h_freqs.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<uint8_t> h_emb_q5k((D / 256) * 176);
    std::vector<float> h_emb_f32(D);
    std::vector<float> h_router(cfg.n_experts), h_bias(cfg.n_experts);
    std::vector<float> h_mix(MIX_N), h_base(MIX_N), h_scale(3);
    std::vector<float> h_pre(HC, 1.0f / HC), h_post(HC, 1.0f), h_comb(HC * HC, 0.0f);
    std::vector<float> h_logits(cfg.n_vocab);
    std::vector<uint8_t> h_q8k_x((D / 256) * 292);
    std::vector<uint8_t> h_q8k_mid((FF / 256) * 292);
    std::vector<std::vector<float>> h_g(TOPK, std::vector<float>(FF));
    std::vector<std::vector<float>> h_u(TOPK, std::vector<float>(FF));
    std::vector<std::vector<float>> h_dn(TOPK, std::vector<float>(D));
    std::vector<uint8_t*> h_exp_scr(TOPK, nullptr);
    for (int s = 0; s < TOPK; ++s) (void) posix_memalign((void**)&h_exp_scr[s], 4096, 4 * 1024 * 1024);

    // Persistent 6-worker parallel O_DIRECT fetch + immediate GPU submit pool (zero spawn overhead!)
    struct MoEJob {
        const TensorInfo* t;
        int ea_id;
        int slot;
        const void* x_q8k;
        float* y_out;
        int* out_ci;
        bool ok;
    };
    MoEJob moe_jobs[TOPK];
    pthread_mutex_t pool_mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t  pool_cv  = PTHREAD_COND_INITIALIZER;
    pthread_cond_t  pool_done_cv = PTHREAD_COND_INITIALIZER;
    int pool_gen = 0, pool_rem = 0;
    bool pool_stop = false;
    struct WorkerCtx {
        int tid;
        ExpertCache* cache;
        const GgufModelLoader* loader;
        uint8_t* scr;
        MoEJob* jobs;
        pthread_mutex_t* mtx;
        pthread_cond_t* cv;
        pthread_cond_t* done_cv;
        int* gen;
        int* rem;
        bool* stop;
    };
    auto worker_fn = [](void* arg) -> void* {
        WorkerCtx* wc = (WorkerCtx*) arg;
        int my_gen = 0;
        for (;;) {
            pthread_mutex_lock(wc->mtx);
            while (!(*wc->stop) && *wc->gen == my_gen) pthread_cond_wait(wc->cv, wc->mtx);
            if (*wc->stop) { pthread_mutex_unlock(wc->mtx); break; }
            my_gen = *wc->gen;
            pthread_mutex_unlock(wc->mtx);

            MoEJob& j = wc->jobs[wc->tid];
            const uint8_t* ptr = wc->cache->fetch(*wc->loader, *j.t, j.ea_id, wc->scr, 4*1024*1024, j.out_ci);
            if (ptr) {
                int ne00 = (int) j.t->dims[0];
                int ne01 = (int) j.t->dims[1];
                const void* xp[1] = { j.x_q8k };
                float* yp[1] = { j.y_out };
                j.ok = (maxmod_ds41_gpu_moe_submit_batch(
                    j.slot, (int) j.t->type, ne00, ne01, (size_t) j.t->nb02 / (size_t) ne01,
                    (size_t) j.t->nb02, 1, ptr, xp, yp,
                    ((*j.out_ci >= 0) && wc->cache->registered) ? 1 : 0, 0) != 0);
            } else {
                j.ok = false;
            }

            pthread_mutex_lock(wc->mtx);
            if (--(*wc->rem) == 0) pthread_cond_signal(wc->done_cv);
            pthread_mutex_unlock(wc->mtx);
        }
        return nullptr;
    };
    pthread_t pool_th[TOPK];
    WorkerCtx wctx[TOPK];
    for (int s = 0; s < TOPK; ++s) {
        wctx[s] = {s, &cache, &loader, h_exp_scr[s], moe_jobs, &pool_mtx, &pool_cv, &pool_done_cv, &pool_gen, &pool_rem, &pool_stop};
        pthread_create(&pool_th[s], nullptr, worker_fn, &wctx[s]);
    }
    auto run_moe_parallel = [&]() {
        pthread_mutex_lock(&pool_mtx);
        pool_rem = TOPK;
        pool_gen++;
        pthread_cond_broadcast(&pool_cv);
        while (pool_rem > 0) pthread_cond_wait(&pool_done_cv, &pool_mtx);
        pthread_mutex_unlock(&pool_mtx);
        maxmod_ds41_gpu_moe_finish(TOPK);
    };

    // Helper: compute HC pre/post/comb from d_hc (exact model.py rsqrt normalization!)
    std::vector<float> h_hc_tmp(HCD);
    auto compute_hc_mix = [&](const LayerWeights& L, bool is_attn) {
        const GpuTensor& fn = is_attn ? L.hc_attn_fn : L.hc_ffn_fn;
        const GpuTensor& bs = is_attn ? L.hc_attn_base : L.hc_ffn_base;
        const GpuTensor& sc = is_attn ? L.hc_attn_scale : L.hc_ffn_scale;
        ds41_matvec(fn.type, fn.ptr, d_hc, d_mix, fn.ne0, fn.ne1, st);
        cudaMemcpyAsync(h_mix.data(), d_mix, MIX_N * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_hc_tmp.data(), d_hc, HCD * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_base.data(), bs.ptr, MIX_N * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_scale.data(), sc.ptr, 3 * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        double ss = 0.0;
        for (int i = 0; i < HCD; ++i) ss += (double) h_hc_tmp[i] * (double) h_hc_tmp[i];
        float rsqrt_hc = 1.0f / std::sqrt((float)(ss / (double) HCD) + 1e-12f);
        for (int i = 0; i < MIX_N; ++i) h_mix[i] *= rsqrt_hc;
        for (int i = 0; i < HC; ++i) {
            h_pre[i] = hc_mix_apply_sigmoid(h_mix[i] * h_scale[0] + h_base[i]);
            h_post[i] = 2.0f * hc_mix_apply_sigmoid(h_mix[HC + i] * h_scale[1] + h_base[HC + i]);
        }
        for (int i = 0; i < HC * HC; ++i) {
            h_comb[i] = h_mix[2 * HC + i] * h_scale[2] + h_base[2 * HC + i];
        }
        cudaMemcpyAsync(d_pre, h_pre.data(), HC * sizeof(float), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_post, h_post.data(), HC * sizeof(float), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_comb, h_comb.data(), HC * HC * sizeof(float), cudaMemcpyHostToDevice, st);
        ds41_hc_sinkhorn(d_comb, HC, cfg.hc_sinkhorn_iters, cfg.hc_eps, st);
    };

    // 4. Autoregressive forward loop (zero llama.cpp!)
    int tok_id = prompt_ids[0];
    int total_steps = (int) prompt_ids.size() + n_gen - 1;
    auto tg0 = std::chrono::steady_clock::now();
    std::string generated_text;
    printf("[maxmod-ds41] Running %d steps (%zu prompt + %d gen, 40 layers, Engram=%s, all 6 routed experts)...\n",
           total_steps, prompt_ids.size(), n_gen, (engram_tbl && !cfg.engram_token_map.empty()) ? "ON" : "OFF");
    for (int pos = 0; pos < total_steps; ++pos) {
        if (pos < (int) prompt_ids.size()) tok_id = prompt_ids[pos];
        tok_history.push_back(tok_id);
        auto step_t0 = std::chrono::steady_clock::now();
        double ms_attn = 0.0, ms_moe = 0.0, ms_eng = 0.0;
        // Embed token (replicate across HC=4 streams)
        loader.read_row_buffered(*tok_embd, (uint64_t) tok_id, h_emb_q5k.data());
        dequant_q5_k_row(h_emb_q5k.data(), h_emb_f32.data(), D);
        for (int h = 0; h < HC; ++h) {
            cudaMemcpyAsync(d_hc + (size_t) h * D, h_emb_f32.data(), D * sizeof(float), cudaMemcpyHostToDevice, st);
        }

        // Uniform initial pre_mix
        for (int h = 0; h < HC; ++h) h_pre[h] = 1.0f / (float) HC;
        cudaMemcpyAsync(d_pre, h_pre.data(), HC * sizeof(float), cudaMemcpyHostToDevice, st);

        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& L = lw[l];
            // --- Engram / PLE lookup on ple.layers ([1, 14]) ---
            if (L.ple_idx >= 0 && L.engram_kv.ptr && L.engram_gate.ptr && engram_tbl && !cfg.engram_token_map.empty()) {
                auto et0 = std::chrono::steady_clock::now();
                int li = L.ple_idx;
                uint64_t toks[8] = {0};
                for (int sh = 0; sh < cfg.ple_ngram && sh < 8; ++sh) {
                    int src_id = (pos >= sh) ? tok_history[pos - sh] : cfg.engram_pad_id;
                    int mapped = (src_id >= 0 && src_id < (int) cfg.engram_token_map.size()) ? cfg.engram_token_map[src_id] : cfg.engram_pad_id;
                    toks[sh] = (pos >= sh) ? (uint64_t)(uint32_t) mapped : (uint64_t)(uint32_t) cfg.engram_pad_id;
                }
                int mult_base = li * cfg.ple_ngram;
                uint64_t rolling = (mult_base < (int) cfg.ple_multipliers.size()) ? (toks[0] * (uint64_t) cfg.ple_multipliers[mult_base]) : toks[0];
                const size_t row_b = (size_t)(cfg.ple_dim / 32) * 18ULL;
                for (int ng = 1; ng < cfg.ple_ngram; ++ng) {
                    uint64_t mult = (mult_base + ng < (int) cfg.ple_multipliers.size()) ? (uint64_t) cfg.ple_multipliers[mult_base + ng] : 1ULL;
                    rolling ^= (toks[ng] * mult);
                    for (int hh = 0; hh < cfg.ple_heads; ++hh) {
                        int col = (ng - 1) * cfg.ple_heads + hh;
                        int gcol = li * n_eng_cols + col;
                        if (gcol < (int) cfg.ple_head_offsets.size() && gcol < (int) cfg.ple_head_vocabs.size()) {
                            uint64_t hid = (rolling % cfg.ple_head_vocabs[gcol]) + cfg.ple_head_offsets[gcol];
                            loader.read_row_buffered(*engram_tbl, hid, h_eng_raw.data() + (size_t) col * row_b);
                        }
                    }
                }
                cudaMemcpyAsync(d_eng_raw, h_eng_raw.data(), h_eng_raw.size(), cudaMemcpyHostToDevice, st);
                ds41_iq4_nl_dequant(d_eng_raw, d_eng_emb, eng_in_dim, st);
                ds41_matvec(L.engram_kv.type, L.engram_kv.ptr, d_eng_emb, d_eng_kv, L.engram_kv.ne0, L.engram_kv.ne1, st);
                ds41_engram_gate_add(d_hc, d_eng_kv, (const float*) L.engram_gate.ptr, HC, D, cfg.rms_eps, st);
                cudaStreamSynchronize(st);
                ms_eng += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - et0).count();
            }
            // --- Attention sub-block ---
            auto at0 = std::chrono::steady_clock::now();
            cudaMemcpyAsync(d_hc_res, d_hc, HCD * sizeof(float), cudaMemcpyDeviceToDevice, st);
            ds41_hc_pre(d_hc, d_pre, d_x, HC, D, st);
            compute_hc_mix(L, true);
            ds41_rmsnorm(d_x, (const float*) L.attn_norm.ptr, d_xn, D, cfg.rms_eps, st);
            ds41_matvec(L.q_a.type, L.q_a.ptr, d_xn, d_qr, L.q_a.ne0, L.q_a.ne1, st);
            ds41_rmsnorm(d_qr, (const float*) L.q_a_norm.ptr, d_qr, cfg.q_lora_rank, cfg.rms_eps, st);
            ds41_matvec(L.q_b.type, L.q_b.ptr, d_qr, d_q, L.q_b.ne0, L.q_b.ne1, st);
            ds41_rope_yarn_inplace(d_q, cfg.n_heads, cfg.head_dim, cfg.rope_dim, pos, d_freqs, 0, st);

            ds41_matvec(L.kv.type, L.kv.ptr, d_xn, d_kv, L.kv.ne0, L.kv.ne1, st);
            ds41_rmsnorm(d_kv, (const float*) L.kv_a_norm.ptr, d_kv, cfg.head_dim, cfg.rms_eps, st);
            ds41_rope_yarn_inplace(d_kv, 1, cfg.head_dim, cfg.rope_dim, pos, d_freqs, 0, st);
            int slot = pos % cfg.sliding_window;
            cudaMemcpyAsync(L.d_kv_cache + (size_t) slot * cfg.head_dim, d_kv, cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
            L.kv_len = std::min(pos + 1, cfg.sliding_window);
            ds41_mla_window_attn(d_q, L.d_kv_cache, (const float*) L.sinks.ptr, d_ao, cfg.n_heads, cfg.head_dim, L.kv_len, sm_scale, st);
            ds41_rope_yarn_inplace(d_ao, cfg.n_heads, cfg.head_dim, cfg.rope_dim, pos, d_freqs, 1, st);
            ds41_wo_a_group(L.wo_a.ptr, d_ao, d_ar, cfg.o_groups, QDIM / cfg.o_groups, cfg.o_lora_rank, st);
            ds41_matvec(L.wo_b.type, L.wo_b.ptr, d_ar, d_ao_proj, L.wo_b.ne0, L.wo_b.ne1, st);
            ds41_hc_post(d_ao_proj, d_hc_res, d_post, d_comb, d_hc, HC, D, st);
            ms_attn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at0).count();

            // --- FFN / MoE sub-block ---
            auto mt0 = std::chrono::steady_clock::now();
            cudaMemcpyAsync(d_hc_res, d_hc, HCD * sizeof(float), cudaMemcpyDeviceToDevice, st);
            ds41_hc_pre(d_hc, d_pre, d_x, HC, D, st);
            compute_hc_mix(L, false);
            ds41_rmsnorm(d_x, (const float*) L.ffn_norm.ptr, d_xn, D, cfg.rms_eps, st);

            // Shared expert (VRAM Q5_K)
            float sh_clamp = (l < (int) cfg.swiglu_clamp_shexp.size()) ? cfg.swiglu_clamp_shexp[l] : 10.0f;
            ds41_matvec(L.sh_gate.type, L.sh_gate.ptr, d_xn, d_sh_g, L.sh_gate.ne0, L.sh_gate.ne1, st);
            ds41_matvec(L.sh_up.type, L.sh_up.ptr, d_xn, d_sh_u, L.sh_up.ne0, L.sh_up.ne1, st);
            ds41_silu_clamp_mul(d_sh_g, d_sh_u, d_sh_g, FF, sh_clamp, st);
            ds41_matvec(L.sh_down.type, L.sh_down.ptr, d_sh_g, d_sh_o, L.sh_down.ne0, L.sh_down.ne1, st);

            // Router top-6 selection (bias steers selection; weights from unbiased scores)
            ds41_matvec(L.gate_inp.type, L.gate_inp.ptr, d_xn, d_router, L.gate_inp.ne0, L.gate_inp.ne1, st);
            ds41_quantize_q8k(d_xn, d_q8k_x, D, st);
            cudaMemcpyAsync(h_router.data(), d_router, cfg.n_experts * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_bias.data(), L.exp_bias.ptr, cfg.n_experts * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_q8k_x.data(), d_q8k_x, h_q8k_x.size(), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);

            std::vector<std::pair<float, int>> scored(cfg.n_experts);
            for (int e = 0; e < cfg.n_experts; ++e) {
                float s = 1.0f / (1.0f + std::exp(-h_router[e]));
                scored[e] = {s + h_bias[e], e};
            }
            std::partial_sort(scored.begin(), scored.begin() + TOPK, scored.end(),
                              [](const auto& a, const auto& b){ return a.first > b.first; });
            int ea_ids[TOPK]; float ea_w[TOPK]; float wsum = 0.0f;
            for (int s = 0; s < TOPK; ++s) {
                ea_ids[s] = scored[s].second;
                ea_w[s] = 1.0f / (1.0f + std::exp(-h_router[ea_ids[s]]));
                wsum += ea_w[s];
            }
            if (cfg.expert_w_norm) for (int s = 0; s < TOPK; ++s) ea_w[s] = (ea_w[s] / (wsum + 1e-20f)) * cfg.expert_w_scale;
            else                   for (int s = 0; s < TOPK; ++s) ea_w[s] *= cfg.expert_w_scale;

            // Stream & execute all 6 routed experts in PARALLEL across both NVMe SSDs + async GPU submit!
            float exp_clamp = (l < (int) cfg.swiglu_clamp_exp.size()) ? cfg.swiglu_clamp_exp[l] : 10.0f;
            int cis_g[TOPK], cis_u[TOPK], cis_d[TOPK];
            for (int s = 0; s < TOPK; ++s) {
                moe_jobs[s] = {L.exp_gate, ea_ids[s], s, h_q8k_x.data(), h_g[s].data(), &cis_g[s], false};
            }
            run_moe_parallel();
            for (int s = 0; s < TOPK; ++s) {
                cache.unpin(cis_g[s]);
                moe_jobs[s] = {L.exp_up, ea_ids[s], s, h_q8k_x.data(), h_u[s].data(), &cis_u[s], false};
            }
            run_moe_parallel();

            // Batch SwiGLU + Q8_K quant for all 6 experts, then parallel down-projection!
            std::vector<std::vector<uint8_t>> h_q8k_mids(TOPK, std::vector<uint8_t>((FF / 256) * 292));
            for (int s = 0; s < TOPK; ++s) {
                cache.unpin(cis_u[s]);
                cudaMemcpyAsync(d_sh_g, h_g[s].data(), FF * sizeof(float), cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(d_sh_u, h_u[s].data(), FF * sizeof(float), cudaMemcpyHostToDevice, st);
                ds41_silu_clamp_mul(d_sh_g, d_sh_u, d_sh_g, FF, exp_clamp, st);
                ds41_quantize_q8k(d_sh_g, d_q8k_mid, FF, st);
                cudaMemcpyAsync(h_q8k_mids[s].data(), d_q8k_mid, h_q8k_mids[s].size(), cudaMemcpyDeviceToHost, st);
            }
            cudaStreamSynchronize(st);
            for (int s = 0; s < TOPK; ++s) {
                moe_jobs[s] = {L.exp_down, ea_ids[s], s, h_q8k_mids[s].data(), h_dn[s].data(), &cis_d[s], false};
            }
            run_moe_parallel();

            cudaMemcpyAsync(d_moe_sum, d_sh_o, D * sizeof(float), cudaMemcpyDeviceToDevice, st);
            for (int s = 0; s < TOPK; ++s) {
                cache.unpin(cis_d[s]);
                cudaMemcpyAsync(d_sh_o, h_dn[s].data(), D * sizeof(float), cudaMemcpyHostToDevice, st);
                ds41_axpy_f32(d_moe_sum, d_sh_o, ea_w[s], D, st);
            }
            ds41_hc_post(d_moe_sum, d_hc_res, d_post, d_comb, d_hc, HC, D, st);
            ms_moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count();
        }

        // Final norm + LM head + greedy argmax
        ds41_hc_pre(d_hc, d_pre, d_x, HC, D, st);
        ds41_rmsnorm(d_x, (const float*) out_norm.ptr, d_xn, D, cfg.rms_eps, st);
        ds41_matvec(out_head.type, out_head.ptr, d_xn, d_logits, out_head.ne0, out_head.ne1, st);
        cudaMemcpyAsync(h_logits.data(), d_logits, cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        int best_id = 0; float best_v = h_logits[0];
        for (int v = 1; v < cfg.n_vocab; ++v) if (h_logits[v] > best_v) { best_v = h_logits[v]; best_id = v; }
        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
        std::string piece = tokenizer.decode_token(best_id);
        if (pos + 1 >= (int) prompt_ids.size()) generated_text += piece;
        printf("[step %2d] in=%6d -> out=%6d %12s (logit=%.2f) | %.1f ms (attn=%.0f moe=%.0f eng=%.0f) | hit=%.1f%%\n",
               pos, tok_id, best_id, piece.c_str(), best_v, step_ms, ms_attn, ms_moe, ms_eng,
               100.0 * (double) cache.hits / (double)(cache.hits + cache.misses + 1));
        if (pos + 1 >= (int) prompt_ids.size()) tok_id = best_id;
    }

    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
    printf("[maxmod-ds41] Output: \"%s\"\n", generated_text.c_str());
    printf("[maxmod-ds41] DONE: %d steps in %.2fs (%.2f tok/s, ZERO llama.cpp!)\n", total_steps, tot_s, total_steps / (tot_s + 1e-9));
    pthread_mutex_lock(&pool_mtx);
    pool_stop = true;
    pthread_cond_broadcast(&pool_cv);
    pthread_mutex_unlock(&pool_mtx);
    for (int s = 0; s < TOPK; ++s) pthread_join(pool_th[s], nullptr);
    return 0;
}
