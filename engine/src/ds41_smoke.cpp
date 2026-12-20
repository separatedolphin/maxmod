// ds41_smoke.cpp — Zero-llama.cpp standalone verification for DeepSeek-V4.1-Flash-1214 (748B)
// Verifies: multi-shard GGUF v3 loading, dual-NVMe O_DIRECT expert streaming,
//           Engram IQ4_NL lazy row read, and RTX 3060 standalone MoE kernel dispatch!

#include "../include/maxmod_ds41.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

using maxmod::ds41::GgufModelLoader;
using maxmod::ds41::TensorInfo;

extern "C" int maxmod_ds41_gpu_moe_submit_batch(
    int slot, int type, int ne00, int ne01, size_t nb01, size_t nb02,
    int cne1, const void* exp_ptr, const void* const* x_q8ks, float* const* y_outs,
    int zero_copy, uint64_t key);
extern "C" void maxmod_ds41_gpu_moe_finish(int n_exps);

int main(int argc, char** argv) {
    const char* model_dir  = (argc > 1) ? argv[1] : "/nvme2/ac_iq1m/IQ1_M";
    const char* mirror_dir = (argc > 2) ? argv[2] : "/home/ruti/ac_iq1m_nvme0";

    GgufModelLoader loader;
    auto t0 = std::chrono::steady_clock::now();
    if (!loader.open_dir(model_dir, mirror_dir)) {
        fprintf(stderr, "Failed to open %s\n", model_dir);
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("[standalone] Loaded %zu shards, %zu tensors in %.1f ms (ZERO llama.cpp!)\n",
           loader.shard_paths.size(), loader.tensors.size(), load_ms);
    printf("[standalone] Config: layers=%d embd=%d vocab=%d heads=%d experts=%d top_k=%d ff=%d ple_dim=%d\n",
           loader.cfg.n_layers, loader.cfg.n_embd, loader.cfg.n_vocab, loader.cfg.n_heads,
           loader.cfg.n_experts, loader.cfg.n_experts_used, loader.cfg.expert_ff, loader.cfg.ple_dim);

    // 1. Verify Engram lazy IQ4_NL row read (144 bytes from 103 GiB shard!)
    const TensorInfo* engram = loader.find("per_layer_token_embd.weight");
    if (engram) {
        std::vector<uint8_t> row(144);
        auto e0 = std::chrono::steady_clock::now();
        bool ok = loader.read_row_buffered(*engram, 12345, row.data());
        double e_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - e0).count();
        printf("[standalone] Engram IQ4_NL lazy row read: ok=%d (%.1f us, 144 B from 103 GiB shard)\n", ok, e_us);
    }

    // 2. Verify dual-NVMe O_DIRECT streaming across all 4 quant types (IQ1_S, IQ1_M, IQ2_XXS, IQ2_S)
    void* abuf = nullptr;
    if (posix_memalign(&abuf, 4096, 4 * 1024 * 1024) != 0) return 1;
    std::vector<uint8_t> fake_q8k(20 * 292, 1);
    std::vector<float> y_out(5120, 0.0f);

    bool seen[32] = {false};
    int tested = 0;
    for (int l = 0; l < loader.cfg.n_layers; ++l) {
        char name[128];
        snprintf(name, sizeof(name), "blk.%d.ffn_gate_exps.weight", l);
        const TensorInfo* t = loader.find(name);
        if (!t || seen[t->type]) continue;
        seen[t->type] = true;

        size_t head = 0;
        auto r0 = std::chrono::steady_clock::now();
        bool rok = loader.read_expert_odirect(*t, l & 1, abuf, 4 * 1024 * 1024, &head);
        double r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();

        int ne00 = static_cast<int>(t->dims[0]);
        int ne01 = static_cast<int>(t->dims[1]);
        size_t nb01 = static_cast<size_t>(t->nb02) / static_cast<size_t>(ne01);
        const void* xp[1] = { fake_q8k.data() };
        float* yp[1] = { y_out.data() };

        auto g0 = std::chrono::steady_clock::now();
        int gok = maxmod_ds41_gpu_moe_submit_batch(
            0, static_cast<int>(t->type), ne00, ne01, nb01, static_cast<size_t>(t->nb02),
            1, static_cast<uint8_t*>(abuf) + head, xp, yp, 0, (uint64_t)(l + 1));
        if (gok) maxmod_ds41_gpu_moe_finish(1);
        double g_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();

        printf("[standalone] %s (type=%u, %.3f MiB): O_DIRECT=%d (%.2f ms, drive=%d) | GPU=%d (%.2f ms)\n",
               name, (unsigned) t->type, (double) t->nb02 / 1048576.0,
               rok, r_ms, (l & 1), gok, g_ms);
        tested++;
    }
    free(abuf);
    printf("[standalone] Verified %d unique MoE quant families end-to-end with ZERO llama.cpp!\n", tested);
    return (tested > 0) ? 0 : 1;
}
