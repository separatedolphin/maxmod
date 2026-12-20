#pragma once
// maxmod_ds41.h — Zero-dependency standalone DeepSeek-V4.1-Flash-1214 (748B) engine header
// Supports tiered VRAM (backbone) + DDR4 RAM (exact-fit packed LRU cache) + Dual-NVMe O_DIRECT.

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>

namespace maxmod::ds41 {

// Standard GGML-compatible quantization type IDs used in GGUF v3 files
enum QuantType : uint32_t {
    QT_F32     = 0,
    QT_F16     = 1,
    QT_Q8_0    = 8,
    QT_Q5_K    = 13,
    QT_IQ2_XXS = 16,
    QT_IQ1_S   = 19,
    QT_IQ4_NL  = 20,
    QT_IQ2_S   = 22,
    QT_IQ1_M   = 29,
    QT_BF16    = 30,
};

struct ModelConfig {
    int n_layers           = 40;
    int n_embd             = 5120;
    int n_vocab            = 129280;
    int n_heads            = 64;
    int n_heads_kv         = 1;
    int head_dim           = 512;
    int rope_dim           = 64;
    int q_lora_rank        = 1280;
    int o_groups           = 8;
    int o_lora_rank        = 1024;
    int sliding_window     = 128;
    int n_experts          = 384;
    int n_experts_used     = 6;
    int expert_ff          = 2304;
    int n_shared_experts   = 1;
    float expert_w_scale   = 1.5f;
    bool expert_w_norm     = true;
    float rms_eps          = 1e-20f;
    float rope_freq_base   = 10000.0f;
    float rope_comp_base   = 160000.0f;
    float rope_factor      = 16.0f;
    int rope_orig_ctx      = 65536;
    float yarn_beta_fast   = 32.0f;
    float yarn_beta_slow   = 1.0f;
    int hc_count           = 4;
    int hc_sinkhorn_iters  = 20;
    float hc_eps           = 1e-6f;
    int ple_dim            = 256;
    int ple_ngram          = 4;
    int ple_heads          = 8;
    int engram_pad_id      = 2;
    std::vector<int> kv_source_layers;
    std::vector<int> indexer_source_layers;
    std::vector<int> ple_layers;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;
    std::vector<int64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocabs;
    std::vector<int32_t> engram_token_map;
    int bos_token_id = 0;
    int eos_token_id = 1;
    std::vector<std::string> vocab_tokens;
    std::vector<std::string> vocab_merges;
};

struct TensorInfo {
    std::string name;
    QuantType type = QT_F32;
    std::vector<uint64_t> dims; // GGUF order: dims[0] is innermost (ne0)
    int shard_idx = -1;
    uint64_t abs_offset = 0;    // absolute byte offset inside shard file
    uint64_t nbytes = 0;
    uint64_t nb02 = 0;          // bytes per expert slice (for 3D *_exps.weight)
};

// Bytes per element block helper (returns 0 for unknown type)
inline size_t quant_block_elems(QuantType t) {
    switch (t) {
        case QT_F32: return 1;
        case QT_F16: return 1;
        case QT_BF16: return 1;
        case QT_Q8_0: return 32;
        case QT_Q5_K: return 256;
        case QT_IQ2_XXS: return 256;
        case QT_IQ1_S: return 256;
        case QT_IQ4_NL: return 32;
        case QT_IQ2_S: return 256;
        case QT_IQ1_M: return 256;
        default: return 0;
    }
}

inline size_t quant_block_bytes(QuantType t) {
    switch (t) {
        case QT_F32: return 4;
        case QT_F16: return 2;
        case QT_BF16: return 2;
        case QT_Q8_0: return 34;
        case QT_Q5_K: return 176;
        case QT_IQ2_XXS: return 66;
        case QT_IQ1_S: return 50;
        case QT_IQ4_NL: return 18;
        case QT_IQ2_S: return 82;
        case QT_IQ1_M: return 56;
        default: return 0;
    }
}

class GgufModelLoader {
public:
    ModelConfig cfg;
    std::vector<std::string> shard_paths;
    std::vector<int> fd_nvme0; // primary or nvme0 mirror (O_DIRECT)
    std::vector<int> fd_nvme1; // secondary nvme1 mirror (O_DIRECT)
    std::vector<bool> has_dual;
    std::vector<int> fd_buffered; // buffered fd for tiny dense tensors & Engram
    std::unordered_map<std::string, TensorInfo> tensors;

    // Open all shards matching model_dir (auto-discovers *.gguf sorted).
    // Optional mirror_dir enables 50/50 within-layer dual-NVMe O_DIRECT striping.
    bool open_dir(const std::string& model_dir, const std::string& mirror_dir = "");
    void close_all();

    const TensorInfo* find(const std::string& name) const;
    bool read_tensor_buffered(const TensorInfo& t, void* dst) const;
    bool read_row_buffered(const TensorInfo& t, uint64_t row_idx, void* dst) const;
    bool read_expert_odirect(const TensorInfo& t, int expert_id, void* aligned_dst, size_t dst_cap, size_t* out_head = nullptr) const;
    ~GgufModelLoader() { close_all(); }
};

} // namespace maxmod::ds41
