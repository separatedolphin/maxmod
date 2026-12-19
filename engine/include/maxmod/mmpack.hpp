#pragma once

#include "maxmod/types.hpp"

#include <string>
#include <utility>
#include <vector>

namespace maxmod {

struct PleMetadata {
    bool enabled = false;
    std::string part0_path;
    std::string part1_path;
    int64_t rows_per_shard = 0;
    int64_t eos_token_id = 248044;
    int64_t layer_multipliers[3] = {0, 0, 0};
    int64_t ngram_heads_offsets[16] = {};
    int64_t ngram_heads_vocab_sizes[16] = {};
};

struct MmpackManifest {
    int format_version = 1;
    std::string model_id;
    ModelArch arch = ModelArch::UNKNOWN;
    int num_layers = 40;
    int hidden_size = 2048;
    int vocab_size = 248320;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int full_attention_interval = 4;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 0.25f;
    int max_position_embeddings = 262144;
    int eos_token_id = 248044;

    // Resolved absolute paths to pack files
    std::string pack_dir;
    std::string core_path;
    std::string core_lean_path;
    std::string embed_path;
    std::string experts_prog_path;
    std::string mtp_path;
    std::string mep_sidecar_path;
    std::string hot_profile_path;
    std::string es_profiles_path;
    std::string tokenizer_dir;

    PleMetadata ple;
};

// Loads and validates <pack_dir>/manifest.json and resolves all relative/absolute paths.
bool load_mmpack_manifest(const std::string &pack_dir, MmpackManifest &out, std::string &err);

// Loads hot expert ordering [(layer, expert_id), ...] from JSON profile.
// Falls back to deterministic round-robin if path is empty or unreadable.
std::vector<std::pair<int, int>> load_hot_profile(
    const std::string &hot_profile_path,
    int num_layers = 40,
    int num_experts = 256
);

// Loads per-profile Phase 3 ES ElasticRoutingPolicy from es_profiles.json if present.
bool load_es_policy(
    const std::string &es_profiles_path,
    const std::string &profile_name,
    ElasticRoutingPolicy &out_policy
);

}  // namespace maxmod
