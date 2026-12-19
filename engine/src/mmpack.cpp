#include "maxmod/mmpack.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

namespace maxmod {

namespace {

bool file_exists(const std::string &path) {
    if (path.empty()) return false;
    struct stat st{};
    return stat(path.c_str(), &st) == 0;
}

std::string resolve_path(const std::string &base_dir, const std::string &p) {
    if (p.empty()) return "";
    if (p[0] == '/') return p;
    return base_dir + "/" + p;
}

std::string read_file_text(const std::string &path) {
    std::ifstream f(path);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Lightweight JSON key extractors (zero external dependencies)
size_t find_key(const std::string &json, const std::string &key, size_t start = 0) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle, start);
    if (pos == std::string::npos) return std::string::npos;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return std::string::npos;
    pos++;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) pos++;
    return pos;
}

bool extract_string(const std::string &json, const std::string &key, std::string &out, size_t start = 0) {
    size_t p = find_key(json, key, start);
    if (p == std::string::npos || p >= json.size()) return false;
    if (json.compare(p, 4, "null") == 0) {
        out.clear();
        return true;
    }
    if (json[p] != '"') return false;
    p++;
    std::string res;
    while (p < json.size() && json[p] != '"') {
        if (json[p] == '\\' && p + 1 < json.size()) {
            p++;
            res.push_back(json[p]);
        } else {
            res.push_back(json[p]);
        }
        p++;
    }
    out = res;
    return true;
}

bool extract_number(const std::string &json, const std::string &key, double &out, size_t start = 0) {
    size_t p = find_key(json, key, start);
    if (p == std::string::npos || p >= json.size()) return false;
    char *endp = nullptr;
    out = std::strtod(json.c_str() + p, &endp);
    return endp != json.c_str() + p;
}

bool extract_bool(const std::string &json, const std::string &key, bool &out, size_t start = 0) {
    size_t p = find_key(json, key, start);
    if (p == std::string::npos || p >= json.size()) return false;
    if (json.compare(p, 4, "true") == 0) { out = true; return true; }
    if (json.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

bool extract_i64_array(const std::string &json, const std::string &key, std::vector<int64_t> &out, size_t start = 0) {
    size_t p = find_key(json, key, start);
    if (p == std::string::npos || p >= json.size() || json[p] != '[') return false;
    size_t end = json.find(']', p);
    if (end == std::string::npos) return false;
    out.clear();
    const char *cur = json.c_str() + p + 1;
    const char *lim = json.c_str() + end;
    while (cur < lim) {
        while (cur < lim && (*cur == ',' || std::isspace(static_cast<unsigned char>(*cur)))) cur++;
        if (cur >= lim) break;
        char *ep = nullptr;
        long long v = std::strtoll(cur, &ep, 10);
        if (ep == cur) break;
        out.push_back(static_cast<int64_t>(v));
        cur = ep;
    }
    return !out.empty();
}

bool extract_f32_array(const std::string &json, const std::string &key, std::vector<float> &out, size_t start = 0) {
    size_t p = find_key(json, key, start);
    if (p == std::string::npos || p >= json.size() || json[p] != '[') return false;
    size_t end = json.find(']', p);
    if (end == std::string::npos) return false;
    out.clear();
    const char *cur = json.c_str() + p + 1;
    const char *lim = json.c_str() + end;
    while (cur < lim) {
        while (cur < lim && (*cur == ',' || std::isspace(static_cast<unsigned char>(*cur)))) cur++;
        if (cur >= lim) break;
        char *ep = nullptr;
        float v = std::strtof(cur, &ep);
        if (ep == cur) break;
        out.push_back(v);
        cur = ep;
    }
    return !out.empty();
}

}  // namespace

bool load_mmpack_manifest(const std::string &pack_dir, MmpackManifest &out, std::string &err) {
    out = MmpackManifest{};
    out.pack_dir = pack_dir;
    std::string mpath = pack_dir + "/manifest.json";
    std::string text = read_file_text(mpath);
    if (text.empty()) {
        err = "Failed to read manifest: " + mpath;
        return false;
    }

    double num = 0.0;
    if (extract_number(text, "format_version", num)) out.format_version = static_cast<int>(num);
    extract_string(text, "model_id", out.model_id);

    std::string arch_str;
    if (!extract_string(text, "arch", arch_str)) {
        err = "Missing 'arch' field in manifest.json";
        return false;
    }
    if (arch_str == "qwen36_moe" || arch_str == "qwen3.6") out.arch = ModelArch::QWEN36_MOE;
    else if (arch_str == "qwen4_moe_ple" || arch_str == "qwen4") out.arch = ModelArch::QWEN4_MOE_PLE;
    else {
        err = "Unknown model architecture in manifest.json: " + arch_str;
        return false;
    }

    if (extract_number(text, "num_layers", num)) out.num_layers = static_cast<int>(num);
    if (extract_number(text, "hidden_size", num)) out.hidden_size = static_cast<int>(num);
    if (extract_number(text, "vocab_size", num)) out.vocab_size = static_cast<int>(num);
    if (extract_number(text, "num_experts", num)) out.num_experts = static_cast<int>(num);
    if (extract_number(text, "num_experts_per_tok", num)) out.num_experts_per_tok = static_cast<int>(num);
    if (extract_number(text, "moe_intermediate_size", num)) out.moe_intermediate_size = static_cast<int>(num);
    if (extract_number(text, "full_attention_interval", num)) out.full_attention_interval = static_cast<int>(num);
    if (extract_number(text, "rms_norm_eps", num)) out.rms_norm_eps = static_cast<float>(num);
    if (extract_number(text, "rope_theta", num)) out.rope_theta = static_cast<float>(num);
    if (extract_number(text, "partial_rotary_factor", num)) out.partial_rotary_factor = static_cast<float>(num);
    if (extract_number(text, "max_position_embeddings", num)) out.max_position_embeddings = static_cast<int>(num);
    if (extract_number(text, "eos_token_id", num)) out.eos_token_id = static_cast<int>(num);

    std::string tmp;
    if (extract_string(text, "core", tmp)) out.core_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "core_lean", tmp)) out.core_lean_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "embed", tmp)) out.embed_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "experts_prog", tmp)) out.experts_prog_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "mtp", tmp)) out.mtp_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "mep_sidecar", tmp)) out.mep_sidecar_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "hot_profile", tmp)) out.hot_profile_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "es_profiles", tmp)) out.es_profiles_path = resolve_path(pack_dir, tmp);
    if (extract_string(text, "tokenizer", tmp)) out.tokenizer_dir = resolve_path(pack_dir, tmp);

    // Optional PLE block
    size_t ple_pos = text.find("\"ple\"");
    if (ple_pos != std::string::npos) {
        extract_bool(text, "enabled", out.ple.enabled, ple_pos);
        if (extract_string(text, "part0", tmp, ple_pos)) out.ple.part0_path = resolve_path(pack_dir, tmp);
        if (extract_string(text, "part1", tmp, ple_pos)) out.ple.part1_path = resolve_path(pack_dir, tmp);
        if (extract_number(text, "rows_per_shard", num, ple_pos)) out.ple.rows_per_shard = static_cast<int64_t>(num);
        if (extract_number(text, "eos_token_id", num, ple_pos)) out.ple.eos_token_id = static_cast<int64_t>(num);
        std::vector<int64_t> arr;
        if (extract_i64_array(text, "layer_multipliers", arr, ple_pos) && arr.size() >= 3) {
            for (int i = 0; i < 3; ++i) out.ple.layer_multipliers[i] = arr[i];
        }
        if (extract_i64_array(text, "ngram_heads_offsets", arr, ple_pos) && arr.size() >= 16) {
            for (int i = 0; i < 16; ++i) out.ple.ngram_heads_offsets[i] = arr[i];
        }
        if (extract_i64_array(text, "ngram_heads_vocab_sizes", arr, ple_pos) && arr.size() >= 16) {
            for (int i = 0; i < 16; ++i) out.ple.ngram_heads_vocab_sizes[i] = arr[i];
        }
    }

    if (!file_exists(out.core_path)) {
        err = "Missing core weights file: " + out.core_path;
        return false;
    }
    if (!file_exists(out.embed_path)) {
        err = "Missing embed_tokens_bf16.bin: " + out.embed_path;
        return false;
    }
    if (!file_exists(out.experts_prog_path)) {
        err = "Missing experts_int5_prog.bin: " + out.experts_prog_path;
        return false;
    }
    return true;
}

std::vector<std::pair<int, int>> load_hot_profile(
    const std::string &hot_profile_path,
    int num_layers,
    int num_experts
) {
    std::vector<std::pair<int, int>> pairs;
    if (!hot_profile_path.empty()) {
        std::string text = read_file_text(hot_profile_path);
        if (!text.empty()) {
            size_t pos = text.find("\"hot_experts\"");
            if (pos == std::string::npos) pos = text.find("\"top_pairs\"");
            if (pos == std::string::npos) pos = 0;
            pos = text.find('[', pos);
            if (pos != std::string::npos) {
                const char *cur = text.c_str() + pos;
                const char *end = text.c_str() + text.size();
                while (cur < end) {
                    while (cur < end && *cur != '[') cur++;
                    if (cur >= end) break;
                    cur++;
                    if (cur < end && *cur == '[') continue;  // outer bracket
                    char *e1 = nullptr;
                    long l = std::strtol(cur, &e1, 10);
                    if (e1 == cur) continue;
                    while (e1 < end && (*e1 == ',' || std::isspace(static_cast<unsigned char>(*e1)))) e1++;
                    char *e2 = nullptr;
                    long e = std::strtol(e1, &e2, 10);
                    if (e2 == e1) { cur = e1; continue; }
                    if (l >= 0 && l < num_layers && e >= 0 && e < num_experts) {
                        pairs.emplace_back(static_cast<int>(l), static_cast<int>(e));
                    }
                    cur = e2;
                }
            }
        }
    }

    if (pairs.empty()) {
        pairs.reserve(static_cast<size_t>(num_layers) * num_experts);
        for (int e = 0; e < num_experts; ++e) {
            for (int l = 0; l < num_layers; ++l) {
                pairs.emplace_back(l, e);
            }
        }
    }
    return pairs;
}

bool load_es_policy(
    const std::string &es_profiles_path,
    const std::string &profile_name,
    ElasticRoutingPolicy &out_policy
) {
    if (es_profiles_path.empty()) return false;
    std::string text = read_file_text(es_profiles_path);
    if (text.empty()) return false;

    size_t pos = text.find("\"" + profile_name + "\"");
    if (pos == std::string::npos) return false;

    bool en = true;
    double num = 0.0;
    if (extract_bool(text, "enabled", en, pos)) out_policy.enabled = en;
    if (extract_number(text, "core_k", num, pos)) out_policy.core_k = static_cast<int>(num);
    if (extract_number(text, "cold_q4_thresh", num, pos)) out_policy.cold_q4_thresh = static_cast<float>(num);
    bool fpa = false;
    if (extract_bool(text, "force_plane_a", fpa, pos)) out_policy.force_plane_a = fpa;

    std::vector<float> arr;
    if (extract_f32_array(text, "bias_t2", arr, pos) && arr.size() >= 40)
        for (int l = 0; l < 40; ++l) out_policy.bias_t2[l] = arr[l];
    if (extract_f32_array(text, "bias_t3", arr, pos) && arr.size() >= 40)
        for (int l = 0; l < 40; ++l) out_policy.bias_t3[l] = arr[l];
    if (extract_f32_array(text, "margin_t2", arr, pos) && arr.size() >= 40)
        for (int l = 0; l < 40; ++l) out_policy.margin_t2[l] = arr[l];
    if (extract_f32_array(text, "margin_t3", arr, pos) && arr.size() >= 40)
        for (int l = 0; l < 40; ++l) out_policy.margin_t3[l] = arr[l];
    if (extract_f32_array(text, "drop_t3_w_thresh", arr, pos) && arr.size() >= 40)
        for (int l = 0; l < 40; ++l) out_policy.drop_t3_w_thresh[l] = arr[l];

    return true;
}

}  // namespace maxmod
