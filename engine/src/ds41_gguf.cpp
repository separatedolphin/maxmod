// ds41_gguf.cpp — Zero-dependency standalone GGUF v3 multi-shard loader & dual-NVMe O_DIRECT reader
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../include/maxmod_ds41.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

namespace maxmod::ds41 {

namespace {

static bool read_all(FILE* f, void* dst, size_t n) {
    return fread(dst, 1, n, f) == n;
}

static uint32_t ru32(FILE* f) { uint32_t v = 0; (void) read_all(f, &v, 4); return v; }
static int32_t  ri32(FILE* f) { int32_t  v = 0; (void) read_all(f, &v, 4); return v; }
static uint64_t ru64(FILE* f) { uint64_t v = 0; (void) read_all(f, &v, 8); return v; }
static int64_t  ri64(FILE* f) { int64_t  v = 0; (void) read_all(f, &v, 8); return v; }
static float    rf32(FILE* f) { float    v = 0; (void) read_all(f, &v, 4); return v; }

static std::string rstr(FILE* f) {
    uint64_t n = ru64(f);
    std::string s(n, '\0');
    if (n > 0) (void) read_all(f, s.data(), n);
    return s;
}

static void skip_val(FILE* f, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: fseek(f, 1, SEEK_CUR); break;
        case 2: case 3: fseek(f, 2, SEEK_CUR); break;
        case 4: case 5: case 6: fseek(f, 4, SEEK_CUR); break;
        case 10: case 11: case 12: fseek(f, 8, SEEK_CUR); break;
        case 8: { uint64_t n = ru64(f); fseek(f, (long) n, SEEK_CUR); break; }
        case 9: {
            uint32_t at = ru32(f);
            uint64_t ln = ru64(f);
            for (uint64_t i = 0; i < ln; ++i) skip_val(f, at);
            break;
        }
        default: break;
    }
}

static void parse_kv(FILE* f, ModelConfig& cfg, uint64_t& align) {
    std::string k = rstr(f);
    uint32_t vt = ru32(f);
    if (k == "general.alignment" && vt == 4) { align = ru32(f); return; }
    if (k == "deepseek41.block_count" && vt == 4) { cfg.n_layers = (int) ru32(f); return; }
    if (k == "deepseek41.embedding_length" && vt == 4) { cfg.n_embd = (int) ru32(f); return; }
    if (k == "deepseek41.attention.head_count" && vt == 4) { cfg.n_heads = (int) ru32(f); return; }
    if (k == "deepseek41.attention.head_count_kv" && vt == 4) { cfg.n_heads_kv = (int) ru32(f); return; }
    if (k == "deepseek41.attention.key_length" && vt == 4) { cfg.head_dim = (int) ru32(f); return; }
    if (k == "deepseek41.rope.dimension_count" && vt == 4) { cfg.rope_dim = (int) ru32(f); return; }
    if (k == "deepseek41.attention.q_lora_rank" && vt == 4) { cfg.q_lora_rank = (int) ru32(f); return; }
    if (k == "deepseek41.attention.output_group_count" && vt == 4) { cfg.o_groups = (int) ru32(f); return; }
    if (k == "deepseek41.attention.output_lora_rank" && vt == 4) { cfg.o_lora_rank = (int) ru32(f); return; }
    if (k == "deepseek41.attention.sliding_window" && vt == 4) { cfg.sliding_window = (int) ru32(f); return; }
    if (k == "deepseek41.expert_count" && vt == 4) { cfg.n_experts = (int) ru32(f); return; }
    if (k == "deepseek41.expert_used_count" && vt == 4) { cfg.n_experts_used = (int) ru32(f); return; }
    if (k == "deepseek41.expert_feed_forward_length" && vt == 4) { cfg.expert_ff = (int) ru32(f); return; }
    if (k == "deepseek41.expert_shared_count" && vt == 4) { cfg.n_shared_experts = (int) ru32(f); return; }
    if (k == "deepseek41.expert_weights_scale" && vt == 6) { cfg.expert_w_scale = rf32(f); return; }
    if (k == "deepseek41.expert_weights_norm" && vt == 7) { uint8_t b = 0; (void) read_all(f, &b, 1); cfg.expert_w_norm = (b != 0); return; }
    if (k == "deepseek41.attention.layer_norm_rms_epsilon" && vt == 6) { cfg.rms_eps = rf32(f); return; }
    if (k == "deepseek41.rope.freq_base" && vt == 6) { cfg.rope_freq_base = rf32(f); return; }
    if (k == "deepseek41.attention.compress_rope_freq_base" && vt == 6) { cfg.rope_comp_base = rf32(f); return; }
    if (k == "deepseek41.rope.scaling.factor" && vt == 6) { cfg.rope_factor = rf32(f); return; }
    if (k == "deepseek41.rope.scaling.original_context_length" && vt == 4) { cfg.rope_orig_ctx = (int) ru32(f); return; }
    if (k == "deepseek41.hyper_connection.count" && vt == 4) { cfg.hc_count = (int) ru32(f); return; }
    if (k == "deepseek41.hyper_connection.sinkhorn_iterations" && vt == 4) { cfg.hc_sinkhorn_iters = (int) ru32(f); return; }
    if (k == "deepseek41.hyper_connection.epsilon" && vt == 6) { cfg.hc_eps = rf32(f); return; }
    if (k == "deepseek41.embedding_length_per_layer_input" && vt == 4) { cfg.ple_dim = (int) ru32(f); return; }
    if (k == "deepseek41.ple.ngram_size" && vt == 4) { cfg.ple_ngram = (int) ru32(f); return; }
    if (k == "deepseek41.ple.heads_per_ngram" && vt == 4) { cfg.ple_heads = (int) ru32(f); return; }
    if (k == "deepseek41.engram.pad_token_id" && vt == 4) { cfg.engram_pad_id = (int) ru32(f); return; }
    if (k == "tokenizer.ggml.bos_token_id" && vt == 4) { cfg.bos_token_id = (int) ru32(f); return; }
    if (k == "tokenizer.ggml.eos_token_id" && vt == 4) { cfg.eos_token_id = (int) ru32(f); return; }
    if (vt == 9) {
        uint32_t at = ru32(f);
        uint64_t ln = ru64(f);
        if (k == "tokenizer.ggml.tokens" && at == 8) {
            cfg.vocab_tokens.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.vocab_tokens[i] = rstr(f);
            return;
        }
        if (k == "tokenizer.ggml.merges" && at == 8) {
            cfg.vocab_merges.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.vocab_merges[i] = rstr(f);
            return;
        }
        if (k == "deepseek41.attention.kv_source_layers" && at == 5) {
            cfg.kv_source_layers.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.kv_source_layers[i] = ri32(f);
            return;
        }
        if (k == "deepseek41.attention.indexer.source_layers" && at == 5) {
            cfg.indexer_source_layers.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.indexer_source_layers[i] = ri32(f);
            return;
        }
        if (k == "deepseek41.ple.layers" && at == 5) {
            cfg.ple_layers.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.ple_layers[i] = ri32(f);
            return;
        }
        if (k == "deepseek41.swiglu_clamp_exp" && at == 6) {
            cfg.swiglu_clamp_exp.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.swiglu_clamp_exp[i] = rf32(f);
            return;
        }
        if (k == "deepseek41.swiglu_clamp_shexp" && at == 6) {
            cfg.swiglu_clamp_shexp.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.swiglu_clamp_shexp[i] = rf32(f);
            return;
        }
        if (k == "deepseek41.ple.layer_multipliers" && at == 11) {
            cfg.ple_multipliers.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.ple_multipliers[i] = ri64(f);
            return;
        }
        if (k == "deepseek41.ple.head_offsets" && at == 10) {
            cfg.ple_head_offsets.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.ple_head_offsets[i] = ru64(f);
            return;
        }
        if (k == "deepseek41.ple.head_vocab_sizes" && at == 10) {
            cfg.ple_head_vocabs.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.ple_head_vocabs[i] = ru64(f);
            return;
        }
        if (k == "deepseek41.engram.token_map" && at == 5) {
            cfg.engram_token_map.resize(ln);
            for (uint64_t i = 0; i < ln; ++i) cfg.engram_token_map[i] = ri32(f);
            return;
        }
        for (uint64_t i = 0; i < ln; ++i) skip_val(f, at);
        return;
    }
    skip_val(f, vt);
}

static bool pread_all(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

} // namespace

bool GgufModelLoader::open_dir(const std::string& model_dir, const std::string& mirror_dir) {
    close_all();
    DIR* dir = opendir(model_dir.c_str());
    if (!dir) { fprintf(stderr, "[maxmod-ds41] cannot open %s: %s\n", model_dir.c_str(), strerror(errno)); return false; }
    while (struct dirent* ent = readdir(dir)) {
        std::string nm(ent->d_name);
        if (nm.size() > 5 && nm.substr(nm.size() - 5) == ".gguf") {
            shard_paths.push_back(model_dir + "/" + nm);
        }
    }
    closedir(dir);
    std::sort(shard_paths.begin(), shard_paths.end());
    if (shard_paths.empty()) return false;

    for (size_t si = 0; si < shard_paths.size(); ++si) {
        const std::string& sp = shard_paths[si];
        FILE* f = fopen(sp.c_str(), "rb");
        if (!f) { fprintf(stderr, "[maxmod-ds41] fopen failed: %s\n", sp.c_str()); return false; }
        char magic[4] = {0};
        (void) read_all(f, magic, 4);
        if (memcmp(magic, "GGUF", 4) != 0) { fclose(f); return false; }
        (void) ru32(f); // version
        uint64_t nt = ru64(f);
        uint64_t nkv = ru64(f);
        uint64_t align = 32;
        for (uint64_t i = 0; i < nkv; ++i) parse_kv(f, cfg, align);

        std::vector<TensorInfo> local(nt);
        for (uint64_t i = 0; i < nt; ++i) {
            TensorInfo& ti = local[i];
            ti.name = rstr(f);
            uint32_t nd = ru32(f);
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = ru64(f);
            ti.type = static_cast<QuantType>(ru32(f));
            ti.abs_offset = ru64(f);
            ti.shard_idx = static_cast<int>(si);
        }
        long pos = ftell(f);
        uint64_t data_start = (static_cast<uint64_t>(pos) + align - 1ULL) & ~(align - 1ULL);
        fclose(f);

        for (auto& ti : local) {
            ti.abs_offset += data_start;
            size_t be = quant_block_elems(ti.type);
            size_t bb = quant_block_bytes(ti.type);
            if (be > 0 && bb > 0) {
                uint64_t ne = 1;
                for (uint64_t d : ti.dims) ne *= d;
                ti.nbytes = (ne / be) * bb;
                if (ti.dims.size() >= 3 && ti.dims[2] > 0) ti.nb02 = ti.nbytes / ti.dims[2];
            }
            tensors[ti.name] = ti;
        }

        int fdb = open(sp.c_str(), O_RDONLY);
        int fd1 = open(sp.c_str(), O_RDONLY | O_DIRECT);
        int fd0 = fd1;
        bool dual = false;
        if (!mirror_dir.empty()) {
            size_t sl = sp.rfind('/');
            std::string bn = (sl == std::string::npos) ? sp : sp.substr(sl + 1);
            std::string mp = mirror_dir + "/" + bn;
            int mfd = open(mp.c_str(), O_RDONLY | O_DIRECT);
            if (mfd >= 0) { fd0 = mfd; dual = true; }
        }
        fd_buffered.push_back(fdb);
        fd_nvme0.push_back(fd0);
        fd_nvme1.push_back(fd1);
        has_dual.push_back(dual);
    }
    return true;
}

void GgufModelLoader::close_all() {
    for (size_t i = 0; i < shard_paths.size(); ++i) {
        if (fd_buffered[i] >= 0) close(fd_buffered[i]);
        if (fd_nvme0[i] >= 0 && fd_nvme0[i] != fd_nvme1[i]) close(fd_nvme0[i]);
        if (fd_nvme1[i] >= 0) close(fd_nvme1[i]);
    }
    shard_paths.clear();
    fd_buffered.clear();
    fd_nvme0.clear();
    fd_nvme1.clear();
    has_dual.clear();
    tensors.clear();
}

const TensorInfo* GgufModelLoader::find(const std::string& name) const {
    auto it = tensors.find(name);
    return (it == tensors.end()) ? nullptr : &it->second;
}

bool GgufModelLoader::read_tensor_buffered(const TensorInfo& t, void* dst) const {
    if (t.shard_idx < 0 || fd_buffered[t.shard_idx] < 0) return false;
    return pread_all(fd_buffered[t.shard_idx], dst, static_cast<size_t>(t.nbytes), t.abs_offset);
}

bool GgufModelLoader::read_row_buffered(const TensorInfo& t, uint64_t row_idx, void* dst) const {
    if (t.shard_idx < 0 || t.dims.size() < 2 || fd_buffered[t.shard_idx] < 0) return false;
    size_t be = quant_block_elems(t.type);
    size_t bb = quant_block_bytes(t.type);
    if (!be || !bb) return false;
    uint64_t row_bytes = (t.dims[0] / be) * bb;
    return pread_all(fd_buffered[t.shard_idx], dst, static_cast<size_t>(row_bytes), t.abs_offset + row_idx * row_bytes);
}

bool GgufModelLoader::read_expert_odirect(const TensorInfo& t, int expert_id, void* aligned_dst, size_t dst_cap, size_t* out_head) const {
    if (t.shard_idx < 0 || t.nb02 == 0) return false;
    uint64_t foff = t.abs_offset + static_cast<uint64_t>(expert_id) * t.nb02;
    uint64_t aoff = foff & ~4095ULL;
    size_t head = static_cast<size_t>(foff - aoff);
    size_t alen = (head + static_cast<size_t>(t.nb02) + 4095ULL) & ~4095ULL;
    if (alen > dst_cap) return false;
    int fd = (has_dual[t.shard_idx] && (expert_id & 1)) ? fd_nvme1[t.shard_idx] : fd_nvme0[t.shard_idx];
    if (fd < 0) return false;
    if (!pread_all(fd, aligned_dst, alen, aoff)) return false;
    if (out_head) *out_head = head;
    return true;
}

} // namespace maxmod::ds41
