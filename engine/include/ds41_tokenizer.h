#pragma once
// ds41_tokenizer.h — Minimal zero-dependency GPT-2/DeepSeek byte-level BPE tokenizer
// Loads directly from GGUF tokenizer.ggml.tokens + tokenizer.ggml.merges.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace maxmod::ds41 {

class BpeTokenizer {
public:
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int> tok_to_id;
    std::unordered_map<std::string, int> merge_rank;
    std::string byte_to_cp[256];
    std::unordered_map<std::string, uint8_t> cp_to_byte;

    static std::string utf8_encode(uint32_t cp) {
        std::string s;
        if (cp < 0x80) { s.push_back((char) cp); }
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init(const std::vector<std::string>& tokens, const std::vector<std::string>& merges) {
        id_to_tok = tokens;
        tok_to_id.reserve(tokens.size() * 2);
        for (size_t i = 0; i < tokens.size(); ++i) tok_to_id[tokens[i]] = (int) i;
        merge_rank.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) merge_rank[merges[i]] = (int) i;

        // Standard GPT-2 byte-to-unicode mapping
        bool used[256] = {false};
        for (int b = 33; b <= 126; ++b) { used[b] = true; byte_to_cp[b] = utf8_encode((uint32_t) b); }
        for (int b = 161; b <= 172; ++b) { used[b] = true; byte_to_cp[b] = utf8_encode((uint32_t) b); }
        for (int b = 174; b <= 255; ++b) { used[b] = true; byte_to_cp[b] = utf8_encode((uint32_t) b); }
        uint32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            if (!used[b]) byte_to_cp[b] = utf8_encode(next_cp++);
            cp_to_byte[byte_to_cp[b]] = (uint8_t) b;
        }
    }

    std::vector<int> encode(const std::string& text, bool add_bos = true, int bos_id = 0) const {
        std::vector<int> out;
        if (add_bos) out.push_back(bos_id);
        if (text.empty()) return out;

        // Split on spaces preserving leading space (matching GPT-2 BPE word units)
        size_t pos = 0;
        while (pos < text.size()) {
            size_t end = pos + 1;
            while (end < text.size() && text[end] != ' ' && text[end] != '\n') end++;
            std::vector<std::string> syms;
            for (size_t i = pos; i < end; ++i) syms.push_back(byte_to_cp[(uint8_t) text[i]]);
            // Greedy lowest-rank BPE merges
            while (syms.size() > 1) {
                int best_rank = 1 << 30;
                size_t best_i = 0;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    std::string pair = syms[i] + " " + syms[i + 1];
                    auto it = merge_rank.find(pair);
                    if (it != merge_rank.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_i = i;
                    }
                }
                if (best_rank == (1 << 30)) break;
                syms[best_i] += syms[best_i + 1];
                syms.erase(syms.begin() + (long)(best_i + 1));
            }
            for (const auto& s : syms) {
                auto it = tok_to_id.find(s);
                if (it != tok_to_id.end()) out.push_back(it->second);
            }
            pos = end;
        }
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int) id_to_tok.size()) return "";
        const std::string& tok = id_to_tok[id];
        if (tok.size() >= 2 && tok[0] == '<' && tok.back() == '>') return tok;
        std::string out;
        size_t i = 0;
        while (i < tok.size()) {
            uint8_t c = (uint8_t) tok[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > tok.size()) break;
            std::string ch = tok.substr(i, len);
            auto it = cp_to_byte.find(ch);
            if (it != cp_to_byte.end()) out.push_back((char) it->second);
            else out += ch;
            i += len;
        }
        return out;
    }
};

} // namespace maxmod::ds41
