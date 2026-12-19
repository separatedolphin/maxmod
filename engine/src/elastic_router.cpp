#include "maxmod/elastic_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace maxmod {

void TierManager::reset() {
    for (int l = 0; l < MAX_LAYERS; ++l) {
        for (int e = 0; e < MAX_EXPERTS; ++e) {
            vram_slot_[l][e] = -1;
            ram_int5_slot_[l][e] = -1;
            ram_q4_slot_[l][e] = -1;
        }
    }
    vram_list_.clear();
    ram_int5_list_.clear();
    ram_q4_list_.clear();
}

void TierManager::assign_from_hot_profile(
    const std::vector<std::pair<int, int>> &hot_pairs,
    int vram_slots,
    int ram_int5_slots,
    int ram_q4_slots
) {
    reset();
    const int total = static_cast<int>(hot_pairs.size());
    int idx = 0;

    for (; idx < total && static_cast<int>(vram_list_.size()) < vram_slots; ++idx) {
        auto [l, e] = hot_pairs[idx];
        if (l < 0 || l >= MAX_LAYERS || e < 0 || e >= MAX_EXPERTS) continue;
        if (vram_slot_[l][e] >= 0) continue;
        vram_slot_[l][e] = static_cast<int>(vram_list_.size());
        vram_list_.emplace_back(l, e);
    }

    for (; idx < total && static_cast<int>(ram_int5_list_.size()) < ram_int5_slots; ++idx) {
        auto [l, e] = hot_pairs[idx];
        if (l < 0 || l >= MAX_LAYERS || e < 0 || e >= MAX_EXPERTS) continue;
        if (vram_slot_[l][e] >= 0 || ram_int5_slot_[l][e] >= 0) continue;
        ram_int5_slot_[l][e] = static_cast<int>(ram_int5_list_.size());
        ram_int5_list_.emplace_back(l, e);
    }

    for (; idx < total && static_cast<int>(ram_q4_list_.size()) < ram_q4_slots; ++idx) {
        auto [l, e] = hot_pairs[idx];
        if (l < 0 || l >= MAX_LAYERS || e < 0 || e >= MAX_EXPERTS) continue;
        if (vram_slot_[l][e] >= 0 || ram_int5_slot_[l][e] >= 0 || ram_q4_slot_[l][e] >= 0) continue;
        ram_q4_slot_[l][e] = static_cast<int>(ram_q4_list_.size());
        ram_q4_list_.emplace_back(l, e);
    }
}

static void topk_softmax_exact(const float *logits, int E, int k_select, int *out_ids, float *out_w) {
    float top_v[MAX_TOPK];
    int top_i[MAX_TOPK];
    for (int k = 0; k < k_select; ++k) {
        top_v[k] = -1e30f;
        top_i[k] = -1;
    }
    for (int i = 0; i < E; ++i) {
        float v = logits[i];
        if (v > top_v[k_select - 1]) {
            int p = k_select - 1;
            while (p > 0 && v > top_v[p - 1]) {
                top_v[p] = top_v[p - 1];
                top_i[p] = top_i[p - 1];
                p--;
            }
            top_v[p] = v;
            top_i[p] = i;
        }
    }
    float max_v = top_v[0];
    float sum = 0.0f;
    for (int k = 0; k < k_select; ++k) {
        out_ids[k] = top_i[k];
        out_w[k] = std::exp(top_v[k] - max_v);
        sum += out_w[k];
    }
    float inv = 1.0f / sum;
    for (int k = 0; k < k_select; ++k) out_w[k] *= inv;
}

int route_topk_elastic(
    const ElasticRoutingPolicy &policy,
    const TierManager &tiers,
    int layer_idx,
    const float *logits,
    int num_experts,
    int k_select,
    int *out_ids,
    float *out_weights,
    ElasticRouteStats *stats
) {
    if (!policy.enabled) {
        topk_softmax_exact(logits, num_experts, k_select, out_ids, out_weights);
        return k_select;
    }

    float raw_v[MAX_TOPK];
    int raw_i[MAX_TOPK];
    for (int k = 0; k < k_select; ++k) {
        raw_v[k] = -1e30f;
        raw_i[k] = -1;
    }
    for (int i = 0; i < num_experts; ++i) {
        float v = logits[i];
        if (v > raw_v[k_select - 1]) {
            int p = k_select - 1;
            while (p > 0 && v > raw_v[p - 1]) {
                raw_v[p] = raw_v[p - 1];
                raw_i[p] = raw_i[p - 1];
                p--;
            }
            raw_v[p] = v;
            raw_i[p] = i;
        }
    }

    int core_k = std::clamp(policy.core_k, 0, k_select);
    uint8_t picked[MAX_EXPERTS] = {};

    // 1. Lock top core_k exact experts
    for (int k = 0; k < core_k; ++k) {
        out_ids[k] = raw_i[k];
        picked[raw_i[k]] = 1;
    }

    // 2. Margin-gated tier-aware swap for tail slots k = core_k .. k_select - 1
    const float b2 = policy.bias_t2[layer_idx];
    const float b3 = policy.bias_t3[layer_idx];
    const float m2 = policy.margin_t2[layer_idx];
    const float m3 = policy.margin_t3[layer_idx];

    for (int k = core_k; k < k_select; ++k) {
        int e_orig = raw_i[k];
        if (picked[e_orig]) {
            float bv = -1e30f;
            int bi = -1;
            for (int c = 0; c < num_experts; ++c) {
                if (!picked[c] && logits[c] > bv) {
                    bv = logits[c];
                    bi = c;
                }
            }
            e_orig = bi;
        }

        const float z_orig = logits[e_orig];
        const int t_orig = tiers.coarse_tier(layer_idx, e_orig);
        int best_e = e_orig;

        if (t_orig > 0) {
            const float pen_orig = (t_orig == 1) ? b2 : b3;
            const float max_m = (t_orig == 1) ? m2 : m3;
            float best_sc = z_orig - pen_orig;

            if (max_m > 0.0f && pen_orig > 0.0f) {
                for (int c = 0; c < num_experts; ++c) {
                    if (picked[c]) continue;
                    const int tc = tiers.coarse_tier(layer_idx, c);
                    if (tc >= t_orig) continue;
                    const float zc = logits[c];
                    if (z_orig - zc > max_m) continue;
                    const float pen_c = (tc == 0) ? 0.0f : b2;
                    const float sc = zc - pen_c;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_e = c;
                    }
                }
            }
            if (best_e != e_orig && stats) {
                if (t_orig == 2) stats->t3_swaps++;
                else stats->t2_swaps++;
            }
        }
        out_ids[k] = best_e;
        picked[best_e] = 1;
    }

    // 3. ALWAYS compute softmax weights from ORIGINAL UNBIASED logits
    float max_v = -1e30f;
    for (int k = 0; k < k_select; ++k) {
        if (logits[out_ids[k]] > max_v) max_v = logits[out_ids[k]];
    }
    float sum = 0.0f;
    for (int k = 0; k < k_select; ++k) {
        out_weights[k] = std::exp(logits[out_ids[k]] - max_v);
        sum += out_weights[k];
    }
    float inv = 1.0f / sum;
    for (int k = 0; k < k_select; ++k) out_weights[k] *= inv;

    // 4. Optional ultra-low-weight Tier-3 drop with renormalization
    const float d_thr = policy.drop_t3_w_thresh[layer_idx];
    int k_act = k_select;
    if (d_thr > 0.0f) {
        int dst = 0;
        float kept_sum = 0.0f;
        for (int k = 0; k < k_select; ++k) {
            int e = out_ids[k];
            if (k >= core_k && tiers.coarse_tier(layer_idx, e) == 2 && out_weights[k] < d_thr) {
                if (stats) stats->t3_drops++;
                continue;
            }
            out_ids[dst] = e;
            out_weights[dst] = out_weights[k];
            kept_sum += out_weights[dst];
            dst++;
        }
        if (dst > 0 && dst < k_select) {
            float inv2 = 1.0f / kept_sum;
            for (int k = 0; k < dst; ++k) out_weights[k] *= inv2;
            k_act = dst;
        }
    }
    return k_act;
}

}  // namespace maxmod
