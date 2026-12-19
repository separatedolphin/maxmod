#pragma once

#include "maxmod/types.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace maxmod {

// Maps every (layer, expert) to its residency tier:
//   0 = Tier-1 Fast (VRAM on discrete GPU, Metal GPU-resident on Unified Memory)
//   1 = Tier-2A RAM Full INT5
//   2 = Tier-2B RAM Plane-A Q4
//   3 = Tier-3 Cold NVMe
class TierManager {
public:
    TierManager() { reset(); }

    void reset();

    void assign_from_hot_profile(
        const std::vector<std::pair<int, int>> &hot_pairs,
        int vram_slots,
        int ram_int5_slots,
        int ram_q4_slots
    );

    // Coarse tier matching the router: 0 = VRAM/GPU, 1 = RAM (INT5 or Q4), 2 = Cold NVMe
    inline int coarse_tier(int l, int e) const {
        if (vram_slot_[l][e] >= 0) return 0;
        if (ram_int5_slot_[l][e] >= 0 || ram_q4_slot_[l][e] >= 0) return 1;
        return 2;
    }

    inline int vram_slot(int l, int e) const { return vram_slot_[l][e]; }
    inline int ram_int5_slot(int l, int e) const { return ram_int5_slot_[l][e]; }
    inline int ram_q4_slot(int l, int e) const { return ram_q4_slot_[l][e]; }

    const std::vector<std::pair<int, int>> &vram_list() const { return vram_list_; }
    const std::vector<std::pair<int, int>> &ram_int5_list() const { return ram_int5_list_; }
    const std::vector<std::pair<int, int>> &ram_q4_list() const { return ram_q4_list_; }

    int num_vram() const { return static_cast<int>(vram_list_.size()); }
    int num_ram_int5() const { return static_cast<int>(ram_int5_list_.size()); }
    int num_ram_q4() const { return static_cast<int>(ram_q4_list_.size()); }

private:
    int vram_slot_[MAX_LAYERS][MAX_EXPERTS];
    int ram_int5_slot_[MAX_LAYERS][MAX_EXPERTS];
    int ram_q4_slot_[MAX_LAYERS][MAX_EXPERTS];
    std::vector<std::pair<int, int>> vram_list_;
    std::vector<std::pair<int, int>> ram_int5_list_;
    std::vector<std::pair<int, int>> ram_q4_list_;
};

// Phase 1 + Phase 3 Shared Protected-Core Margin-Gated Elastic Router.
// Locks top `core_k` exact experts, swaps tail slots only within tight logit margins,
// always computes softmax weights from the ORIGINAL UNBIASED logits, and optionally drops
// ultra-low-weight cold Tier-3 tail experts with weight renormalization.
struct ElasticRouteStats {
    uint64_t t2_swaps = 0;
    uint64_t t3_swaps = 0;
    uint64_t t3_drops = 0;
};

int route_topk_elastic(
    const ElasticRoutingPolicy &policy,
    const TierManager &tiers,
    int layer_idx,
    const float *logits,
    int num_experts,
    int k_select,
    int *out_ids,
    float *out_weights,
    ElasticRouteStats *stats = nullptr
);

}  // namespace maxmod
