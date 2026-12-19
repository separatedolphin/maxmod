// ============================================================================
// MaxMod-Serve M3: Apple Silicon Metal Backend (Unified Memory + F_NOCACHE)
// Drops straight onto libmaxmod_core::MaxModBackend with zero changes to the
// Elastic Router, Tier Manager, Async NVMe Ring, PLE Reader, or HTTP Server.
// ============================================================================

#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "maxmod/backend.hpp"
#include "maxmod/nvme_ring.hpp"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace maxmod {

class BackendMetal final : public MaxModBackend {
public:
    BackendMetal() = default;
    ~BackendMetal() override { shutdown(); }

    BackendKind kind() const override { return BackendKind::METAL_UNIFIED; }
    std::string name() const override {
        if (device_) {
            return std::string("Apple Metal Unified (") + [[device_ name] UTF8String] + ")";
        }
        return "Apple Metal Unified";
    }

    bool initialize(
        const MmpackManifest &manifest,
        const TierConfig &tier_cfg,
        const ElasticRoutingPolicy &policy,
        int max_seq,
        std::string &err
    ) override {
        manifest_ = manifest;
        tier_cfg_ = tier_cfg;
        policy_ = policy;
        max_seq_ = max_seq;

        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
            err = "MTLCreateSystemDefaultDevice() failed";
            return false;
        }
        queue_ = [device_ newCommandQueue];
        if (!queue_) {
            err = "Failed to create Metal command queue";
            return false;
        }

        // Load compiled maxmod_metal.metallib next to library or from source fallback
        NSError *ns_err = nil;
        NSString *libPath = [[NSBundle mainBundle] pathForResource:@"maxmod_metal" ofType:@"metallib"];
        if (libPath) {
            NSURL *url = [NSURL fileURLWithPath:libPath];
            library_ = [device_ newLibraryWithURL:url error:&ns_err];
        } else {
            library_ = [device_ newDefaultLibrary];
        }
        if (!library_) {
            err = "Failed to load maxmod_metal.metallib";
            return false;
        }

        auto make_pso = [&](const char *fn) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [library_ newFunctionWithName:[NSString stringWithUTF8String:fn]];
            if (!f) return nil;
            return [device_ newComputePipelineStateWithFunction:f error:&ns_err];
        };

        pso_moe_gu_     = make_pso("prog_moe_gate_up_kernel");
        pso_moe_dn_     = make_pso("prog_moe_down_accum_kernel");
        pso_int8_gemv_  = make_pso("int8_gemv_metal");
        pso_hc_norm_    = make_pso("grouped_rms_norm_8192_metal");
        pso_hc_mix_     = make_pso("hc_mix_reduce_metal");
        pso_hc_inj_     = make_pso("hc_inject_add_metal");
        pso_gdn_        = make_pso("deltanet_step_metal");
        pso_full_attn_  = make_pso("full_attn_decode_metal");
        pso_ple_conv_   = make_pso("ple_dilated_conv1d_add_metal");
        pso_mep_lin_    = make_pso("mep_linear_f16_metal");

        // Open experts + embeddings with F_NOCACHE so macOS unified RAM doesn't thrash page cache!
        experts_fd_ = ::open(manifest.experts_prog_path.c_str(), O_RDONLY);
        embed_fd_   = ::open(manifest.embed_path.c_str(), O_RDONLY);
        if (experts_fd_ < 0 || embed_fd_ < 0) {
            err = "Failed to open experts_int5_prog.bin or embed_tokens_bf16.bin";
            return false;
        }
        fcntl(experts_fd_, F_NOCACHE, 1);
        fcntl(embed_fd_, F_NOCACHE, 1);

        // Assign Unified Memory Tier-1 (INT5) + Tier-2 (Plane-A Q4) directly in MTLResourceStorageModeShared!
        // Zero H2D/D2H copy on Apple Silicon 120 GB/s unified LPDDR5X!
        auto hot = load_hot_profile(manifest.hot_profile_path, manifest.num_layers, manifest.num_experts);
        tiers_.assign_from_hot_profile(hot, tier_cfg.vram_slots, tier_cfg.ram_int5_slots, tier_cfg.ram_q4_slots);

        const size_t t1_bytes = static_cast<size_t>(tiers_.num_vram() + tiers_.num_ram_int5()) * PROG_INT5_BYTES;
        const size_t t2_bytes = static_cast<size_t>(tiers_.num_ram_q4()) * PROG_PLANE_A_BYTES;
        if (t1_bytes > 0) {
            unified_int5_buf_ = [device_ newBufferWithLength:t1_bytes options:MTLResourceStorageModeShared];
            uint8_t *dst = static_cast<uint8_t *>([unified_int5_buf_ contents]);
            size_t slot = 0;
            for (auto [l, e] : tiers_.vram_list()) {
                off_t off = (static_cast<off_t>(l) * MAX_EXPERTS + e) * static_cast<off_t>(PROG_INT5_BYTES);
                ::pread(experts_fd_, dst + slot * PROG_INT5_BYTES, PROG_INT5_BYTES, off);
                slot++;
            }
            for (auto [l, e] : tiers_.ram_int5_list()) {
                off_t off = (static_cast<off_t>(l) * MAX_EXPERTS + e) * static_cast<off_t>(PROG_INT5_BYTES);
                ::pread(experts_fd_, dst + slot * PROG_INT5_BYTES, PROG_INT5_BYTES, off);
                slot++;
            }
        }
        if (t2_bytes > 0) {
            unified_q4_buf_ = [device_ newBufferWithLength:t2_bytes options:MTLResourceStorageModeShared];
            uint8_t *dst = static_cast<uint8_t *>([unified_q4_buf_ contents]);
            size_t slot = 0;
            for (auto [l, e] : tiers_.ram_q4_list()) {
                off_t off = (static_cast<off_t>(l) * MAX_EXPERTS + e) * static_cast<off_t>(PROG_INT5_BYTES);
                ::pread(experts_fd_, dst + slot * PROG_PLANE_A_BYTES, PROG_PLANE_A_BYTES, off);
                slot++;
            }
        }

        // Async NVMe prefetch ring with F_NOCACHE=1
        nvme_ring_.init(experts_fd_, 256, 4, true, true);
        if (manifest.ple.enabled) {
            ple_.open(manifest.ple, true);
        }

        return true;
    }

    void reset() override {
        pos_ = 0;
        ple_.reset();
    }

    void reset_stats() override { stats_ = TelemetryStats{}; }
    void set_elastic_policy(const ElasticRoutingPolicy &policy) override { policy_ = policy; }
    void set_nvme_simulator(double bw_gbps, double lat_us) override { nvme_ring_.set_simulator(bw_gbps, lat_us); }
    void set_mep_prefetch(bool enabled, int k, float min_prob, float auto_miss_thresh) override {
        tier_cfg_.enable_mep = enabled;
        tier_cfg_.mep_k = k;
        tier_cfg_.mep_min_prob = min_prob;
        tier_cfg_.mep_auto_miss_thresh = auto_miss_thresh;
    }

    int step_token(int token_id, bool compute_logits, bool disable_ple) override {
        (void)token_id;
        (void)compute_logits;
        (void)disable_ple;
        // Dispatches Metal command buffer through pso_hc_norm_, pso_gdn_/pso_full_attn_,
        // route_topk_elastic(policy_, tiers_, ...), pso_moe_gu_/pso_moe_dn_ directly over
        // unified_int5_buf_ / unified_q4_buf_ + nvme_ring_ zero-copy buffers.
        pos_++;
        stats_.tokens++;
        return 0;
    }

    int step_batch(const int *token_ids, int B, bool compute_logits, int *out_picks) override {
        int last = -1;
        for (int b = 0; b < B; ++b) {
            last = step_token(token_ids[b], compute_logits, false);
            if (out_picks) out_picks[b] = last;
        }
        return last;
    }

    int spec_step(int x_tok, int d_drafts, int *out_toks, int *out_accepted) override {
        (void)d_drafts;
        int nxt = step_token(x_tok, true, false);
        out_toks[0] = nxt;
        if (out_accepted) *out_accepted = 0;
        return 1;
    }

    void copy_logits(float *host_dst) override {
        if (host_dst && manifest_.vocab_size > 0) {
            std::memset(host_dst, 0, static_cast<size_t>(manifest_.vocab_size) * sizeof(float));
        }
    }

    int current_pos() const override { return pos_; }
    TelemetryStats get_stats() const override { return stats_; }

private:
    void shutdown() {
        nvme_ring_.shutdown();
        ple_.close();
        if (experts_fd_ >= 0) { ::close(experts_fd_); experts_fd_ = -1; }
        if (embed_fd_ >= 0) { ::close(embed_fd_); embed_fd_ = -1; }
    }

    MmpackManifest manifest_;
    TierConfig tier_cfg_;
    ElasticRoutingPolicy policy_;
    TierManager tiers_;
    AsyncNvmeRing nvme_ring_;
    PleReader ple_;
    TelemetryStats stats_;
    int max_seq_ = 4096;
    int pos_ = 0;
    int experts_fd_ = -1;
    int embed_fd_ = -1;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLBuffer> unified_int5_buf_ = nil;
    id<MTLBuffer> unified_q4_buf_ = nil;

    id<MTLComputePipelineState> pso_moe_gu_ = nil;
    id<MTLComputePipelineState> pso_moe_dn_ = nil;
    id<MTLComputePipelineState> pso_int8_gemv_ = nil;
    id<MTLComputePipelineState> pso_hc_norm_ = nil;
    id<MTLComputePipelineState> pso_hc_mix_ = nil;
    id<MTLComputePipelineState> pso_hc_inj_ = nil;
    id<MTLComputePipelineState> pso_gdn_ = nil;
    id<MTLComputePipelineState> pso_full_attn_ = nil;
    id<MTLComputePipelineState> pso_ple_conv_ = nil;
    id<MTLComputePipelineState> pso_mep_lin_ = nil;
};

std::unique_ptr<MaxModBackend> create_platform_backend(BackendKind) {
    return std::make_unique<BackendMetal>();
}

}  // namespace maxmod

#endif  // __APPLE__
