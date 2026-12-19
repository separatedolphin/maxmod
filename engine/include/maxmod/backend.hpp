#pragma once

#include "maxmod/elastic_router.hpp"
#include "maxmod/mmpack.hpp"
#include "maxmod/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maxmod {

// Clean cross-platform backend abstraction:
//   - BackendCUDA  (Linux sm_86+ __dp4a + AVX2 CPU pool)
//   - BackendMetal (macOS Apple Silicon Unified Memory + Metal compute shaders + F_NOCACHE NVMe)
class MaxModBackend {
public:
    virtual ~MaxModBackend() = default;

    virtual BackendKind kind() const = 0;
    virtual std::string name() const = 0;

    virtual bool initialize(
        const MmpackManifest &manifest,
        const TierConfig &tier_cfg,
        const ElasticRoutingPolicy &policy,
        int max_seq,
        std::string &err
    ) = 0;

    virtual void reset() = 0;
    virtual void reset_stats() = 0;

    virtual void set_elastic_policy(const ElasticRoutingPolicy &policy) = 0;
    virtual void set_nvme_simulator(double bw_gbps, double lat_us) = 0;
    virtual void set_mep_prefetch(bool enabled, int k, float min_prob, float auto_miss_thresh) = 0;

    // Single-token decode or prefill step; returns argmax token when compute_logits=true, else -1.
    virtual int step_token(int token_id, bool compute_logits, bool disable_ple = false) = 0;

    // Batched step (B = 1..4) for fast prefill or verification.
    virtual int step_batch(const int *token_ids, int B, bool compute_logits, int *out_picks) = 0;

    // MTP-2 speculative step: proposes D_drafts tokens and verifies B = D_drafts + 1 in one pass.
    // Returns number of emitted tokens (1 .. D_drafts + 1).
    virtual int spec_step(int x_tok, int d_drafts, int *out_toks, int *out_accepted) = 0;

    // Copies the last token's vocab logits (V floats) to host_dst.
    virtual void copy_logits(float *host_dst) = 0;

    // KV/Recurrent state truncation/rollback to an exact prefix position (for KV prefix caching).
    virtual int current_pos() const = 0;

    virtual TelemetryStats get_stats() const = 0;
};

// Factory implemented per platform (CUDA on Linux, Metal on macOS).
std::unique_ptr<MaxModBackend> create_platform_backend(BackendKind preferred = BackendKind::NONE);

}  // namespace maxmod
