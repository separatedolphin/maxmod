#pragma once

#include "maxmod/types.hpp"

#include <string>

namespace maxmod {

// Probes live GPU VRAM / Apple Unified Memory, system RAM, CPU cores, and runs a
// ~200 ms direct SSD bandwidth + random-read latency micro-benchmark on probe_file_path.
HardwareCapabilities probe_hardware(const std::string &probe_file_path = "", int ssd_bench_ms = 200);

// Selects optimal P1 / P2 / P3 TierConfig & ElasticRoutingPolicy given hardware capabilities
// and model architecture (or explicit profile override: "auto", "p1", "p2", "p3").
TierConfig select_tier_config(
    const HardwareCapabilities &hw,
    ModelArch arch,
    const std::string &profile_override = "auto"
);

ElasticRoutingPolicy default_elastic_policy(ProfileId profile, ModelArch arch);

}  // namespace maxmod
