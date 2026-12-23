#pragma once

// ZONOS3-Small single-stream generation driver (host entry; the body is CUDA).

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/model.h"
#include "zonos_moe_load.h"

namespace lsxcommon::sample {
class ISampler;
}

namespace lsxcommon::zonos {

struct ZonosGenerationResult {
    bool ok = false;
    std::string error_msg;
    std::vector<int32_t> tokens;
    int32_t first_token = -1;
    std::vector<float> final_logits;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    std::uint64_t resident_bytes = 0;
    bool eos_terminated = false;
};

ZonosGenerationResult RunZonosGeneration(ZonosWeights &weights,
                                         const ModelRequest &req,
                                         sample::ISampler &sampler,
                                         cudaStream_t stream);

} // namespace lsxcommon::zonos
