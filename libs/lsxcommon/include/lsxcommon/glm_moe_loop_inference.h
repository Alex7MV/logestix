#pragma once

// GLM-5.4 inference contour. The physical layers execute as
// 26 prelude + 2 x 28 loop + 24 coda (106 effective banks); the loop region
// shares weights across cycles and carries the first cycle's K/V bank into
// the second cycle's attention.
#include "lsxcommon/glm_moe_loop_load.h"
#include "lsxcommon/expert_device_cache.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <string>
#include <vector>

namespace lsxcommon::glm_moe_loop {

// Largest context this ingestion supports per request. The checkpoint
// declares 1M, but a 1M KV bank is not a real-weight gate on a 32 GB card;
// the canonical 2048-token protocol and the parity prompt set are what is
// measured. Requests past this bound fail explicitly instead of OOM.
inline constexpr int kGlmLoopMaxContext = 8192;

struct GlmLoopGenerationResult {
    bool ok = false;
    std::string error_msg;
    std::vector<int32_t> tokens;
    std::vector<float> final_logits;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    std::uint64_t resident_bytes = 0;
    bool eos_terminated = false;
    int kv_slots_used = 0;
    float first_maxv = 0.0f;
    int expert_cache_slots = 0;
    std::int64_t cache_hits = 0;
    std::int64_t cache_misses = 0;
};

cudaError_t RunGlmLoopGeneration(
    cudaStream_t stream, const LoopPinnedWeights &pw,
    moe::MoEExpertStore &experts, gpu::ExpertDeviceCache &cache,
    const std::vector<int32_t> &prompt, int max_new,
    const std::vector<int> &eos_ids, bool ignore_eos,
    GlmLoopGenerationResult &result, sample::ISampler &sampler,
    const GenerationStream *gs);

// One base NVFP4 GEMM plus the residual plane (acc=true) when it exists.
cudaError_t RunGlmLoopGemmPair(
    cudaStream_t stream, const __half *x,
    const lsx_nvfp4::LsxNvfp4Weight &base,
    const lsx_nvfp4::LsxNvfp4Weight &res, __half *y, int seq, int K, int N,
    bool acc = false);

// Absorbed-MLA head GEMV: per head, y[h,n] = W[h,n,:] . x[h,:] over the
// NVFP4 planes. `out_f32` selects the FP32 latent/FP16 projection variants.
cudaError_t RunGlmLoopHeadGemv(
    cudaStream_t stream, const lsx_nvfp4::LsxNvfp4Weight &base,
    const lsx_nvfp4::LsxNvfp4Weight &res, const __half *x, __half *y,
    float *y_f32, int heads, int K, int N);

}  // namespace lsxcommon::glm_moe_loop