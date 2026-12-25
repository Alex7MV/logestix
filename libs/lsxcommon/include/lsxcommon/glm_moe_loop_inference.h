#pragma once

// GLM-5.4 inference contour. The physical layers execute as
// 26 prelude + 2 x 28 loop + 24 coda (106 effective banks); the loop region
// shares weights across cycles and carries the first cycle's K/V bank into
// the second cycle's attention.
#include "lsxcommon/glm_moe_loop_load.h"
#include "lsxcommon/cpu_moe_hybrid.h"
#include "lsxcommon/expert_device_cache.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <array>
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

// GLM-5.4 host placement for the neutral hybrid seam. The resolver reads the
// neutral ExpertStore's mmap views (gate=w1, up=w3, down=w2); the optional
// device cache is only queried, never mutated.
struct GlmLoopPlacementCtx {
    const moe::MoEExpertStore *store = nullptr;
    gpu::ExpertDeviceCache *cache = nullptr;
    int hidden = 0;
    int moe_inter = 0;
    int num_experts = 0;
};

cpu::moe::RoutedMoeSpec GlmLoopHybridSpec(const LoopConfig &top);
bool GlmLoopResolvePlacement(void *user, int layer, int id,
                             cpu::moe::Placement *out);

struct GlmLoopHostScratch {
    std::vector<float> xf;
    std::vector<float> sw;
    std::vector<float> mid;
    std::vector<float> alpha;
    std::vector<float> inv_alpha;
};

struct GlmLoopHybrid {
    cpu::moe::HybridContext *ctx = nullptr;
    cpu::moe::RoutedMoeSpec spec;
    GlmLoopPlacementCtx placement;
    std::array<int, 16> h_ids{};
    std::array<float, 16> h_coeff{};
    __half *h_x = nullptr;
    float *h_routed = nullptr;
    const float *silu = nullptr;
    GlmLoopHostScratch scratch;
};

bool GlmLoopHostRoutedFfn(
    cpu::ThreadPool &pool, const cpu::moe::ExpertView *views,
    const float *coeffs, int K, int H, int I, const __half *x,
    const float *silu_table, GlmLoopHostScratch &scratch, float *out,
    const std::atomic<bool> *abort);
GlmLoopHybrid *CreateGlmLoopHybrid(const LoopPinnedWeights &pw,
                                   moe::MoEExpertStore &store,
                                   gpu::ExpertDeviceCache *cache,
                                   std::string *why);
void FreeGlmLoopHybrid(GlmLoopHybrid *h);
std::int64_t GlmLoopHostExperts(const GlmLoopHybrid *h);
cudaError_t RunGlmLoopRoutedExperts(
    GlmLoopHybrid *h, cudaStream_t stream, int layer,
    const moe::MoERoutedSlot *h_slots, int K, const __half *h_x,
    const __half *d_x, float *d_routed, std::string &error);

cudaError_t RunGlmLoopGeneration(
    cudaStream_t stream, const LoopPinnedWeights &pw,
    moe::MoEExpertStore &experts, gpu::ExpertDeviceCache &cache,
    const std::vector<int32_t> &prompt, int max_new,
    const std::vector<int> &eos_ids, bool ignore_eos,
    GlmLoopGenerationResult &result, sample::ISampler &sampler,
    const GenerationStream *gs, GlmLoopHybrid *hybrid = nullptr);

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