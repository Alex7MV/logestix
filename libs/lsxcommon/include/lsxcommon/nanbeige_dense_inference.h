#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/nanbeige_dense_constants.h"
#include "lsxcommon/nanbeige_dense_load.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon {
namespace nanbeige {

cudaError_t RunNanbeigeRmsNormKernel(cudaStream_t stream, __half *out,
                                     const __half *x, const __half *w,
                                     int rows, int hidden, float eps);
cudaError_t RunNanbeigeRopeKernel(cudaStream_t stream, __half *q, __half *k,
                                  const int32_t *pos, int seq, int nh, int nkv,
                                  int hd, double theta);
cudaError_t RunNanbeigeAttentionKernel(cudaStream_t stream, const __half *q,
                                       const __half *k, const __half *v,
                                       __half *out, float *partials, int seq,
                                       int nh, int nkv, int hd, float scale,
                                       int kv_base);
cudaError_t RunNanbeigeSwiGLUKernel(cudaStream_t stream, const __half *gate,
                                    const __half *up, __half *out, int n);

struct NanbeigeGenerationResult {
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

// Per-session looped GQA KV cache: one slot per (physical layer, loop) in
// pos-major order [slot][max_total][NKV*HD]. num_slots = num_layers*num_loops
// (44 for the real model).
struct NanbeigeKvCache {
    __half *d_k = nullptr;
    __half *d_v = nullptr;
    int32_t last_tok = -1;
    int kv_rows = 0;
    int max_total = 0;
    int64_t cache_bytes = 0;

    bool allocated() const { return d_k != nullptr; }
    std::uint64_t Bytes() const {
        return static_cast<std::uint64_t>(cache_bytes);
    }
    cudaError_t Allocate(const NanbeigePinnedWeights &pw, int max_total,
                         cudaStream_t stream);
    cudaError_t EnsureCapacity(const NanbeigePinnedWeights &pw, int needed,
                               cudaStream_t stream);
    void Free();
};

// Greedy/sampled generation over the looped dense stack: per loop, 22 layers
// of RMSNorm -> q/k/v -> RoPE -> causal GQA attention (per-loop KV slot) -> o
// residual -> RMSNorm -> SwiGLU -> residual; final norm after each loop;
// untied FP16 lm_head. `kv` persists the session cache across calls.
cudaError_t RunNanbeigeGeneration(
    cudaStream_t stream, const NanbeigePinnedWeights &pw,
    const std::vector<int32_t> &prompt, int max_new, int eos_id,
    NanbeigeGenerationResult &result,
    lsxcommon::sample::ISampler &sampler = lsxcommon::sample::DefaultSampler(),
    NanbeigeKvCache *kv = nullptr,
    const lsxcommon::GenerationStream *gs = nullptr);

} // namespace nanbeige
} // namespace lsxcommon
