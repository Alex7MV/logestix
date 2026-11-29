#pragma once

// Mellum2 incremental session + generation driver (Model Ingestion Protocol
// stages 3/5/8).
//
// Session state is created and published INSIDE RunUnderResidencyLock (the
// model TU owns that lock); this header only names the state so the model can
// own it across calls.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "lsxcommon/inference_gpu.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/mellum_moe_load.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon {
namespace mellum {

// Persistent incremental session: a pos-major KV cache for all 28 layers. The
// 21 sliding layers keep full-length rows too (a 1024-row ring is a memory
// optimisation with its own follow-up, not part of ingestion); `window` bounds
// the attention range, not the storage.
struct MellumSession {
    __half *d_kv_k = nullptr;   // [layers][capacity][kv_heads][head_dim]
    __half *d_kv_v = nullptr;   // same
    KvCacheGeometry geom;       // pos-major; the layout this engine builds
    int64_t capacity = 0;
    int64_t kv_rows = 0;        // positions cached so far
    int64_t cache_bytes = 0;    // K + V, both directions
    int32_t last_tok = -1;      // last generated token (session continuation)
    std::vector<int32_t> gen_tail;   // last call's generated tokens

    bool allocated() const { return d_kv_k != nullptr; }
    std::int64_t Bytes() const;
    void Free();
    // Grows (never shrinks) the cache to `capacity`; a fresh session allocates.
    cudaError_t EnsureCapacity(const MellumTopology &top, int64_t capacity,
                               cudaStream_t stream);
    void Reset();
};

// Per-session device scratch (reused across Infer calls; grown on demand).
struct MellumScratch {
    void *arena = nullptr;
    size_t arena_bytes = 0;
    float *d_rope_cos_sliding = nullptr;   // [capacity][rotary_dim]
    float *d_rope_sin_sliding = nullptr;
    float *d_rope_cos_full = nullptr;
    float *d_rope_sin_full = nullptr;
    int64_t rope_positions = 0;
    int32_t *d_ids = nullptr;
    int32_t *d_top_ids = nullptr;
    int32_t *d_argmax = nullptr;
    float *d_maxv = nullptr;
    moe::MoERoutedSlot *d_slots = nullptr;
    moe::MoERoutedSlot *h_slots = nullptr;
    float *d_logits = nullptr;   // [vocab] F32
    void Free();
};

// End-to-end generation: prefill + decode, one Emit per decoded token through
// `gs`, polling gs->Aborted() between steps. `eos_ids` terminates the turn.
gpu::InferenceResult RunMellumInference(
    const std::string &model_path, const std::vector<int32_t> &input_ids,
    int max_gen_tokens, const std::vector<int32_t> &eos_ids,
    const MellumPinnedWeights &pw, MellumSession &session,
    MellumScratch &scratch, sample::ISampler &sampler, cudaStream_t stream,
    bool ignore_eos, const GenerationStream *gs);

} // namespace mellum
} // namespace lsxcommon
