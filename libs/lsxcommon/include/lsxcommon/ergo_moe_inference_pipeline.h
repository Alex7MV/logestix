#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/ergo_moe_kernels.h"
#include "lsxcommon/ergo_moe_load.h"
#include "lsxcommon/inference_gpu.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon::ergo {

// Persistent incremental session: pos-major KV cache for all 64 layers. The
// hybrid pattern does NOT change the storage — every layer keeps its K/V rows
// and a sliding layer simply reads the last `local_window` of them. Session
// state is created and published INSIDE RunUnderResidencyLock (model TU).
struct ErgoSession {
    __half *d_k = nullptr;  // [layers][capacity][kv_heads][head_dim]
    __half *d_v = nullptr;
    KvCacheGeometry geom;
    int64_t capacity = 0;
    int64_t kv_rows = 0;
    int32_t last_tok = -1;
    std::vector<int32_t> gen_tail;

    bool allocated() const { return d_k != nullptr; }
    std::int64_t Bytes() const;
    void Free();
    cudaError_t EnsureCapacity(const ErgoTopology &top, int64_t capacity,
                               cudaStream_t stream);
    void Reset();
};

// Per-session device scratch (reused across Infer calls; grown on demand).
struct ErgoScratch {
    void *arena = nullptr;
    size_t arena_bytes = 0;
    int64_t half_elems = 0;
    int64_t float_elems = 0;
    int64_t logits_elems = 0;
    int32_t *d_ids = nullptr;
    int32_t *d_argmax = nullptr;
    float *d_maxv = nullptr;
    ErgoRoutedSlot *d_slots = nullptr;
    ErgoRoutedSlot *h_slots = nullptr;
    float *d_logits = nullptr;  // [vocab] F32
    void Free();
};

// End-to-end generation: token-by-token prefill + decode, one Emit per decoded
// token and an abort poll between steps.
gpu::InferenceResult RunErgoInference(
    const std::string &model_path, const std::vector<int32_t> &input_ids,
    int max_gen_tokens, ErgoPinnedWeights &pw, ErgoSession &session,
    ErgoScratch &scratch, sample::ISampler &sampler, cudaStream_t stream,
    bool ignore_eos, const GenerationStream *gs);

} // namespace lsxcommon::ergo
