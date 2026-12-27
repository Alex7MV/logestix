#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/expert_device_cache.h"
#include "lsxcommon/inference_gpu.h"
#include "lsxcommon/ling_moe_flash_load.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon::ling_flash {

// Persistent incremental session. Sparse-MLA layers keep the shared 576-dim
// latent key cache (pos-major, one latent head) addressed through
// KvCacheGeometry, the per-token indexer feature cache and one pooled key per
// completed 4-token block; KDA layers keep the recurrent state and the
// short-conv history. All created and published inside the residency lock.
struct LingFlashSession {
    __half *d_kv = nullptr;       // [mla_layers][capacity][1][576]
    KvCacheGeometry geom;         // pos-major, layers == mla layer count
    __half *d_idx_feat = nullptr; // [mla_layers][capacity][kIndexFeatureDim]
    __half *d_idx_key = nullptr;  // [mla_layers][max_blocks][kIndexHeadDim]
    int64_t max_blocks = 0;
    float *d_kda_state = nullptr;  // [kda_layers][heads][head_dim][head_dim]
    __half *d_conv_hist = nullptr; // [kda_layers][conv-1][3*KD]
    int64_t capacity = 0;
    int64_t kv_rows = 0;
    int32_t last_tok = -1;
    std::vector<int32_t> gen_tail;

    bool allocated() const { return d_kv != nullptr; }
    std::int64_t Bytes() const;
    void Free();
    void Reset(const LingFlashIndex &top, cudaStream_t stream);
    cudaError_t EnsureCapacity(const LingFlashIndex &top, int64_t capacity,
                               cudaStream_t stream);
};

struct LingFlashScratch {
    void *arena = nullptr;
    size_t arena_bytes = 0;
    float *d_logits = nullptr;
    int64_t logits_elems = 0;
    int32_t *d_argmax = nullptr;
    float *d_maxv = nullptr;
    moe::MoERoutedSlot *d_slots = nullptr;
    moe::MoERoutedSlot *h_slots = nullptr;
    float *d_scores = nullptr;      // [heads * capacity] sparse-MLA scores
    int64_t scores_elems = 0;
    float *d_moe_acc = nullptr;
    // Sparse-MLA / indexer per-step scratch.
    float *d_mla_ctx = nullptr;     // [heads * kv_lora] FP32
    float *d_idx_w = nullptr;       // [index_heads] FP32
    float *d_cos = nullptr;         // [kIndexRotaryDim/2]
    float *d_sin = nullptr;
    float *d_idx_scores = nullptr;  // [max_blocks]
    uint8_t *d_block_keep = nullptr;
    int64_t block_keep_elems = 0;
    uint8_t *d_pos_keep = nullptr;  // [capacity]
    int64_t pos_keep_elems = 0;
    gpu::ExpertDeviceCache cache;
    bool cache_ready = false;
    void Free();
};

// Allocates the device expert slot cache from free VRAM (2 GiB reserve;
// LSX_LING_FLASH_EXPERT_CACHE_SLOTS overrides). Idempotent.
bool LingFlashPrepareExpertCache(LingFlashPinnedWeights &pw,
                                 LingFlashScratch &scratch, std::string &error);

// Token-by-token prefill + decode, one GenerationStream::Emit per decoded
// token, abort polled between steps.
gpu::InferenceResult RunLingFlashInference(
    const std::string &model_path, const std::vector<int32_t> &input_ids,
    int max_gen_tokens, const std::vector<int32_t> &eos_ids,
    LingFlashPinnedWeights &pw, LingFlashSession &session,
    LingFlashScratch &scratch, sample::ISampler &sampler, cudaStream_t stream,
    bool ignore_eos, const GenerationStream *gs);

} // namespace lsxcommon::ling_flash
