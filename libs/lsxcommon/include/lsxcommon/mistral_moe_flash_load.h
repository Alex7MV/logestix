#pragma once

// Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview loader (Model Ingestion
// Protocol stage 3). Uploads the dense graph (BF16 edges + NVFP4 projections)
// once and points the routed experts at the neutral mmap expert store, which
// streams them through a device slot LRU.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/expert_device_cache.h"
#include "lsxcommon/mistral_moe_flash_convert.h"
#include "lsxcommon/expert_store.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_moe_inference.h"

namespace lsxcommon {
namespace mistral_flash {

struct FlashBf16Weight {
    const __nv_bfloat16 *data = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t bytes = 0;
    bool valid() const { return data != nullptr; }
};

struct FlashLayerWeights {
    // Shared per-subblock edges.
    const __nv_bfloat16 *attention_norm = nullptr;
    const float *attn_read_logit = nullptr;
    const float *attn_write_logit = nullptr;
    const float *attn_retention_logit = nullptr;
    const __nv_bfloat16 *ffn_norm = nullptr;
    const float *ffn_read_logit = nullptr;
    const float *ffn_write_logit = nullptr;
    const float *ffn_retention_logit = nullptr;

    // GDP linear attention (BF16 weights, source precision).
    FlashBf16Weight gdp_wq, gdp_wk, gdp_wv, gdp_wo, gdp_wo_gate;
    FlashBf16Weight gdp_w_decay, gdp_w_beta;
    FlashBf16Weight gdp_q_conv, gdp_k_conv, gdp_v_conv;
    const __nv_bfloat16 *gdp_o_norm = nullptr;  // [gdp_out]
    const float *gdp_a_log = nullptr;           // [gdp_heads]
    const float *gdp_dt_bias = nullptr;         // [gdp_heads]

    // Full attention (DSA sparse MQA, NoPE).
    lsx_nvfp4::LsxNvfp4Weight full_wq;
    lsx_nvfp4::LsxNvfp4Weight full_wk;
    lsx_nvfp4::LsxNvfp4Weight full_wv;
    lsx_nvfp4::LsxNvfp4Weight full_wo;
    lsx_nvfp4::LsxNvfp4Weight indexer_wq_b;
    FlashBf16Weight indexer_wk;
    FlashBf16Weight indexer_weights_proj;
    const __nv_bfloat16 *indexer_q_norm_w = nullptr;
    const __nv_bfloat16 *indexer_q_norm_b = nullptr;
    const __nv_bfloat16 *indexer_k_norm_w = nullptr;
    const __nv_bfloat16 *indexer_k_norm_b = nullptr;

    // Dense FFN (un-gated clamped relu2).
    lsx_nvfp4::LsxNvfp4Weight dense_w1;  // [dense_inter, H]
    lsx_nvfp4::LsxNvfp4Weight dense_w2;  // [H, dense_inter]

    // MoE block.
    FlashBf16Weight router_gate;  // [E, H]
    const float *router_biases = nullptr;  // [E]
    const __nv_bfloat16 *shortcut_norm = nullptr;  // [H]
    const float *shortcut_read_logit = nullptr;    // [3]
    FlashBf16Weight routed_down;  // [latent, H]
    const __nv_bfloat16 *routed_norm = nullptr;  // [latent]
    FlashBf16Weight routed_up;    // [H, latent]
    lsx_nvfp4::LsxNvfp4Weight shared_w1;  // [shared_inter, H]
    lsx_nvfp4::LsxNvfp4Weight shared_w2;  // [H, shared_inter]

    // Topology flags from the converted index.
    bool is_full = false;
    bool has_ffn = false;
    bool is_moe = false;
    bool is_dense_ffn = false;
};

FlashTopology LoadMistralFlashTopology(const std::string &model_path);

struct FlashExpertRecord {
    int64_t up_packed = 0;
    int64_t up_scales = 0;
    int64_t down_packed = 0;
    int64_t down_scales = 0;
    int64_t pack_stride = 0;
    int64_t scale_stride = 0;
};

struct FlashPinnedWeights {
    FlashTopology top;
    // Globals (BF16 tables + F32 readout logits).
    FlashBf16Weight embed;
    FlashBf16Weight head;
    const __nv_bfloat16 *final_norm = nullptr;
    const float *final_read_logit = nullptr;
    std::vector<FlashLayerWeights> layers;

    // Neutral mmap expert store + device slot cache.
    moe::MoEExpertDb experts;
    gpu::ExpertDeviceCache cache;
    FlashExpertRecord expert_meta;
    int expert_slots = 0;
    // True when the routed-expert host store was parsed in parallel and pinned
    // with cudaHostRegister at load: staging copies are then genuinely
    // asynchronous DMAs, and the host LRU/EnsureResident path is bypassed.
    bool experts_pinned = false;
    // Per-expert NVFP4 global scales, captured the first time an expert is
    // staged. The host MoEExpertDb LRU evicts parsed entries under its own
    // max_open bound (entries become zeroed), so a cache HIT must not read the
    // scale back from `experts.entries` — these host copies are the authority.
    std::vector<float> expert_w3_gs;
    std::vector<float> expert_w2_gs;

    // Every device allocation the loader made (raw edges, NVFP4 planes, logits).
    std::vector<const void *> owned;
    std::uint64_t resident_bytes = 0;
};

void FreeMistralFlashWeights(FlashPinnedWeights &pw);

cudaError_t LoadMistralFlashWeights(const std::string &model_path,
                                   FlashPinnedWeights &pw,
                                   cudaStream_t stream, std::string &error);

// Maps the host view (mmap, LRU-bounded) and stages the expert into a device
// cache slot: [up packed | down packed][up scales | down scales].
int EnsureMistralFlashExpertResident(FlashPinnedWeights &pw, int layer, int eid,
                                    cudaStream_t stream, std::string &error);

} // namespace mistral_flash
} // namespace lsxcommon
