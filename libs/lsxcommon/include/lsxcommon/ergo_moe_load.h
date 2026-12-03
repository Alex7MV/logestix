#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "lsxcommon/ergo_moe_convert.h"
#include "lsxcommon/expert_device_cache.h"
#include "lsxcommon/expert_store.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/schema.h"

namespace lsxcommon::ergo {

// One routed expert as the NEUTRAL host store hands it out: a view into an mmap,
// never owned bytes. The field order is the order ExpertStore<TEntry>::
// DecodeEntry() aggregate-fills (w1..w3 payload, w1..w3 scales, the three global
// scales, then the six byte counts), so the store and this struct cannot drift.
// Ergo's w1 (the gate projection) is legitimately EMPTY: its routed expert is a
// non-gated relu^2 MLP.
struct ErgoExpertEntry {
    const uint8_t *host_w1 = nullptr;
    const uint8_t *host_w2 = nullptr;
    const uint8_t *host_w3 = nullptr;
    const uint8_t *host_w1_scales = nullptr;
    const uint8_t *host_w2_scales = nullptr;
    const uint8_t *host_w3_scales = nullptr;
    float w1_global_scale = 1.0f;
    float w2_global_scale = 1.0f;
    float w3_global_scale = 1.0f;
    int64_t w1_bytes = 0;
    int64_t w2_bytes = 0;
    int64_t w3_bytes = 0;
    int64_t w1_scales_bytes = 0;
    int64_t w2_scales_bytes = 0;
    int64_t w3_scales_bytes = 0;
};

// The R1 view contract, machine-checked: the entry is a POD the store can
// aggregate-fill and the decode reads through — never an owning container.
static_assert(std::is_trivially_copyable_v<ErgoExpertEntry>,
              "ExpertStore entry must be trivially copyable (R1: a view, not a "
              "container)");
static_assert(sizeof(ErgoExpertEntry) <= 128,
              "ExpertStore entry must stay <= 128 bytes (R1)");

// R1: the host expert set is the neutral, mmap-view, LRU-bounded store. The set
// is 575 GB at NVFP4, so it is never pinned and never materialized: peak host
// RSS tracks `max_open`, not the model.
using ErgoExpertDb = gpu::expert_store::ExpertStore<ErgoExpertEntry>;

// Per-layer attention weights (pinned device). Projections are NVFP4; the norms
// are FP16 with the PLAIN weight form, the residual gates stay F32.
struct ErgoAttnWeights {
    lsx_nvfp4::LsxNvfp4Weight wqkv;  // [(NH + 2*NKV)*HD, H] fused q|k|v
    lsx_nvfp4::LsxNvfp4Weight wo;    // [H, NH*HD]
    __half *d_input_norm = nullptr;      // [H]  (attention_norm)
    __half *d_post_norm = nullptr;       // [H]  (post_attention_norm)
    __half *d_q_norm = nullptr;          // [HD]
    __half *d_k_norm = nullptr;          // [HD]
    float *d_gate = nullptr;             // [H]  (post_attention_residual.scale)
    __half *d_arena = nullptr;           // one allocation for the norm payload
    size_t arena_bytes = 0;
};

struct ErgoLayerWeights {
    ErgoAttnWeights attn;
    bool is_moe = false;
    __half *d_pre_ffn_norm = nullptr;    // [H]  (ffn_norm)
    __half *d_post_ffn_norm = nullptr;   // [H]  (post_ffn_norm)
    float *d_ffn_gate = nullptr;         // [H]  (post_ffn_residual.scale)
    // Dense relu^2 MLP on layers < first_moe_layer (layer 0).
    lsx_nvfp4::LsxNvfp4Weight dense_up;    // [kDenseIntermediate, H]
    lsx_nvfp4::LsxNvfp4Weight dense_down;  // [H, kDenseIntermediate]
    // MoE block on layers >= first_moe_layer.
    float *d_router = nullptr;           // [E, H] F32 (transposed gate_kernel)
    float *d_router_bias = nullptr;      // [E] F32
    float *d_expert_norm = nullptr;      // [E, H] F32 (per-expert output norm)
    lsx_nvfp4::LsxNvfp4Weight shared_up;    // [kSharedIntermediate, H]
    lsx_nvfp4::LsxNvfp4Weight shared_down;  // [H, kSharedIntermediate]
    __half *d_shared_norm = nullptr;     // [H] (shared_expert_output_norm.scale)
};

// Uniform geometry of one routed expert in the artifact (immutable metadata).
struct ErgoExpertRecord {
    int64_t up_packed = 0;   // I*H/2
    int64_t up_scales = 0;   // I*H/16
    int64_t down_packed = 0; // H*I/2
    int64_t down_scales = 0; // H*I/16
    int64_t pack_stride = 0;  // up_packed + down_packed
    int64_t scale_stride = 0; // up_scales + down_scales
};

struct ErgoPinnedWeights {
    ErgoTopology top;
    // FP16 embed table and head matrix: the head's row error multiplies every
    // logit, so it is never 4-bit (phi-4 / gemma-4 rule).
    __half *d_embed = nullptr;  // [V, H]
    __half *d_head = nullptr;   // [V, H]
    int64_t embed_elems = 0;
    int64_t head_elems = 0;
    __half *d_final_norm = nullptr;
    std::vector<ErgoLayerWeights> layers;

    // Host routed-expert store (R1): mmap views + LRU, bounded by max_open.
    ErgoExpertDb experts;
    // Device slot cache over the same store (an LRU over experts, one slot per
    // resident expert holding [up|down] packed and [up|down] scales).
    gpu::ExpertDeviceCache cache;
    ErgoExpertRecord expert_meta;
    int expert_slots = 0;

    std::uint64_t resident_bytes = 0;
    bool loaded = false;
    void Free();
};

void FreeErgoPinnedWeights(ErgoPinnedWeights &pw);

// Uploads the pinned side of the converted model and opens the routed-expert
// store, then sizes the device expert cache from free VRAM.
bool LoadErgoDenseWeights(const std::string &model_path,
                          const ErgoPassportGeometry &expect,
                          ErgoPinnedWeights &pw, cudaStream_t stream,
                          std::string &error);

bool LoadErgoDenseWeights(const std::string &model_path, ErgoPinnedWeights &pw,
                          cudaStream_t stream, std::string &error);

// Reads model.index.json -> ErgoTopology (the loader's geometry gate).
ErgoTopology LoadErgoTopology(const std::string &model_path);

// Maps expert (layer, eid) into host memory (mmap view, LRU bounded) and copies
// it into a device cache slot, staging H2D on `stream`. Returns the slot index,
// or -1 with `error` set.
int EnsureErgoExpertResident(ErgoPinnedWeights &pw, int layer, int eid,
                             cudaStream_t stream, std::string &error);

// Geometry of the persistent KV cache (pos-major; the measured default).
KvCacheGeometry ErgoKvGeometry(const ErgoTopology &top, int64_t capacity);

} // namespace lsxcommon::ergo
