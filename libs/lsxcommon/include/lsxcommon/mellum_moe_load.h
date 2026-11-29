#pragma once

// JetBrains/Mellum2-12B-A2.5B-Thinking loader surface (Model Ingestion
// Protocol stage 3).
//
// The routed-expert set of this model is 11.09 B parameters = 6.24 GiB at
// NVFP4, which fits a 32 GiB card beside the ~1.3 GiB of dense weights. So this
// family takes the flint shape: EVERY routed expert is uploaded once into one
// device slab per MoE layer, and decoding resolves router offsets into that
// slab. No ExpertStore, no LRU, no host side expert container, no pinned arena
// — the whole model is device-resident and the host footprint is the mmap.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/mellum_moe_convert.h"

namespace lsxcommon {
namespace mellum {

// Per-expert byte geometry inside a layer slab (immutable metadata). Field
// order is the order the slab is written in, so the offsets are also the
// decoder's walk.
struct MellumExpertRecord {
    int64_t w1_off = 0, w1_bytes = 0;  // gate rows  [I, H]
    int64_t w2_off = 0, w2_bytes = 0;  // down rows  [H, I]
    int64_t w3_off = 0, w3_bytes = 0;  // up rows    [I, H]
    int64_t s1_off = 0, s1_bytes = 0;
    int64_t s2_off = 0, s2_bytes = 0;
    int64_t s3_off = 0, s3_bytes = 0;
    float gs1 = 1.0f, gs2 = 1.0f, gs3 = 1.0f;
};

// Per-layer weights. Attention projections are NVFP4; every norm is FP16 and
// the router is BF16 (it decides the top-k selection).
struct MellumAttnWeights {
    lsx_nvfp4::LsxNvfp4Weight q, k, v, o;   // [NH*HD,H] / [NKV*HD,H] / [H,NH*HD]
    // Second NVFP4 plane (w - dequant(base)), decoded with acc=true. Null on a
    // legacy single-plane tree; the decode then skips the accumulate pass.
    lsx_nvfp4::LsxNvfp4Weight q_res, k_res, v_res, o_res;
    __half *d_input_norm = nullptr;         // [H]
    __half *d_post_norm = nullptr;          // [H]
    __half *d_q_norm = nullptr;             // [HD]
    __half *d_k_norm = nullptr;             // [HD]
    __half *d_arena = nullptr;              // one allocation for the four norms
    size_t arena_bytes = 0;
};

struct MellumLayerWeights {
    MellumAttnWeights attn;
    bool is_full_attn = false;
    int window = 0;                          // 0 = full attention
    uint8_t *d_router = nullptr;             // [E, H] BF16 raw bits
    int64_t router_bytes = 0;
    // ALL routed experts of this layer resident in one device slab.
    uint8_t *expert_slab = nullptr;
    size_t slab_bytes = 0;
    std::vector<MellumExpertRecord> experts;  // [E]
    // Host pointer tables feeding the neutral batched expert GEMV.
    std::vector<const uint8_t *> packed_gate, scales_gate;
    std::vector<const uint8_t *> packed_down, scales_down;
    std::vector<const uint8_t *> packed_up, scales_up;
    std::vector<float> gs_gate, gs_down, gs_up;
    // Device-resident [3E] pointer table ([gate E][down E][up E]).
    lsx_nvfp4::LsxExpertPtrRow *d_row_table = nullptr;
    // SECOND plane: the expert residual (w - dequant(base)), same per-expert
    // record layout, its own slab and pointer tables. Null on a tree the
    // converter wrote without it, and the decode then skips the accumulate pass.
    uint8_t *expert_res_slab = nullptr;
    size_t slab_res_bytes = 0;
    std::vector<MellumExpertRecord> experts_res;
    std::vector<const uint8_t *> packed_gate_res, scales_gate_res;
    std::vector<const uint8_t *> packed_down_res, scales_down_res;
    std::vector<const uint8_t *> packed_up_res, scales_up_res;
    std::vector<float> gs_gate_res, gs_down_res, gs_up_res;
    // Which projections actually carry a plane. A tree may carry a SUBSET: the
    // converter writes the cheapest set that clears the gates (measured, see
    // docs/model-reports), and the decode then accumulates only those.
    bool has_res_gate = false, has_res_up = false, has_res_down = false;
    bool loaded = false;
};

struct MellumPinnedWeights {
    MellumTopology top;
    // FP16 edges: the head's per-row error multiplies every logit.
    __half *d_embed = nullptr;      // [V, H]
    __half *d_head = nullptr;       // [V, H]
    int64_t embed_elems = 0;
    int64_t head_elems = 0;
    __half *d_final_norm = nullptr; // [H]

    std::vector<MellumLayerWeights> layers;

    // Copied from model.index.json: the converter that wrote the tree decides
    // the tables, so the runtime never re-derives them.
    int64_t capacity = 0;

    std::uint64_t resident_bytes = 0;
    void Free();
};

void FreeMellumPinnedWeights(MellumPinnedWeights &pw);

// Reads model.index.json into a topology and gates the format tag. A non-zero
// `num_layers` means the index was read and admitted; otherwise `error_msg`
// says why.
MellumTopology LoadMellumTopology(const std::string &model_path);

// Uploads the whole converted tree (globals, per-layer attention/router/norms,
// every routed expert) from `model_path`.
bool LoadMellumWeights(const std::string &model_path, MellumPinnedWeights &pw,
                       cudaStream_t stream, std::string &error);

// Geometry of the persistent KV cache (pos-major: the documented measured
// default; both layouts are bit-exact so switching is a config change).
KvCacheGeometry MellumKvGeometry(const MellumTopology &top, int64_t capacity);

} // namespace mellum
} // namespace lsxcommon
