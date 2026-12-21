#pragma once

#include <cuda_fp16.h>

#include <string>
#include <vector>

#include "lsxcommon/qwen_inference_load.h"
#include "lsxcommon/qwen_moe_expert_cache.h"
#include "lsxcommon/qwen_moe_exp_convert.h"
#include "lsxcommon/qwen_moe_load.h"  // moe::MoEExpertStore base + record types

namespace lsxcommon::qwen_moe_exp {

// Dequantized fp16 twin of a layer's hyper-connection weights (down/up +
// optional inject), built once at load. Eliminates the per-token
// dequantize-everything cost of the hc GatedResidual path.
struct ExpHcDequantCache {
    __half *down = nullptr;    // [lowrank, hc*H]
    __half *up = nullptr;      // [hc*H, lowrank]
    __half *inject = nullptr;  // [hc, hc*H]; null when absent (mixer)
    int64_t down_elems = 0, up_elems = 0, inject_elems = 0;

    void Free();
};

// Dequantizes the three hc weights once (on load). The mixer passes an
// empty inject_w: inject cache stays null. Strict on allocation failure.
// `*_res` are the residual planes (w - dequant(base)); pass an empty weight to
// skip one. When present they are folded into the fp16 cache with acc=true, so
// the cache carries ~8 effective bits at ZERO decode cost — the hc path already
// consumes these caches instead of the NVFP4 planes.
// int8-w8a16 counterpart: the same fp16 caches, filled by the int8 table
// dequant. Every hc consumer reads these caches, so the decode arithmetic is
// IDENTICAL between profiles and only the weight values differ — which is what
// makes a cross-profile gate comparison meaningful.
cudaError_t BuildExpHcDequantCacheInt8(cudaStream_t stream,
                                       const gemv::DenseWeight &down,
                                       const gemv::DenseWeight &up,
                                       const gemv::DenseWeight &inject_w,
                                       ExpHcDequantCache &out);

cudaError_t BuildExpHcDequantCache(cudaStream_t stream,
                                   const lsx_nvfp4::LsxNvfp4Weight &down,
                                   const lsx_nvfp4::LsxNvfp4Weight &up,
                                   const lsx_nvfp4::LsxNvfp4Weight &inject_w,
                                   ExpHcDequantCache &out,
                                   const lsx_nvfp4::LsxNvfp4Weight &down_res = {},
                                   const lsx_nvfp4::LsxNvfp4Weight &up_res = {},
                                   const lsx_nvfp4::LsxNvfp4Weight &inject_res = {});

// Per-layer device weights: reused dense attention block + qwen4_exp extras
// (hyper-connection norms kept BF16 on device; hc down/up/inject NVFP4;
// router BF16 raw; shared expert NVFP4 trio + FP16 scalar gate; PLE
// projections on the PLE layer).
struct ExpLayerWeights {
    lsxcommon::attn::LayerWeights attn;  // norms + attention/GDN (no dense MLP)
    lsx_nvfp4::LsxNvfp4Weight indexer_qk;  // QSA: hidden -> (idx_h+idx_kv)*idx_hd

    // Hyper-connections (GatedResidual): group-RMSNorm weights BF16 raw,
    // low-rank projections NVFP4, block-inject NVFP4.
    uint8_t *d_attn_hc_norm = nullptr;  // [hc*H] BF16 bits
    uint8_t *d_mlp_hc_norm = nullptr;   // [hc*H] BF16 bits
    int64_t hc_norm_bytes = 0;
    lsx_nvfp4::LsxNvfp4Weight attn_hc_down;    // [lowrank, hc*H]
    lsx_nvfp4::LsxNvfp4Weight attn_hc_up;      // [hc*H, lowrank]
    lsx_nvfp4::LsxNvfp4Weight attn_hc_inject;  // [hc, hc*H]
    lsx_nvfp4::LsxNvfp4Weight mlp_hc_down;
    lsx_nvfp4::LsxNvfp4Weight mlp_hc_up;
    lsx_nvfp4::LsxNvfp4Weight mlp_hc_inject;
    // Residual planes (null on a 4-bit-only tree). The hyper-connection mix is
    // where every branch result re-enters the residual hyper-stream, so its
    // precision compounds across all 2*num_layers mixes.
    lsx_nvfp4::LsxNvfp4Weight attn_hc_down_res;
    lsx_nvfp4::LsxNvfp4Weight attn_hc_up_res;
    lsx_nvfp4::LsxNvfp4Weight attn_hc_inject_res;
    lsx_nvfp4::LsxNvfp4Weight mlp_hc_down_res;
    lsx_nvfp4::LsxNvfp4Weight mlp_hc_up_res;
    lsx_nvfp4::LsxNvfp4Weight mlp_hc_inject_res;
    // Pre-dequantized fp16 hc weights (built once at load; per-token hc
    // dequant eliminated). Null until BuildExpHcDequantCache runs.
    ExpHcDequantCache *attn_hc_cache = nullptr;
    ExpHcDequantCache *mlp_hc_cache = nullptr;

    // MoE.
    uint8_t *d_router = nullptr;  // raw BF16 bits [E, H]
    int64_t router_bytes = 0;
    lsx_nvfp4::LsxNvfp4Weight shared_w1;  // gate_proj [SI, H]
    lsx_nvfp4::LsxNvfp4Weight shared_w2;  // down_proj [H, SI]
    lsx_nvfp4::LsxNvfp4Weight shared_w3;  // up_proj    [SI, H]
    lsx_nvfp4::LsxNvfp4Weight shared_w1_res;
    lsx_nvfp4::LsxNvfp4Weight shared_w2_res;
    lsx_nvfp4::LsxNvfp4Weight shared_w3_res;
    __half *d_shared_gate = nullptr;  // [H] fp16
    bool moe_loaded = false;

    // PLE (only on the PLE layer, otherwise null).
    lsx_nvfp4::LsxNvfp4Weight ple_key;    // [hc*H, ple_embed]
    lsx_nvfp4::LsxNvfp4Weight ple_value;  // [H, ple_embed]
    lsx_nvfp4::LsxNvfp4Weight ple_key_res;
    lsx_nvfp4::LsxNvfp4Weight ple_value_res;
    uint8_t *d_ple_norm_key = nullptr;    // [hc*H] BF16 bits
    uint8_t *d_ple_norm_query = nullptr;  // [hc*H] BF16 bits
    uint8_t *d_ple_norm_conv = nullptr;   // [hc*H] BF16 bits
    uint8_t *d_ple_conv_bf16 = nullptr;   // [hc*H, k] BF16 bits (raw file)
    int64_t ple_conv_bytes = 0;
    int ple_conv_state_len = 0;
    bool is_ple_layer = false;

    // ── int8-w8a16 companions ─────────────────────────────────────────────
    //
    // ONE encoding per projection: on an int8 tree the NVFP4 members above are
    // null and these hold the I8 codes plus their F32 row scales (the attention
    // projections use the `attn::LayerWeights::*_bf16` stored handles instead,
    // which is where the qwen-dense loader puts them). `is_int8()` is false for
    // a default-constructed handle, which is how the decode picks its arm
    // without a second flag.
    gemv::DenseWeight indexer_qk_i8;
    gemv::DenseWeight attn_hc_down_i8;
    gemv::DenseWeight attn_hc_up_i8;
    gemv::DenseWeight attn_hc_inject_i8;
    gemv::DenseWeight mlp_hc_down_i8;
    gemv::DenseWeight mlp_hc_up_i8;
    gemv::DenseWeight mlp_hc_inject_i8;
    gemv::DenseWeight shared_w1_i8;   // gate_proj [SI, H]
    gemv::DenseWeight shared_w2_i8;   // down_proj [H, SI]
    gemv::DenseWeight shared_w3_i8;   // up_proj   [SI, H]
    gemv::DenseWeight ple_key_i8;     // [hc*H, ple_embed]
    gemv::DenseWeight ple_value_i8;   // [H, ple_embed]
    // Device arena backing those handles (one allocation per layer, like the
    // attn block's BF16 arena). Null on an nvfp4 tree.
    void *d_arena_i8 = nullptr;
    size_t arena_bytes_i8 = 0;
};

// PLE n-gram hash meta: multipliers (bit-exact splitmix64) + per-head prime
// vocab sizes and offsets. Verified against checkpoint buffers at load.
struct ExpPleMeta {
    static constexpr int kMaxHeads = 32;
    int64_t multipliers[3] = {0, 0, 0};
    int64_t head_vocab_sizes[kMaxHeads] = {};
    int64_t head_offsets[kMaxHeads] = {};
    int num_heads = 0;
    int head_dim = 0;       // 160 on the real model
    int context_len = 0;    // ngram_size - 1
    int split_parts = 0;    // the table's shard count (config split_ngram_parts)
    int64_t padded_vocab = 0;
};

// Computes the PLE hash meta from config + checkpoint cross-check. Prefers
// the stored meta.arrow values; hard-verifies both against recomputation.
// Exposed (not file-local) because it owns the row-space arithmetic that the
// decode-side lookup must agree with, and a test has to pin that agreement
// without a GPU. `stored_meta` may be empty.
bool ComputePleMeta(const Qwen4ExpTopology &exp,
                    const std::vector<TensorRecord> &stored_meta,
                    ExpPleMeta &meta, std::string &error);

// Non-owning mmap view of one PLE n-gram shard.
struct ExpPleShardView {
    const uint8_t *data = nullptr;
    size_t bytes = 0;
    int shard = -1;
    std::shared_ptr<void> keepalive;  // keeps the mmap alive
};

struct ExpPinnedWeights {
    qwen::QwenTopology top;    // dense view for kernel reuse
    Qwen4ExpTopology exp_top;  // full topology incl. qwen4_exp fields
    lsx_nvfp4::LsxNvfp4Weight embed;
    // Residual plane of the embedding table. The table is dequantized ONCE into
    // an fp16 gather source at load, so folding the plane here costs no decode
    // time and lifts the precision of the one tensor every token passes
    // through.
    lsx_nvfp4::LsxNvfp4Weight embed_res;
    lsx_nvfp4::LsxNvfp4Weight head;   // legacy NVFP4 view (unused for qwen38)
    // LM head as a persistent FP16 table ([V, H], from BF16 raw global.arrow)
    // for the FP16 head GEMV: NVFP4 logit noise exceeds the top-1/top-2
    // margin of this model.
    __half *d_head_f16 = nullptr;
    int64_t head_elems = 0;
    // Global hyper-connection mixer (GatedResidual, use_combine=false):
    // norm BF16 raw + down/up NVFP4; output [H] (mean over streams).
    uint8_t *d_mixer_norm = nullptr;  // [hc*H] BF16 bits
    int64_t mixer_norm_bytes = 0;
    lsx_nvfp4::LsxNvfp4Weight mixer_down;  // [lowrank, hc*H]
    lsx_nvfp4::LsxNvfp4Weight mixer_up;    // [hc*H, lowrank]
    lsx_nvfp4::LsxNvfp4Weight mixer_down_res;
    lsx_nvfp4::LsxNvfp4Weight mixer_up_res;
    ExpHcDequantCache *mixer_hc_cache = nullptr;  // pre-dequant mixer weights
    __half *d_final_norm = nullptr;
    int final_norm_size = 0;
    std::vector<ExpLayerWeights> layers;
    ExpPleMeta ple_meta;
    std::size_t resident_bytes = 0;

    // ── int8-w8a16 (see ExpLayerWeights' companions) ──────────────────────
    // The embedding is a gather source: the engine dequantizes it ONCE into its
    // fp16 gather table, so int8 costs no decode time. `d_head_f16` stays what
    // it was on every profile — the head is never quantized (logit noise).
    bool is_int8 = false;
    gemv::DenseWeight embed_i8;       // [vocab, H]
    gemv::DenseWeight mixer_down_i8;  // [lowrank, hc*H]
    gemv::DenseWeight mixer_up_i8;    // [hc*H, lowrank]
    void *d_arena_i8 = nullptr;
    size_t arena_bytes_i8 = 0;

    void Free();
};

// Loads dense parts (globals, hc mixer, attention/GDN, hc, norms, router,
// shared expert, PLE projections) from <model_path>/logestix/. Routed experts
// are NOT resident; they go through ExpExpertStore separately. Strict: returns
// false and fills `error` on any missing/malformed input.
bool LoadQwen4ExpDenseWeights(const std::string &model_path,
                              ExpPinnedWeights &pw, cudaStream_t stream,
                              std::string &error);

void FreeQwen4ExpPinnedWeights(ExpPinnedWeights &pw);

// Host-resident routed-expert payloads (pinned slabs), laid out per layer.
// The generation context stages slices of these into the LRU device cache.
// Record layout is IDENTICAL to lsxcommon::moe::MoEExpertRecord (fused staging
// consumes both stores through the same kernels); aliasing the type makes
// the pairing structural instead of convention.
using ExpExpertRecord = moe::MoEExpertRecord;
using ExpExpertMetaDev = moe::MoEExpertMetaDev;

// Qwen3.8-Flash-Next expert store: EXTENDS lsxcommon::moe::MoEExpertStore so
// the shared routed-expert kernels (RunMoERoutedFFN, RunMoERouterTopK,
// moe::EnsureMoEExpertResident family) consume it directly — no
// reinterpret_cast pairing, no layout-drift bug class.
struct ExpExpertStore : public lsxcommon::moe::MoEExpertStore {
    // Payload lives in the base type's neutral store (`experts`: mmap views,
    // LRU-bounded by `max_open`), NOT in a pinned arena. The routed set is
    // 32.2 B parameters — 32.2 GB at int8 — so an arena pinned the whole tree
    // into host RAM, which is the defect class `docs/OPEN_TASKS.md` §V retired
    // for qwen MoE / ornith / mistral. `records` keeps geometry and the global
    // scales only.
    void Free();
};

// Maps every experts/layer_<l>/exp_<e>.arrow under <model_path> through the
// neutral store. Host memory is bounded by the store's `max_open`, not by the
// model. Strict errors.
//
// The tree's encoding decides the scale validation: `nvfp4` experts carry
// per-16 block scales, `int8-w8a16` experts carry one F32 scale per output ROW
// (so `scale_block_size` is 0 and the block arithmetic is skipped).
bool LoadQwen4ExpExpertStore(const std::string &model_path,
                             ExpExpertStore &store, std::string &error);

// Allocates the LRU device cache sized to the largest expert payload.
bool AllocateQwen4ExpExpertCache(ExpExpertStore &store, int slots,
                                 gpu::ExpertDeviceCache &cache,
                                 std::string &error);
void FreeQwen4ExpExpertCache(gpu::ExpertDeviceCache &cache);

// Ensures expert `eid` of `layer` is resident in the device cache; stages its
// payload H2D from the pinned slab on miss. Returns slot index, -1 on error
// (error text goes to `error` when non-null). When `h2d_stream` is provided,
// miss staging is enqueued on that (copy) stream instead of `stream`; set
// *missed so the caller can fence the upload before consuming the slot.
int EnsureQwen4ExpExpertResident(ExpExpertStore &store, int layer, int eid,
                                 gpu::ExpertDeviceCache &cache,
                                 cudaStream_t stream, std::string &error,
                                 cudaStream_t h2d_stream = nullptr,
                                 bool *missed = nullptr);

// Warm a fully resident expert cache (slots == layers * experts) by uploading
// every expert once, before the first measured generation. This turns the
// first-token/route-miss H2D stream into load work and leaves decode with a
// pure-compute working set. No-op (success) when the cache is not full.
bool WarmQwen4ExpExpertCache(ExpExpertStore &store,
                             gpu::ExpertDeviceCache &cache,
                             cudaStream_t stream, std::string &error);

// Memory-maps all ple/shard_<S>.arrow files (S in 0..split_parts-1) under
// <model_path>/logestix/. `shards` must have room for split_ngram_parts
// entries (read from pw.exp_top). Strict errors.
bool LoadQwen4ExpPleShards(const std::string &model_path, ExpPinnedWeights &pw,
                           ExpPleShardView *shards, std::string &error);

// Device bytes the qwen38 generation context allocates AFTER the expert
// cache: KV history (KvCache::Allocate) + the max_seq-scaled arena
// (RunExpGeneration carving, incl. the two max_seq x V fp32 logits buffers).
// Both grow linearly with the context, so the LRU sizing reserve must be a
// function of the supported context, not a fixed constant (the model-neutral
// 8 GiB reserve was tuned for models with ~150k vocab; qwen38's V=248320
// alone makes the arena ~4.5 GiB at a 2k context — the max-gen-2048 OOM).
// `top` is the member's loaded topology, NOT the passport: the reserve must
// describe the arena this model actually carves.
std::size_t GenContextBytes(const Qwen4ExpTopology &top, int max_seq);
// The qwen4_exp member's footprint, from its passport. Kept for callers that
// predate the topology form.
std::size_t GenContextBytes(int max_seq);

// Float-region plan of the PLE gather + fp32 logits inside one generation's
// arena. Host-computable, so the layout is assertable without a GPU.
//
// The regions must not overlap: the gather writes `max_seq * ple_embed_floats`
// floats and the logits start must be at or after the end of it, while also
// leaving room for one full vocab row. Until 2026-12-04 the logits started at
// `d_emb_rows + vocab` and the two only missed each other because
// `max_seq * 2560 >= 248320` for the contexts in use — an accident of the
// qwen4_exp geometry, not a layout.
struct ExpPleArenaPlan {
    int64_t emb_floats = 0;       // gather region reserved for the run
    int64_t logits_offset = 0;    // first float of the fp32 logits region
    int64_t ple_embed_floats = 0; // one token's gather width
    int64_t total_floats = 0;     // logits_offset + both logits buffers
};
ExpPleArenaPlan PlanExpPleArena(int max_seq, int ple_embed_floats, int vocab);

// Model-aware LRU slot sizing: lifecycle::ExpertCacheSlots with a reserve of
// GenContextBytes(max_seq) + kPostCacheFloorBytes (embed dequant + TC fused
// builds + driver margin — the max_seq-independent post-cache floor).
//
// `already_resident_bytes` is the part of that footprint the process already
// holds: this family keeps the generation arena and the fp16 embed table in
// process-lifetime statics (RunExpGeneration's "single session per process"
// etalon), so after the first decode they are inside `free_bytes`'s
// complement. Charging them again through the reserve double-counts the
// context and starves the cache on every subsequent Load in the same process
// (measured: the second load of one perf target sized 5350 -> 2202 slots).
// Pass the resident bytes to refund them; 0 (the default) is a cold load.
int SizeExpertCacheSlots(std::size_t free_bytes, std::size_t per_expert_bytes,
                         int total_experts, int max_seq, int slots_pct,
                         std::size_t already_resident_bytes = 0,
                         const Qwen4ExpTopology *top = nullptr,
                         // Post-cache reserve for the process-lifetime embed
                         // table, fused builds and driver margin. The default
                         // preserves the historical 4 GiB reservation; a
                         // caller whose measured footprint is smaller passes
                         // its own value.
                         std::size_t post_cache_floor_bytes = 4ull << 30);

// Bytes of the generation-context footprint (arena + fp16 embed table) that are
// CURRENTLY allocated by this process. 0 before the first decode. Feeds
// SizeExpertCacheSlots' refund argument; defined in the inference TU, which owns
// the buffers.
std::size_t GenContextResidentBytes();

} // namespace lsxcommon::qwen_moe_exp
