#pragma once

// Gemma-4-31B-it (dense) pinned-weight loader — Model Ingestion Protocol
// step 3.
//
// Reads <model_path>/logestix/pinned/{global.arrow,global_nvfp4.arrow,
// layer_N.arrow} and uploads every tensor: the eight linear projections of a
// layer as NVFP4 triples (packed nibbles + E4M3 block scales + an F32 global
// scale), the four norms + q_norm/k_norm as FP16, and layer_scalar as F32.
// Norms and scalars are NEVER quantized.
//
// Activations and weights are FP16 (FP32 accumulation); the per-layer scalar
// keeps an F32 device copy plus a host mirror so the hot loop never reads it
// back.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/gemma_dense_constants.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kv_cache.h"

namespace lsxcommon {
namespace gemma_dense {

struct GemmaDenseLayerWeights {
    // FP16 norms (raw high precision — never quantized).
    __half *d_input_norm = nullptr;
    __half *d_post_norm = nullptr;    // post_attention_layernorm
    __half *d_pre_ffn = nullptr;      // pre_feedforward_layernorm
    __half *d_post_ffn = nullptr;     // post_feedforward_layernorm
    __half *d_q_norm = nullptr;
    __half *d_k_norm = nullptr;
    float *d_layer_scalar = nullptr;  // F32 [1]

    // NVFP4 projections. On a full-attention layer attn_v.d_packed is null
    // when the checkpoint ties V to K (attention_k_eq_v), so V is the RAW
    // k_proj output and v_norm is applied to it (NOT the k-normed, rotated
    // key). On a KV-SHARED layer attn_k, attn_v AND d_k_norm are all null:
    // that layer reads the producer layer's cache.
    lsx_nvfp4::LsxNvfp4Weight attn_q, attn_k, attn_v, attn_o;
    lsx_nvfp4::LsxNvfp4Weight mlp_gate, mlp_up, mlp_down;

    // Per-Layer Embeddings (gemma-4 "E4B" variant): the layer-local half of the
    // mechanism. Null on every checkpoint without PLE (31B/12B).
    lsx_nvfp4::LsxNvfp4Weight ple_gate;   // [ple_dim, hidden]
    lsx_nvfp4::LsxNvfp4Weight ple_proj;   // [hidden, ple_dim]
    __half *d_ple_post_norm = nullptr;    // [hidden] post_per_layer_input_norm

    // Second NVFP4 plane per projection: the residual `w - dequant(base)`.
    // Uploaded from the `<name>.res.*` records when the tree carries them (the
    // decode then runs one more GEMV with acc=true); left NULL on a legacy
    // 4-bit-only tree, and the decode simply skips the accumulate pass. The
    // tied embed/lm_head table has no residual: it is the largest plane in the
    // tree and the measured 26B recipe left it at 4 bits.
    lsx_nvfp4::LsxNvfp4Weight attn_q_res, attn_k_res, attn_v_res, attn_o_res;
    lsx_nvfp4::LsxNvfp4Weight mlp_gate_res, mlp_up_res, mlp_down_res;
    lsx_nvfp4::LsxNvfp4Weight ple_gate_res, ple_proj_res;

    // ── The SAME projections in the `int8-w8a16` encoding ──────────────────
    //
    // A tree holds exactly ONE encoding per projection: an nvfp4 tree leaves
    // these invalid, an int8 tree leaves the NVFP4 handles above null. `valid()`
    // is how the decode decides which it has, so a half-loaded tree is visibly
    // incomplete rather than silently reading a null plane.
    //
    // An int8 tree has no residual plane (the residual exists to recover 4-bit
    // body error, and 8-bit codes do not need it), so these carry no `.res`
    // sibling and `Res()` is always empty.
    gemv::DenseWeight attn_q_dense, attn_k_dense, attn_v_dense, attn_o_dense;
    gemv::DenseWeight mlp_gate_dense, mlp_up_dense, mlp_down_dense;
    gemv::DenseWeight ple_gate_dense, ple_proj_dense;

    // Non-null when the norms came from one arena allocation; Free() releases
    // it as a whole.
    void *d_arena = nullptr;
    size_t arena_bytes = 0;
    // The stored (int8/bf16) planes get their OWN arena: RunUploadJobs allocates
    // one per call, and two planes cannot share a single owner without the second
    // Free() releasing the first.
    void *d_arena_dense = nullptr;
    size_t arena_bytes_dense = 0;

    // Encoding-agnostic: "does this layer project V / carry PLE", not "is the
    // handle nvfp4". Testing only d_packed is what once left every layer of a
    // bf16 tree marked incomplete while the weights were on the device.
    bool HasV() const
    {
        return attn_v.d_packed != nullptr || attn_v_dense.valid();
    }
    bool HasPle() const
    {
        return ple_gate.d_packed != nullptr || ple_gate_dense.valid();
    }

    void Free();
};

// The global half of Per-Layer Embeddings: the packed token-identity table, the
// context projection and the ple_dim-wide norm over that projection's output.
struct GemmaDensePleWeights {
    lsx_nvfp4::LsxNvfp4Weight embed;      // [vocab_ple, layers*ple_dim]
    lsx_nvfp4::LsxNvfp4Weight model_proj; // [layers*ple_dim, hidden]
    // The same two tables on an `int8-w8a16` tree. The packed table is the
    // largest tensor of the checkpoint (5.25 GiB in BF16), which is why this
    // profile cannot leave it unquantized on a 16 GB board.
    gemv::DenseWeight embed_dense;
    gemv::DenseWeight model_proj_dense;
    __half *d_proj_norm = nullptr;        // [ple_dim]
    void *arena = nullptr;
    size_t arena_bytes = 0;
    void *d_arena_dense = nullptr;
    size_t arena_bytes_dense = 0;

    void Free();
};

struct GemmaDensePinnedWeights {
    // Tied embed / lm_head: ONE NVFP4 table, sampled through the embed gather
    // and again through the logits kernel. It carries NO residual plane: a
    // measured experiment (2026-11-28) added one, cost 0.6 GiB and left the FSI
    // gate byte-identical, so the projections' planes are the whole recipe.
    lsx_nvfp4::LsxNvfp4Weight embed;
    // The tied table on an `int8-w8a16` tree: [vocab, hidden] int8 codes plus one
    // f32 scale per row. Both gathers read this one plane, so no FP16 copy of the
    // vocabulary is ever made (the defect the qwen int8 row had to fix).
    gemv::DenseWeight embed_dense;
    __half *d_final_norm = nullptr;
    // Arena holding the final norm (released by Free() as a whole).
    void *final_norm_arena = nullptr;
    size_t final_norm_arena_bytes = 0;
    // Arena holding the stored (int8/bf16) global tables, released as a whole.
    void *d_arena_dense = nullptr;
    size_t arena_bytes_dense = 0;
    int vocab_size = 0;
    int hidden = 0;
    std::vector<GemmaDenseLayerWeights> layers;

    // Host mirror of layer_scalar (constant weight; read once at upload
    // instead of a device readback per layer per forward).
    std::vector<float> h_layer_scalar;

    GemmaDenseTopology top;  // from <root>/model.index.json
    std::uint64_t resident_bytes = 0;

    // Per-Layer Embeddings (gemma-4 "E4B" variant). `has_ple` is false on every
    // checkpoint without the mechanism, and the decode then skips the whole
    // path — a legacy tree keeps loading unchanged.
    GemmaDensePleWeights ple;
    bool has_ple = false;
    // bf16(sqrt(ple_dim)) = 16.0 at 256: the SECOND embedding table's own
    // scale, not the main table's 50.5.
    float ple_embed_scale = 1.0f;
    // hidden_size**-0.5, applied to the context projection before its norm.
    float ple_context_scale = 1.0f;
    // 2**-0.5, the combine factor of the two PLE components.
    float ple_combine_scale = 0.70710678118654752f;

    // Arithmetic constants of THIS checkpoint, filled by the loader from the
    // topology it read: the embedding multiplier (bf16-rounded sqrt(hidden)) and
    // the attention score scale (1.0 for every Gemma-4 member). Kept as data so
    // the shared generation loop holds no model's geometry.
    float embed_scale = 1.0f;
    float attention_scale = 1.0f;

    void Free();
};

// Persistent per-session KV cache. The two layer kinds store DIFFERENT
// geometries, so the cache carries one KvCacheGeometry per layer (pos-major:
// [pos][head][dim]); every address in the runtime goes through Offset().
struct GemmaDenseKvCache {
    std::vector<__half *> dk;
    std::vector<__half *> dv;
    std::vector<KvCacheGeometry> geo;
    int max_total = 0;
    std::uint64_t cache_bytes = 0;

    bool allocated() const { return !dk.empty(); }
    cudaError_t Allocate(const GemmaDensePinnedWeights &pw, int max_total);
    void Free();
};

// Reads the pinned layout and uploads every tensor. Strict: a missing file or
// a malformed tensor is a hard error. Sizes
// GemmaDensePinnedWeights::layers from the layer_*.arrow files present.
cudaError_t LoadGemmaDensePinnedWeights(const std::string &model_path,
                                        GemmaDensePinnedWeights &pw,
                                        cudaStream_t stream);

} // namespace gemma_dense
} // namespace lsxcommon
