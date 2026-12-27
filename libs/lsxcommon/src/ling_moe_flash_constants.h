#pragma once
#include "lsxcommon/verification_kind.h"

// Frozen Ling-3.3-flash geometry (compile-time passport).
// Source of truth: /mnt/fast_storage/lsx_model/inclusionAI/Ling-3.3-flash
// (config.json text_config, modeling_bailing_moe_v3_3.py,
// configuration_bailing_moe_v3_3.py + the safetensors index, audited
// 2026-12-26): 53 shards, 528 GB, 211 321 tensors. VL wrapper
// (`bailing_moe_v3_vl`) whose `text_config` (`bailing_hybrid`) is the model.
//
// Tower: 72 main layers (63 KDA + 9 sparse absorbed MLA with a CSA indexer at
// every 8th layer), 68 MoE layers (4 dense-MLP prefix, 512 routed experts
// top-8, one shared expert), no MTP layer. Semantic deltas against Ling-3.1:
// rope theta 20 000 000; SwiGLU clamp 10.0 on layers 64..71 (expert AND
// shared); MLA layers carry w_kc/w_vc + indexer instead of kv_b_proj.
// Source precision: F8_E4M3 block-128 linears, BF16 MLA gate / w_kc / w_vc /
// indexer / router gate / norms / convs, F32 A_log / dt_bias / expert_bias.

#include <cstdint>
#include <string>

namespace lsxcommon::ling_flash {
namespace frozen {

inline constexpr const char *kType = "ling-3.3-flash";
inline constexpr const char *kModelName = "Ling-3.3-flash";
inline constexpr const char *kFormatTag = "logestix-ling-flash-nvfp4";
inline constexpr int kTokenizerKind = 5;

inline constexpr int kHidden = 4096;
inline constexpr int kLayers = 72;  // main layers 0..71 (no MTP layer)
inline constexpr int kVocab = 157184;
inline constexpr int kHeads = 64;
inline constexpr int kKvHeads = 64;
inline constexpr int kHeadDim = 128;   // KDA head dim / MLA v head dim
inline constexpr int kQkHeadDim = 192;
inline constexpr int kQkNope = 128;
inline constexpr int kQkRope = 64;
inline constexpr int kVHead = 128;
inline constexpr int kQLora = 1536;
inline constexpr int kKvLora = 512;
inline constexpr int kConvKernel = 4;
inline constexpr int kNumExperts = 512;
inline constexpr int kTopK = 8;
inline constexpr int kMoeIntermediate = 1280;
inline constexpr int kSharedIntermediate = 1280;
inline constexpr int kDenseIntermediate = 10240;
inline constexpr int kFirstKDense = 4;
inline constexpr int kMoeFirstLayer = 4;
inline constexpr int kGroupCount = 8;
inline constexpr int kTopkGroup = 4;

inline constexpr double kRmsEps = 1e-6;
inline constexpr double kRopeTheta = 20000000.0;

// routed_scaling_factor 2.5 — exact rational to avoid fp parsing drift.
inline constexpr int kRoutedScalingNum = 25;
inline constexpr int kRoutedScalingDen = 10;
inline constexpr double kRoutedScaling = 2.5;

// KDA safe gate lower bound (config kda_lower_bound).
inline constexpr double kKdaLowerBound = -5.0;

// Official SwiGLU clamp: 10.0 on layers 64..71 for the routed AND the shared
// expert (config expert_swiglu_limit_list / share_expert_swiglu_limit_list).
inline constexpr int kExpertSwiGLULimitLayer = 64;
inline constexpr float kSwiGLULimit = 10.0f;

// Sparse absorbed MLA / CSA indexer geometry.
inline constexpr int kMlaKeyDim = kKvLora + kQkRope;   // 576
inline constexpr int kIndexRatio = 4;                  // index_compress_ratio
inline constexpr int kIndexHeads = 32;                 // index_n_heads
inline constexpr int kIndexHeadDim = 128;              // index_head_dim
inline constexpr int kIndexTopk = 2048;                // index_topk (tokens)
inline constexpr int kIndexBudget = kIndexTopk / kIndexRatio;  // 512 blocks
inline constexpr int kIndexCutTokens = (kIndexBudget + 1) * kIndexRatio;
inline constexpr int kIndexRotaryDim = kQkRope;        // leading 64 dims
inline constexpr double kIndexKNormEps = 1e-6;
// Cached per-token indexer features: cos(rotary_dim/2) | sin(rotary_dim/2) |
// wk(index_head_dim) | wk_gate(index_head_dim). The reference caches the full
// 128-wide cos/sin emb but only ever reads its first half (the freqs).
inline constexpr int kIndexFeatureDim =
    kIndexRotaryDim + 2 * kIndexHeadDim;

// Tokenizer / special ids (tokenizer_config.json + generation_config.json).
inline constexpr int kBosId = -1;
inline constexpr int kEosId = 156895;    // <|role_end|>
inline constexpr int kPadId = 156892;    // <|endoftext|>
inline constexpr int kStopIdAlt = 156892;
inline constexpr int kStartOfTextId = 156891;

// (layer + 1) % 8 == 0 → sparse MLA; every other main layer is KDA.
inline constexpr int kMlaLayerIds[9] = {7, 15, 23, 31, 39, 47, 55, 63, 71};
inline constexpr int kMlaLayerCount = 9;
inline constexpr int kKdaLayerCount = 63;
inline constexpr int kMoeLayerCount = 68;

static_assert(kMlaLayerCount + kKdaLayerCount == kLayers,
              "MLA + KDA layer tables must cover all main layers");
static_assert(kMlaLayerCount ==
                  sizeof(kMlaLayerIds) / sizeof(kMlaLayerIds[0]),
              "MLA layer table length mismatch");
static_assert(kMlaLayerCount * 8 == kLayers,
              "one sparse MLA layer in every group of eight");
static_assert(kMoeFirstLayer == kFirstKDense,
              "MoE starts where the dense-MLP prefix ends");
static_assert(kMoeLayerCount == kLayers - kFirstKDense,
              "MoE layer count mismatch");
static_assert(kTopK <= kNumExperts, "top-k exceeds expert count");
static_assert(kGroupCount > 0 && kTopkGroup > 0 &&
                  kTopkGroup <= kGroupCount &&
                  kNumExperts % kGroupCount == 0,
              "group-limited top-k geometry");
static_assert(kQkNope + kQkRope == kQkHeadDim, "qk head dim split");
static_assert(kHidden % 128 == 0, "hidden must tile by 128");
static_assert(kMlaKeyDim == 576, "MLA key is 512 latent + 64 rope");
static_assert(kMoeIntermediate % 64 == 0 && kSharedIntermediate % 64 == 0,
              "expert intermediate must tile by 64");
static_assert(kRoutedScalingDen != 0, "routed scaling denominator");
static_assert(kIndexHeads * kIndexHeadDim == 4096, "indexer q width");
static_assert(kIndexBudget % 64 == 0, "indexer budget must tile the selector");
static_assert(kIndexCutTokens == 2052,
              "the sparse cut starts just past the canonical 2048 tokens");

inline constexpr bool IsMlaLayer(int l)
{
    for (int i = 0; i < kMlaLayerCount; ++i)
        if (kMlaLayerIds[i] == l) return true;
    return false;
}

inline constexpr bool IsKdaLayer(int l)
{
    return l >= 0 && l < kLayers && !IsMlaLayer(l);
}

inline constexpr bool IsMoeLayer(int l)
{
    return l >= 0 && l < kLayers && l >= kMoeFirstLayer;
}

// Per-layer SwiGLU clamp: 10.0 for layers 64..71, 0 (no clamp) before.
inline constexpr float SwiGLULimitForLayer(int l)
{
    return l >= kExpertSwiGLULimitLayer && l < kLayers ? kSwiGLULimit : 0.0f;
}

}  // namespace frozen

// Tensor kinds of the Ling-3.3-flash checkpoint.
enum class LingFlashTensorKind {
    Unknown,
    Embed,      // model.word_embeddings.weight
    LmHead,     // lm_head.weight
    FinalNorm,  // model.norm.weight
    InputNorm,
    PostNorm,
    // KDA (linear_attention) layer tensors.
    KdaQ,
    KdaK,
    KdaV,
    KdaO,
    KdaF,        // attention.f_proj (direct, no_kda_lora)
    KdaG,        // attention.g_proj (output gate)
    KdaConv,     // attention.{q,k,v}_conv1d.weight
    KdaALog,
    KdaDtBias,
    KdaB,        // attention.b_proj.weight
    KdaONorm,    // attention.o_norm.weight
    // Sparse absorbed MLA (full attention) layer tensors.
    MlaQa,
    MlaQb,
    MlaKvA,      // attention.kv_a_proj_with_mqa.weight
    MlaDense,    // attention.dense.weight (o_proj)
    MlaG,        // attention.g_proj.weight (head-wise gate)
    MlaNorm,     // q_a_layernorm / kv_a_layernorm
    MlaWkc,      // attention.w_kc [heads, qk_nope, kv_lora] BF16
    MlaWvc,      // attention.w_vc [heads, kv_lora, v_head] BF16
    // CSA indexer on every MLA layer.
    IndexerWqB,     // [index_heads*index_head_dim, q_lora]
    IndexerWk,      // [index_head_dim, hidden]
    IndexerWkGate,  // [index_head_dim, hidden]
    IndexerWkGateApe,  // [index_ratio, index_head_dim]
    IndexerWeights,    // [index_heads, hidden]
    IndexerKNorm,      // k_norm.{weight,bias} [index_head_dim]
    // MoE.
    RouterGate,  // mlp.gate.weight BF16
    RouterBias,  // mlp.gate.expert_bias F32
    DenseMlpGate,
    DenseMlpUp,
    DenseMlpDown,
    SharedGate,
    SharedUp,
    SharedDown,
    RoutedGate,
    RoutedDown,
    RoutedUp,
    // Stored-not-applied (layers >= kLayers) and VL-wrapper ballast.
    Mtp,
    Visual,
};

struct ParsedLingFlashTensor {
    LingFlashTensorKind kind = LingFlashTensorKind::Unknown;
    int layer = -1;
    int expert = -1;
    int proj_id = 0;  // {gate,down,up}_proj -> {1,2,3}
};

// Classifies a BailingMoeV3.3 tensor name ("model." prefix required, as in the
// source checkpoint). Layers >= frozen::kLayers are the MTP block; the VL
// wrapper ballast is `model.visual.*` and `linear_proj.*`.
ParsedLingFlashTensor classify_ling_flash_tensor(const std::string &name);

// True when the kind is an NVFP4-quantized resident matrix (FP8 source).
bool ling_flash_tensor_is_nvfp4(LingFlashTensorKind kind);

// True when the kind carries the second resident NVFP4 residual plane.
bool ling_flash_tensor_has_residual(LingFlashTensorKind kind);

bool ling_flash_tensor_is_routed_expert(LingFlashTensorKind kind);

}  // namespace lsxcommon::ling_flash

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::ling_flash::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
}  // namespace lsxcommon::ling_flash::frozen
