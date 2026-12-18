// Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview frozen geometry passport
// (Model Ingestion Protocol stage 3). Leaf header: never includes another
// model's passport. Every number is compile-time; the converter and the loader
// cross-check the parsed source against this block (a mismatch must fail).
// Tests relax it only through LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY.
//
// Source of truth:
//   <source root>/mistralai/NemoChonk-Nano-95B-A7B-Preview/params.json
//   .../consolidated.safetensors.index.json (60861 tensors, 63.3 GB)
//   reference: mistral/Mistral5-NemoChonk-Preview (vllm/models/mistral/
//   mistral_large5/nvidia/*) + mistral-common 1.13.0 tekken v15.
//
// Architecture (Mistral Large 5 / Mistral 5 Nano):
//   * 40 decoder blocks laid out by hybrid_layer_pattern over 72 sublayers:
//     32 Gated DeltaProduct (GDP) linear attention blocks + 8 no-position-
//     encoding DSA sparse MQA blocks (16 heads, 1 KV head, head_dim 256,
//     indexer 4x128 top-2048, FP8 indexer and FP8 KV cache).
//   * 3-stream wide residual (write = 2*sigmoid(write_logit),
//     retention = 1 - 0.1*sigmoid(-retention_logit), read = sigmoid(read_logit)).
//   * 28 sparse latent shortcut MoE blocks (512 routed experts top-10,
//     latent width 768, intermediate 4096, shared expert width 4096,
//     clamped squared ReLU with tanh clamp scale 16, sigmoid router with a
//     score-space load-balancing bias and routed_scale 3.16), 4 dense FFN
//     blocks (intermediate 12288, clamped squared ReLU) and 8 no-FFN blocks.
//   * Routed experts are MXFP4 in the source (E2M1 nibbles + E8M0 per 32);
//     the nvfp4 profile repacks/re-quantizes them to per-16 E4M3 NVFP4.
//   * Vision tower and MTP head are stripped ballast.
#pragma once
#include "lsxcommon/verification_kind.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace lsxcommon {
namespace mistral_nano {
namespace frozen {

inline constexpr const char *kType = "mistral-5-nano-95b";
inline constexpr const char *kFormat = "logestix-mistral5-nano-nvfp4";
inline constexpr const char *kModelName = "NemoChonk-Nano-95B-A7B-Preview";
inline constexpr const char *kHybridPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// ── Backbone ────────────────────────────────────────────────────────────────
inline constexpr int   kHidden          = 3072;
inline constexpr int   kSublayers       = 72;
inline constexpr int   kLayers          = 40;
inline constexpr int   kVocab           = 262144;
inline constexpr int   kSpecials        = 1000;
inline constexpr float kRmsEps          = 1e-5f;
inline constexpr int   kResidualStreams = 3;
inline constexpr float kMaxForget       = 0.1f;
inline constexpr float kActClampScale   = 16.0f;

// Per-block mixer: 1 = GDP linear attention, 0 = full (sparse) attention.
inline constexpr std::array<std::uint8_t, kLayers> kFullAttn = {
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};

// Per-block FFN: 0 = none, 1 = dense MLP, 2 = latent shortcut MoE.
inline constexpr std::array<std::uint8_t, kLayers> kFfn = {
    1, 1, 0, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2,
    2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 1, 1};

// Every full-attention layer runs the DSA indexer (dsa.sharing = "full" at
// every '*' sublayer).
inline constexpr std::array<std::uint8_t, kLayers> kIndexerLayer = {
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};

inline constexpr int kGdpLayers   = 32;
inline constexpr int kFullLayers  = 8;
inline constexpr int kMoeLayers   = 28;
inline constexpr int kDenseLayers = 4;

constexpr bool IsFullAttn(int l)
{
    return l >= 0 && l < kLayers && kFullAttn[static_cast<size_t>(l)] != 0;
}
constexpr bool IsGdp(int l) { return l >= 0 && l < kLayers && !IsFullAttn(l); }
constexpr bool IsMoe(int l)
{
    return l >= 0 && l < kLayers && kFfn[static_cast<size_t>(l)] == 2;
}
constexpr bool IsDenseFfn(int l)
{
    return l >= 0 && l < kLayers && kFfn[static_cast<size_t>(l)] == 1;
}
constexpr bool HasFfn(int l)
{
    return l >= 0 && l < kLayers && kFfn[static_cast<size_t>(l)] != 0;
}

// ── GDP linear attention ────────────────────────────────────────────────────
inline constexpr int   kGdpHeads       = 24;
inline constexpr int   kGdpKHeadDim    = 128;
inline constexpr int   kGdpVHeadDim    = 64;
inline constexpr int   kGdpHouseholder = 3;
inline constexpr int   kConvKernel     = 4;
inline constexpr int   kGdpQDim        = kGdpHeads * kGdpKHeadDim;                 // 3072
inline constexpr int   kGdpKDim        = kGdpHeads * kGdpHouseholder * kGdpKHeadDim; // 9216
inline constexpr int   kGdpVDim        = kGdpHeads * kGdpHouseholder * kGdpVHeadDim; // 4608
inline constexpr int   kGdpOutDim      = kGdpHeads * kGdpVHeadDim;                 // 1536
inline constexpr int   kGdpConvDim     = kGdpQDim + kGdpKDim + kGdpVDim;          // 16896
inline constexpr float kGdpScale       = 0.08838834764831845f;  // 1/sqrt(128)
inline constexpr float kGdpNormEps     = 1e-6f;                 // FLA L2 norm eps

// ── Full attention (DSA sparse MQA, NoPE) ──────────────────────────────────
inline constexpr int   kFullHeads     = 16;
inline constexpr int   kFullKvHeads   = 1;
inline constexpr int   kFullHeadDim   = 256;
inline constexpr int   kFullQSize     = kFullHeads * kFullHeadDim;  // 4096
inline constexpr int   kFullKvSize    = kFullKvHeads * kFullHeadDim; // 256
inline constexpr int   kFullOSize     = kFullHeads * kFullHeadDim;  // 4096
inline constexpr float kFullAttnScale = 0.0625f;                    // 1/sqrt(256)
inline constexpr int   kIndexHeads    = 4;
inline constexpr int   kIndexHeadDim  = 128;
inline constexpr int   kIndexTopk     = 2048;
inline constexpr float kIndexNormEps  = 1e-6f;
// weights_proj output is scaled by head_dim^-0.5 * n_heads^-0.5.
inline constexpr float kIndexWeightScale = 0.04419417382415922f;
inline constexpr float kFp8Max            = 448.0f;
inline constexpr float kFp8AmaxFloor      = 1e-10f;

// ── MoE / FFN ───────────────────────────────────────────────────────────────
inline constexpr int   kRoutedLatent    = 768;
inline constexpr int   kMoeIntermediate = 4096;
inline constexpr int   kDenseIntermediate = 12288;
inline constexpr int   kSharedIntermediate = kMoeIntermediate;
inline constexpr int   kNumExperts      = 512;
inline constexpr int   kTopK            = 10;
inline constexpr int   kSharedExperts   = 1;
inline constexpr float kRoutedScale     = 3.16f;
inline constexpr int   kRouterBiasSpaceScore = 1;

// ── Tokenizer (tekken v15) ──────────────────────────────────────────────────
inline constexpr int kTokenizerKind     = 15;
inline constexpr int32_t kUnkId         = 0;
inline constexpr int32_t kBosId         = 1;
inline constexpr int32_t kEosId         = 2;
inline constexpr int32_t kInstId        = 3;
inline constexpr int32_t kInstEndId     = 4;
inline constexpr int32_t kAvailableToolsId = 5;
inline constexpr int32_t kAvailableToolsEndId = 6;
inline constexpr int32_t kToolResultsId = 7;
inline constexpr int32_t kToolResultsEndId = 8;
inline constexpr int32_t kToolCallsId   = 9;
inline constexpr int32_t kPadId         = 11;
inline constexpr int32_t kSystemPromptId = 17;
inline constexpr int32_t kSystemPromptEndId = 18;
inline constexpr int32_t kToolContentId = 19;
inline constexpr int32_t kArgsId        = 32;
inline constexpr int32_t kCallIdId      = 33;
inline constexpr int32_t kThinkId       = 34;
inline constexpr int32_t kThinkEndId    = 35;
inline constexpr int32_t kModelSettingsId = 36;
inline constexpr int32_t kModelSettingsEndId = 37;

// ── Compile-time invariants ─────────────────────────────────────────────────
static_assert(kHidden == 3072, "hidden size");
static_assert(kLayers == 40, "decoder blocks");
static_assert(kSublayers == 72, "sublayers");
static_assert(kGdpLayers + kFullLayers == kLayers, "hybrid layer split");
static_assert(kMoeLayers + kDenseLayers + 8 == kLayers, "ffn split");
static_assert(kGdpQDim == 3072 && kGdpKDim == 9216 && kGdpVDim == 4608 &&
                  kGdpOutDim == 1536,
              "GDP projection widths");
static_assert(kGdpConvDim == 16896, "GDP conv width");
static_assert(kFullQSize == 4096 && kFullKvSize == 256 && kFullOSize == 4096,
              "full attention widths");
static_assert(kIndexHeads * kIndexHeadDim == 512, "indexer q width");
static_assert(kFullAttn[3] == 1 && kFullAttn[7] == 1 && kFullAttn[12] == 1 &&
                  kFullAttn[17] == 1 && kFullAttn[22] == 1 &&
                  kFullAttn[27] == 1 && kFullAttn[32] == 1 &&
                  kFullAttn[36] == 1,
              "full attention layer map");
static_assert(kFfn[0] == 1 && kFfn[1] == 1 && kFfn[38] == 1 &&
                  kFfn[39] == 1 && kFfn[2] == 0 && kFfn[3] == 2,
              "ffn layer map");
static_assert(kTopK <= kNumExperts, "top-k exceeds expert count");
static_assert(kHidden % 128 == 0 && kMoeIntermediate % 128 == 0 &&
                  kDenseIntermediate % 128 == 0 && kRoutedLatent % 128 == 0,
              "widths tile by 128");
static_assert(kVocab == kSpecials + 261144, "tekken v15 vocabulary");
static_assert(kTopK == 10, "router top-k");
static_assert(std::string_view(kHybridPattern).size() == kSublayers,
              "hybrid pattern length");

} // namespace frozen
} // namespace mistral_nano
} // namespace lsxcommon

namespace lsxcommon::mistral_nano::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::mistral_nano::frozen
