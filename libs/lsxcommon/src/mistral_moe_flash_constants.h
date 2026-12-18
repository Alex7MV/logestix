// Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview frozen geometry passport
// (Model Ingestion Protocol stage 3). Leaf header: never includes another
// model's passport. Every number is compile-time; the converter and the loader
// cross-check the parsed source against this block (a mismatch must fail).
// Tests relax it only through LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY.
//
// Source of truth:
//   <source root>/mistralai/NemoChonk-Flash-422B-A24B-Preview/params.json
//   .../consolidated.safetensors.index.json (77432 tensors, 258.3 GB)
//   reference: mistral/Mistral5-NemoChonk-Preview (vllm/models/mistral/
//   mistral_large5/nvidia/*) + mistral-common 1.13.0 tekken v15.
//
// Architecture (Mistral 5 Flash, NemoChonk 422B-A24B):
//   * 52 decoder blocks laid out by hybrid_layer_pattern over 92 sublayers:
//     40 Gated DeltaProduct (GDP) linear attention blocks + 12 no-position-
//     encoding DSA sparse MQA blocks (32 heads, 1 KV head, head_dim 256,
//     indexer 8x128 top-2048, FP8 indexer and FP8 KV cache).
//   * 3-stream wide residual (write = 2*sigmoid(write_logit),
//     retention = 1 - 0.1*sigmoid(-retention_logit), read = sigmoid(read_logit)).
//   * 36 sparse latent shortcut MoE blocks (512 routed experts top-10,
//     latent width 1536, intermediate 7168, shared expert width 7168,
//     clamped squared ReLU with tanh clamp scale 16, sigmoid router with a
//     LOGIT-space load-balancing bias and routed_scale 3.16), 4 dense FFN
//     blocks (intermediate 22528, clamped squared ReLU) and 12 no-FFN blocks.
//   * GDP decay: log_decay = max(-exp(A_log)*softplus(decay+dt_bias), -20.0).
//   * Routed experts are MXFP4 in the source (E2M1 nibbles + E8M0 per 32);
//     the nvfp4 profile repacks/re-quantizes them to per-16 E4M3 NVFP4.
//   * Vision tower and MTP head are stripped ballast.
#pragma once
#include "lsxcommon/verification_kind.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace lsxcommon {
namespace mistral_flash {
namespace frozen {

inline constexpr const char *kType = "mistral-5-flash-422b";
inline constexpr const char *kFormat = "logestix-mistral5-flash-nvfp4";
inline constexpr const char *kModelName = "NemoChonk-Flash-422B-A24B-Preview";
inline constexpr const char *kHybridPattern =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*"
    "EMEMEM*EMEMEM*EMEM-M-";

// ── Backbone ────────────────────────────────────────────────────────────────
inline constexpr int   kHidden          = 5632;
inline constexpr int   kSublayers       = 92;
inline constexpr int   kLayers          = 52;
inline constexpr int   kVocab           = 262144;
inline constexpr int   kSpecials        = 1000;
inline constexpr float kRmsEps          = 1e-5f;
inline constexpr int   kResidualStreams = 3;
inline constexpr float kMaxForget       = 0.1f;
inline constexpr float kActClampScale   = 16.0f;

// Per-block mixer: 1 = full (sparse) attention, 0 = GDP linear attention.
inline constexpr std::array<std::uint8_t, kLayers> kFullAttn = {
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
    0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
    1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0};

// Per-block FFN: 0 = none, 1 = dense MLP, 2 = latent shortcut MoE.
inline constexpr std::array<std::uint8_t, kLayers> kFfn = {
    1, 1, 0, 2, 2, 2, 0, 2, 2, 2,
    0, 2, 2, 2, 0, 2, 2, 2, 0, 2,
    2, 2, 0, 2, 2, 2, 0, 2, 2, 2,
    2, 0, 2, 2, 2, 0, 2, 2, 2, 0,
    2, 2, 2, 0, 2, 2, 2, 0, 2, 2,
    1, 1};

// Every full-attention layer runs the DSA indexer (dsa.sharing = "full" at
// every '*' sublayer).
inline constexpr std::array<std::uint8_t, kLayers> kIndexerLayer = {
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
    0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
    1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0};

inline constexpr int kGdpLayers   = 40;
inline constexpr int kFullLayers  = 12;
inline constexpr int kMoeLayers   = 36;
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
inline constexpr int   kGdpHeads       = 40;
inline constexpr int   kGdpKHeadDim    = 128;
inline constexpr int   kGdpVHeadDim    = 64;
inline constexpr int   kGdpHouseholder = 3;
inline constexpr int   kConvKernel     = 4;
inline constexpr int   kGdpQDim        = kGdpHeads * kGdpKHeadDim;                 // 5120
inline constexpr int   kGdpKDim        = kGdpHeads * kGdpHouseholder * kGdpKHeadDim; // 15360
inline constexpr int   kGdpVDim        = kGdpHeads * kGdpHouseholder * kGdpVHeadDim; // 7680
inline constexpr int   kGdpOutDim      = kGdpHeads * kGdpVHeadDim;                 // 2560
inline constexpr int   kGdpConvDim     = kGdpQDim + kGdpKDim + kGdpVDim;          // 28160
inline constexpr float kGdpScale       = 0.08838834764831845f;  // 1/sqrt(128)
inline constexpr float kGdpNormEps     = 1e-6f;                 // FLA L2 norm eps
// gdp.decay.lower_bound: log_decay is clamped from below at -20.0.
inline constexpr float kGdpDecayLowerBound = -20.0f;

// ── Full attention (DSA sparse MQA, NoPE) ──────────────────────────────────
inline constexpr int   kFullHeads     = 32;
inline constexpr int   kFullKvHeads   = 1;
inline constexpr int   kFullHeadDim   = 256;
inline constexpr int   kFullQSize     = kFullHeads * kFullHeadDim;  // 8192
inline constexpr int   kFullKvSize    = kFullKvHeads * kFullHeadDim; // 256
inline constexpr int   kFullOSize     = kFullHeads * kFullHeadDim;  // 8192
inline constexpr float kFullAttnScale = 0.0625f;                    // 1/sqrt(256)
inline constexpr int   kIndexHeads    = 8;
inline constexpr int   kIndexHeadDim  = 128;
inline constexpr int   kIndexTopk     = 2048;
inline constexpr float kIndexNormEps  = 1e-6f;
// weights_proj output is scaled by head_dim^-0.5 * n_heads^-0.5.
inline constexpr float kIndexWeightScale = 0.03125f;  // 1/sqrt(128*8)
inline constexpr float kFp8Max            = 448.0f;
inline constexpr float kFp8AmaxFloor      = 1e-10f;

// ── MoE / FFN ───────────────────────────────────────────────────────────────
inline constexpr int   kRoutedLatent    = 1536;
inline constexpr int   kMoeIntermediate = 7168;
inline constexpr int   kDenseIntermediate = 22528;
inline constexpr int   kSharedIntermediate = kMoeIntermediate;
inline constexpr int   kNumExperts      = 512;
inline constexpr int   kTopK            = 10;
inline constexpr int   kSharedExperts   = 1;
inline constexpr float kRoutedScale     = 3.16f;
// moe.router_bias_space = "logit": top-k keys are logit + bias, while the
// selected weights are sigmoid(logit) renormalized and scaled by routed_scale.
inline constexpr int   kRouterBiasLogit = 1;
inline constexpr const char *kRouterBiasSpace = "logit";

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
static_assert(kHidden == 5632, "hidden size");
static_assert(kLayers == 52, "decoder blocks");
static_assert(kSublayers == 92, "sublayers");
static_assert(kGdpLayers + kFullLayers == kLayers, "hybrid layer split");
static_assert(kDenseLayers == 4, "dense blocks");
static_assert(kMoeLayers == 36, "moe blocks");
static_assert(kMoeLayers + kDenseLayers + 12 == kLayers, "ffn block split");
static_assert(kGdpQDim == 5120 && kGdpKDim == 15360 && kGdpVDim == 7680 &&
                  kGdpOutDim == 2560,
              "GDP projection widths");
static_assert(kGdpConvDim == 28160, "GDP conv width");
static_assert(kFullQSize == 8192 && kFullKvSize == 256 && kFullOSize == 8192,
              "full attention widths");
static_assert(kIndexHeads * kIndexHeadDim == 1024, "indexer q width");
static_assert(kFullAttn[3] == 1 && kFullAttn[7] == 1 && kFullAttn[11] == 1 &&
                  kFullAttn[15] == 1 && kFullAttn[19] == 1 &&
                  kFullAttn[23] == 1 && kFullAttn[27] == 1 &&
                  kFullAttn[32] == 1 && kFullAttn[36] == 1 &&
                  kFullAttn[40] == 1 && kFullAttn[44] == 1 &&
                  kFullAttn[48] == 1,
              "full attention layer map");
static_assert(kFfn[0] == 1 && kFfn[1] == 1 && kFfn[50] == 1 &&
                  kFfn[51] == 1 && kFfn[2] == 0 && kFfn[3] == 2,
              "ffn layer map");
static_assert(kTopK <= kNumExperts, "top-k exceeds expert count");
static_assert(kHidden % 128 == 0 && kMoeIntermediate % 128 == 0 &&
                  kDenseIntermediate % 128 == 0 && kRoutedLatent % 128 == 0,
              "widths tile by 128");
static_assert(kVocab == kSpecials + 261144, "tekken v15 vocabulary");
static_assert(kTopK == 10, "router top-k");
static_assert(kRouterBiasLogit == 1, "logit-space router bias");
static_assert(kGdpDecayLowerBound == -20.0f, "GDP decay lower bound");
static_assert(kIndexWeightScale * kIndexWeightScale ==
                  (1.0f / 128.0f) * (1.0f / 8.0f),
              "indexer weight scale");
static_assert(std::string_view(kHybridPattern).size() == kSublayers,
              "hybrid pattern length");

} // namespace frozen
} // namespace mistral_flash
} // namespace lsxcommon

namespace lsxcommon::mistral_flash::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::mistral_flash::frozen
