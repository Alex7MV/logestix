#pragma once
#include "lsxcommon/verification_kind.h"

// Frozen Nibbling geometry (compile-time passport).
// Source of truth: /mnt/fast_storage/lsx_model/baselabs/nibbling
// (config.json + hf_quant_config.json + safetensors headers, audited
// 2026-12-26). Nibbling is a post-train of Inkling-2-Small: the text tower
// geometry and semantics are identical, but the full-attention log-scaling
// floor is 8192 (Small: 128000) and the source stores routed experts
// per-expert (`experts.<e>.w1/w2/w3`) rather than as fused w13/w2 slabs.
//
// Text tower: 48 MoE decoder layers, hidden 4608, 48 query heads / 8 kv heads
// at head_dim 128, no RoPE. 40 sliding-window layers (1024) and 8 full-attention
// layers at {5,11,17,23,29,35,41,47}; a learned relative-position bank of
// d_rel 16 over 1024 backward distances replaces RoPE. The full layers
// log-scale q and the relative states from position 8192.
//
// AttnRes depth mixing: every layer's attention input (layers > 0) and MLP
// input is a single-head scaled-dot-product mixture over a stack of block
// prefix sums; block 6, and a boundary (layer%6==0) appends the incoming
// hidden state instead of keeping a local residual. Full layers ask for
// three mixtures; sliding layers and every MLP input ask for one.
//
// MoE: 384 routed experts, top-8, no shared experts, sigmoid scoring with a
// selection-only FP32 correction bias, weights renormalised to 1 then scaled
// by 8.0. Experts are softcapped SwiGLU accumulated in FP32.
//
// Source precision: layers 0..39 store per-expert NVFP4 (E2M1 nibbles +
// per-16 E4M3 scales + per-expert global scale amax/2688; w3 shares w1's
// amax), layers 40..47 store per-expert MXFP8 (E4M3 + ue8m0 per 32). The
// Nibbling artifact converts every routed expert to NVFP4. Dense resident
// projections are NVFP4 base + a second NVFP4 residual plane; norms, biases,
// router, relative bank, clip scales, conv taps, AttnRes queries, embeddings
// and the LM head stay in their source precision. Vision and MTP are stripped.

#include <array>

namespace lsxcommon::inkling::nibbling {
namespace frozen {

inline constexpr char kModelType[] = "nibbling";
inline constexpr char kFormatTag[] = "logestix-nibbling-nvfp4";
inline constexpr char kSourceModelType[] = "inkling2_mm_model";
// tiktoken BPE (same tokenizer files as Inkling-2-Small).
inline constexpr int kTokenizerKind = 2;

// ── text tower ────────────────────────────────────────────────────────────
inline constexpr int kHidden = 4608;
inline constexpr int kLayers = 48;
inline constexpr int kHeads = 48;
inline constexpr int kKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kGqaGroups = kHeads / kKvHeads;
inline constexpr double kRmsNormEps = 1e-6;
inline constexpr double kAttnScaleDenom = 128.0;  // head_dim**-0.5
inline constexpr int kConvKernel = 4;

// ── hybrid attention tables (0-based) ─────────────────────────────────────
inline constexpr int kFullLayerCount = 8;
inline constexpr int kSlidingLayerCount = kLayers - kFullLayerCount;
inline constexpr std::array<int, kFullLayerCount> kFullLayers = {
    5, 11, 17, 23, 29, 35, 41, 47};
inline constexpr int kSlidingWindow = 1024;
inline constexpr int kRelExtent = 1024;
inline constexpr int kDRel = 16;
inline constexpr double kQkL2Clip = 22.627416997969522;  // 16*sqrt(2)
inline constexpr double kRelL2Clip = 8.0;
inline constexpr int kLogScaleFloor = 8192;
inline constexpr double kLogScaleAlpha = 0.1;

constexpr bool IsFullLayer(int layer)
{
    for (int l : kFullLayers)
        if (l == layer) return true;
    return false;
}

constexpr bool IsSlidingLayer(int layer) { return !IsFullLayer(layer); }

// ── AttnRes depth mixer ───────────────────────────────────────────────────
inline constexpr int kAttnResBlock = 6;
inline constexpr int kAttnResBlocks = kLayers / kAttnResBlock;  // 8
inline constexpr int kAttnResMaxSources = kAttnResBlocks + 1;
inline constexpr int kFullLayerMixQueries = 3;
inline constexpr int kSingleMixQueries = 1;

constexpr bool IsBlockBoundary(int layer) { return layer % kAttnResBlock == 0; }

// ── routed MoE ────────────────────────────────────────────────────────────
inline constexpr int kExperts = 384;
inline constexpr int kTopK = 8;
inline constexpr int kMoeIntermediate = 2304;
inline constexpr int kSharedExperts = 0;
inline constexpr double kRouteScale = 8.0;
inline constexpr double kMlpGateSoftcap = 4.0;
inline constexpr double kMlpUpSoftcap = 25.0;
inline constexpr double kFinalLogitSoftcap = 30.0;
inline constexpr int kExpertGateUpRows = 2 * kMoeIntermediate;

// ── source quantization (the artifact itself is all-NVFP4 experts) ────────
inline constexpr int kQuantBlock = 16;
inline constexpr double kOuterScaleDenominator = 2688.0;  // 6 * 448
inline constexpr int kNovfp4ExpertLayerCount = 40;
inline constexpr int kMxfp8ExpertLayerCount = kLayers - kNovfp4ExpertLayerCount;
inline constexpr int kMxfp8Block = 32;

constexpr bool ExpertIsNovfp4(int layer) { return layer < kNovfp4ExpertLayerCount; }

// ── vocabulary / special ids ──────────────────────────────────────────────
inline constexpr int kVocab = 201024;
inline constexpr int kBaseVocab = 200058;
inline constexpr int kAddedTokenBase = 199998;
inline constexpr int kBosId = -1;
inline constexpr int kEosId = 200006;       // <|content_model_end_sampling|>
inline constexpr int kStopIdAlt = 199999;   // <|endoftext|>
inline constexpr int kPadId = -1;

// ── chat / tool markers (Nibbling chat_template.jinja) ────────────────────
inline constexpr int kMarkerUnused = 199998;
inline constexpr int kMarkerUser = 200000;
inline constexpr int kMarkerModel = 200001;
inline constexpr int kMarkerSystem = 200002;
inline constexpr int kMarkerTool = 200003;
inline constexpr int kMarkerText = 200004;
inline constexpr int kMarkerImage = 200005;
inline constexpr int kMarkerEndSampling = 200006;
inline constexpr int kMarkerThinking = 200008;
inline constexpr int kMarkerEndMessage = 200010;
inline constexpr int kMarkerToolError = 200022;
inline constexpr int kMarkerXml = 200024;
inline constexpr int kMarkerBeginOfText = 200028;
inline constexpr int kMarkerInvokeJson = 200049;
inline constexpr int kMarkerInvokeText = 200057;
inline constexpr int kImagePlaceholder = 200054;

// ── frozen-geometry invariant checks ──────────────────────────────────────
static_assert(kHidden == 4608, "Nibbling has hidden 4608");
static_assert(kLayers == 48, "Nibbling has 48 decoder layers");
static_assert(kHeads * kHeadDim == 6144, "query projection width");
static_assert(kKvHeads * kHeadDim == 1024, "key/value projection width");
static_assert(kGqaGroups == 6, "one kv head serves six query heads");
static_assert(kFullLayerCount + kSlidingLayerCount == kLayers,
              "the hybrid tables must partition the stack");
static_assert(kFullLayers.back() == kLayers - 1,
              "the final layer is full attention");
static_assert(kAttnResBlock * kAttnResBlocks == kLayers,
              "AttnRes blocks must tile the stack");
static_assert(kSlidingWindow == kRelExtent,
              "sliding layers gather the relative bias over the window");
static_assert(kTopK > 0 && kTopK <= kExperts, "bad top-k");
static_assert(kMoeIntermediate * 2 == kExpertGateUpRows,
              "gate/up concat width");
static_assert(kNovfp4ExpertLayerCount + kMxfp8ExpertLayerCount == kLayers,
              "the source codec tables must cover every layer");
static_assert(kBaseVocab + 1024 >= kVocab, "padded vocabulary sanity");
static_assert(kBosId < 0 && kPadId < 0,
              "the checkpoint carries neither a BOS nor a pad id");
static_assert(kMarkerUser == 200000 && kMarkerInvokeText == 200057,
              "marker ids come from the checkpoint added_tokens band");
static_assert(kEosId == kMarkerEndSampling,
              "the configured eos is the end-of-sampling marker");
static_assert(kStopIdAlt == 199999, "<|endoftext|> id from added_tokens");
static_assert(sizeof(float) == 4, "FP32 assumptions");

}  // namespace frozen
}  // namespace lsxcommon::inkling::nibbling

namespace lsxcommon::inkling::nibbling {
namespace frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
}  // namespace frozen
}  // namespace lsxcommon::inkling::nibbling