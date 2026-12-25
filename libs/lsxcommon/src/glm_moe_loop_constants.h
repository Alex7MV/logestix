#pragma once
#include "lsxcommon/verification_kind.h"

// GLM-5.4 frozen geometry — Model Ingestion Protocol step 3.
// Source: zai-org/GLM-5.4 config.json (text_config), verified against the
// checkpoint's 118,980 tensors. 78 physical text layers execute as
// 26 prelude + 2 x 28 loop + 24 coda = 106 layer applications per token.
namespace lsxcommon::glm_moe_loop {
namespace frozen {

inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;

inline constexpr int kHidden = 6144;
inline constexpr int kLayers = 78;
inline constexpr int kHeads = 64;
inline constexpr int kQkNope = 192;
inline constexpr int kQkRope = 64;
inline constexpr int kQkHeadDim = kQkNope + kQkRope;
inline constexpr int kVHead = 256;
inline constexpr int kQLora = 2048;
inline constexpr int kKvLora = 512;
inline constexpr int kDenseInter = 12288;
inline constexpr int kMoeInter = 2048;
inline constexpr int kExperts = 256;
inline constexpr int kTopK = 8;
inline constexpr int kSharedExperts = 1;
inline constexpr int kFirstDense = 3;
inline constexpr int kMoeLayers = kLayers - kFirstDense;  // 75
inline constexpr int kVocab = 154880;
inline constexpr int kLoopPrelude = 26;
inline constexpr int kLoopLayers = 28;
inline constexpr int kLoopCycles = 2;
inline constexpr int kLoopCoda = 24;
inline constexpr int kLoopSwaWindow = 128;
inline constexpr int kEffectiveLayers =
    kLoopPrelude + kLoopCycles * kLoopLayers + kLoopCoda;  // 106
inline constexpr int kMtpLayer = 78;
inline constexpr int kIndexHeads = 32;
inline constexpr int kIndexHeadDim = 128;
inline constexpr int kIndexTopK = 2048;
inline constexpr float kRmsEps = 1e-5f;
inline constexpr float kRopeTheta = 8000000.0f;
inline constexpr float kRoutedScaling = 2.5f;
inline constexpr int kEos0 = 154820;
inline constexpr int kEos1 = 154827;
inline constexpr int kEos2 = 154829;

inline constexpr bool IsMoeLayer(int l) { return l >= kFirstDense && l < kLayers; }
// [0,1,2,6,10,...,74]: the first three layers and every fourth after that.
inline constexpr bool IsFullIndexerLayer(int l)
{
    return l >= 0 && l < kLayers && (l < 3 || l % 4 == 2);
}
inline constexpr int LoopBank(int physical_layer, int cycle)
{
    return physical_layer + cycle * kLoopLayers;
}
inline constexpr int CodaBank(int physical_layer)
{
    return physical_layer + (kLoopCycles - 1) * kLoopLayers;
}

static_assert(kLoopPrelude + kLoopLayers + kLoopCoda == kLayers,
              "GLM-5.4 loop regions must cover the physical layers");
static_assert(kEffectiveLayers == 106, "GLM-5.4 effective layer count drifted");
static_assert(kQkHeadDim == 256, "GLM-5.4 qk head width drifted");
static_assert(kMoeLayers == 75, "GLM-5.4 MoE layer count drifted");

}  // namespace frozen
}  // namespace lsxcommon::glm_moe_loop
