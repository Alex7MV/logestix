#pragma once

// Kimi-K2.6 frozen geometry passport (Model Ingestion Protocol step 3).
//
// Source of truth: moonshotai/Kimi-K2.6 config.json (KimiK25ForConditionalGeneration
// over a DeepseekV3-style `kimi_k2` text tower), verified 2026-12-27.
//
// WHAT THIS MODEL IS. The same 61-layer / 7168-wide MLA + MoE tower as
// Kimi-K2.7-Code: 64 attention heads, kv_lora 512, q_lora 1536, qk_nope 128,
// qk_rope 64, v_head 128, 384 routed experts top-8 plus one shared expert,
// layer 0 dense (intermediate 18432), MoE intermediate 2048, vocab 163840,
// YaRN factor 64 over a 4096-token original window, rope theta 50000,
// sigmoid router with e_score_correction_bias, routed scaling 2.827.
//
// It reuses the family converter, loader, expert store, kernels and tool codec
// verbatim; this header holds only this checkpoint's numbers, re-declared
// because the model-independence invariant gives every registered model its
// own namespace and passport (the medgemma/nemotron sibling precedent).
// tests/test_kimi_k26_model.cpp pins these values against the K2.7 sibling.
//
// It is a LEAF (nothing but the standard library) and device-safe.

#include "lsxcommon/verification_kind.h"

namespace lsxcommon {
namespace kimi_k26 {
namespace frozen {

inline constexpr char kModelType[] = "kimi-k2.6";

// Frozen compile-time geometry (config.json text_config).
inline constexpr int kHidden = 7168;
inline constexpr int kNumLayers = 61;
inline constexpr int kNumHeads = 64;
inline constexpr int kKvLoraRank = 512;
inline constexpr int kQLoraRank = 1536;
inline constexpr int kQkNope = 128;
inline constexpr int kQkRope = 64;
inline constexpr int kHeadV = 128;
inline constexpr int kMoeIntermediate = 2048;
inline constexpr int kDenseIntermediate = 18432;
inline constexpr int kNumRouted = 384;
inline constexpr int kNumShared = 1;
inline constexpr int kTopK = 8;
inline constexpr int kVocab = 163840;
inline constexpr int kFirstKDenseReplace = 1;

// Frozen-geometry passport (MODEL INGEST INVARIANT step 3).
static_assert(kHidden == 7168 && kNumLayers == 61 && kNumHeads == 64,
              "Kimi-K2.6 frozen passport drifted");
static_assert(kNumRouted == 384 && kTopK == 8 && kNumShared == 1,
              "Kimi-K2.6 MoE passport drifted");
static_assert(kFirstKDenseReplace == 1 && kVocab == 163840,
              "Kimi-K2.6 topology passport drifted");

// Generation stop/alignment ids from config.json (text_config). The reference
// tokenizer never emits [BOS] (verified against tokenization_kimi.py), so the
// conversion passes bos=-1.
inline constexpr int kEosTokenId = 163586;   // <|im_end|>
inline constexpr int kPadTokenId = 163839;   // [PAD]

// Numeric knobs.
inline constexpr float kRoutedScalingFactor = 2.827f;
inline constexpr float kRmsEps = 1e-5f;
inline constexpr float kRopeTheta = 50000.0f;
inline constexpr float kYarnFactor = 64.0f;
inline constexpr int kYarnOriginalMaxPos = 4096;

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;

} // namespace frozen
} // namespace kimi_k26
} // namespace lsxcommon
