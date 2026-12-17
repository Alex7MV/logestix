#pragma once

// Verification class of a model (Model Ingestion Protocol).
//
// This header is a LEAF: it carries only the enum and its manifest spelling so
// model passports (including the device-safe ones) can declare their class
// without pulling the host-only SelfCheck report or model headers. The manifest
// field `verification_class` uses the same four spellings; the two live classes
// are `generative_llm` (Paris SelfCheck + FSI/CODE/DET/MCP) and
// `decision_scorer` (DECSelfCheck); the other two are reserved for upcoming
// model families and have no model-side stub.

#include <cstdint>

namespace lsxcommon {

enum class VerificationKind : std::uint8_t {
    kGenerativeLlm = 0,
    kDecisionScorer = 1,
    kMultimodalVlm = 2,
    kEmbeddingReranker = 3,
};

// Manifest spelling (`verification_class` / docs/SELFCHECK_MATRIX.md).
inline constexpr const char *VerificationKindName(VerificationKind kind)
{
    switch (kind) {
    case VerificationKind::kGenerativeLlm: return "generative_llm";
    case VerificationKind::kDecisionScorer: return "decision_scorer";
    case VerificationKind::kMultimodalVlm: return "multimodal_vlm";
    case VerificationKind::kEmbeddingReranker: return "embedding_reranker";
    }
    return "unknown";
}

} // namespace lsxcommon
