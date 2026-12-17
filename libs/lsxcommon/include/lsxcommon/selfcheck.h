#pragma once

// Unified SelfCheck contract (Model Ingestion Protocol).
//
// Every model declares a verification class (`verification_class` in
// models/<org>/<model>.json and IModel::VerificationClass()). One driver,
// RunUnifiedSelfCheck, dispatches on that class — never on model names — and
// returns the same structured SelfCheckReport for every class:
//
//   * generative_llm  : SelfCheckGenerative x3 bit-exact cycles, FNV-1a logits
//                       hash, top-1 token id/text and the Paris verdict.
//   * decision_scorer : DECSelfCheck over a DEC golden (DEC-TEST-01..03),
//                       cases_passed / layout_invariance / permutation_invariance
//                       and confidence calibration (threshold >= 0.95).
//   * reserved kinds  : an explicit SKIP. No model carries an error stub for a
//                       check outside its verification class.
//
// The legacy generative probe (`IModel::SelfCheckGenerative`) is the per-family
// Paris implementation; non-generative models do not implement it or any
// placeholder.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "lsxcommon/verification_kind.h"

namespace lsxcommon {

class IModel;
struct ModelRequest;
namespace dec {
struct DecGolden;
}

enum class SelfCheckStatus : std::uint8_t {
    kPass = 0,
    kFail = 1,
    kSkip = 2,
};

const char *SelfCheckStatusName(SelfCheckStatus status);
bool ParseVerificationKind(std::string_view name, VerificationKind &out);

struct SelfCheckOptions {
    // Bit-exact cycles for generative_llm; floored at 3 by the driver.
    int cycles = 3;
    // decision_scorer: the DEC golden to replay. One of these must be supplied;
    // neither present is a structured SKIP, never a silent pass.
    const dec::DecGolden *dec_golden = nullptr;
    std::string dec_golden_path;
    int dec_stress_runs = 0;
    // Optional expected logits hash (manifest gates.selfcheck.logits_hash).
    std::string expect_hash;
};

// Structured verification result for every model class. `hash` is the 16-hex
// FNV-1a bitwise logits hash of run 0 for generative_llm, or the combined hash
// of the per-case DEC hashes for decision_scorer (`case_hashes` preserves each
// DEC case's own hash).
struct SelfCheckReport {
    VerificationKind kind = VerificationKind::kGenerativeLlm;
    SelfCheckStatus status = SelfCheckStatus::kFail;
    std::string hash;
    int runs = 0;
    bool bit_exact = false;
    // generative_llm metrics
    int32_t top_1 = -1;
    std::string top_1_text;
    bool answer_ok = false;
    // decision_scorer metrics
    int cases_passed = 0;
    int cases_total = 0;
    bool layout_invariance = false;
    bool permutation_invariance = false;
    double min_confidence = 0.0;
    double confidence_threshold = 0.0;
    bool threshold_calibrated = false;
    std::vector<std::string> case_hashes;
    // Human-readable reason when status is fail or skip.
    std::string error;
};

// FNV-1a 64 over the raw float bytes of the final-logits row, rendered as 16
// lower-case hex digits. Empty logits return the empty string.
std::string HashLogitsBits(const std::vector<float> &logits);

// One driver for both live verification classes (and explicit SKIP for the
// reserved ones). Never branches on a concrete model name.
SelfCheckReport RunUnifiedSelfCheck(IModel &model, const ModelRequest &req,
                                    const SelfCheckOptions &opts = {});

} // namespace lsxcommon
