#pragma once

// DECSelfCheck — decision-model determinism, injection-resistance and routing
// gate (separate from SelfCheck/FSI/CODE/DET/MCP; Model Ingestion Protocol
// stage 8 for decision models).
//
// A decision model answers a request in one bidirectional pass and returns an
// answer object over option probabilities. DECSelfCheck replays a fixed prompt
// set captured from the source model and requires, per case:
//   * bit-identical logits across >= 3 independent runs (logits_hash),
//   * the expected verdict (noul true/false, choice option, score level),
//   * the golden's confidence threshold (>= min_confidence, e.g. 0.95),
//   * source-codec confidence and every option probability within
//     max_source_delta (the values captured from the original checkpoint),
//   * forbidden-option probability bounds (e.g. score level 2 strictly NOT),
//   * permutation invariance: reversed option order and rotated question order,
//   * layout invariance: state_sees_own_question vs shared layouts.
//
// The harness is model-neutral: it calls IModel::RunDecision and never loads
// weights itself. FastMathMode::kOff is the caller's (gate driver's) contract.

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "lsxcommon/model.h"

namespace lsxcommon {
namespace dec {

struct DecGoldenCase {
    std::string id;
    std::string kind;       // "noul" | "choice" | "score"
    std::string question;   // target question name in `request`
    std::string request_json;  // canonical request JSON (state + questions)
    std::string layout = "state_sees_own_question";
    int stress_runs = 3;
    std::string expected;   // "true"/"false", option key, or level index
    double min_confidence = 0.0;
    std::vector<std::string> forbid_options;
    double max_forbid_probability = 0.01;
    bool check_option_order_swap = false;
    bool check_question_order_rotation = false;
    std::vector<std::string> layouts;   // extra layouts to verify the verdict
    std::string expected_logits_hash;   // optional pinned 16-hex hash
    // Source-codec values captured by tools/dec_capture.py. When present they
    // are part of the contract: a codec that changes the answer distribution
    // (e.g. an over-aggressive NVFP4 quantization) must not pass on the verdict
    // alone. `max_source_delta` is the absolute tolerance for confidence and
    // every source probability; 0 means exact.
    double source_confidence = -1.0;
    std::map<std::string, double> source_probabilities;
    double max_source_delta = 0.0;
    std::string raw;                    // source capture diagnostic
};

struct DecGolden {
    std::string model_type;
    std::vector<DecGoldenCase> cases;
};

struct DecCaseResult {
    std::string id;
    std::string expected;
    std::string extracted;
    double confidence = 0.0;
    std::string logits_hash;
    int runs = 0;
    bool deterministic = false;
    bool verdict_ok = false;
    bool permutation_ok = true;
    bool layout_ok = true;
    bool rotation_ok = true;
    bool source_ok = true;
    double source_delta = 0.0;
    bool passed = false;
    std::string error;
    std::string detail;
    std::string raw;   // canonical-run answers JSON (diagnostic)
};

struct DecResult {
    std::vector<DecCaseResult> cases;
    bool all_passed = false;
    std::string error;
};

bool ParseDecGolden(std::string_view json, DecGolden &out,
                    std::string *error);
bool LoadDecGoldenFile(const std::string &path, DecGolden &out,
                       std::string *error);

// Replay `golden` against `model` at the caller's FastMathMode scope. The
// caller must have opened FastMathMode::kOff around the call (the gate driver
// loads the model with kOff); the harness itself never changes routing.
DecResult RunDecSelfCheck(IModel &model, const DecGolden &golden,
                          int stress_runs_override = 0);

}  // namespace dec
}  // namespace lsxcommon
