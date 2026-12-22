#pragma once

// TOOLSelfCheck — the unified tool-use gate.
//
// Three contract-defined cases exercise the part of an agent harness that
// FSI/CODE/DET/MCP do not: selecting the right tool from a set of similar
// schemas, emitting arguments with the exact JSON types, and closing the
// tool-result loop without calling another tool.
//
// The expected calls are TOOL-contract-defined, not model-defined, so a golden
// is captured tokenizer-only (like MCP): `input_ids` are the source
// checkpoint's own framing of the fixed prompt and tools. The harness itself
// depends only on the neutral IModel surface and never loads weights.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "lsxcommon/model.h"

namespace lsxcommon {
namespace tool {

enum class ToolCaseKind {
    kSchemaDisambiguation,
    kParameterTypeIsolation,
    kToolResultLoop,
};

const char *ToolCaseKindName(ToolCaseKind kind);

struct ToolGoldenCase {
    std::string id;
    ToolCaseKind kind = ToolCaseKind::kSchemaDisambiguation;
    std::vector<int32_t> input_ids;
    int max_new_tokens = 256;
    int runs = 3;                 // determinism repetition count (floored at 3)
    std::string body;             // user turn, needed to build the loop turn
    std::string expected_name;
    std::string expected_arguments_json;
    bool exact_arguments = true;  // TOOL-TEST-03 checks loop closure, not args
    std::string tool_result;      // TOOL-TEST-03 payload returned to the model
    std::string raw;              // diagnostic only
};

struct ToolGolden {
    std::string model_type;
    std::string source;
    std::string runtime;
    std::string system;
    std::vector<ToolSpec> tools;
    std::vector<ToolGoldenCase> cases;
};

struct ToolCaseResult {
    std::string id;
    std::string expected;
    std::string extracted;
    std::string raw;              // first-turn decoded text
    std::string final_raw;        // TOOL-TEST-03 final-turn decoded text
    std::string diff;             // first contract violation, "" on pass
    int runs = 0;
    bool deterministic = false;
    bool passed = false;
    std::string error;
};

struct ToolResult {
    std::vector<ToolCaseResult> cases;
    bool all_passed = false;
    std::string error;
};

bool ParseToolGolden(std::string_view json, ToolGolden &out,
                     std::string *error);
bool LoadToolGoldenFile(const std::string &path, ToolGolden &out,
                        std::string *error);

// Strict JSON comparison. Objects must have exactly the same key set (no
// duplicates, no extras), arrays the same length/order, and scalar types must
// match: an expected integer rejects both a string and a floating-point JSON
// number. `diff` names the first differing path.
bool ValidateToolArguments(std::string_view expected_json,
                           std::string_view actual_json, std::string *diff);

bool ValidateToolCall(const ToolCall &call, std::string_view expected_name,
                      std::string_view expected_arguments_json,
                      std::string *diff);

using ToolDecodeFn = std::function<std::string(const std::vector<int32_t> &)>;

ToolResult RunToolSelfCheck(IModel &model, const ToolGolden &golden,
                           const ToolDecodeFn &decode,
                           int runs_override = 0);
ToolResult RunToolSelfCheck(IModel &model, const ToolGolden &golden);

}  // namespace tool
}  // namespace lsxcommon
