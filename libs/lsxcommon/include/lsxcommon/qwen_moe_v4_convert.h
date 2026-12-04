#pragma once

// Qwen4-35B-A3B (qwen4_moe_text) conversion entry point. Shares the qwen4
// conversion body with qwen3.8-flash-next: the module graph is identical, so
// what this header adds is the member's frozen gate and its row-space spec.

#include <arrow/api.h>

#include <string>

#include "lsxcommon/qwen_moe_exp_convert.h"

namespace lsxcommon::qwen_moe_v4 {

// Converts a Qwen4-35B-A3B checkpoint (33 BF16 shards + config.json + the
// tokenizer-compat/ BPE files) into the unified artifact layout.
// Format tag: logestix-qwen4moe.
arrow::Status ConvertQwen4MoeModel(const std::string &input_dir,
                                   const std::string &output_root);

// Cross-checks a parsed topology against this model's frozen passport.
// Exposed for the real-config test, which must prove the passport still
// describes the checkpoint on disk. Returns false and fills `why`.
bool CheckFrozenGeometryV4(const qwen_moe_exp::Qwen4ExpTopology &top,
                           std::string &why);

} // namespace lsxcommon::qwen_moe_v4
