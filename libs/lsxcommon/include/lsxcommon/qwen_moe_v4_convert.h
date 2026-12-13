#pragma once

// Qwen4-35B-A3B (qwen4_moe_text) conversion entry point. Shares the qwen4
// conversion body with qwen3.8-flash-next: the module graph is identical, so
// what this header adds is the member's frozen gate and its row-space spec.

#include <arrow/api.h>

#include <string>

#include "lsxcommon/codec_profile.h"
#include "lsxcommon/qwen_moe_exp_convert.h"

namespace lsxcommon::qwen_moe_v4 {

// Where this release keeps its byte-level BPE (tokenizer.json + chat_template
// .jinja) while the model root carries a `tiktoken.model` reference encoder.
// The converter copies both files from here into the artifact, and lsxforge's
// preflight looks here before the root, so the gate and the converter cannot
// disagree about which file is the tokenizer.
inline constexpr const char *kQwen4TokenizerSubdir = "tokenizer-compat";

// Converts a Qwen4-35B-A3B checkpoint (33 BF16 shards + config.json + the
// tokenizer-compat/ BPE files) into the unified artifact layout.
// Format tag: logestix-qwen4moe.
// `profile` selects the weight encoding: `nvfp4` (the sm_120 artifact) or
// `int8-w8a16` (the only profile GA10x executes). Every other profile is
// refused before a byte is read.
// `stats` (optional) receives the run's measured host-memory shape; see
// ConvertStats.
arrow::Status ConvertQwen4MoeModel(
    const std::string &input_dir, const std::string &output_root,
    CodecProfile profile = CodecProfile::kNvFp4,
    qwen_moe_exp::ConvertStats *stats = nullptr);

// Cross-checks a parsed topology against this model's frozen passport.
// Exposed for the real-config test, which must prove the passport still
// describes the checkpoint on disk. Returns false and fills `why`.
bool CheckFrozenGeometryV4(const qwen_moe_exp::Qwen4ExpTopology &top,
                           std::string &why);

} // namespace lsxcommon::qwen_moe_v4
