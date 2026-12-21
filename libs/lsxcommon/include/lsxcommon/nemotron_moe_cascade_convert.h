#pragma once

// Nemotron-Labs-Cascade-3-30B-A3B converter entry point (BF16 source ->
// NVFP4). The shared NemotronH pipeline does the work; this wrapper pins the
// sibling's own model name, tokenizer post-processor and stop set.

#include <arrow/api.h>
#include <string>

namespace lsxcommon::nemotron_cascade {

arrow::Status ConvertNemotronCascadeModel(const std::string &input_dir,
                                         const std::string &output_root);

}  // namespace lsxcommon::nemotron_cascade