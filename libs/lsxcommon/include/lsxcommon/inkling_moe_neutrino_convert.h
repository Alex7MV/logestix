#pragma once

// Neutrino-2 converter (Model Ingestion Protocol stages 1-2).
// Fermion Research's QAD release of the looped Inkling-2-Mini architecture:
// same frozen geometry as inkling-2-mini, its own card name/template, and a
// decoded BF16 source tree (dense + routed experts) used to build the GA10x
// int8-w8a16 profile.
#include <arrow/api.h>

#include <string>

#include "lsxcommon/codec_profile.h"
#include "lsxcommon/inkling_moe_loop_convert.h"

namespace lsxcommon::inkling {

// Neutrino-2's own conversion contract: own card name, own passport values,
// identical looped geometry by measurement.
InklingLoopConvertSpec NeutrinoConvertSpec();

// Converts the decoded Neutrino-2 checkpoint into the logestix-neutrino-2
// int8-w8a16 layout under <output_root>.
arrow::Status ConvertNeutrinoModel(const std::string &input_dir,
                                   const std::string &output_root,
                                   CodecProfile profile);

}  // namespace lsxcommon::inkling
