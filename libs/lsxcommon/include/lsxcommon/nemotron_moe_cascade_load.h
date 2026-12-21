#pragma once

// Nemotron-Labs-Cascade-3-30B-A3B loader seam: the shared NemotronH index
// parser/weight graph, with this sibling's own model-name and frozen-geometry
// gate.

#include <string>

#include "lsxcommon/nemotron_moe_load.h"

namespace lsxcommon::nemotron_cascade {

bool LoadNemotronCascadeIndex(const std::string &model_path,
                             nemotron_moe::NemotronIndex &out,
                             std::string &error);

bool ValidateNemotronCascadeGeometry(
    const nemotron_moe::NemotronIndex &idx, std::string &error);

}  // namespace lsxcommon::nemotron_cascade