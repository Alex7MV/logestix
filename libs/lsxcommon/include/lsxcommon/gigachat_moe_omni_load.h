#pragma once

// Loader-stage passport for GigaChat3.5-Omni-432B-A28B. Parses
// <model_path>/model.index.json through the family loader and validates it
// against the compile-time frozen geometry (src/gigachat_moe_omni_constants.h)
// before any weight is touched — plus the one field this member does not share
// with its sibling: the 4x YaRN factor the conversion wrote.
#include <string>

#include "lsxcommon/gigachat_moe_load.h"

namespace lsxcommon::gigachat_omni {

// True when `idx` matches the Omni passport. The YaRN factor is checked
// separately because a tree converted by the Reasoning pipeline carries either
// 0.0 (no key) or 8.0, and either one means the rope tables this model would
// build are not the ones the checkpoint trained with. The error message always
// contains the word "yarn" so a red gate names its own cause.
bool ValidateOmniGeometryAgainst(const gigachat::GigaChatIndex &idx,
                                 std::string &error);

} // namespace lsxcommon::gigachat_omni
