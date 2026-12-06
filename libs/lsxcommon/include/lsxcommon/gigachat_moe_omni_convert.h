#pragma once

// GigaChat3.5-Omni-432B-A28B converter (Model Ingestion Protocol stage 1).
//
// The checkpoint is `GigaChat35OmniForConditionalGeneration`: the GigaChat3.5
// text tower (the SAME architecture as GigaChat3.5-432B-A28B-Reasoning) under a
// `language_model.` prefix, plus an InternViT vision tower, a GigaAM audio tower
// and two projectors. This engine has no image/audio input surface, so the text
// tower is ingested and the towers are counted as ballast (stage 0.4) — the
// Cosmos3-Edge precedent.
//
// The conversion itself is the family core (`ConvertGigaChatModelWithSpec`); this
// header owns what is genuinely Omni-specific: the prefix, the ballast roots and
// the 4x YaRN factor.

#include <arrow/status.h>

#include <string>

#include "lsxcommon/gigachat_moe_convert.h"

namespace lsxcommon::gigachat {

// Number of ballast roots the classifier can report (see ballast_root).
inline constexpr int kOmniBallastRoots = 4;

// The ballast root table, in `ParsedGigaChatTensor::ballast_root` order. Exact
// prefixes: a name that merely contains one is NOT ballast.
const char *const *OmniBallastRoots();

// Classifies an Omni checkpoint tensor name.
//   * `language_model.<rest>` -> the family classifier's verdict for `<rest>`
//   * one of the four ballast prefixes -> Ballast with the root index
//   * anything else -> Unknown, which the converter treats as a hard error
ParsedGigaChatTensor classify_gigachat_omni_tensor(const std::string &name);

// The spec the Omni row converts with: `language_model.` prefix, four ballast
// roots, 4x YaRN factor, and the Omni model name in model.index.json.
GigaChatIngestSpec GigaChatOmniIngestSpec();

arrow::Status ConvertGigaChatOmniModel(const std::string &input_path,
                                       const std::string &output_path);

} // namespace lsxcommon::gigachat
