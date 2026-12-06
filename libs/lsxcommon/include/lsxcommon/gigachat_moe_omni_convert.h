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
// header owns what is genuinely Omni-specific: the prefix, the ballast roots, the
// 4x YaRN factor and the passport name.

#include <arrow/status.h>

#include <string>

#include "lsxcommon/gigachat_moe_convert.h"

namespace lsxcommon::gigachat {

// The spec the Omni row converts with: `language_model.` prefix, the four tower
// roots, 4x YaRN factor, and the Omni model name in model.index.json.
GigaChatIngestSpec GigaChatOmniIngestSpec();

// Classifies an Omni checkpoint tensor name:
//   * `language_model.<rest>`            -> the family verdict for `<rest>`
//   * one of the four ballast roots      -> Ballast (+ the root index)
//   * anything else (including an unprefixed reasoning name) -> Unknown, which
//     the converter treats as a hard error
ParsedGigaChatTensor classify_gigachat_omni_tensor(const std::string &name);

arrow::Status ConvertGigaChatOmniModel(const std::string &input_path,
                                       const std::string &output_path);

} // namespace lsxcommon::gigachat
