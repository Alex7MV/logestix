// GigaChat3.5-Omni-432B-A28B converter entry point (Model Ingestion Protocol
// stage 1/2). Nothing about the conversion differs from the text-tower sibling:
// this file exists so the shared core never has to know which member it is
// converting. Every member-specific value arrives in the GigaChatIngestSpec.
#include "lsxcommon/gigachat_moe_omni_convert.h"

#include <array>

namespace lsxcommon::gigachat {

namespace {

// The four tower roots, in ballast_root order. Exact-prefix match only.
constexpr std::array<const char *, 4> kBallastRoots = {
    "vision_tower.", "audio_tower.", "vision_projector.", "audio_projector."};

} // namespace

GigaChatIngestSpec GigaChatOmniIngestSpec()
{
    GigaChatIngestSpec spec;
    spec.name_prefix = "language_model.";
    spec.model_name = "GigaChat3.5-Omni-432B-A28B";
    spec.ballast_roots.assign(kBallastRoots.begin(), kBallastRoots.end());
    // config.text_config.rope_scaling.factor == 4.0. The Reasoning checkpoint of
    // this same tower uses 8.0, so this is NOT a value to inherit.
    spec.yarn_factor = 4.0;
    return spec;
}

ParsedGigaChatTensor classify_gigachat_omni_tensor(const std::string &name)
{
    return classify_gigachat_tensor_with_spec(name, GigaChatOmniIngestSpec());
}

arrow::Status ConvertGigaChatOmniModel(const std::string &input_path,
                                       const std::string &output_path)
{
    return ConvertGigaChatModelWithSpec(input_path, output_path,
                                        GigaChatOmniIngestSpec());
}

} // namespace lsxcommon::gigachat
