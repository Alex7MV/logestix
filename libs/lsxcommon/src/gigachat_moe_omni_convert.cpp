// GigaChat3.5-Omni-432B-A28B converter entry point (Model Ingestion Protocol
// stage 1/2). Nothing about the conversion differs from the text-tower sibling:
// this file exists so the shared core never has to know which member it is
// converting. Every member-specific value arrives in the GigaChatIngestSpec.
#include "lsxcommon/gigachat_moe_omni_convert.h"

#include <array>
#include <string_view>

namespace lsxcommon::gigachat {

namespace {

// The four tower roots, in ballast_root order. Exact-prefix match only.
constexpr std::array<const char *, kOmniBallastRoots> kBallastRoots = {
    "vision_tower.", "audio_tower.", "vision_projector.", "audio_projector."};

constexpr std::string_view kTextPrefix = "language_model.";

} // namespace

const char *const *OmniBallastRoots() { return kBallastRoots.data(); }

ParsedGigaChatTensor classify_gigachat_omni_tensor(const std::string &name)
{
    const std::string_view n(name);
    for (int i = 0; i < kOmniBallastRoots; ++i)
    {
        const std::string_view root(kBallastRoots[static_cast<size_t>(i)]);
        if (n.size() >= root.size() && n.compare(0, root.size(), root) == 0)
        {
            ParsedGigaChatTensor out;
            out.kind = GigaChatTensorKind::Ballast;
            out.ballast_root = i;
            return out;
        }
    }
    if (n.size() > kTextPrefix.size() &&
        n.compare(0, kTextPrefix.size(), kTextPrefix) == 0)
        return classify_gigachat_tensor(std::string(n.substr(kTextPrefix.size())));
    // Deliberately Unknown: an unprefixed name means the caller pointed the omni
    // pipeline at the Reasoning checkpoint, and converting that would produce a
    // tree with no weights and no error.
    return ParsedGigaChatTensor{};
}

GigaChatIngestSpec GigaChatOmniIngestSpec()
{
    GigaChatIngestSpec spec;
    spec.name_prefix = "language_model.";
    spec.model_name = "GigaChat3.5-Omni-432B-A28B";
    spec.ballast_roots.assign(kBallastRoots.begin(), kBallastRoots.end());
    // config.text_config.rope_scaling.factor == 4.0. The Reasoning checkpoint of
    // the same tower uses 8.0, so this is NOT a value to inherit.
    spec.yarn_factor = 4.0;
    return spec;
}

arrow::Status ConvertGigaChatOmniModel(const std::string &input_path,
                                       const std::string &output_path)
{
    return ConvertGigaChatModelWithSpec(input_path, output_path,
                                        GigaChatOmniIngestSpec());
}

} // namespace lsxcommon::gigachat
