#pragma once

// GigaChat3.5-Omni-432B-A28B `IModel` (kType "gigachat3.5-432b-a28b-omni").
//
// The text tower of an omni-modal checkpoint: the GigaChat3.5 hybrid architecture
// (MLA at layers 3..39 step 4, GatedDeltaNet elsewhere, 256 routed experts top-8,
// ZeroCenteredGatedNorm) with a 4x YaRN factor and 131072 positions.
//
// The decode body is the family's (GigaChat35Model::Load/Infer/SelfCheck and the
// chatml-v5 GCML tool bridge); this class supplies its passport and its variant
// knobs, so there is exactly one copy of the loop. The frozen geometry lives in
// src/gigachat_moe_omni_constants.h and Load refuses a converted tree whose
// declared YaRN factor is not this checkpoint's.
#include <string>

#include "lsxcommon/gigachat_moe_model.h"

namespace lsxcommon {

class GigaChat35OmniModel final : public GigaChat35Model {
public:
    static const std::string kType;  // "gigachat3.5-432b-a28b-omni"

    explicit GigaChat35OmniModel(ModelInitConfig cfg);
    ~GigaChat35OmniModel() override = default;

    const std::string &Type() const override { return kType; }

    // Test/diagnostics: the dims the pipeline was built with, so a test can prove
    // the YaRN factor reached the rope tables rather than the family default.
    const gigachat::GcPipelineDims &PipelineDimsForTest() const
    {
        return dims_for_test_;
    }

protected:
    bool ValidateMemberGeometry(const gigachat::GigaChatIndex &idx,
                                std::string &error) const override;
    void ApplyMemberPipelineDims(gigachat::GcPipelineDims &dims) const override;

private:
    // Captured by ApplyMemberPipelineDims (the last step of dim construction), so
    // a test reads the dims the pipeline was actually built with.
    mutable gigachat::GcPipelineDims dims_for_test_;
};

} // namespace lsxcommon
