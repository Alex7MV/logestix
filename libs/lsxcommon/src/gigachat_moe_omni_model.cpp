// GigaChat3.5-Omni-432B-A28B `IModel` (Model Ingestion Protocol stage 3/5).
//
// What is local to this member is its passport and the variant knobs that are NOT
// the sibling's. Everything mechanical — Load's weight graph, the decode loop, the
// expert cache, the governor leases, the chatml-v5 GCML tool bridge — is the
// family's, which is why this TU is short: a second copy of that loop is a second
// place for the model to drift.
#include "lsxcommon/gigachat_moe_omni_model.h"

#include "gigachat_moe_omni_constants.h"
#include "lsxcommon/gigachat_moe_omni_load.h"

#include <absl/strings/str_format.h>

namespace lsxcommon {

const std::string GigaChat35OmniModel::kType = gigachat_omni::frozen::kType;

GigaChat35OmniModel::GigaChat35OmniModel(ModelInitConfig cfg)
    : GigaChat35Model(std::move(cfg))
{
}

bool GigaChat35OmniModel::ValidateMemberGeometry(
    const gigachat::GigaChatIndex &idx, std::string &error) const
{
    return gigachat_omni::ValidateOmniGeometryAgainst(idx, error);
}

void GigaChat35OmniModel::ApplyMemberPipelineDims(
    gigachat::GcPipelineDims &d) const
{
    using namespace gigachat_omni::frozen;

    // The one value that is not the sibling's. GcPipelineDims' defaults are
    // GigaChat3.5-Reasoning's 8x tables, so leaving this unset would build the
    // wrong rope for every position beyond the trained window — without an error.
    d.yarn.theta = kRopeTheta;
    d.yarn.factor = kYarnFactor;   // 4.0
    d.yarn.orig = kYarnOrig;
    d.yarn.beta_fast = kYarnBetaFast;
    d.yarn.beta_slow = kYarnBetaSlow;

    // Explicitly the 3.5 contour, not GigaChat4's: the omni tower keeps the
    // zero-centred gated norm (offset 1+w, gate from the normalized row), the
    // plain-scale GDN output gate at 2.0, no logit soft cap and no DSA indexer.
    d.norm_w_offset = 1.0f;
    d.norm_gate_from_scaled = false;
    d.gdn_w_offset = 1.0f;
    d.gdn_sigmoid_gate_scale = kLinearSigmoidGateScale;
    d.logit_softcap = 0.0f;
    d.attn_scale = 0.0f;   // 0 => the pipeline derives the 3.5 YaRN value
    d.index_heads = 0;
    d.index_head_dim = 0;
    d.index_topk = 0;
    d.index_rope = 0;

    // G11 re-measurement on the 80-thread pool (same Release binary, canonical
    // 2048-token protocol): automatic host split 11.6 t/s vs device 9.6 t/s.
    // The old 5.69 t/s figure came from the 64-thread cap, so the automatic
    // host path is NOT vetoed here; the cap was the defect.
    d.auto_host_experts = true;

    dims_for_test_ = d;
}

} // namespace lsxcommon
