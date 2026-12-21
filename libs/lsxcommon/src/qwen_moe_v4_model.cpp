#include "qwen_moe_v4_model.h"
#include "qwen_moe_v4_constants.h"

#include "lsxcommon/qwen_moe_v4_convert.h"

#include <absl/strings/str_cat.h>

#include "lsxcommon/log.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/synthetic_geometry.h"

namespace lsxcommon {

const std::string QwenV4MoeModel::kType = "qwen4-35b-a3b";

QwenV4MoeModel::QwenV4MoeModel(ModelInitConfig cfg)
    : Qwen4ModelBase(std::move(cfg))
{
}

QwenV4MoeModel::~QwenV4MoeModel() = default;

std::size_t QwenV4MoeModel::ExpertCacheFloorBytes() const
{
    return 3584ull << 20;
}

gpu::InferenceResult QwenV4MoeModel::Infer(const ModelRequest &req)
{
    // Model independence: this model's own kernel-routing policy for the
    // duration of the call (see LsxFastMathScope in lsx_inference_nvfp4.h).
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));
    return RunInferShared(req);
}

bool QwenV4MoeModel::ValidateGeometry(
    const qwen_moe_exp::Qwen4ExpTopology &top) const
{
    if (SyntheticGeometryAllowed()) return true;

    // The gate is the converter's, not a second hand-written table: a model that
    // loads a tree its own converter would refuse is the failure mode this
    // prevents (and the two drifting apart is how a passport becomes fiction).
    std::string why;
    if (!qwen_moe_v4::CheckFrozenGeometryV4(top, why)) {
        log::error(absl::StrCat("[qwen4-35b-a3b] frozen geometry mismatch: ",
                                why));
        return false;
    }
    return true;
}

} // namespace lsxcommon
