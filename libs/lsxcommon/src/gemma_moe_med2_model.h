#pragma once

#include <string>

#include "gemma_base_model.h"
#include "lsxcommon/gemma_moe_med2_constants.h"

namespace lsxcommon {

// medgemma-2-26B-A4B-it (`Gemma4ForConditionalGeneration`, `model_type:
// gemma4`): the medical sibling of gemma-4-26B-A4B-it. 30 layers / 2816 hidden
// / 16 Q heads at head_dim 256 / 8 sliding KV + 2 global KV heads at head_dim
// 512 / 2112-wide dense MLP beside 128 routed experts top-8 at moe width 704 /
// 1024-token sliding window / five full-attention layers. The wrapper's vision
// tower (356 tensors) is stripped and counted at conversion; this is a text-only
// runtime, exactly like the sibling rows.
//
// The decode body is GemmaBaseModel's (converter, pinned loader, routed-expert
// store, kernels, tool codec all shared with the family): only the frozen
// passport differs, which is what `ValidateGeometry` compares the converted tree
// against. Its chat template is byte-identical to the 26B sibling's, so the
// family framing with the empty thinking channel is the correct generation
// prompt — NOT the channel-free frame medgemma-2-E4B-it needs.
class Gemma4_Med2_26BA4BModel final : public GemmaBaseModel {
public:
    static const std::string kType;

    explicit Gemma4_Med2_26BA4BModel(ModelInitConfig cfg)
        : GemmaBaseModel(std::move(cfg))
    {
        type_ = kType;
    }

    const std::string &Type() const override { return kType; }

    // The geometry gate as a pure function of a topology, reporting EVERY
    // mismatch as `"<field>: expected <a>, got <b>"` instead of stopping at the
    // first. ValidateGeometry() is Load's boolean wrapper around it; the
    // string form exists so the passport test can say WHY a tree was refused
    // (a bare false cannot distinguish "wrong width" from "wrong window").
    static std::string GeometryMismatch(const gemma::GemmaTopology &top);

protected:
    bool ValidateGeometry(const gemma::GemmaTopology &top) const override;
};

} // namespace lsxcommon
