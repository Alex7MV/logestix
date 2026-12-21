#pragma once

// Qwen4-35B-A3B model (kType "qwen4-35b-a3b"). Second member of the qwen4
// family: it shares the decode body through Qwen4ModelBase and owns only what
// differs — its frozen passport (src/qwen_moe_v4_constants.h), the geometry
// cross-check that passport implies, and the 4.x chat wire.
//
// Model independence: this class is the one that appears in
// test_model_independence_guard's `consumers`, and Infer reaches the shared
// body through the base's per-call LsxFastMathScope, exactly as the sibling
// does.

#include "qwen_moe_exp_model.h"
#include "qwen_moe_model.h"

namespace lsxcommon {

class QwenV4MoeModel final : public Qwen4ModelBase {
public:
    static const std::string kType;  // "qwen4-35b-a3b"

    explicit QwenV4MoeModel(ModelInitConfig cfg);
    ~QwenV4MoeModel() override;

    const std::string &Type() const override { return kType; }

    // Model independence: this member asserts its own kernel-routing policy for
    // the duration of every call, then runs the shared decode body.
    gpu::InferenceResult Infer(const ModelRequest &req) override;

    // The 4.x wire: unconditional system turn with the reasoning-effort line,
    // its own tools preamble, inline `<think>` on every assistant turn, and the
    // `tool` role for tool results.
    const QwenRenderPolicy &RenderPolicy() const override
    {
        return kQwen4RenderPolicy;
    }
    bool ValidateGeometry(
        const qwen_moe_exp::Qwen4ExpTopology &top) const override;

protected:
    // Measured on the RTX 5090 nvfp4 artifact: a 4 GiB floor leaves 158 of
    // 10240 expert slots unallocated; 3.5 GiB fits the full pool and removes
    // the capacity miss stream. The generation arena and embed table are
    // already accounted separately, so this is a floor, not the whole reserve.
    std::size_t ExpertCacheFloorBytes() const override;
    bool UseSplitHc() const override { return true; }
};

} // namespace lsxcommon
