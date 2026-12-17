#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/model_base.h"
#include "lsxcommon/zaya_moe_inference.h"
#include "lsxcommon/zaya_moe_load.h"

namespace lsxcommon {

// Zyphra/ZAYA1.5-8B-Diffusion, AR text backbone only (registry
// "zaya1.5-8b-diffusion").
//
// 40 x (compressed convolutional attention + top-1 MoE with a 17th skip class
// and a cross-layer router state). Every routed expert is resident in a
// per-layer device slab; the dense planes (attention, router, norms, input
// affine) stay in their checkpoint BF16 form, so there is no dense NVFP4 plane.
// The checkpoint's three diffusion draft tensors are counted by the converter
// and never executed: this class runs the autoregressive lifecycle only.
class ZayaMoeModel final : public ModelBase {
public:
    static const std::string kType;
    explicit ZayaMoeModel(ModelInitConfig cfg);
    ~ZayaMoeModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return kType; }

    // The cache this engine builds (pos-major through KvCacheGeometry).
    KvCacheLayout KvLayout() const override { return KvCacheLayout::kPosMajor; }

    // Chat framing (Model Ingestion Protocol stage 4b) comes from the
    // checkpoint's own chat_template.jinja, implemented in
    // zaya_moe_tool_format. A chat model must never see an unframed prompt.
    bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids) const override;
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

private:
    void TeardownWeights() override;

    zaya::ZayaPinnedWeights pw_;
    zaya::ZayaSession session_;
    std::vector<int32_t> eos_ids_;
};

} // namespace lsxcommon
