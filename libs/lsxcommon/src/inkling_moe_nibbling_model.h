#pragma once

#include <string>
#include <vector>

#include "lsxcommon/inkling_moe_inference_pipeline.h"
#include "lsxcommon/inkling_moe_load.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

// Nibbling (baselabs/nibbling): the Inkling-2-Small post-train with a
// per-expert source layout, an 8192 log-scaling floor, all-NVFP4 routed
// experts and resident dense NVFP4 base + residual planes. The engine is the
// shared Inkling-2 loader/kernels/generation pipeline; only the identity,
// passport and converter differ.
class InklingMoeNibblingModel final : public ModelBase {
public:
    static const std::string kType;  // "nibbling"

    explicit InklingMoeNibblingModel(ModelInitConfig cfg);
    ~InklingMoeNibblingModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids) const override;

    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

    bool TraceForward(const std::vector<int32_t> &tokens,
                      const std::string &path);

    const std::string &Type() const override { return kType; }

protected:
    void TeardownWeights() override;

    inkling::InklingTopology top_;
    inkling::InklingPinnedWeights pw_;
    std::unique_ptr<inkling::InklingExpertDb> experts_;
    inkling::InklingSession session_;
    inkling::InklingScratch scratch_;
    bool weights_loaded_ = false;
};

}  // namespace lsxcommon