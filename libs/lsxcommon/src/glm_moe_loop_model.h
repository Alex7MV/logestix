#pragma once

#include "lsxcommon/glm_moe_loop_inference.h"
#include "lsxcommon/model_base.h"

#include <memory>
#include <string>

namespace lsxcommon {

class GlmLoopModel final : public ModelBase {
public:
    static const std::string kType;
    explicit GlmLoopModel(ModelInitConfig cfg);
    ~GlmLoopModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return kType; }
    std::uint64_t ResidentWeightBytes() const override
    {
        return resident_bytes_;
    }
    const VramProfile &VramRequirements() const override { return vram_; }

    bool HybridPlacementActive() const { return hybrid_ != nullptr; }
    std::int64_t HostExpertsComputed() const;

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

    glm_moe_loop::LoopPinnedWeights pw_;
    moe::MoEExpertStore experts_;
    gpu::ExpertDeviceCache cache_;
    glm_moe_loop::GlmLoopHybrid *hybrid_ = nullptr;
    VramProfile vram_;
    std::uint64_t resident_bytes_ = 0;
};

}  // namespace lsxcommon