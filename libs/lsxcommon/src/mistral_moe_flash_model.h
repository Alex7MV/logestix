#pragma once

// Mistral 5 Flash (kType "mistral-5-flash-422b") — Mistral 5 / NemoChonk 422B-A24B.
// 52 blocks: 40 GDP linear attention + 12 DSA sparse MQA (indexer), wide 3-stream
// residuals, 36 latent shortcut MoE blocks (512 experts top-10) + 4 dense FFN.
// Frozen geometry lives in mistral_moe_flash_constants.h and is cross-checked at
// Load (relaxed only under LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY).

#include <memory>
#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/mistral_moe_flash_inference_pipeline.h"
#include "lsxcommon/mistral_moe_flash_load.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

class Mistral5FlashMoeModel final : public ModelBase {
public:
    static const std::string kType;  // "mistral-5-flash-422b"

    explicit Mistral5FlashMoeModel(ModelInitConfig cfg);
    ~Mistral5FlashMoeModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return kType; }
    KvCacheLayout KvLayout() const override { return KvCacheLayout::kPosMajor; }

    bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids) const override;
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

protected:
    void TeardownWeights() override;

private:
    bool ValidateGeometry() const;

    mistral_flash::FlashPinnedWeights pw_;
    std::unique_ptr<mistral_flash::FlashSession> session_;
};

} // namespace lsxcommon
