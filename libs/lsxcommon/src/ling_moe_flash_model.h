#pragma once

#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/ling_moe_flash_inference.h"
#include "lsxcommon/ling_moe_flash_load.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

// Ling-3.3-flash (BailingMoeV3.3 hybrid: 63 KDA + 9 sparse absorbed-MLA
// layers with a CSA indexer, 68 MoE layers with 512 routed experts top-8 and
// one shared expert, SwiGLU clamp 10.0 on layers 64..71, rope theta 20M).
class LingFlashMoeModel final : public ModelBase {
public:
    static const std::string kType;
    explicit LingFlashMoeModel(ModelInitConfig cfg);
    ~LingFlashMoeModel() override;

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

private:
    void TeardownWeights() override;

    ling_flash::LingFlashPinnedWeights pw_;
    ling_flash::LingFlashSession session_;
    ling_flash::LingFlashScratch scratch_;
    std::vector<int32_t> eos_ids_;
};

} // namespace lsxcommon
