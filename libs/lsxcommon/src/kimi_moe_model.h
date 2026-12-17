#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

#include "lsxcommon/kimi_moe_expert_cache.h"
#include "lsxcommon/kimi_moe_load.h"
#include "lsxcommon/lifecycle_strategy.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

class KimiK27CodeModel final : public ModelBase {
public:
    static const std::string kType;   // "kimi-k2.7-code"
    explicit KimiK27CodeModel(ModelInitConfig cfg);
    ~KimiK27CodeModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return kType; }

    // Tool-calling bridge (Model Ingestion Protocol step 4b): the checkpoint's
    // own <|im_*|>/<|tool_call_*|> grammar, not the generic Hermes fallback.
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                  const ChatConversation &conv,
                                  std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

    // Diagnostics/test hook: persistent pinned weights (load-once lifecycle).
    const kimi::KimiPinnedWeights &PinnedWeights() const { return pw_; }

private:
    void TeardownWeights() override;

    kimi::KimiPinnedWeights pw_;
    kimi::KimiExpertDb experts_{};
    kimi::KimiExpertCacheState expert_cache_{};
};

} // namespace lsxcommon
