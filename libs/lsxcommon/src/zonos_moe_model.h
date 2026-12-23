#pragma once

#include <string>

#include "lsxcommon/model_base.h"
#include "zonos_moe_load.h"
#include "zonos_moe_tool_format.h"

namespace lsxcommon {

class ZonosMoeModel : public ModelBase {
public:
    static const std::string kType;

    explicit ZonosMoeModel(ModelInitConfig cfg);

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    const std::string &Type() const override { return kType; }

    bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids) const override;
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

protected:
    void TeardownWeights() override;

private:
    zonos::ZonosWeights weights_;
};

} // namespace lsxcommon
