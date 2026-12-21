#pragma once

// Nemotron-Labs-Cascade-3-30B-A3B model leaf.
//
// The converted layout, loader, expert cache, kernels and generation body are
// the shared NemotronH contour. What this leaf owns is the registered identity,
// its own frozen-passport gate, its per-call fast-math policy, and the native
// Cascade conversation renderer (the checkpoint's chat_template.jinja differs
// from the Lightning sibling's: no newline after the generation `<think>`,
// `tool`-role tool results, and a tokenizer post-processor BOS).

#include "nemotron_moe_model.h"

namespace lsxcommon {

class NemotronCascadeModel final : public NemotronModelBase {
public:
    static const std::string kType;  // "nemotron-labs-cascade-3-30b-a3b"

    explicit NemotronCascadeModel(ModelInitConfig cfg);
    ~NemotronCascadeModel() override;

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

    // Exact renderer for this checkpoint's chat_template.jinja.
    static bool RenderNemotronCascadeConversation(const ChatConversation &conv,
                                                  std::string &out);

protected:
    bool LoadAndValidateIndex(std::string &error) override;
};

}  // namespace lsxcommon