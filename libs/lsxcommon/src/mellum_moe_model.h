#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/mellum_moe_inference_pipeline.h"
#include "lsxcommon/mellum_moe_load.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

// JetBrains Mellum2-12B-A2.5B-Thinking (registry
// "mellum2-12b-a2.5b-thinking").
//
// Hybrid sliding/full GQA + per-head QK-norm + routed-only MoE (64 experts,
// top-8, no shared expert), with TWO rotary tables selected by layer type:
// plain RoPE theta 500000 on the 21 sliding layers, YaRN + attention_factor on
// the 7 full-attention layers. Every routed expert is resident in a per-layer
// device slab.
class MellumMoeModel final : public ModelBase {
public:
    static const std::string kType;
    explicit MellumMoeModel(ModelInitConfig cfg);
    ~MellumMoeModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return kType; }
    // The cache this engine actually builds (pos-major, see MellumSession).
    KvCacheLayout KvLayout() const override { return KvCacheLayout::kPosMajor; }

    // This checkpoint is a chat model: the raw control prompt must never reach
    // the model unframed.
    bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids) const override;

    // Tool/function-calling bridge (Model Ingestion Protocol step 4b): the
    // checkpoint's native ChatML frame plus its `<tool_call>{json}</tool_call>`
    // codec, both verified against chat_template.jinja.
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

private:
    void TeardownWeights() override;

    mellum::MellumPinnedWeights pw_;
    mellum::MellumSession session_;
    mellum::MellumScratch scratch_;
    std::vector<int32_t> eos_ids_;
};

} // namespace lsxcommon
