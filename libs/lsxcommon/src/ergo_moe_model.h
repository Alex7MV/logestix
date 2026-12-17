#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/ergo_moe_inference_pipeline.h"
#include "lsxcommon/ergo_moe_load.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

// Amazon-FMR/Ergo (registry "ergo-1.0"): 1.1 T-parameter hybrid-attention MoE
// decoder, 55 B active per token.
//   * 64 layers, 64 Q / 8 KV heads at head_dim 128;
//   * layers 3, 7, … 63 (every 4th) attend the WHOLE context with NO position
//     embedding, the other 48 attend the last 512 positions with interleaved
//     RoPE (theta 1e6);
//   * two norms per sublayer plus a learned per-channel 2-D residual gate;
//   * layer 0 has a dense relu^2 MLP, layers 1..63 a sigmoid-top8 router with an
//     expert bias plus 256 non-gated relu^2 experts (each with its own output
//     RMSNorm) and one shared expert.
class ErgoModel final : public ModelBase {
public:
    static const std::string kType;
    explicit ErgoModel(ModelInitConfig cfg);
    ~ErgoModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return kType; }
    KvCacheLayout KvLayout() const override { return KvCacheLayout::kPosMajor; }

    // Single-prompt framing: a chat model must never see an unframed prompt, so
    // the raw control prompt goes through the checkpoint's own template as one
    // user turn.
    bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids) const override;

    // Tool/function-calling bridge (Model Ingestion Protocol step 4b): the
    // checkpoint's `Label<ctrl0>…<ctrl100>` turn format with `<ctrl3>{json}<ctrl4>`
    // tool calls.
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

private:
    void TeardownWeights() override;

    ergo::ErgoPinnedWeights pw_;
    ergo::ErgoSession session_;
    ergo::ErgoScratch scratch_;
};

} // namespace lsxcommon
