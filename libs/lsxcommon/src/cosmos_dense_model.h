#pragma once

#include <memory>
#include <string>
#include <vector>

#include "lsxcommon/cosmos_dense_constants.h"
#include "lsxcommon/cosmos_dense_inference.h"
#include "lsxcommon/cosmos_dense_load.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

// NVIDIA Cosmos3-Edge, text (Reasoner) tower. Registry id `cosmos-edge`; frozen
// passport in cosmos_dense_constants.h.
//
// The artifact holds ONE pathway of an omni-modal checkpoint: the autoregressive
// text stream. The generation pathway, the vision encoder and the VAE are
// stripped by the converter and counted in model.index.json's `deferred` block —
// this class is text in, text out, and says so rather than pretending otherwise.
class CosmosDenseModel final : public ModelBase {
public:
    static const std::string kType;

    explicit CosmosDenseModel(ModelInitConfig cfg);
    ~CosmosDenseModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;
    const std::string &Type() const override { return kType; }
    // One pos-major KV buffer per layer: [pos][kv-head][head-dim].
    KvCacheLayout KvLayout() const override { return KvCacheLayout::kPosMajor; }

    // ── Token bridge (Model Ingestion Protocol stage 4 + 4b) ──────────────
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
    bool ValidateGeometry(const cosmos::CosmosTopology &top) const;

    cosmos::CosmosPinnedWeights pw_;
    bool weights_loaded_ = false;
    std::unique_ptr<cosmos::CosmosKvCache> kv_;
    std::vector<int32_t> session_tail_;
};

} // namespace lsxcommon
