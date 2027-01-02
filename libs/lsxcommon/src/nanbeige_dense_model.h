#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lsxcommon/model_base.h"
#include "lsxcommon/nanbeige_dense_constants.h"
#include "lsxcommon/nanbeige_dense_inference.h"
#include "lsxcommon/nanbeige_dense_load.h"

namespace lsxcommon {

// Nanbeige4.3-3B: looped dense decoder (22 physical layers x 2 passes, final
// norm after each pass, per-loop KV slots). Registry id `nanbeige4.3-3b`;
// frozen passport in nanbeige_dense_constants.h.
class NanbeigeDenseModel final : public ModelBase {
public:
    static constexpr int kHiddenSize = nanbeige::frozen::kHiddenSize;
    static constexpr int kNumLayers = nanbeige::frozen::kNumLayers;
    static constexpr int kNumLoops = nanbeige::frozen::kNumLoops;
    static constexpr int kNumHeads = nanbeige::frozen::kNumHeads;
    static constexpr int kNumKVHeads = nanbeige::frozen::kNumKVHeads;
    static constexpr int kHeadDim = nanbeige::frozen::kHeadDim;
    static constexpr int kIntermediateSize =
        nanbeige::frozen::kIntermediateSize;
    static constexpr int kVocabSize = nanbeige::frozen::kVocabSize;

    static_assert(kNumKVHeads > 0 && kNumKVHeads <= kNumHeads,
                  "num_key_value_heads must be in (0, num_attention_heads]");
    static_assert(kNumLayers > 0 && kNumLoops >= 1,
                  "positive looped geometry required");

    static const std::string kType;

    explicit NanbeigeDenseModel(ModelInitConfig cfg);
    ~NanbeigeDenseModel() override;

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
    bool ValidateGeometry(const nanbeige::NanbeigeTopology &top) const;

    nanbeige::NanbeigePinnedWeights pw_;
    bool weights_loaded_ = false;
    std::unique_ptr<nanbeige::NanbeigeKvCache> kv_;
    std::vector<int32_t> session_tail_;
};

} // namespace lsxcommon
