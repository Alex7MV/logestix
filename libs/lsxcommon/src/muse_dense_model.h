#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lsxcommon/muse_dense_constants.h"
#include "lsxcommon/muse_dense_inference.h"
#include "lsxcommon/muse_dense_load.h"
#include "lsxcommon/model_base.h"

namespace lsxcommon {

// Expected frozen geometry for one Muse-Glimmer checkpoint. Both the 30B and
// the 1.5-30B share the text tower; the declared context length (131072 vs
// 1048576) and the ATEM codec revision are what differ.
struct MuseDenseFrozenExpect {
    const char *model_type;
    int hidden_size;
    int num_layers;
    int num_attention_heads;
    int num_key_value_heads;
    int head_dim;
    int intermediate_size;
    int vocab_size;
    int sliding_window;
    int max_position_embeddings;
    bool v15_codec;
};

// Muse-Glimmer dense gated-attention decoder (52 layers / 6656 hidden / 32 Q /
// 2 KV x 128 / 19968 SwiGLU MLP), [sliding x3, full-NoPE] x 13 pattern,
// centered norms, weightless embed norm, untied FP16 head with softcapped
// logits. Shared by the 30B and 1.5-30B siblings (identical tensor layout);
// each subclass carries its own frozen passport and card-name identity.
class MuseDenseModelBase : public ModelBase {
public:
    MuseDenseModelBase(ModelInitConfig cfg, const MuseDenseFrozenExpect &expect);
    ~MuseDenseModelBase() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return type_; }

    // ATEM framing (stages 4/4b): native channel markers + tool codec, at the
    // revision of this checkpoint's chat_template.jinja (v1 or 1.5).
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
    // Hard geometry gate (protocol step 3): false when the loaded topology
    // does not match the frozen compile-time constants (synthetic tests
    // bypass via SyntheticGeometryAllowed()).
    bool ValidateGeometry(const muse_dense::MuseDenseTopology &top) const;

    void TeardownWeights() override;

    std::string type_;
    MuseDenseFrozenExpect expect_;
    muse_dense::MuseDensePinnedWeights pw_;
    bool weights_loaded_ = false;

    // Incremental-session state. The generation loop always prefills its
    // input (capacity-grown workspace); the tail is tracked for orchestrator
    // introspection. Both are created/reset/published INSIDE the residency
    // lock.
    std::unique_ptr<muse_dense::MuseDenseKvCache> kv_;
    std::vector<int32_t> session_tail_;

    muse_dense::MuseDenseGenContext *gen_ctx_ = nullptr;
};

// The original Muse-Glimmer-30B checkpoint (registry "muse-glimmer-30b").
class MuseGlimmer30BModel final : public MuseDenseModelBase {
public:
    static const std::string kType;

    explicit MuseGlimmer30BModel(ModelInitConfig cfg);
};

// The 1.5-30B update of the same tower (registry "muse-glimmer-1.5-30b"):
// identical tensor geometry, re-trained weights, 1M declared context and the
// revised ATEM chat template.
class MuseGlimmer15_30BModel final : public MuseDenseModelBase {
public:
    static const std::string kType;

    explicit MuseGlimmer15_30BModel(ModelInitConfig cfg);
};

} // namespace lsxcommon
