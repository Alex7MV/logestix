#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lsxcommon/model_base.h"
#include "lsxcommon/nemotron_dense_constants.h"
#include "lsxcommon/nemotron_dense_decision.h"
#include "lsxcommon/nemotron_dense_inference.h"
#include "lsxcommon/nemotron_dense_load.h"

namespace lsxcommon {

// NVIDIA-Nemotron-3.5-Decision-8B: dense Ministral-3 backbone used as a
// one-pass decision scorer (bidirectional attention, no KV cache, no
// generation). Registry id `nemotron-3.5-decision-8b`; frozen passport in
// nemotron_dense_constants.h.
//
// The model's real surface is the decision bridge `Decide`/`DecideJson`
// (stage 4, replaces the chat/tool bridge: this checkpoint has no chat or tool
// template). IModel::Infer remains a single bidirectional pass over a prepared
// read that returns the vocabulary logits at the final position (one emitted
// argmax token, cooperative cancel honoured before the pass).
class NemotronDenseDecisionModel final : public ModelBase {
public:
    static const std::string kType;

    explicit NemotronDenseDecisionModel(ModelInitConfig cfg);
    ~NemotronDenseDecisionModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    // Structured SelfCheck is inherited from IModel and dispatches on
    // VerificationClass(); this model has no generative Paris probe and no
    // error-stub SelfCheck override.
    VerificationKind VerificationClass() const override;
    const std::string &Type() const override { return kType; }
    // No KV cache: the model is stateless per read.
    KvCacheLayout KvLayout() const override { return KvCacheLayout::kPosMajor; }

    // Decision bridge (Model Ingestion Protocol stage 4 for decision models).
    // Parses a request JSON, renders the decision reads, runs one bidirectional
    // pass per read and decodes the answers JSON.
    bool DecideJson(const std::string &request_json, std::string &answers_json,
                    std::string &error);
    // Same, with an explicit layout override ("" = decision.json default).
    bool Decide(const nemotron_decision::DecisionRequest &request,
                const std::string &layout_override,
                std::string &answers_json, std::string &error);
    // The neutral IModel decision surface (DECSelfCheck): answers JSON plus
    // per-question candidate logits for determinism hashing.
    bool RunDecision(const std::string &request_json,
                     const std::string &layout_override,
                     DecisionRunOutput &out) override;

    // The parse of decision.json embedded in the converted index.
    const nemotron_decision::DecisionConfig &DecisionCfg() const
    {
        return decision_cfg_;
    }

private:
    bool DecideParsed(const nemotron_decision::DecisionRequest &request,
                      const std::string &layout_override,
                      DecisionRunOutput &out);
    void TeardownWeights() override;
    bool ValidateGeometry(
        const nemotron_decision::NemotronDecisionTopology &top) const;

    nemotron_decision::NemotronDecisionPinnedWeights pw_;
    bool weights_loaded_ = false;
    nemotron_decision::DecisionConfig decision_cfg_;
    std::vector<int32_t> empty_tokens_;
};

} // namespace lsxcommon
