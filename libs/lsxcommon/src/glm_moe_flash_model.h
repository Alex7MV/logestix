#pragma once

// GLM-5.3-Flash / Feynman-0-Flash model (glm5_next sibling pair).
//
//   Glm5NextFlashModel    -> "glm-5.3-flash"    (zai-org/GLM-5.3-Flash, FP8)
//   Glm5NextFeynmanModel  -> "feynman-0-flash"  (benchflow/Feynman-0-Flash,
//                                                BF16 merged LoRA of the parent)
//
// Stage 0 triage (2026-12-14) proved the two checkpoints share a byte-identical
// text tower geometry (GLM-5.3-Flash's text_config vs Feynman's is field-for-
// field equal) and the same tokenizer files, so they are a SIBLING VARIANT:
// one converter, one loader, one kernel set, one generation body. Only the
// frozen passport and the kType are per model, because the independence guard
// requires one namespace and one registry id per REGISTERED model. The two
// passports are pinned against each other here, so a source drift is a compile
// error rather than a silent cross-model load.
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/model_base.h"
#include "lsxcommon/lsx_attn_inference.h"
#include "lsxcommon/glm_moe_flash_inference.h"
#include "lsxcommon/glm_moe_flash_load.h"

#include "glm_moe_feynman_constants.h"
#include "glm_moe_flash_constants.h"

namespace lsxcommon {

namespace glm_sibling_detail {
static_assert(glm_moe_feynman::frozen::kHidden ==
                  glm_moe_flash::frozen::kHidden,
              "sibling hidden width");
static_assert(glm_moe_feynman::frozen::kLayers ==
                  glm_moe_flash::frozen::kLayers,
              "sibling layer count");
static_assert(glm_moe_feynman::frozen::kMtpLayer ==
                  glm_moe_flash::frozen::kMtpLayer,
              "sibling MTP layer");
static_assert(glm_moe_feynman::frozen::kVocab ==
                  glm_moe_flash::frozen::kVocab,
              "sibling vocab");
static_assert(glm_moe_feynman::frozen::kHeads ==
                  glm_moe_flash::frozen::kHeads,
              "sibling head count");
static_assert(glm_moe_feynman::frozen::kHeadDim ==
                  glm_moe_flash::frozen::kHeadDim,
              "sibling KDA head dim");
static_assert(glm_moe_feynman::frozen::kQkHeadDim ==
                  glm_moe_flash::frozen::kQkHeadDim,
              "sibling MLA head dim");
static_assert(glm_moe_feynman::frozen::kQLora ==
                  glm_moe_flash::frozen::kQLora,
              "sibling q_lora rank");
static_assert(glm_moe_feynman::frozen::kKvLora ==
                  glm_moe_flash::frozen::kKvLora,
              "sibling kv_lora rank");
static_assert(glm_moe_feynman::frozen::kConvKernel ==
                  glm_moe_flash::frozen::kConvKernel,
              "sibling conv kernel");
static_assert(glm_moe_feynman::frozen::kGateLowrank ==
                  glm_moe_flash::frozen::kGateLowrank,
              "sibling gate lowrank");
static_assert(glm_moe_feynman::frozen::kFirstKDense ==
                  glm_moe_flash::frozen::kFirstKDense,
              "sibling dense prefix");
static_assert(glm_moe_feynman::frozen::kNumExperts ==
                  glm_moe_flash::frozen::kNumExperts,
              "sibling expert count");
static_assert(glm_moe_feynman::frozen::kTopK ==
                  glm_moe_flash::frozen::kTopK,
              "sibling top-k");
static_assert(glm_moe_feynman::frozen::kMoeIntermediate ==
                  glm_moe_flash::frozen::kMoeIntermediate,
              "sibling moe intermediate");
static_assert(glm_moe_feynman::frozen::kDenseIntermediate ==
                  glm_moe_flash::frozen::kDenseIntermediate,
              "sibling dense intermediate");
static_assert(glm_moe_feynman::frozen::kHcCount ==
                  glm_moe_flash::frozen::kHcCount,
              "sibling hc multiplier");
static_assert(glm_moe_feynman::frozen::kHcFnRows ==
                  glm_moe_flash::frozen::kHcFnRows,
              "sibling hc fn rows");
static_assert(glm_moe_feynman::frozen::kIndexerHeads ==
                  glm_moe_flash::frozen::kIndexerHeads,
              "sibling indexer heads");
static_assert(glm_moe_feynman::frozen::kIndexerHeadDim ==
                  glm_moe_flash::frozen::kIndexerHeadDim,
              "sibling indexer head dim");
static_assert(glm_moe_feynman::frozen::kIndexerTopk ==
                  glm_moe_flash::frozen::kIndexerTopk,
              "sibling indexer topk");
static_assert(glm_moe_feynman::frozen::kIndexerKpool ==
                  glm_moe_flash::frozen::kIndexerKpool,
              "sibling indexer kpool");
static_assert(glm_moe_feynman::frozen::kMoeFirstLayer ==
                  glm_moe_flash::frozen::kMoeFirstLayer,
              "sibling first MoE layer");
static_assert(glm_moe_feynman::frozen::kRoutedScalingNum ==
                  glm_moe_flash::frozen::kRoutedScalingNum,
              "sibling routed scaling numerator");
static_assert(glm_moe_feynman::frozen::kRoutedScalingDen ==
                  glm_moe_flash::frozen::kRoutedScalingDen,
              "sibling routed scaling denominator");
} // namespace glm_sibling_detail

// The shared body. Owns the pinned weights and the expert store; the concrete
// classes only bind their own registry id and frozen passport.
class Glm5NextBackboneModel : public ModelBase {
public:
    Glm5NextBackboneModel(ModelInitConfig cfg, const std::string &type);
    ~Glm5NextBackboneModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return type_; }

    // Single-prompt bridge (Model Ingestion Protocol stage 4). A chat model
    // must never see an unframed prompt: --run, --testprompt and SelfCheck all
    // land here, and the checkpoint's own template opens with
    // `[gMASK]<sop><|system|>Reasoning Effort: Max` before the user turn.
    bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids) const override;

    // Tool/function-calling bridge (Model Ingestion Protocol step 4b). GLM-5.3-
    // Flash / Feynman-0-Flash native template (verified chat_template.jinja):
    // a `<|system|>` tools block and
    // `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`
    // calls; tool results ride a `<|observation|>` turn.
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

    static bool RenderGlmFlashConversation(const ChatConversation &conv,
                                           std::string &out);
    static std::vector<ToolCall> ParseGlmFlashToolCallText(std::string_view text);

protected:
    void TeardownWeights() override;

private:
    // Bound to the concrete class's `static const std::string kType`, which has
    // static storage duration (see the constructors in the .cpp).
    const std::string &type_;
    glm_moe_flash::FlashPinnedWeights pw_;
    moe::MoEExpertStore experts_;
    gpu::ExpertDeviceCache cache_{};
    glm_moe_flash::GlmFlashHybrid *hybrid_ = nullptr;
};

// The parent checkpoint (registry "glm-5.3-flash").
class Glm5NextFlashModel final : public Glm5NextBackboneModel {
public:
    static const std::string kType;  // "glm-5.3-flash"

    explicit Glm5NextFlashModel(ModelInitConfig cfg);
};

// The Feynman-0-Flash sibling (registry "feynman-0-flash"): the same
// glm5_next tower re-trained with agentic RL over merged BF16 weights.
class Glm5NextFeynmanModel final : public Glm5NextBackboneModel {
public:
    static const std::string kType;  // "feynman-0-flash"

    explicit Glm5NextFeynmanModel(ModelInitConfig cfg);
};

} // namespace lsxcommon
