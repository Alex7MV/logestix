#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/model_base.h"

#include "hy_moe_flash_constants.h"
#include "hy_moe_flash_41_constants.h"
#include "hy_moe_flash_load.h"
#include "lsxcommon/hy_moe_flash_inference_pipeline.h"

namespace lsxcommon {

// Hy4-flash text backbone (tencent/Hy4-flash) — ONE implementation body, TWO
// registered checkpoints:
//
//   Hy4FlashModel  -> "hy4-flash"   (the 2026-11-23 tree)
//   Hy41FlashModel -> "hy4.1-flash" (the 2026-12-26 tree, re-trained weights)
//
// Stage 0 triage proved the two checkpoints share every frozen geometry field
// and the tokenizer corpus; only the payload (and the cut DFly2.1 drafter's
// tensor count) differs. The independence invariant requires one namespace and
// one kType per REGISTERED model, so the sibling re-declares its passport in
// hy_moe_flash_41_constants.h and the two are pinned against each other here:
// a source drift fails to compile instead of silently validating one checkpoint
// with the other's geometry.
static_assert(hy41::kHidden == hy4::kHidden, "sibling hidden width");
static_assert(hy41::kLayers == hy4::kLayers, "sibling layer count");
static_assert(hy41::kVocab == hy4::kVocab, "sibling vocab");
static_assert(hy41::kDenseIntermediate == hy4::kDenseIntermediate,
              "sibling dense intermediate");
static_assert(hy41::kMoeIntermediate == hy4::kMoeIntermediate,
              "sibling moe intermediate");
static_assert(hy41::kLatent == hy4::kLatent, "sibling latent width");
static_assert(hy41::kSharedIntermediate == hy4::kSharedIntermediate,
              "sibling shared intermediate");
static_assert(hy41::kNumRouted == hy4::kNumRouted, "sibling routed experts");
static_assert(hy41::kTopK == hy4::kTopK, "sibling top-k");
static_assert(hy41::kQLora == hy4::kQLora, "sibling q_lora");
static_assert(hy41::kKvLora == hy4::kKvLora, "sibling kv_lora");
static_assert(hy41::kQkNope == hy4::kQkNope, "sibling qk_nope");
static_assert(hy41::kQkRope == hy4::kQkRope, "sibling qk_rope");
static_assert(hy41::kVHead == hy4::kVHead, "sibling v_head");
static_assert(hy41::kHeadsDsa == hy4::kHeadsDsa, "sibling sparse heads");
static_assert(hy41::kHeadsSwa == hy4::kHeadsSwa, "sibling swa heads");
static_assert(hy41::kSwaWindow == hy4::kSwaWindow, "sibling swa window");
static_assert(hy41::kHcMult == hy4::kHcMult, "sibling hc mult");
static_assert(hy41::kIndexNHeads == hy4::kIndexNHeads, "sibling index heads");
static_assert(hy41::kIndexHeadDim == hy4::kIndexHeadDim,
              "sibling index head dim");
static_assert(hy41::kIndexTopk == hy4::kIndexTopk, "sibling index topk");
static_assert(hy41::kRmsEps == hy4::kRmsEps, "sibling rms eps");
static_assert(hy41::kHcEps == hy4::kHcEps, "sibling hc eps");
static_assert(hy41::kHcMagnitude == hy4::kHcMagnitude,
              "sibling hc magnitude");
static_assert(hy41::kRouteScale == hy4::kRouteScale, "sibling route scale");
static_assert(hy41::kSwigluLimit == hy4::kSwigluLimit,
              "sibling swiglu limit");
static_assert(hy41::kRopeThetaDsa == hy4::kRopeThetaDsa,
              "sibling sparse rope theta");
static_assert(hy41::kRopeThetaSwa == hy4::kRopeThetaSwa,
              "sibling swa rope theta");
static_assert(hy41::kBosId == hy4::kBosId, "sibling bos id");
static_assert(hy41::kEosId == hy4::kEosId, "sibling eos id");
static_assert(hy41::kPadId == hy4::kPadId, "sibling pad id");

// The shared body. Owns the pinned weights and the mmap routed-expert store.
class Hy4BackboneModel : public ModelBase {
public:
    Hy4BackboneModel(ModelInitConfig cfg, const std::string &type);
    ~Hy4BackboneModel() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    const std::string &Type() const override { return type_; }

    // Model Ingestion Protocol step 4b: the checkpoint's native Hunyuan
    // conversation and tool format.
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
    void TeardownWeights() override;

private:
    // Bound to the concrete class's `static const std::string kType`, which has
    // static storage duration.
    const std::string &type_;
    hy4::gpu::PinnedWeights pw_;
    hy4::gpu::ExpertDb expert_db_;
    bool expert_db_ready_ = false;
    hy4::gpu::Session session_;
    hy4::gpu::Scratch scratch_;
    std::vector<int32_t> eos_ids_;
};

// The original Hy4-flash checkpoint (registry "hy4-flash").
class Hy4FlashModel final : public Hy4BackboneModel {
public:
    static const std::string kType;
    explicit Hy4FlashModel(ModelInitConfig cfg);
};

// The Hy4.1-flash update of the same architecture (registry "hy4.1-flash"):
// identical geometry and layout, re-trained weights.
class Hy41FlashModel final : public Hy4BackboneModel {
public:
    static const std::string kType;
    explicit Hy41FlashModel(ModelInitConfig cfg);
};

} // namespace lsxcommon
