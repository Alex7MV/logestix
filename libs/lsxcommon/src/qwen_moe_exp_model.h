#pragma once

// Qwen4 decode base. ONE body serves every qwen4 member: the graph
// (hybrid GDN/QSA + QSA indexer, hyper-connections, 256/512-expert MoE, PLE
// n-gram injection, MTP stored-not-applied) is the same module graph in the
// qwen4_exp and qwen4_moe checkpoints — verified 2026-12-04 as 973
// shape-identical tensors and 0 mismatches for Qwen4-35B-A3B against the
// qwen4_exp modeling code.
//
// Members:
//   * Qwen38FlashNextModel  ("qwen3.8-flash-next", qwen4_exp_text, 2560/48)
//   * QwenV4MoeModel        ("qwen4-35b-a3b",     qwen4_moe_text, 2048/40)
//
// What each member owns is exactly what differs: its frozen-geometry passport,
// its ValidateGeometry cross-check, and its chat render policy. Everything
// geometry-dependent inside the base reads `pw_.exp_top` (the loaded topology),
// never a passport constant, so adding a member cannot move another's numbers.

#include <memory>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/model_base.h"
#include "lsxcommon/lsx_attn_inference.h"
#include "lsxcommon/qwen_moe_exp_inference.h"
#include "lsxcommon/qwen_moe_exp_load.h"
#include "lsxcommon/qwen_tool_format.h"

namespace lsxcommon {

class Qwen4ModelBase : public ModelBase {
public:
    explicit Qwen4ModelBase(ModelInitConfig cfg);
    ~Qwen4ModelBase() override;

    bool Load() override;
    gpu::InferenceResult Infer(const ModelRequest &req) override;
    gpu::InferenceResult SelfCheckGenerative(const ModelRequest &req) override;

    // Stage 4b bridges. Both route through RenderPolicy() so a member that
    // frames differently overrides one pure predicate rather than the codec.
    bool BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                   const ChatConversation &conv,
                                   std::vector<int32_t> &out_ids) const override;
    bool ParseToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls) const override;

    // The wire this member frames with. Public and const because it is a pure
    // predicate over static policy, and a test has to pin each member's choice.
    virtual const QwenRenderPolicy &RenderPolicy() const = 0;
    // The member's frozen-geometry gate. False must fail Load. Public for the
    // same reason: a test drives it with both members' topologies.
    virtual bool ValidateGeometry(
        const qwen_moe_exp::Qwen4ExpTopology &top) const = 0;

protected:
    // The decode body without the fast-math scope. Each member's own Infer
    // opens `LsxFastMathScope(EffectiveFastMathMode(cfg_))` and calls this, so
    // the per-call policy assertion lives in the member's TU (the
    // Qwen36MoeModel/RunInferShared precedent) instead of being inherited
    // silently.
    gpu::InferenceResult RunInferShared(const ModelRequest &req);

    void TeardownWeights() override;

    // Post-cache VRAM reserve used by the expert-cache sizer. The default is
    // the historical 4 GiB; a member whose measured steady-state footprint is
    // smaller can lower it (the reserve decides whether the whole expert pool
    // stays resident, which is worth several t/s on a streamed-expert model).
    virtual std::size_t ExpertCacheFloorBytes() const;

    // Whether this member opts into the split-K HC reduction (deterministic,
    // tolerance-class). The default keeps the bit-exact fast path; a member
    // that has validated the split path against its own gates overrides it.
    virtual bool UseSplitHc() const;

    qwen_moe_exp::ExpPinnedWeights pw_;
    qwen_moe_exp::ExpExpertStore experts_;
    std::vector<qwen_moe_exp::ExpPleShardView> ple_shards_;
    gpu::ExpertDeviceCache cache_{};
    qwen_moe_exp::ExpPleState ple_state_{};
    std::unique_ptr<qwen::KvCache> kv_;
    std::vector<qwen_moe_exp::ExpQsaIndexerState> qsa_;
    std::vector<int32_t> session_tail_;
};

// Qwen3.8-Flash-Next model (kType "qwen3.8-flash-next"). Frozen geometry in
// src/qwen_moe_exp_constants.h; the base cross-checks it at load.
class Qwen38FlashNextModel final : public Qwen4ModelBase {
public:
    static const std::string kType;  // "qwen3.8-flash-next"

    explicit Qwen38FlashNextModel(ModelInitConfig cfg);
    ~Qwen38FlashNextModel() override;

    const std::string &Type() const override { return kType; }

    const QwenRenderPolicy &RenderPolicy() const override
    {
        return kQwen38RenderPolicy;
    }
    bool ValidateGeometry(
        const qwen_moe_exp::Qwen4ExpTopology &top) const override;
};

} // namespace lsxcommon
