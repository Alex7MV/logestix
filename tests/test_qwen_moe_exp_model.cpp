#include <catch2/catch_test_macros.hpp>
#include "lsxcommon/model_factory.h"
#include "qwen_moe_exp_model.h"
#include "lsxcommon/synthetic_geometry.h"
#include "qwen_moe_exp_constants.h"
#include "lsxcommon/qwen_moe_exp_convert.h"
#include "lsxcommon/qwen_tool_format.h"

#include <cstdlib>
#include <filesystem>
#include <string>

using namespace lsxcommon;

TEST_CASE("registry resolves qwen3.8-flash-next by kType", "[qwen-exp-model]")
{
    ModelInitConfig cfg;
    cfg.model_type = "qwen3.8-flash-next";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Type() == "qwen3.8-flash-next");
}

TEST_CASE("frozen geometry differs from synthetic fixture", "[qwen-exp-model]")
{
    // Reflex: the frozen passport constants describe the real 48-layer model,
    // not the tiny synthetic fixture geometry.
    qwen_moe_exp::Qwen4ExpTopology bad{};
    bad.num_layers = 4;
    bad.hidden_size = 64;
    bad.num_experts = 8;
    bad.hc_count = 2;
    REQUIRE(bad.num_layers != qwen_moe_exp::frozen::kLayers);
    REQUIRE(bad.hidden_size != qwen_moe_exp::frozen::kHidden);
    REQUIRE(bad.num_experts != qwen_moe_exp::frozen::kNumExperts);
    REQUIRE(bad.hc_count != qwen_moe_exp::frozen::kHcCount);
}

// Stage 4b: the model must frame with its own template, not the 3.5/3.6 one.
//
// Only the deltas that genuinely vary per family live in QwenRenderPolicy; the
// shared rules (`render_content|trim` and `tool|tojson`) are unconditional in
// the codec and are pinned by test_qwen_tool_framing against the template
// rendered by transformers. Pin what the model does choose, so a default flip
// added without a decision fails here instead of silently changing the wire.
TEST_CASE("qwen4_exp model frames with the checkpoint's own template deltas",
          "[qwen-exp-model]")
{
    const QwenRenderPolicy &p = kQwen38RenderPolicy;
    // The goldens (FSI/CODE/DET) and the tool round-trip are captured with
    // thinking disabled: the generation prompt closes the empty think block.
    REQUIRE(p.enable_thinking == false);
    // Every assistant *history* turn keeps the closed think block:
    // `assistant\n<think>\n{reasoning}\n</think>\n\n{content}`. This is the 3.8
    // template's preserve_thinking default; 3.5/3.6 do not have it.
    REQUIRE(p.history_think_block);
    // A leading system turn with empty (trimmed) content is dropped -- the 3.8
    // template wraps that turn in `{%- if content %}`.
    REQUIRE(p.suppress_empty_system);
}

// The base split (2026-12-04) exists so a second qwen4 member can share the
// decode body. Both members must reach the shared code through their own
// policy, so the sibling's choice is pinned through the base's virtual.
TEST_CASE("qwen38 renders and validates through the qwen4 base",
          "[qwen-exp-model]")
{
    ModelInitConfig cfg;
    cfg.model_type = "qwen3.8-flash-next";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    // The factory hands back the concrete member; the policy it renders with
    // comes from the base's virtual, not from a duplicated accessor.
    auto *eager = dynamic_cast<Qwen4ModelBase *>(model.get());
    REQUIRE(eager != nullptr);
    const QwenRenderPolicy &p = eager->RenderPolicy();
    REQUIRE(p.history_think_block);
    REQUIRE(p.suppress_empty_system);
    REQUIRE_FALSE(p.enable_thinking);
    // And its frozen gate still accepts its own passport geometry and refuses
    // a topology that describes a different member.
    qwen_moe_exp::Qwen4ExpTopology top{};
    top.hidden_size = qwen_moe_exp::frozen::kHidden;
    top.num_layers = qwen_moe_exp::frozen::kLayers;
    top.num_experts = qwen_moe_exp::frozen::kNumExperts;
    top.num_experts_per_tok = qwen_moe_exp::frozen::kTopK;
    top.moe_intermediate_size = qwen_moe_exp::frozen::kMoeIntermediate;
    top.shared_expert_intermediate_size =
        qwen_moe_exp::frozen::kSharedIntermediate;
    top.num_attention_heads = qwen_moe_exp::frozen::kHeads;
    top.num_key_value_heads = qwen_moe_exp::frozen::kKVHeads;
    top.head_dim = qwen_moe_exp::frozen::kHeadDim;
    top.vocab_size = qwen_moe_exp::frozen::kVocab;
    top.hc_count = qwen_moe_exp::frozen::kHcCount;
    top.hc_lowrank = qwen_moe_exp::frozen::kHcLowrank;
    top.indexer_budget = qwen_moe_exp::frozen::kIndexerBudget;
    top.indexer_compress_ratio = qwen_moe_exp::frozen::kIndexerCompress;
    top.ngram_size = qwen_moe_exp::frozen::kPleNgramSize;
    top.split_ngram_parts = qwen_moe_exp::frozen::kPleSplitParts;
    top.layer_types.assign(qwen_moe_exp::frozen::kLayers, "linear_attention");
    for (int l = qwen_moe_exp::frozen::kFullAttnInterval - 1;
         l < qwen_moe_exp::frozen::kLayers;
         l += qwen_moe_exp::frozen::kFullAttnInterval)
        top.layer_types[static_cast<size_t>(l)] = "full_attention";
    // This target runs with the synthetic-fixture escape hatch SET (the
    // manifest's env), and the gate short-circuits on it. Exercise the gate the
    // way a real load does: with the escape removed, then restored.
    const char *saved = std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    const std::string saved_value = saved ? saved : "";
    const bool had = saved != nullptr;
#ifdef _WIN32
    _putenv_s("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "");
#else
    unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
#endif
    REQUIRE_FALSE(lsxcommon::SyntheticGeometryAllowed());
    const bool own_ok = eager->ValidateGeometry(top);
    top.hidden_size = 2048;                     // the Qwen4 member
    const bool foreign_ok = eager->ValidateGeometry(top);
#ifdef _WIN32
    _putenv_s("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY",
              had ? saved_value.c_str() : "");
#else
    if (had) setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", saved_value.c_str(), 1);
    else unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
#endif
    REQUIRE(own_ok);          // its own passport geometry is accepted
    REQUIRE_FALSE(foreign_ok); // another member's is refused
}
