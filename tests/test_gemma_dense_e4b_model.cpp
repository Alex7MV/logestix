// medgemma-2-E4B-it: frozen-passport + registration test (Model Ingestion
// Protocol step 3). Host-only: no CUDA context, no converted checkpoint, no
// weights — this is the stage that decides whether the engine would accept the
// right tree and reject the wrong ones, and it must be cheap enough to run on
// every diff.
//
// The E4B is a VARIANT of the gemma-4 dense family: same decoder composition as
// the 31B/12B, plus Per-Layer Embeddings and KV sharing, and with
// `attention_k_eq_v` false. Both are served by ONE converter and ONE kernel
// set, so the only thing that keeps the three apart is the passport each class
// validates the converted tree against.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <string>
#include <vector>

#include "test_manifest_query_root.h"

#include "lsxcommon/gemma_dense_12b_constants.h"
#include "lsxcommon/gemma_dense_31b_constants.h"
#include "lsxcommon/gemma_dense_constants.h"
#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/gemma_dense_e4b_constants.h"
#include "lsxcommon/model_factory.h"

namespace {

// A `GemmaDenseTopology` carrying exactly the numbers this checkpoint's
// config.json declares. Kept in the test on purpose: if the passport and this
// table ever disagree, the passport is wrong, not the test.
lsxcommon::gemma_dense::GemmaDenseTopology TopologyE4B()
{
    using namespace lsxcommon::gemma_dense_e4b::frozen;
    lsxcommon::gemma_dense::GemmaDenseTopology t;
    t.num_layers = kNumLayers;
    t.hidden_size = kHiddenSize;
    t.intermediate_size = kIntermediateSize;
    t.vocab_size = kVocabSize;
    t.num_attention_heads = kNumHeads;
    t.num_key_value_heads = kNumKVHeads;
    t.num_global_key_value_heads = kNumGlobalKVHeads;
    t.head_dim = kHeadDim;
    t.global_head_dim = kGlobalHeadDim;
    t.sliding_window = kSlidingWindow;
    t.rms_norm_eps = static_cast<float>(kRmsNormEps);
    t.rope_theta_sliding = static_cast<float>(kRopeThetaSliding);
    t.rope_theta_full = static_cast<float>(kRopeThetaFull);
    t.partial_rotary_factor = static_cast<float>(kPartialRotaryFactor);
    t.final_logit_softcapping = kFinalLogitSoftcap;
    t.hidden_size_per_layer_input = kPleDim;
    t.vocab_size_per_layer_input = kPleVocab;
    t.num_kv_shared_layers = kNumKvSharedLayers;
    t.attention_k_eq_v = kAttentionKEqV;
    for (int l = 0; l < kNumLayers; ++l)
        t.layer_types.push_back((l + 1) % kFullLayerPeriod == 0
                                    ? "full_attention"
                                    : "sliding_attention");
    return t;
}

} // namespace

TEST_CASE("medgemma-2-E4B passport: geometry invariants are what the checkpoint "
          "says",
          "[gemma_e4b][model]")
{
    using namespace lsxcommon::gemma_dense_e4b::frozen;
    // config.json (text_config), 2026-12-06.
    CHECK(kHiddenSize == 2560);
    CHECK(kNumLayers == 42);
    CHECK(kNumHeads == 8);
    CHECK(kNumKVHeads == 2);
    CHECK(kNumGlobalKVHeads == 2);
    CHECK(kHeadDim == 256);
    CHECK(kGlobalHeadDim == 512);
    CHECK(kIntermediateSize == 10240);
    CHECK(kVocabSize == 262144);
    CHECK(kSlidingWindow == 512);

    // The mechanisms that separate this member from its siblings.
    CHECK(kPleDim == 256);
    CHECK(kNumKvSharedLayers == 18);
    CHECK(kFirstKvSharedLayer == 24);
    CHECK_FALSE(kAttentionKEqV);

    // Derived geometry.
    CHECK(kFullLayerPeriod == 6);
    CHECK(kNumFullLayers == 7);
    CHECK(kNumSlidingLayers == 35);
    CHECK(kFullRotaryAngles == 64);

    // The embedding multipliers are per-table and bf16-rounded: 50.5 (not the
    // exact 50.5964) for the main table, exactly 16.0 for the PLE table.
    CHECK(lsxcommon::gemma_dense::GemmaDenseEmbedScale(kHiddenSize) == 50.5f);
    CHECK(lsxcommon::gemma_dense::GemmaDenseEmbedScale(kPleDim) == 16.0f);

    // The producers: last sliding non-shared layer 22, last full 23.
    auto top = TopologyE4B();
    CHECK(top.KvProducerLayer(24) == 22);
    CHECK(top.KvProducerLayer(29) == 23);
    CHECK(top.KvProducerLayer(41) == 23);
    CHECK(top.StoresSharedKv(22));
    CHECK(top.StoresSharedKv(23));
    CHECK_FALSE(top.StoresSharedKv(21));
    CHECK_FALSE(top.StoresSharedKv(24));
}

TEST_CASE("medgemma-2-E4B passport: the geometry gate accepts only its own tree",
          "[gemma_e4b][model]")
{
    using lsxcommon::gemma_dense::GemmaDenseGeometryMismatch;

    const auto e4b = TopologyE4B();
    CHECK(GemmaDenseGeometryMismatch(
              lsxcommon::gemma_dense_e4b::frozen::kFrozen, e4b)
              .empty());

    // The 31B and 12B passports must REFUSE this tree, and this one must refuse
    // theirs. A shared geometry would let one member decode another's tree at a
    // plausible-looking width.
    CHECK_FALSE(GemmaDenseGeometryMismatch(
                    lsxcommon::gemma_dense::frozen::kFrozen, e4b)
                    .empty());
    CHECK_FALSE(GemmaDenseGeometryMismatch(
                    lsxcommon::gemma_dense_12b::frozen::kFrozen, e4b)
                    .empty());

    auto b31 = e4b;
    b31.num_layers = lsxcommon::gemma_dense::frozen::kNumLayers;
    CHECK_FALSE(b31.num_layers == e4b.num_layers);
    CHECK_FALSE(GemmaDenseGeometryMismatch(
                    lsxcommon::gemma_dense_e4b::frozen::kFrozen, b31)
                    .empty());
}

TEST_CASE("medgemma-2-E4B passport: PLE and KV sharing are part of the gate",
          "[gemma_e4b][model]")
{
    using lsxcommon::gemma_dense::GemmaDenseGeometryMismatch;
    const auto &f = lsxcommon::gemma_dense_e4b::frozen::kFrozen;

    SECTION("a tree without PLE") {
        auto t = TopologyE4B();
        t.hidden_size_per_layer_input = 0;
        t.vocab_size_per_layer_input = 0;
        const auto m = GemmaDenseGeometryMismatch(f, t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("hidden_size_per_layer_input") != std::string::npos);
    }
    SECTION("a tree whose last layers do not share K/V") {
        auto t = TopologyE4B();
        t.num_kv_shared_layers = 0;
        const auto m = GemmaDenseGeometryMismatch(f, t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("num_kv_shared_layers") != std::string::npos);
    }
    SECTION("a tree that ties V to K") {
        auto t = TopologyE4B();
        t.attention_k_eq_v = true;
        const auto m = GemmaDenseGeometryMismatch(f, t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("attention_k_eq_v") != std::string::npos);
    }
    SECTION("the sliding window is a real gate for this member (512)") {
        auto t = TopologyE4B();
        t.sliding_window = 1024;  // the 31B/12B value
        const auto m = GemmaDenseGeometryMismatch(f, t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("sliding_window") != std::string::npos);
    }
}

TEST_CASE("medgemma-2-E4B: the factory serves the registered kType",
          "[gemma_e4b][model]")
{
    lsxcommon::EnsureModelRegistry();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_type = "medgemma-2-e4b-it";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "medgemma-2-e4b-it");

    // The two dense siblings still resolve to their OWN classes, not this one:
    // the e4b passport must not have captured the family.
    for (const char *sibling : {"gemma-4-12b-it", "gemma-4-31b-it"}) {
        lsxcommon::ModelInitConfig c2;
        c2.model_type = sibling;
        auto s = lsxcommon::LsxModelFactory::Create(c2);
        INFO(sibling);
        REQUIRE(s != nullptr);
        CHECK(s->Type() == sibling);
        CHECK(s->Type() != model->Type());
    }
}

TEST_CASE("medgemma-2-E4B: the real config.json parses to this passport",
          "[gemma_e4b][model]")
{
    manifest_query::RequireSourceRoot();
    const auto dir = manifest_query::SourceDirFor("medgemma-2-e4b-it");
    if (dir.empty()) SKIP("medgemma-2-e4b-it has no manifest row");
    const auto cfg = dir / "config.json";
    if (!std::filesystem::exists(cfg))
        SKIP("no checkpoint config at " + cfg.string());

    auto top = lsxcommon::gemma_dense::load_gemma_dense_topology(cfg.string());
    REQUIRE(top.error_msg.empty());
    // The parse cannot fill the null global-KV field; the converter derives it.
    CHECK(top.num_global_key_value_heads == 0);
    top.num_global_key_value_heads =
        lsxcommon::gemma_dense_e4b::frozen::kNumGlobalKVHeads;
    CHECK(lsxcommon::gemma_dense::GemmaDenseGeometryMismatch(
              lsxcommon::gemma_dense_e4b::frozen::kFrozen, top)
              .empty());
}
