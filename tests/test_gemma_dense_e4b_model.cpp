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

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "test_manifest_query_root.h"
#include "test_streaming_assert.h"

#include "lsxcommon/inference_gpu.h"
#include "lsxcommon/model.h"

#include "lsxcommon/gemma_dense_12b_constants.h"
#include "lsxcommon/gemma_dense_31b_constants.h"
#include "lsxcommon/gemma_dense_constants.h"
#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/gemma_dense_e4b_constants.h"
#include "lsxcommon/model_factory.h"

#include "test_gemma_dense_e4b_fixture.h"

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

// ── The model stage on an `int8-w8a16` tree ────────────────────────────────
//
// The profile is a STORAGE change, so the lifecycle contract is unchanged — but
// every handle the decode reads is a different object, and a missed one is a
// null plane (crash) or an un-uploaded one (fluent garbage). A dispatch mistake
// here does NOT fail to compile; it produces wrong tokens. That is why this case
// runs the same body as the NVFP4 stage — load, decode, determinism, streaming,
// cancellation — on a tree whose every 2-D weight is I8.
//
// Two things this case deliberately does NOT assert, and why:
//
//   * `ArtifactProfile()` is EMPTY here. It reads `artifact.fb`, which the
//     lsxforge PUBLISH step writes after the converter (`main.cpp` ScanArtifact
//     Tree); the family converter never writes one. A fixture tree is therefore
//     `synthetic` by contract and has no profile to report. The encoding is
//     proven instead by (a) the tree holding no NVFP4 triple at all — the loader
//     refuses an encoding-less layer, pinned by test_gemma_dense_e4b_loader —
//     and (b) the on-disk-versus-resident bound below.
//   * The token ids are not compared to a golden. This is a synthetic
//     checkpoint; the Paris/FSI/CODE/DET goldens belong to the real weights and
//     run as their own ctest targets.
namespace {

// TWO spellings, and they are not interchangeable:
//   * the checkpoint directory's leaf name is what the converter copies into
//     `model.index.json` as `"model"` — the store spells it `medgemma-2-E4B-it`;
//   * `ModelInitConfig::model_type` is the REGISTRY key the factory looks up,
//     which is the manifest's `model_type`: `medgemma-2-e4b-it`.
// Using one for both is a factory miss ("no registered model for type ..."), and
// using the registry key as the directory would make the emitted index name a
// model the store does not have.
constexpr const char *kVaultDir = "medgemma-2-E4B-it";
constexpr const char *kModelType = "medgemma-2-e4b-it";

std::filesystem::path BuildConvertedInt8Fixture()
{
    namespace fs = std::filesystem;
    auto root = fs::temp_directory_path() / "gemma_e4b_model_int8_test";
    fs::remove_all(root);
    const auto tmp = root / kVaultDir;
    fs::create_directories(tmp);
    synthtest::WriteSafetensors(tmp, "model.safetensors",
                                gemma_e4b_test::BuildSyntheticGemmaE4BModel());
    gemma_e4b_test::WriteConfig(tmp);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
                  tmp / "tokenizer.json");
    const auto out = tmp / "out";
    lsxcommon::gemma_dense::GemmaDenseConvertOptions opts;
    opts.profile = lsxcommon::CodecProfile::kInt8W8A16;
    const auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
        tmp.string(), out.string(), opts);
    REQUIRE(st.ok());
    return out;
}

// Bytes the tree actually holds on disk (Arrow footers included). Used as the
// scale for the residency bound: an int8 tree is ~1 byte per weight plus one F32
// per row, so a loader that dequantised to BF16 at load would sit far ABOVE this
// number, and a loader that uploaded nothing would sit far below it.
//
// RECURSIVE on purpose: the weights live under `pinned/`, so a flat iteration
// counts one index file and three tokenizer blobs. Measured 2026-12-08: the flat
// version reported `disk=1046` bytes against `resident=232592`, which reads as a
// loader that uploaded 200x the tree.
std::uint64_t TreeDiskBytes(const std::filesystem::path &dir)
{
    std::uint64_t total = 0;
    for (const auto &e :
         std::filesystem::recursive_directory_iterator(dir))
        if (e.is_regular_file()) total += e.file_size();
    return total;
}

} // namespace

TEST_CASE("medgemma-2-E4B model stage: an int8-w8a16 tree generates and stays "
          "deterministic", "[gemma_e4b][model]")
{
    const auto out = BuildConvertedInt8Fixture();

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    // Fixture: built by the family converter into a temporary directory, so it
    // predates artifact.fb. The storage resolve and the codec gate are skipped
    // explicitly; the gate itself is pinned by test_load_codec_gate.
    cfg.synthetic = true;
    cfg.model_type = kModelType;

    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    // The resident weight set is the int8 payload, not a BF16 dequantisation of
    // it. This is the ONE assertion that catches "the load silently widened the
    // planes": a 2x number here is a 2x VRAM bill on a 10.55 GiB pool, and it is
    // invisible to the token stream.
    const std::uint64_t disk = TreeDiskBytes(out);
    const std::uint64_t resident = model->ResidentWeightBytes();
    INFO("resident=" << resident << " disk=" << disk);
    REQUIRE(disk > 0);
    CHECK(resident <= disk * 3 / 2);
    CHECK(resident >= disk * 3 / 10);

    lsxcommon::ModelRequest req;
    req.input_ids = {10, 11, 12, 13, 14};
    req.max_gen_tokens = 3;

    const auto r1 = model->Infer(req);
    INFO(r1.error_msg);
    REQUIRE(r1.ok);
    CHECK(!r1.gen_tokens.empty());
    CHECK(r1.num_layers == gemma_e4b_test::TestCfg().num_layers);
    CHECK(r1.weight_resident_bytes > 0);

    // A second, independently loaded instance must produce the same bits: the
    // int8 path dequantises inside the epilogue with a fixed-geometry reduction,
    // so a nondeterministic one would show here.
    auto model2 = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model2 != nullptr);
    REQUIRE(model2->Load());
    const auto r2 = model2->Infer(req);
    INFO(r2.error_msg);
    REQUIRE(r2.ok);
    CHECK(r1.gen_tokens == r2.gen_tokens);
    REQUIRE(r1.final_logits.size() == r2.final_logits.size());
    for (size_t i = 0; i < r1.final_logits.size(); ++i) {
        INFO("first differing logit at " << i);
        REQUIRE(r1.final_logits[i] == r2.final_logits[i]);
    }

    model2->Unload();
    model->Unload();
    std::filesystem::remove_all(out.parent_path().parent_path());
}

TEST_CASE("medgemma-2-E4B model stage: an int8 tree streams one emit per token "
          "and honours a pre-set abort", "[gemma_e4b][model]")
{
    // `--serve` consumes the stream exclusively, so a family that never emits
    // delivers an empty response and cannot be cancelled. Pinned on the int8
    // tree because that is the profile this board runs.
    const auto out = BuildConvertedInt8Fixture();

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = kModelType;

    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    lsxcommon::ModelRequest req;
    req.input_ids = {10, 11, 12};
    req.max_gen_tokens = 3;

    std::vector<std::int32_t> emitted;
    req.token_callback = [&emitted](const lsxcommon::TokenChunk &c) {
        emitted.push_back(static_cast<std::int32_t>(c.token_id));
    };

    const auto r = model->Infer(req);
    INFO(r.error_msg);
    REQUIRE(r.ok);
    INFO("emitted " << emitted.size() << ", tokens " << r.gen_tokens.size());
    CHECK(!emitted.empty());
    // One emit per decoded token, in order, with the same ids.
    CHECK(emitted.size() == r.gen_tokens.size());
    for (size_t i = 0; i < emitted.size() && i < r.gen_tokens.size(); ++i)
        CHECK(emitted[i] == r.gen_tokens[i]);

    // Cancelability. This used to assert `gen_tokens.empty()` for a pre-set
    // flag, which is STRICTER than the contract this tree actually implements
    // and stricter than the shared helper every other family is held to: the
    // first token comes out of the prefill step, and the flag is tested between
    // steps, so a pre-set abort yields ONE token, not zero. Measured
    // 2026-12-08 (`aborted: ok=1 tokens=1 emitted=1`) — a real behaviour, not a
    // defect: `--serve` needs "stops promptly and reports what it produced",
    // and a caller that demanded zero would be demanding that the prefill not
    // happen at all.
    //
    // Using the shared assertion instead of a hand-rolled one also buys the
    // cases I did not write: a MID-generation abort, and a control run that
    // must produce the full budget.
    // CANONICAL budget/stop_after (24/2), not a tightened pair. The helper's
    // first assertion is `gen_tokens.size() < budget`, so a budget of 1 is
    // unsatisfiable BY CONSTRUCTION — there is no run that produces fewer than
    // one token while also producing one. Measured 2026-12-08: `1 < 1` failed on
    // the mid-generation case, which is the assertion doing its job.
    ExpectCooperativeCancelStops(*model, req);

    model->Unload();
    std::filesystem::remove_all(out.parent_path().parent_path());
}
