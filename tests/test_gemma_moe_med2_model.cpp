// medgemma-2-26B-A4B-it: frozen-passport + registration + decode test (Model
// Ingestion Protocol steps 3 and 8).
//
// The checkpoint is `Gemma4ForConditionalGeneration` over the SAME MoE text
// tower as gemma-4-26B-A4B-it: 30 layers / 2816 wide / 16 Q heads (256) + 2
// global KV heads (512) / 128 routed experts top-8 / 1024 sliding window / five
// full-attention layers at 5, 11, 17, 23, 29. One converter, one loader and one
// kernel set serve both; only the passport each class validates the converted
// tree against keeps them apart — which is exactly why this row needs its own
// header and namespace (model-independence invariant).
//
// What differs from the sibling is DATA, not shape: a different vision tower
// (1120 soft tokens/image instead of 280), a different tokenizer era
// (transformers 5.16.1) and different weights. Its chat template is
// byte-identical to the sibling's, so the generation frame is the FAMILY one
// (gemma::kFraming with the empty thinking channel) — NOT the channel-free frame
// medgemma-2-E4B-it needs.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <filesystem>
#include <string>
#include <vector>

#include "test_manifest_query_root.h"

#include "test_gemma_moe_fixture.h"
#include "test_streaming_assert.h"

#include "gemma_moe_med2_model.h"
#include "lsxcommon/gemma_moe_convert.h"
#include "lsxcommon/gemma_moe_load.h"
#include "lsxcommon/gemma_moe_med2_constants.h"
#include "lsxcommon/model_factory.h"
#include "lsxcommon/synthetic_geometry.h"

namespace fs = std::filesystem;

namespace {

// A `GemmaTopology` carrying exactly the numbers this checkpoint's config.json
// declares. Kept here on purpose: if the passport and this table ever disagree,
// the passport is wrong, not the test.
lsxcommon::gemma::GemmaTopology TopologyMed2()
{
    using namespace lsxcommon::gemma_med2::frozen;
    lsxcommon::gemma::GemmaTopology t;
    t.num_layers = kNumLayers;
    t.hidden_size = kHiddenSize;
    t.intermediate_size = kIntermediateSize;
    t.moe_intermediate_size = kMoeIntermediateSize;
    t.vocab_size = kVocabSize;
    t.num_attention_heads = kNumHeads;
    t.num_key_value_heads = kNumKVHeads;
    t.num_global_key_value_heads = kNumGlobalKVHeads;
    t.head_dim = kHeadDim;
    t.global_head_dim = kGlobalHeadDim;
    t.sliding_window = kSlidingWindow;
    t.num_experts = kNumExperts;
    t.top_k_experts = kTopK;
    t.rms_norm_eps = static_cast<float>(kRmsNormEps);
    t.rope_theta_sliding = static_cast<float>(kRopeThetaSliding);
    t.rope_theta_full = static_cast<float>(kRopeThetaFull);
    t.partial_rotary_factor = static_cast<float>(kPartialRotaryFactor);
    t.final_logit_softcapping = kFinalLogitSoftcap;
    t.bos_id = kBosId;
    t.pad_id = kPadId;
    t.eos_ids.assign(kEosIds.begin(), kEosIds.end());
    for (int l = 0; l < kNumLayers; ++l)
        t.layer_types.push_back((l + 1) % kFullLayerPeriod == 0
                                    ? "full_attention"
                                    : "sliding_attention");
    return t;
}

fs::path MakeConvertedSynthetic()
{
    auto tmp = fs::temp_directory_path() / "medgemma26b_model_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    auto tensors = gemmatest::BuildSyntheticGemmaModel();
    gemmatest::WriteSafetensors(tmp, "model.safetensors", tensors);
    gemmatest::WriteConfig(tmp);
    std::filesystem::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
                               tmp / "tokenizer.json");
    auto out = tmp / "out";
    REQUIRE(lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string())
                .ok());
    return out;
}

} // namespace

TEST_CASE("medgemma-2-26B passport: the geometry invariants are the "
          "checkpoint's",
          "[gemma_med2][model]")
{
    using namespace lsxcommon::gemma_med2::frozen;

    // config.json text_config, 2026-12-06.
    CHECK(kHiddenSize == 2816);
    CHECK(kNumLayers == 30);
    CHECK(kNumHeads == 16);
    CHECK(kNumKVHeads == 8);
    CHECK(kNumGlobalKVHeads == 2);
    CHECK(kHeadDim == 256);
    CHECK(kGlobalHeadDim == 512);
    CHECK(kIntermediateSize == 2112);
    CHECK(kMoeIntermediateSize == 704);
    CHECK(kVocabSize == 262144);
    CHECK(kNumExperts == 128);
    CHECK(kTopK == 8);
    CHECK(kSlidingWindow == 1024);

    // Derived geometry: the 5:1 pattern divides the depth exactly and leaves a
    // single full layer in each period.
    CHECK(kFullLayerPeriod == 6);
    CHECK(kNumFullLayers == 5);
    CHECK(kNumSlidingLayers == 25);
    CHECK(kFullRotaryAngles == 64);   // 0.25 * global_head_dim / 2

    // Semantics that change the answer if a converter/driver drops them.
    CHECK(kAttentionKEqV);            // full layers ship no v_proj
    CHECK(kTieWordEmbeddings);        // embed table IS the head
    CHECK(kFinalLogitSoftcap == 30.0f);
    CHECK(kAttentionScale == 1.0f);   // per-head QK-norm, no score scale

    // Special ids come from text_config + generation_config.
    CHECK(kBosId == 2);
    CHECK(kPadId == 0);
    CHECK(std::vector<int32_t>(kEosIds.begin(), kEosIds.end()) ==
          std::vector<int32_t>({1, 106, 50}));

    // The full-attention layers are (l + 1) % 6 == 0; config.json's
    // `per_layer_config` names the same five indices.
    std::vector<int> full;
    for (int l = 0; l < kNumLayers; ++l)
        if ((l + 1) % kFullLayerPeriod == 0) full.push_back(l);
    CHECK(full == std::vector<int>({5, 11, 17, 23, 29}));
    CHECK(static_cast<int>(full.size()) == kNumFullLayers);
}

TEST_CASE("medgemma-2-26B passport: pinned against the MoE sibling's numbers",
          "[gemma_med2][model]")
{
    // The two checkpoints are architecturally identical, so the numbers MUST
    // agree; they are re-declared rather than shared because the independence
    // guard gives each registered model its own namespace (the nemotron
    // BF16/NVFP4 pair is the precedent). This case is the pin: a sibling whose
    // geometry moves without a measurement here fails, instead of two rows
    // silently describing different towers.
    using namespace lsxcommon::gemma_med2::frozen;
    CHECK(kHiddenSize == lsxcommon::gemma::kGemmaHidden);
    CHECK(kNumLayers == lsxcommon::gemma::kGemmaNumLayers);
    CHECK(kNumHeads == lsxcommon::gemma::kGemmaNumHeads);
    CHECK(kNumKVHeads == lsxcommon::gemma::kGemmaKVHeads);
    CHECK(kNumGlobalKVHeads == lsxcommon::gemma::kGemmaGlobalKVHeads);
    CHECK(kHeadDim == lsxcommon::gemma::kGemmaHeadDim);
    CHECK(kGlobalHeadDim == lsxcommon::gemma::kGemmaGlobalHeadDim);
    CHECK(kNumExperts == lsxcommon::gemma::kGemmaNumExperts);
    CHECK(kTopK == lsxcommon::gemma::kGemmaTopK);

    // ... and the namespace is NOT the sibling's: one header per registered
    // model is what keeps a tuning change from reaching the other row.
    CHECK(std::string(lsxcommon::gemma_med2::frozen::kModelType) ==
          "medgemma-2-26b-a4b-it");
    CHECK(std::string(lsxcommon::gemma_med2::frozen::kModelType) !=
          "gemma-4-26b-a4b-it");
}

TEST_CASE("medgemma-2-26B passport: the geometry gate accepts only its own tree",
          "[gemma_med2][model]")
{
    using lsxcommon::Gemma4_Med2_26BA4BModel;

    const auto good = TopologyMed2();
    CHECK(Gemma4_Med2_26BA4BModel::GeometryMismatch(good).empty());

    // A converted tree of a DIFFERENT member is refused: the dense E4B tower
    // (42 layers / 2560 wide / 8 heads / window 512), and the dense 31B.
    SECTION("the medgemma-2-E4B dense tower") {
        auto t = good;
        t.num_layers = 42;
        t.hidden_size = 2560;
        t.num_attention_heads = 8;
        t.num_key_value_heads = 2;
        t.head_dim = 256;
        t.sliding_window = 512;
        t.intermediate_size = 10240;
        const auto m = Gemma4_Med2_26BA4BModel::GeometryMismatch(t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("hidden_size") != std::string::npos);
    }
    SECTION("the dense 31B tower") {
        auto t = good;
        t.num_layers = 62;
        t.hidden_size = 5376;
        CHECK_FALSE(Gemma4_Med2_26BA4BModel::GeometryMismatch(t).empty());
    }
    // A near-miss of THIS tower: one field at a time, each is a way to decode
    // plausible garbage.
    SECTION("expert count") {
        auto t = good;
        t.num_experts = 64;
        const auto m = Gemma4_Med2_26BA4BModel::GeometryMismatch(t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("num_experts") != std::string::npos);
    }
    SECTION("top-k") {
        auto t = good;
        t.top_k_experts = 4;
        const auto m = Gemma4_Med2_26BA4BModel::GeometryMismatch(t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("top_k_experts") != std::string::npos);
    }
    SECTION("sliding window (the E4B value, not this member's 1024)") {
        auto t = good;
        t.sliding_window = 512;
        const auto m = Gemma4_Med2_26BA4BModel::GeometryMismatch(t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("sliding_window") != std::string::npos);
    }
    SECTION("MoE intermediate width") {
        auto t = good;
        t.moe_intermediate_size = 512;
        const auto m = Gemma4_Med2_26BA4BModel::GeometryMismatch(t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("moe_intermediate_size") != std::string::npos);
    }
    SECTION("global head width") {
        auto t = good;
        t.global_head_dim = 256;
        CHECK_FALSE(Gemma4_Med2_26BA4BModel::GeometryMismatch(t).empty());
    }
    SECTION("the 5:1 attention pattern") {
        auto t = good;
        t.layer_types[11] = "sliding_attention";   // a full layer demoted
        const auto m = Gemma4_Med2_26BA4BModel::GeometryMismatch(t);
        CHECK_FALSE(m.empty());
        CHECK(m.find("layer_types") != std::string::npos);
    }
    SECTION("a tree with no layer types at all") {
        auto t = good;
        t.layer_types.clear();
        CHECK_FALSE(Gemma4_Med2_26BA4BModel::GeometryMismatch(t).empty());
    }
    SECTION("the soft cap") {
        auto t = good;
        t.final_logit_softcapping = 15.0f;
        CHECK_FALSE(Gemma4_Med2_26BA4BModel::GeometryMismatch(t).empty());
    }
    SECTION("rope theta") {
        auto t = good;
        t.rope_theta_full = 500000.0f;
        CHECK_FALSE(Gemma4_Med2_26BA4BModel::GeometryMismatch(t).empty());
    }
}

TEST_CASE("medgemma-2-26B: the factory serves the registered kType",
          "[gemma_med2][model]")
{
    CHECK(lsxcommon::Gemma4_Med2_26BA4BModel::kType ==
          "medgemma-2-26b-a4b-it");

    lsxcommon::EnsureModelRegistry();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_type = lsxcommon::Gemma4_Med2_26BA4BModel::kType;
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "medgemma-2-26b-a4b-it");

    // The MoE sibling and the dense members still resolve to their OWN classes:
    // this passport must not have captured the family.
    for (const char *sibling : {"gemma-4-26b-a4b-it", "gemma-4-31b-it",
                                "medgemma-2-e4b-it"}) {
        lsxcommon::ModelInitConfig c2;
        c2.model_type = sibling;
        auto s = lsxcommon::LsxModelFactory::Create(c2);
        INFO(sibling);
        REQUIRE(s != nullptr);
        CHECK(s->Type() == sibling);
        CHECK(s->Type() != model->Type());
    }
}

TEST_CASE("medgemma-2-26B: the real config.json parses to this passport",
          "[gemma_med2][model]")
{
    const auto dir = manifest_query::SourceDirFor("medgemma-2-26b-a4b-it");
    if (dir.empty()) SKIP("medgemma-2-26b-a4b-it has no manifest row");
    const auto cfg = dir / "config.json";
    if (!fs::exists(cfg)) SKIP("no checkpoint config at " + cfg.string());

    auto top = lsxcommon::gemma::load_gemma_topology(cfg.string());
    REQUIRE(top.error_msg.empty());
    CHECK(top.num_global_key_value_heads == 2);   // spelled in this config
    const auto mismatch = lsxcommon::Gemma4_Med2_26BA4BModel::GeometryMismatch(top);
    INFO("mismatch: " << mismatch);
    CHECK(mismatch.empty());
}

TEST_CASE("medgemma-2-26B loads its converted tree and decodes deterministically",
          "[gemma_med2][model]")
{
    // The synthetic fixture is tiny by construction; the geometry gate's
    // synthetic escape hatch is a runtime env var, exactly like the converter's.
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    auto out = MakeConvertedSynthetic();

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    // Fixture: this tree was built by the family converter into a temporary
    // directory, so it predates artifact.fb. The storage resolve and the codec
    // gate are skipped explicitly.
    cfg.synthetic = true;
    cfg.model_type = "medgemma-2-26b-a4b-it";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Type() == "medgemma-2-26b-a4b-it");
    REQUIRE(model->Load());

    lsxcommon::ModelRequest req;
    req.input_ids = {0, 3, 5, 7};
    req.max_gen_tokens = 2;
    auto r = model->Infer(req);
    if (!r.ok) FAIL("Infer failed: " << r.error_msg);
    CHECK(r.gen_tokens.size() >= 1);
    CHECK(r.gen_tokens.size() <= 2);

    // Determinism: a second identical run must be bit-exact, and the resident
    // footprint must be reported (it drives the governor lease).
    auto r2 = model->Infer(req);
    if (!r2.ok) FAIL("second Infer failed: " << r2.error_msg);
    CHECK(r2.gen_tokens == r.gen_tokens);
    REQUIRE(r.final_logits.size() == r2.final_logits.size());
    CHECK(std::memcmp(r.final_logits.data(), r2.final_logits.data(),
                      r.final_logits.size() * sizeof(float)) == 0);
    CHECK(r.weight_resident_bytes > 0);

    ExpectStreamMatchesTokens(*model, req);

    model->Unload();
    fs::remove_all(out.parent_path());
    unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
}

TEST_CASE("medgemma-2-26B honours cooperative cancel", "[gemma_med2][model]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    auto out = MakeConvertedSynthetic();

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "medgemma-2-26b-a4b-it";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    lsxcommon::ModelRequest req;
    req.input_ids = {0, 3, 5, 7};
    ExpectCooperativeCancelStops(*model, req);

    model->Unload();
    fs::remove_all(out.parent_path());
    unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
}

// ── The synthetic fixture must be a NUMERIC probe, not a NaN pump ──────────
//
// The family fixture builds every tensor from raw pseudo-random 16-bit
// patterns. Those are finite but astronomically scaled (the first eight rows
// read 0.0, 1.1e35, -1.8e31, 2.8e27, ...), so an RMSNorm weight of that
// magnitude drives x^2 past FLT_MAX two layers later and the logits become
// NaN. The old failure mode was silent in the worst way: NaN logits make
// argmax return its -1 sentinel, and -1 then indexes the embedding table one
// row before its base — an out-of-bounds READ that poisons the CUDA context and
// makes every later case in the binary fail (OPEN_TASKS A3.7 recorded the
// symptom, "the gather indexes just outside the NVFP4 embed planes"). Bound the
// fixture instead of masking the gather.
TEST_CASE("medgemma-2-26B: the synthetic fixture carries finite, bounded values",
          "[gemma_med2][model][fixture]")
{
    const auto tensors = gemmatest::BuildSyntheticGemmaModel();
    REQUIRE_FALSE(tensors.empty());
    std::size_t checked = 0, offenders = 0;
    std::string first_offender;
    for (const auto &t : tensors) {
        if (t.dtype != "BF16") continue;
        const auto *v = reinterpret_cast<const uint16_t *>(t.data.data());
        const std::size_t n = t.data.size() / 2;
        for (std::size_t i = 0; i < n; ++i) {
            // BF16 -> float by bit shift (exact, no rounding involved).
            const uint32_t bits = static_cast<uint32_t>(v[i]) << 16;
            float f = 0.f;
            std::memcpy(&f, &bits, 4);
            ++checked;
            if (!std::isfinite(f) || std::fabs(f) > 8.0f) {
                ++offenders;
                if (first_offender.empty())
                    first_offender = t.name + "[" + std::to_string(i) +
                                     "]=" + std::to_string(f);
            }
        }
    }
    INFO("checked " << checked << " bf16 values; first offender: "
                    << first_offender);
    // A decode test needs weights whose products stay inside float range:
    // RMSNorm divides by the row RMS and multiplies by the weight, so a
    // |w| ~ 1e35 (which the raw pattern produced) is not "large", it is
    // unrepresentable one layer later.
    CHECK(offenders == 0);
}

// ── An out-of-vocabulary id must be REFUSED, never gathered ────────────────
//
// The embedding gather indexes `packed[token * (hidden/2)]`, so a caller passing
// an id >= vocab reads past the plane and one passing -1 reads BEFORE it. Both
// are out-of-bounds device reads: the first kills the CUDA context for every
// later request in the process, the second silently returns another row's
// weights. The contract is that such a request fails cleanly and the next
// request still works.
TEST_CASE("medgemma-2-26B: an out-of-vocabulary input id fails cleanly",
          "[gemma_med2][model]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    auto out = MakeConvertedSynthetic();

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "medgemma-2-26b-a4b-it";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    for (const int32_t bad : {std::numeric_limits<int32_t>::min(), -1, 64,
                              1 << 20}) {
        lsxcommon::ModelRequest req;
        req.input_ids = {0, 3, bad, 7};
        req.max_gen_tokens = 1;
        const auto r = model->Infer(req);
        INFO("id " << bad);
        CHECK_FALSE(r.ok);
        CHECK_FALSE(r.error_msg.empty());
    }

    // ... and the failure must not have poisoned the context: a valid request
    // still decodes afterwards.
    lsxcommon::ModelRequest good;
    good.input_ids = {0, 3, 5, 7};
    good.max_gen_tokens = 2;
    const auto ok = model->Infer(good);
    if (!ok.ok) FAIL("Infer after rejected ids: " << ok.error_msg);
    CHECK_FALSE(ok.gen_tokens.empty());

    model->Unload();
    fs::remove_all(out.parent_path());
    unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
}
