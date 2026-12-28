// Kimi-K2.6 — frozen passport + factory/lifecycle test (Model Ingestion
// Protocol steps 3 and 8).
//
// K2.6 is the same DeepseekV3-style KimiK25 tower as K2.7-Code: 61 layers,
// hidden 7168, MLA (kv_lora 512 / q_lora 1536 / qk_nope 128 / qk_rope 64 /
// v_head 128), 384 routed experts top-8 + 1 shared, first layer dense.
// It therefore reuses the family converter, loader, expert store, kernels and
// tool codec; this row owns only its identity and its re-declared passport.
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <string>

#include "test_manifest_query_root.h"

#include "test_kimi_moe_fixture.h"
#include "kimi_moe_k26_model.h"
#include "kimi_moe_k26_constants.h"
#include "lsxcommon/kimi_moe_convert.h"
#include "lsxcommon/kimi_moe_load.h"
#include "lsxcommon/model_factory.h"

namespace fs = std::filesystem;

using namespace lsxcommon;

namespace {

std::string BuildConvertedFixture()
{
    auto in = fs::temp_directory_path() / "kimi_k26_model_in";
    auto out = fs::temp_directory_path() / "kimi_k26_model_out";
    std::error_code ec;
    fs::remove_all(in, ec);
    fs::remove_all(out, ec);
    fs::create_directories(in);

    kimitest::WriteKimiConfig(in);
    kimitest::WriteSafetensors(in, "model-00001-of-00001.safetensors",
                               kimitest::BuildSyntheticKimiModel(3));
    kimitest::WriteKimiTokenizerFiles(in);
    REQUIRE(lsxcommon::kimi::ConvertKimiModel(in.string(), out).ok());
    return out.string();
}

} // namespace

TEST_CASE("Kimi-K2.6 passport is pinned against the K2.7 sibling",
          "[kimi_k26][model]")
{
    using namespace lsxcommon::kimi_k26::frozen;
    // The two checkpoints are architecturally identical, so the numbers MUST
    // agree; they are re-declared rather than shared because the independence
    // guard gives each registered model its own namespace.
    CHECK(kHidden == lsxcommon::kimi::kKimiHidden);
    CHECK(kNumLayers == lsxcommon::kimi::kKimiNumLayers);
    CHECK(kNumHeads == lsxcommon::kimi::kKimiNumHeads);
    CHECK(kKvLoraRank == lsxcommon::kimi::kKimiKvLoraRank);
    CHECK(kQLoraRank == lsxcommon::kimi::kKimiQLoraRank);
    CHECK(kQkNope == lsxcommon::kimi::kKimiQkNope);
    CHECK(kQkRope == lsxcommon::kimi::kKimiQkRope);
    CHECK(kHeadV == lsxcommon::kimi::kKimiHeadV);
    CHECK(kMoeIntermediate == lsxcommon::kimi::kKimiMoeIntermediate);
    CHECK(kDenseIntermediate == lsxcommon::kimi::kKimiDenseIntermediate);
    CHECK(kNumRouted == lsxcommon::kimi::kKimiNumRouted);
    CHECK(kNumShared == lsxcommon::kimi::kKimiNumShared);
    CHECK(kTopK == lsxcommon::kimi::kKimiTopK);
    CHECK(kVocab == lsxcommon::kimi::kKimiVocab);
    CHECK(kFirstKDenseReplace == lsxcommon::kimi::kKimiFirstKDenseReplace);
    CHECK(kEosTokenId == lsxcommon::kimi::kKimiEosTokenId);
    CHECK(kPadTokenId == lsxcommon::kimi::kKimiPadTokenId);
    CHECK(kRoutedScalingFactor == lsxcommon::kimi::kKimiRoutedScalingFactor);
    CHECK(kRmsEps == lsxcommon::kimi::kKimiRmsEps);
    CHECK(kRopeTheta == lsxcommon::kimi::kKimiRopeTheta);
    CHECK(kYarnFactor == lsxcommon::kimi::kKimiYarnFactor);
    CHECK(kYarnOriginalMaxPos == lsxcommon::kimi::kKimiYarnOriginalMaxPos);
    CHECK(std::string(kModelType) == "kimi-k2.6");
}

TEST_CASE("Kimi-K2.6 model type is registered in the factory",
          "[kimi_k26][model]")
{
    EnsureModelRegistry();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_type = "kimi-k2.6";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "kimi-k2.6");
}

TEST_CASE("Kimi-K2.6 lifecycle on a synthetic fixture", "[kimi_k26][model]")
{
    EnsureModelRegistry();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = BuildConvertedFixture();
    cfg.synthetic = true;
    cfg.model_type = "kimi-k2.6";
    auto m = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(m != nullptr);

    // The 3-layer/64-vocab fixture cannot satisfy the frozen 61-layer
    // passport: Load must fail cleanly and leave no resident weights.
    CHECK_FALSE(m->Load());
    CHECK(m->ResidentWeightBytes() == 0);
    m->Unload();
}
