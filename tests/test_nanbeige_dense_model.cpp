#include <catch2/catch_all.hpp>

#include <lsxcommon/codec_profile.h>
#include <lsxcommon/model_factory.h>
#include <lsxcommon/nanbeige_dense_convert.h>

#include "test_nanbeige_dense_fixture.h"
#include "test_streaming_assert.h"

#include <cmath>
#include <filesystem>
#include <memory>

using namespace lsxcommon;

namespace {

std::filesystem::path BuildConvertedFixture(const char *name)
{
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / name;
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    nbtest::WriteSyntheticCheckpoint(tmp);
    auto st = nanbeige::ConvertNanbeigeModel(
        tmp.string(), tmp.string(), CodecProfile::kInt8W8A16);
    INFO(st.ToString());
    REQUIRE(st.ok());
    return tmp;
}

ModelInitConfig SyntheticConfig(const std::filesystem::path &tmp)
{
    ModelInitConfig cfg;
    cfg.model_path = tmp.string();
    cfg.synthetic = true;
    cfg.model_type = "nanbeige4.3-3b";
    return cfg;
}

} // namespace

TEST_CASE("nanbeige model type autodetects from the converted index",
          "[nanbeige][model]")
{
    const auto tmp = BuildConvertedFixture("nanbeige_model_detect_test");
    CHECK(LsxModelFactory::DetectType(tmp.string()) == "nanbeige4.3-3b");
    std::filesystem::remove_all(tmp);
}

TEST_CASE("nanbeige model loads, infers, streams and is deterministic",
          "[nanbeige][model]")
{
    const auto tmp = BuildConvertedFixture("nanbeige_model_test");
    auto cfg = SyntheticConfig(tmp);
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "nanbeige4.3-3b");
    REQUIRE(model->Load());

    ModelRequest req;
    req.input_ids = {10, 11, 12, 13, 14};
    req.max_gen_tokens = 3;
    req.ignore_eos = true;

    auto r1 = model->Infer(req);
    REQUIRE(r1.ok);
    REQUIRE(r1.gen_tokens.size() == 3);
    CHECK(r1.num_layers == nbtest::TestCfg().num_layers);

    auto model2 = LsxModelFactory::Create(cfg);
    REQUIRE(model2 != nullptr);
    REQUIRE(model2->Load());
    auto r2 = model2->Infer(req);
    REQUIRE(r2.ok);
    CHECK(r1.gen_tokens == r2.gen_tokens);
    REQUIRE(r1.final_logits.size() == r2.final_logits.size());
    for (size_t i = 0; i < r1.final_logits.size(); ++i)
        CHECK(r1.final_logits[i] == r2.final_logits[i]);

    ExpectStreamMatchesTokens(*model, req);

    model2->Unload();
    model->Unload();
    std::filesystem::remove_all(tmp);
}

TEST_CASE("nanbeige honours cooperative cancel", "[nanbeige][model][lifecycle]")
{
    const auto tmp = BuildConvertedFixture("nanbeige_model_cancel_test");
    auto cfg = SyntheticConfig(tmp);
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    ModelRequest req;
    req.input_ids = {10, 11, 12, 13, 14};
    ExpectCooperativeCancelStops(*model, req);

    model->Unload();
    std::filesystem::remove_all(tmp);
}

TEST_CASE("nanbeige continuation appends to all loop KV slots like a fresh prefill",
          "[nanbeige][model]")
{
    const auto tmp = BuildConvertedFixture("nanbeige_model_cont_test");
    auto cfg = SyntheticConfig(tmp);
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    ModelRequest req;
    req.input_ids = {10, 11, 12, 13, 14};
    req.max_gen_tokens = 3;
    req.ignore_eos = true;
    const auto r1 = model->Infer(req);
    REQUIRE(r1.ok);
    REQUIRE(r1.gen_tokens.size() == 3);

    ModelRequest cont;
    cont.input_ids = r1.gen_tokens;
    cont.max_gen_tokens = 3;
    cont.ignore_eos = true;
    const auto r2 = model->Infer(cont);
    REQUIRE(r2.ok);
    model->Unload();

    auto fresh = LsxModelFactory::Create(cfg);
    REQUIRE(fresh != nullptr);
    REQUIRE(fresh->Load());
    ModelRequest same;
    same.input_ids = req.input_ids;
    same.input_ids.insert(same.input_ids.end(), r1.gen_tokens.begin(),
                          r1.gen_tokens.end());
    same.max_gen_tokens = 3;
    same.ignore_eos = true;
    const auto r3 = fresh->Infer(same);
    REQUIRE(r3.ok);
    fresh->Unload();

    CHECK(r2.gen_tokens == r3.gen_tokens);
    REQUIRE(r2.final_logits.size() == r3.final_logits.size());
    double max_abs = 0.0;
    for (size_t i = 0; i < r2.final_logits.size(); ++i)
        max_abs = std::max(max_abs,
                           (double)std::abs(r2.final_logits[i] -
                                            r3.final_logits[i]));
    INFO("max logit delta = " << max_abs);
    CHECK(max_abs < 1e-3);
    CHECK(r2.kv_slots_used == r3.kv_slots_used);

    std::filesystem::remove_all(tmp);
}
