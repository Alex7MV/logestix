// ZONOS3-Small loader/model stage on a synthetic converted tree.
#include <catch2/catch_test_macros.hpp>

#include "test_zonos_moe_fixture.h"
#include "test_streaming_assert.h"

#include "lsxcommon/model_factory.h"
#include "lsxcommon/zonos_moe_convert.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace {

std::filesystem::path ConvertFixture()
{
    const auto root = std::filesystem::temp_directory_path() / "zonos_model_src";
    const auto out = std::filesystem::temp_directory_path() / "zonos_model_artifact";
    std::filesystem::remove_all(out);
    zonostest::MakeSynthetic(root);
    auto st = lsxcommon::zonos::ConvertZonosMoeModel(root.string(), out);
    REQUIRE(st.ok());
    return out;
}

} // namespace

TEST_CASE("zonos synthetic model loads and decodes deterministically",
          "[zonos][model]")
{
    const auto artifact = ConvertFixture();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = artifact.string();
    cfg.model_type = "zonos3-small";
    cfg.synthetic = true;
    cfg.fast_math_mode = lsxcommon::FastMathMode::kOff;
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    std::vector<int32_t> ids;
    REQUIRE(model->BuildPromptInputIds(model->Tokenizer(),
                                       "The capital of France is", ids));
    REQUIRE(!ids.empty());
    CHECK(ids.front() == 2);

    lsxcommon::ModelRequest req;
    req.input_ids = ids;
    req.max_gen_tokens = 4;
    req.ignore_eos = true;
    const auto a = model->Infer(req);
    const auto b = model->Infer(req);
    REQUIRE(a.ok);
    REQUIRE(b.ok);
    CHECK(a.gen_tokens.size() == 4);
    CHECK(a.gen_tokens == b.gen_tokens);
    REQUIRE(a.final_logits.size() == 41088);
    CHECK(a.final_logits == b.final_logits);
    CHECK(a.first_gen_tok_id == a.gen_tokens.front());
    CHECK(a.num_layers == 4);
    CHECK(a.weight_resident_bytes > 0);
    CHECK(a.expert_cache_slots > 0);

    ExpectStreamMatchesTokens(*model, req);
    ExpectCooperativeCancelStops(*model, req, 4, 2);

    auto sampled_req = req;
    sampled_req.sampling.temperature = 0.8f;
    sampled_req.sampling.top_p = 0.95f;
    sampled_req.sampling.top_k = 40;
    sampled_req.sampling.seed = 123;
    const auto s1 = model->Infer(sampled_req);
    const auto s2 = model->Infer(sampled_req);
    REQUIRE(s1.ok);
    REQUIRE(s2.ok);
    CHECK(s1.gen_tokens == s2.gen_tokens);

    model->Unload();
    CHECK(model->ResidentWeightBytes() == 0);
}
