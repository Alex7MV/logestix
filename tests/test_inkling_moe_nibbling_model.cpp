// Nibbling model-stage test: the whole engine on the synthetic per-expert
// converted tree. Pins registration, Load, deterministic decode, the
// streaming callback and cooperative abort.
#include <catch2/catch_test_macros.hpp>

#include <lsxcommon/inkling_moe_convert.h>
#include <lsxcommon/inkling_moe_load.h>
#include <lsxcommon/model_factory.h>
#include <lsxcommon/model_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../libs/lsxcommon/src/inkling_moe_nibbling_constants.h"
#include "inkling_moe_nibbling_model.h"
#include "test_inkling_moe_nibbling_fixture.h"

namespace fs = std::filesystem;
using namespace nibblingtest;

namespace {

void RegisterNibblingOnce()
{
    static bool once = [] {
        lsxcommon::LsxModelFactory::Register<
            lsxcommon::InklingMoeNibblingModel>();
        return true;
    }();
    (void)once;
}

fs::path EnsureSyntheticModel()
{
    const fs::path in = fs::temp_directory_path() / "nibbling_model_in";
    const fs::path out = fs::temp_directory_path() / "nibbling_model_out";
    fs::remove_all(in);
    fs::remove_all(out);
    fs::create_directories(in);
    WriteCheckpoint(in);
    auto st = lsxcommon::inkling::ConvertNibblingModel(in.string(),
                                                       out.string());
    REQUIRE(st.ok());
    return out;
}

lsxcommon::ModelInitConfig Cfg(const fs::path &root)
{
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = root.string();
    cfg.synthetic = true;
    cfg.model_type = lsxcommon::InklingMoeNibblingModel::kType;
    return cfg;
}

std::vector<int32_t> Prompt(int n, int seed)
{
    std::vector<int32_t> ids(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        ids[static_cast<size_t>(i)] =
            (seed * 37 + i * 11 + 5) % (kUnpadded - 1) + 1;
    return ids;
}

bool SameFloatRow(const std::vector<float> &a, const std::vector<float> &b)
{
    return !a.empty() && a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("nibbling model decodes deterministically on the synthetic tree",
          "[nibbling][model]")
{
    if (std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY") == nullptr)
        SKIP("synthetic-geometry fixture not enabled");
    const fs::path root = EnsureSyntheticModel();

    lsxcommon::inkling::InklingTopology top;
    REQUIRE(lsxcommon::inkling::LoadInklingTopology(root.string(), top).ok());
    CHECK(top.log_scaling_n_floor == 8192);

    RegisterNibblingOnce();
    auto model = lsxcommon::LsxModelFactory::Create(Cfg(root));
    REQUIRE(model != nullptr);
    REQUIRE(model->Type() == "nibbling");
    REQUIRE(model->Load());
    REQUIRE(model->ResidentWeightBytes() > 0);

    lsxcommon::ModelRequest req;
    req.input_ids = Prompt(6, 1);
    req.max_gen_tokens = 4;
    req.ignore_eos = true;
    const auto first = model->Infer(req);
    INFO("error: " << first.error_msg);
    REQUIRE(first.ok);
    REQUIRE(first.num_tokens == 4);
    REQUIRE(first.first_gen_tok_id == first.gen_tokens.front());
    REQUIRE(first.num_layers == kLayers);
    REQUIRE(first.weight_resident_bytes > 0);
    REQUIRE(first.final_logits.size() == static_cast<size_t>(kUnpadded));
    for (int32_t id : first.gen_tokens) CHECK((id >= 0 && id < kUnpadded));
    for (float v : first.final_logits) {
        REQUIRE(std::isfinite(v));
        REQUIRE(std::fabs(v) <= 30.0f + 1e-3f);
    }

    lsxcommon::ModelRequest req2 = req;
    const auto second = model->Infer(req2);
    REQUIRE(second.ok);
    CHECK(second.gen_tokens == first.gen_tokens);
    CHECK(SameFloatRow(second.final_logits, first.final_logits));

    lsxcommon::ModelRequest other = req;
    other.input_ids = Prompt(6, 9);
    const auto alt = model->Infer(other);
    REQUIRE(alt.ok);
    CHECK_FALSE(SameFloatRow(alt.final_logits, first.final_logits));
    model->Unload();
}

TEST_CASE("nibbling model streams and honours a pre-set abort",
          "[nibbling][model]")
{
    if (std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY") == nullptr)
        SKIP("synthetic-geometry fixture not enabled");
    const fs::path root = EnsureSyntheticModel();
    RegisterNibblingOnce();
    auto model = lsxcommon::LsxModelFactory::Create(Cfg(root));
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    SECTION("the callback sees exactly the generated tokens, in order")
    {
        lsxcommon::ModelRequest req;
        req.input_ids = Prompt(5, 2);
        req.max_gen_tokens = 3;
        req.ignore_eos = true;
        std::vector<int32_t> seen;
        std::vector<uint32_t> steps;
        req.token_callback = [&](const lsxcommon::TokenChunk &c) {
            seen.push_back(static_cast<int32_t>(c.token_id));
            steps.push_back(c.step_t);
        };
        const auto r = model->Infer(req);
        INFO("error: " << r.error_msg);
        REQUIRE(r.ok);
        CHECK(seen == r.gen_tokens);
        REQUIRE(steps.size() == seen.size());
        for (size_t i = 0; i < steps.size(); ++i)
            CHECK(steps[i] == static_cast<uint32_t>(i));
    }

    SECTION("an abort flag set before the first step yields no tokens")
    {
        lsxcommon::ModelRequest req;
        req.input_ids = Prompt(5, 2);
        req.max_gen_tokens = 8;
        req.ignore_eos = true;
        std::atomic<bool> abort{true};
        req.abort_flag = &abort;
        std::vector<int32_t> seen;
        req.token_callback = [&](const lsxcommon::TokenChunk &c) {
            seen.push_back(static_cast<int32_t>(c.token_id));
        };
        const auto r = model->Infer(req);
        REQUIRE(r.ok);
        CHECK(r.gen_tokens.empty());
        CHECK(seen.empty());
        CHECK(r.ttft_ms == 0.0);
    }
    model->Unload();
}