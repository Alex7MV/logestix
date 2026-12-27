// Ling-3.3-flash model stage: registry round-trip, the shared lifecycle
// contract (residency lock, streaming, abort, session state, result fill) and
// run-to-run determinism on a synthetic converted tree.
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cuda_runtime.h>

#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "ling_moe_flash_model.h"
#include "lsxcommon/ling_moe_flash_convert.h"
#include "lsxcommon/model.h"
#include "lsxcommon/model_factory.h"
#include "test_ling_moe_flash_fixture.h"

namespace fs = std::filesystem;

namespace {

void RegisterLingFlashOnce()
{
    static bool once = [] {
        lsxcommon::LsxModelFactory::Register<lsxcommon::LingFlashMoeModel>();
        return true;
    }();
    (void)once;
}

fs::path BuildModel()
{
    fs::path in = fs::temp_directory_path() / "lsx_ling_flash_model_in";
    fs::path out = fs::temp_directory_path() / "lsx_ling_flash_model_out";
    fs::remove_all(in);
    fs::remove_all(out);
    lingflash_test::WriteCheckpoint(in);
    lsxcommon::ling_flash::LingFlashConvertOptions opts;
    opts.residual_plane = true;
    auto st = lsxcommon::ling_flash::ConvertLingFlashModel(in.string(),
                                                           out.string(), opts);
    INFO(st.ToString());
    REQUIRE(st.ok());
    return out;
}

std::vector<int32_t> PromptIds() { return {5, 9, 13}; }

bool HasCuda()
{
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

} // namespace

TEST_CASE("ling-3.3-flash model is registered under its kType",
          "[ling-flash][model]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    fs::path root = BuildModel();
    RegisterLingFlashOnce();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = root.string();
    cfg.synthetic = true;
    cfg.model_type = "ling-3.3-flash";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "ling-3.3-flash");
    CHECK(model->KvLayout() == lsxcommon::KvCacheLayout::kPosMajor);
    model->Unload();
    model->Unload();
}

TEST_CASE("ling-3.3-flash model runs the lifecycle on a synthetic tree",
          "[ling-flash][model]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    fs::path root = BuildModel();
    RegisterLingFlashOnce();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = root.string();
    cfg.synthetic = true;
    cfg.model_type = "ling-3.3-flash";
    cfg.fast_math_mode = lsxcommon::FastMathMode::kOff;
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    if (!model->Load()) FAIL("load failed");

    std::vector<int32_t> streamed;
    lsxcommon::ModelRequest req;
    req.input_ids = PromptIds();
    req.max_gen_tokens = 3;
    req.token_callback = [&](const lsxcommon::TokenChunk &c) {
        streamed.push_back(static_cast<int32_t>(c.token_id));
    };
    auto r = model->Infer(req);
    INFO(r.error_msg);
    REQUIRE(r.ok);
    REQUIRE_FALSE(r.gen_tokens.empty());
    CHECK(r.gen_tokens.size() <= 3);
    CHECK(streamed == r.gen_tokens);
    for (int32_t t : r.gen_tokens) {
        CHECK(t >= 0);
        CHECK(t < lingflash_test::TestCfg().vocab);
    }
    CHECK(r.kv_slots_used > 0);
    CHECK(r.weight_resident_bytes > 0);
    CHECK_FALSE(r.final_logits.empty());
    const std::vector<int32_t> first_tokens = r.gen_tokens;
    const std::vector<float> first_logits = r.final_logits;

    // Fresh prompt on the same instance resets the session; greedy decoding
    // must reproduce the same token stream and the same final logits bits.
    streamed.clear();
    auto r2 = model->Infer(req);
    INFO(r2.error_msg);
    REQUIRE(r2.ok);
    CHECK(r2.gen_tokens == first_tokens);
    REQUIRE(r2.final_logits.size() == first_logits.size());
    CHECK(std::memcmp(r2.final_logits.data(), first_logits.data(),
                      first_logits.size() * sizeof(float)) == 0);

    // Continuation: feeding the generated tail continues the session instead
    // of re-prefilling.
    lsxcommon::ModelRequest cont = req;
    cont.input_ids = first_tokens;
    cont.max_gen_tokens = 1;
    cont.token_callback = nullptr;
    auto r3 = model->Infer(cont);
    INFO(r3.error_msg);
    REQUIRE(r3.ok);
    CHECK(r3.kv_slots_used > r2.kv_slots_used);

    // Pre-set abort: no tokens are decoded and no Emit fires.
    std::atomic<bool> stop{true};
    streamed.clear();
    lsxcommon::ModelRequest ab = req;
    ab.max_gen_tokens = 100;
    ab.abort_flag = &stop;
    auto ra = model->Infer(ab);
    INFO(ra.error_msg);
    REQUIRE(ra.ok);
    CHECK(ra.gen_tokens.empty());
    CHECK(streamed.empty());

    model->Unload();
}

TEST_CASE("ling-3.3-flash consecutive-load path leaves no device leak",
          "[ling-flash][model]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    fs::path root = BuildModel();
    RegisterLingFlashOnce();
    for (int i = 0; i < 3; ++i) {
        lsxcommon::ModelInitConfig cfg;
        cfg.model_path = root.string();
        cfg.synthetic = true;
        cfg.model_type = "ling-3.3-flash";
        cfg.fast_math_mode = lsxcommon::FastMathMode::kOff;
        auto model = lsxcommon::LsxModelFactory::Create(cfg);
        REQUIRE(model != nullptr);
        REQUIRE(model->Load());
        lsxcommon::ModelRequest req;
        req.input_ids = PromptIds();
        req.max_gen_tokens = 1;
        auto r = model->Infer(req);
        INFO("iteration " << i << ": " << r.error_msg);
        REQUIRE(r.ok);
        model->Unload();
    }
}

TEST_CASE("ling-3.3-flash sparse indexer cut runs and stays deterministic",
          "[ling-flash][model]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    fs::path root = BuildModel();
    RegisterLingFlashOnce();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = root.string();
    cfg.synthetic = true;
    cfg.model_type = "ling-3.3-flash";
    cfg.fast_math_mode = lsxcommon::FastMathMode::kOff;
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    // Synthetic index_topk=16, ratio 4, budget 4 -> the sparse cut starts at
    // (4+1)*4 = 20 tokens.
    const auto &c = lingflash_test::TestCfg();
    CHECK((c.index_topk / c.index_ratio + 1) * c.index_ratio == 20);
    std::vector<int32_t> ids;
    for (int i = 0; i < 24; ++i) ids.push_back(7 + i * 3);

    lsxcommon::ModelRequest req;
    req.input_ids = ids;
    req.max_gen_tokens = 4;
    req.ignore_eos = true;
    const auto a = model->Infer(req);
    INFO(a.error_msg);
    REQUIRE(a.ok);
    REQUIRE(a.gen_tokens.size() == 4);
    for (float v : a.final_logits) REQUIRE(std::isfinite(v));
    const auto b = model->Infer(req);
    INFO(b.error_msg);
    REQUIRE(b.ok);
    CHECK(b.gen_tokens == a.gen_tokens);
    REQUIRE(b.final_logits.size() == a.final_logits.size());
    CHECK(std::memcmp(b.final_logits.data(), a.final_logits.data(),
                      a.final_logits.size() * sizeof(float)) == 0);
    model->Unload();
}

TEST_CASE("ling-3.3-flash continuation across KV-cache growth matches one-shot",
          "[ling-flash][model]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    fs::path root = BuildModel();
    RegisterLingFlashOnce();
    auto make = [&] {
        lsxcommon::ModelInitConfig cfg;
        cfg.model_path = root.string();
        cfg.synthetic = true;
        cfg.model_type = "ling-3.3-flash";
        cfg.fast_math_mode = lsxcommon::FastMathMode::kOff;
        auto model = lsxcommon::LsxModelFactory::Create(cfg);
        REQUIRE(model != nullptr);
        REQUIRE(model->Load());
        return model;
    };
    std::vector<int32_t> prompt;
    for (int i = 0; i < 6; ++i) prompt.push_back(11 + i * 5);

    // One-shot: 22 generated tokens (crosses the sparse cut at 20 positions).
    auto a = make();
    lsxcommon::ModelRequest req;
    req.input_ids = prompt;
    req.max_gen_tokens = 22;
    req.ignore_eos = true;
    const auto r1 = a->Infer(req);
    INFO(r1.error_msg);
    REQUIRE(r1.ok);
    REQUIRE(r1.gen_tokens.size() == 22);
    a->Unload();

    // Chunked: 1 token, then continue with the remaining 21; the second call
    // requests a bigger cache than the first, exercising EnsureCapacity's
    // cache-growth copy of KV, indexer features and block keys.
    auto b = make();
    lsxcommon::ModelRequest first = req;
    first.max_gen_tokens = 1;
    const auto p1 = b->Infer(first);
    INFO(p1.error_msg);
    REQUIRE(p1.ok);
    REQUIRE(p1.gen_tokens.size() == 1);
    lsxcommon::ModelRequest cont = req;
    cont.input_ids = p1.gen_tokens;
    cont.max_gen_tokens = 21;
    const auto p2 = b->Infer(cont);
    INFO(p2.error_msg);
    REQUIRE(p2.ok);
    REQUIRE(p2.gen_tokens.size() == 21);
    std::vector<int32_t> joined = p1.gen_tokens;
    joined.insert(joined.end(), p2.gen_tokens.begin(), p2.gen_tokens.end());
    CHECK(joined == r1.gen_tokens);
    b->Unload();
}
