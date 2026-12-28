// Kimi-K2.6 full inference parity (Model Ingestion Protocol).
// Real-model test: SKIPs when the converted K2.6 artifact is absent.
#include <catch2/catch_test_macros.hpp>

#include "test_manifest_query_root.h"

#include "test_streaming_assert.h"

#include <cuda_runtime.h>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "kimi_moe_kernels.h"

#include <lsxcommon/model.h>
#include <lsxcommon/model_factory.h>
#include <lsxcommon/tokenizer.h>

namespace {

std::filesystem::path KimiK26ModelPath()
{
    const char *env = std::getenv("LSX_TEST_KIMI_K26_MODEL_PATH");
    return env ? std::filesystem::path(env)
               : manifest_query::ConvertedDirFor("kimi-k2.6");
}

std::vector<int32_t> EncodePrompt(lsxcommon::ArrowTokenizerDb &tok,
                                  const char *prompt)
{
    std::vector<int32_t> ids(512, 0);
    size_t cap = ids.size();
    const int32_t n = lsxcommon::arrow_tokenizer_encode(
        tok, prompt, std::strlen(prompt), ids.data(), &cap);
    if (n <= 0) return {};
    ids.resize(static_cast<size_t>(n));
    return ids;
}

} // namespace

TEST_CASE("Kimi-K2.6 full inference is deterministic across calls",
          "[kimi_k26][model][inference][real-model]")
{
    const std::filesystem::path model = KimiK26ModelPath();
    if (!std::filesystem::exists(model / "pinned"))
        SKIP(std::string("converted Kimi-K2.6 model directory not present: ") +
             model.string());

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = model.string();
    cfg.model_type = "kimi-k2.6";
    auto m = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(m != nullptr);
    REQUIRE(m->Load());

    const std::vector<int32_t> ids =
        EncodePrompt(m->Tokenizer(), "The capital of France is");
    REQUIRE(ids.size() > 0);

    lsxcommon::ModelRequest req;
    req.input_ids = ids;
    req.max_gen_tokens = 4;

    auto r1 = m->Infer(req);
    if (!r1.ok) FAIL("r1 failed: " + r1.error_msg);
    REQUIRE(r1.ok);
    REQUIRE(r1.gen_tokens.size() == 4);

    // Streaming contract: one chunk per decoded token, in order.
    ExpectStreamMatchesTokens(*m, req);
    // Cooperative cancellation must stop the decode before the budget.
    ExpectCooperativeCancelStops(*m, req);
    REQUIRE(!r1.final_logits.empty());

    // A failed call after the cancel runs would be a lifecycle leak: the abort
    // path must leave the instance usable.
    auto r2 = m->Infer(req);
    if (!r2.ok) FAIL("infer after cancel failed: " + r2.error_msg);
    REQUIRE(r2.ok);
    CHECK(r2.gen_tokens == r1.gen_tokens);
    CHECK(std::memcmp(r2.final_logits.data(), r1.final_logits.data(),
                      r1.final_logits.size() * sizeof(float)) == 0);

    (void)m->Inspect();
    m->Unload();
}

TEST_CASE("Kimi-K2.6 repeated inference keeps the instance usable",
          "[kimi_k26][model][inference][real-model]")
{
    const std::filesystem::path model = KimiK26ModelPath();
    if (!std::filesystem::exists(model / "pinned"))
        SKIP(std::string("converted Kimi-K2.6 model directory not present: ") +
             model.string());

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = model.string();
    cfg.model_type = "kimi-k2.6";
    auto m = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(m != nullptr);
    REQUIRE(m->Load());

    lsxcommon::ModelRequest req;
    req.input_ids = EncodePrompt(m->Tokenizer(), "The capital of France is");
    REQUIRE(!req.input_ids.empty());
    req.max_gen_tokens = 4;

    std::vector<int32_t> first;
    for (int call = 0; call < 6; ++call) {
        const auto r = m->Infer(req);
        INFO("call " << call << " error: " << r.error_msg);
        REQUIRE(r.ok);
        REQUIRE(r.gen_tokens.size() == 4);
        if (call == 0) first = r.gen_tokens;
        else CHECK(r.gen_tokens == first);
    }
    m->Unload();
}
