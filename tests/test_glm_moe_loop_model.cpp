// GLM-5.4 model stage: synthetic converted tree -> load -> deterministic Infer.
#include <catch2/catch_test_macros.hpp>

#include "test_glm_moe_loop_fixture.h"

#include "lsxcommon/glm_moe_loop_convert.h"
#include "glm_moe_loop_model.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef TOKENIZER_TEST_DATA_DIR
#define TOKENIZER_TEST_DATA_DIR ""
#endif

namespace {

lsxcommon::ModelInitConfig GlmLoopSyntheticConfig(const char *tag)
{
    const fs::path src =
        fs::temp_directory_path() / (std::string(tag) + "_src");
    const fs::path out =
        fs::temp_directory_path() / (std::string(tag) + "_out");
    fs::remove_all(src);
    fs::remove_all(out);
    glmlooptest::BuildSyntheticCheckpoint(src);
    std::error_code ec;
    fs::copy_file(fs::path(TOKENIZER_TEST_DATA_DIR) /
                      "synthetic_glm_flash_tok.json",
                  src / "tokenizer.json",
                  fs::copy_options::overwrite_existing, ec);
    REQUIRE_FALSE(ec);
    auto st = lsxcommon::glm_moe_loop::ConvertGlmLoopModel(src.string(), out);
    INFO(st.ToString());
    REQUIRE(st.ok());
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.model_type = "glm-5.4";
    cfg.synthetic = true;
    cfg.max_gen_tokens = 2;
    return cfg;
}

}  // namespace

TEST_CASE("glm-5.4 model loads a synthetic tree and decodes deterministically",
          "[model][glm_loop]")
{
    const fs::path src = fs::temp_directory_path() / "glm_loop_model_src";
    const fs::path out = fs::temp_directory_path() / "glm_loop_model_out";
    fs::remove_all(src);
    fs::remove_all(out);
    glmlooptest::BuildSyntheticCheckpoint(src);
    std::error_code ec;
    fs::copy_file(fs::path(TOKENIZER_TEST_DATA_DIR) /
                      "synthetic_glm_flash_tok.json",
                  src / "tokenizer.json",
                  fs::copy_options::overwrite_existing, ec);
    REQUIRE_FALSE(ec);
    auto st = lsxcommon::glm_moe_loop::ConvertGlmLoopModel(src.string(), out);
    INFO(st.ToString());
    REQUIRE(st.ok());

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.model_type = "glm-5.4";
    cfg.synthetic = true;
    cfg.max_gen_tokens = 2;
    lsxcommon::GlmLoopModel model(cfg);
    REQUIRE(model.Load());
    CHECK(model.Type() == "glm-5.4");
    CHECK(model.ResidentWeightBytes() > 0);

    lsxcommon::ModelRequest req;
    req.input_ids = {3, 5, 7, 11};
    req.max_gen_tokens = 2;
    const auto a = model.Infer(req);
    INFO(a.error_msg);
    REQUIRE(a.ok);
    REQUIRE_FALSE(a.gen_tokens.empty());
    CHECK(a.final_logits.size() == 128);
    CHECK(a.num_layers == 4);
    CHECK(a.weight_resident_bytes > 0);

    const auto b = model.Infer(req);
    INFO(b.error_msg);
    REQUIRE(b.ok);
    CHECK(b.gen_tokens == a.gen_tokens);
    REQUIRE(b.final_logits.size() == a.final_logits.size());
    CHECK(std::memcmp(b.final_logits.data(), a.final_logits.data(),
                      a.final_logits.size() * sizeof(float)) == 0);

    // Native tool-call parse: encode a GLM XML call through the tokenizer and
    // verify the model's parser recovers the exact JSON argument types.
    const std::string call_text =
        "<tool_call>get_current_weather<arg_key>city</arg_key>"
        "<arg_value>Paris</arg_value><arg_key>days</arg_key>"
        "<arg_value>3</arg_value></tool_call>";
    std::vector<int32_t> call_ids(call_text.size() * 4 + 32, 0);
    std::size_t call_cap = call_ids.size();
    const int32_t n = lsxcommon::arrow_tokenizer_encode(
        model.Tokenizer(), call_text.data(), call_text.size(), call_ids.data(),
        &call_cap);
    REQUIRE(n > 0);
    call_ids.resize(static_cast<size_t>(n));
    std::vector<lsxcommon::ToolCall> calls;
    REQUIRE(model.ParseToolCalls(model.Tokenizer(), call_ids, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_current_weather");
    CHECK(calls[0].arguments_json.find("\"city\":\"Paris\"") !=
          std::string::npos);
    CHECK(calls[0].arguments_json.find("\"days\":3") != std::string::npos);
    model.Unload();
}

TEST_CASE("glm-5.4 all-cpu placement computes routed experts on the host",
          "[model][glm_loop][cpu_moe]")
{
    if (!lsxcommon::cpu::moe::HostHasAvx512())
        SKIP("host AVX-512 expert path unavailable");
    setenv("LSX_CPU_MOE", "all-cpu", 1);
    const auto cfg = GlmLoopSyntheticConfig("glm_loop_host_model");
    lsxcommon::GlmLoopModel model(cfg);
    REQUIRE(model.Load());
    CHECK(model.HybridPlacementActive());
    lsxcommon::ModelRequest req;
    req.input_ids = {3, 5, 7, 11};
    req.max_gen_tokens = 2;
    const auto a = model.Infer(req);
    INFO(a.error_msg);
    REQUIRE(a.ok);
    CHECK(model.HostExpertsComputed() > 0);
    const auto b = model.Infer(req);
    REQUIRE(b.ok);
    CHECK(b.gen_tokens == a.gen_tokens);
    REQUIRE(b.final_logits.size() == a.final_logits.size());
    CHECK(std::memcmp(b.final_logits.data(), a.final_logits.data(),
                      a.final_logits.size() * sizeof(float)) == 0);
    model.Unload();
    unsetenv("LSX_CPU_MOE");
}

TEST_CASE("glm-5.4 device placement keeps routed experts off the host",
          "[model][glm_loop][cpu_moe]")
{
    setenv("LSX_CPU_MOE", "off", 1);
    const auto cfg = GlmLoopSyntheticConfig("glm_loop_device_model");
    lsxcommon::GlmLoopModel model(cfg);
    REQUIRE(model.Load());
    lsxcommon::ModelRequest req;
    req.input_ids = {3, 5, 7, 11};
    req.max_gen_tokens = 2;
    const auto a = model.Infer(req);
    REQUIRE(a.ok);
    CHECK_FALSE(model.HybridPlacementActive());
    CHECK(model.HostExpertsComputed() == 0);
    model.Unload();
    unsetenv("LSX_CPU_MOE");
}

TEST_CASE("glm-5.4 host placement preserves top-1 on real weights",
          "[model][glm_loop][cpu_moe][real]")
{
    const char *root = std::getenv("LSX_TEST_GLM_5_4_ROOT");
    if (root == nullptr) SKIP("LSX_TEST_GLM_5_4_ROOT unset");

    auto run = [&](const char *mode) {
        setenv("LSX_CPU_MOE", mode, 1);
        lsxcommon::ModelInitConfig cfg;
        cfg.model_path = root;
        cfg.model_type = "glm-5.4";
        cfg.max_gen_tokens = 2;
        cfg.fast_math_mode = lsxcommon::FastMathMode::kOff;
        lsxcommon::GlmLoopModel model(cfg);
        REQUIRE(model.Load());
        const char *prompt = "The capital of France is";
        std::vector<int32_t> ids(std::strlen(prompt) + 64, 0);
        std::size_t cap = ids.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            model.Tokenizer(), prompt, std::strlen(prompt), ids.data(), &cap);
        REQUIRE(n > 0);
        ids.resize(static_cast<std::size_t>(n));
        lsxcommon::ModelRequest req;
        req.input_ids = ids;
        req.max_gen_tokens = 2;
        auto r = model.Infer(req);
        INFO(r.error_msg);
        REQUIRE(r.ok);
        model.Unload();
        unsetenv("LSX_CPU_MOE");
        return r;
    };

    const auto dev = run("off");
    const auto host = run("all-cpu");
    const auto host2 = run("all-cpu");
    REQUIRE_FALSE(dev.gen_tokens.empty());
    REQUIRE_FALSE(host.gen_tokens.empty());
    CHECK(dev.gen_tokens.front() == host.gen_tokens.front());
    CHECK(host.gen_tokens == host2.gen_tokens);
    REQUIRE(host.final_logits.size() == host2.final_logits.size());
    CHECK(std::memcmp(host.final_logits.data(), host2.final_logits.data(),
                      host.final_logits.size() * sizeof(float)) == 0);
}

TEST_CASE("glm-5.4 auto placement activates the host backend on AVX-512",
          "[model][glm_loop][cpu_moe]")
{
    if (!lsxcommon::cpu::moe::HostHasAvx512())
        SKIP("host AVX-512 expert path unavailable");
    unsetenv("LSX_CPU_MOE");
    const auto cfg = GlmLoopSyntheticConfig("glm_loop_auto_model");
    lsxcommon::GlmLoopModel model(cfg);
    REQUIRE(model.Load());
    CHECK(model.HybridPlacementActive());
    lsxcommon::ModelRequest req;
    req.input_ids = {3, 5, 7, 11};
    req.max_gen_tokens = 2;
    const auto a = model.Infer(req);
    REQUIRE(a.ok);
    CHECK(model.HostExpertsComputed() > 0);
    model.Unload();
}