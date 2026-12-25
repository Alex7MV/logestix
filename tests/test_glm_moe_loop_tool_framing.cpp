// GLM-5.4 stage-4b framing/parse test on the synthetic GLM tokenizer.
#include <catch2/catch_test_macros.hpp>

#include "glm_moe_loop_model.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/tokenizer_arrows.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef TOKENIZER_TEST_DATA_DIR
#define TOKENIZER_TEST_DATA_DIR ""
#endif

TEST_CASE("glm-5.4 conversation framing emits native role markers",
          "[tool][glm_loop]")
{
    const fs::path dir = fs::temp_directory_path() / "glm_loop_tool_tok";
    fs::remove_all(dir);
    fs::create_directories(dir / "pinned");
    auto st = lsxcommon::BuildTokenizerArrowFiles(
        (fs::path(TOKENIZER_TEST_DATA_DIR) / "synthetic_glm_flash_tok.json")
            .string(),
        dir / "pinned", lsxcommon::TokenizerSpecialPolicy{});
    INFO(st.ToString());
    REQUIRE(st.ok());
    lsxcommon::ArrowTokenizerDb tok;
    REQUIRE(lsxcommon::LoadTokenizerArrows(dir.string(), tok));

    lsxcommon::GlmLoopModel model{lsxcommon::ModelInitConfig{}};
    lsxcommon::ChatConversation conv;
    conv.messages.push_back(
        {"system", "You are a helpful assistant.", "", {}});
    conv.messages.push_back({"user", "Weather in Paris?", "", {}});
    lsxcommon::ToolSpec spec;
    spec.name = "get_current_weather";
    spec.description = "Get the current weather for a city";
    spec.parameters_json =
        R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
    conv.tools.push_back(spec);
    std::vector<int32_t> ids;
    REQUIRE(model.BuildConversationInputIds(tok, conv, ids));
    REQUIRE_FALSE(ids.empty());

    // Role sentinels are injected as ids, not BPE-split text.
    const int32_t user = arrow_tokenizer_lookup(tok, "<|user|>", 8);
    const int32_t assistant = arrow_tokenizer_lookup(tok, "<|assistant|>", 13);
    REQUIRE(user >= 0);
    REQUIRE(assistant >= 0);
    CHECK(std::find(ids.begin(), ids.end(), user) != ids.end());
    CHECK(std::find(ids.begin(), ids.end(), assistant) != ids.end());
}

TEST_CASE("glm-5.4 tool parser keeps string and integer argument types",
          "[tool][glm_loop]")
{
    const fs::path dir = fs::temp_directory_path() / "glm_loop_tool_tok2";
    fs::remove_all(dir);
    fs::create_directories(dir / "pinned");
    auto st = lsxcommon::BuildTokenizerArrowFiles(
        (fs::path(TOKENIZER_TEST_DATA_DIR) / "synthetic_glm_flash_tok.json")
            .string(),
        dir / "pinned", lsxcommon::TokenizerSpecialPolicy{});
    INFO(st.ToString());
    REQUIRE(st.ok());
    lsxcommon::ArrowTokenizerDb tok;
    REQUIRE(lsxcommon::LoadTokenizerArrows(dir.string(), tok));

    const std::string text =
        "<tool_call>get_hourly_forecast<arg_key>city</arg_key>"
        "<arg_value>Paris</arg_value><arg_key>hours</arg_key>"
        "<arg_value>12</arg_value></tool_call>";
    std::vector<int32_t> ids(text.size() * 4 + 32, 0);
    std::size_t cap = ids.size();
    const int32_t n = lsxcommon::arrow_tokenizer_encode(
        tok, text.data(), text.size(), ids.data(), &cap);
    REQUIRE(n > 0);
    ids.resize(static_cast<size_t>(n));
    lsxcommon::GlmLoopModel model{lsxcommon::ModelInitConfig{}};
    std::vector<lsxcommon::ToolCall> calls;
    REQUIRE(model.ParseToolCalls(tok, ids, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_hourly_forecast");
    CHECK(calls[0].arguments_json ==
          "{\"city\":\"Paris\",\"hours\":12}");
}