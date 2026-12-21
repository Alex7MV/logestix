// TDD — Nemotron-Labs-Cascade-3-30B-A3B model/factory stage (Model
// Ingestion Protocol steps 3 and 4b).
#include <catch2/catch_test_macros.hpp>

#include "test_nemotron_moe_cascade_fixture.h"
#include "test_streaming_assert.h"

#include "nemotron_moe_cascade_model.h"
#include "lsxcommon/model_factory.h"
#include "lsxcommon/nemotron_moe_cascade_convert.h"

#include <cstdlib>
#include <string>

using namespace lsxcommon;

namespace {

void SetEnv(const char *k, const char *v)
{
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

ChatMessage Msg(const std::string &role, const std::string &content)
{
    ChatMessage m;
    m.role = role;
    m.content = content;
    return m;
}

ToolSpec WeatherTool()
{
    ToolSpec t;
    t.name = "get_weather";
    t.description = "Get the current weather for a city";
    t.parameters_json =
        R"({"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]})";
    return t;
}

}  // namespace

TEST_CASE("cascade model loads and runs the synthetic hybrid pipeline",
          "[nemotron][cascade][model]")
{
    SetEnv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1");
    const auto src = nemotroncascadetest::MakeTempDir("nmc_model_src");
    const auto dst = nemotroncascadetest::MakeTempDir("nmc_model_dst");
    nemotroncascadetest::WriteCascadeCheckpoint(src);
    REQUIRE(nemotron_cascade::ConvertNemotronCascadeModel(src.string(),
                                                         dst.string())
                .ok());

    ModelInitConfig cfg;
    cfg.model_path = dst.string();
    cfg.synthetic = true;
    cfg.model_type = NemotronCascadeModel::kType;
    NemotronCascadeModel model(cfg);
    REQUIRE(model.Load());
    CHECK(model.Type() == "nemotron-labs-cascade-3-30b-a3b");

    ModelRequest req;
    req.input_ids = {1, 2, 3};
    req.max_gen_tokens = 2;
    req.ignore_eos = true;
    auto r = model.Infer(req);
    REQUIRE(r.error_msg.empty());
    REQUIRE(r.ok);
    CHECK(r.num_tokens == 2);
    CHECK(r.gen_tokens.size() == 2);
    CHECK(r.final_logits.size() == 32);
    ExpectStreamMatchesTokens(model, req);
    model.Unload();
}

TEST_CASE("cascade single-prompt framing matches its chat template",
          "[nemotron][cascade][framing]")
{
    ChatConversation conv;
    conv.messages.push_back(Msg("user", "The capital of France is"));
    std::string out;
    REQUIRE(NemotronCascadeModel::RenderNemotronCascadeConversation(conv,
                                                                   out));
    CHECK(out ==
          "<|im_start|>system\n<|im_end|>\n"
          "<|im_start|>user\nThe capital of France is<|im_end|>\n"
          "<|im_start|>assistant\n<think>");
}

TEST_CASE("cascade tool round-trip framing uses the tool role",
          "[nemotron][cascade][tool_framing]")
{
    ChatConversation conv;
    conv.messages.push_back(Msg("user", "weather?"));
    ChatMessage a = Msg("assistant", "");
    ToolCall c;
    c.name = "get_weather";
    c.arguments_json = R"({"city":"Paris"})";
    a.tool_calls.push_back(c);
    conv.messages.push_back(std::move(a));
    conv.messages.push_back(Msg("tool", "sunny"));
    conv.messages.push_back(Msg("user", "thanks"));
    conv.tools.push_back(WeatherTool());

    std::string out;
    REQUIRE(NemotronCascadeModel::RenderNemotronCascadeConversation(conv,
                                                                   out));
    const std::string expected =
        "<|im_start|>system\n"
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        "<function>\n<name>get_weather</name>\n"
        "<description>Get the current weather for a city</description>\n"
        "<parameters>\n"
        "<parameter>\n<name>city</name>\n<type>string</type>\n"
        "<description>City name</description>\n</parameter>\n"
        "<required>[\"city\"]</required>\n"
        "</parameters>\n</function>\n"
        "</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format "
        "with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n"
        "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second "
        "parameter\nthat can span\nmultiple lines\n</parameter>\n"
        "</function>\n</tool_call>\n\n"
        "<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner "
        "<function=...></function> block must be nested within "
        "<tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in "
        "natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like "
        "normal with your current knowledge and do not tell the user about "
        "function calls\n"
        "</IMPORTANT><|im_end|>\n"
        "<|im_start|>user\nweather?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>\n"
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "</function>\n</tool_call>\n<|im_end|>\n"
        "<|im_start|>tool\n<tool_response>\nsunny\n</tool_response>\n"
        "<|im_end|>\n"
        "<|im_start|>user\nthanks<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    CHECK(out == expected);
}

TEST_CASE("cascade tool argument rendering matches Jinja scalar and JSON forms",
          "[nemotron][cascade][tool_framing]")
{
    ChatConversation conv;
    ChatMessage a = Msg("assistant", "Let me check.");
    ToolCall c;
    c.name = "get_weather";
    c.arguments_json =
        R"({"city":"Paris","units":"metric","ok":true,"opts":{"lang":"pt"}})";
    a.tool_calls.push_back(c);
    conv.messages.push_back(std::move(a));
    conv.messages.push_back(Msg("tool", "sunny"));
    conv.messages.push_back(Msg("tool", "again"));

    std::string out;
    REQUIRE(NemotronCascadeModel::RenderNemotronCascadeConversation(conv,
                                                                   out));
    CHECK(out.find("<|im_start|>assistant\n<think></think>Let me check.\n"
                   "<tool_call>") != std::string::npos);
    CHECK(out.find("<parameter=ok>\nTrue\n</parameter>") !=
          std::string::npos);
    CHECK(out.find("<parameter=opts>\n{\"lang\": \"pt\"}\n</parameter>") !=
          std::string::npos);
    CHECK(out.find("<|im_start|>tool\n<tool_response>\nsunny\n"
                   "</tool_response>\n<tool_response>\nagain\n"
                   "</tool_response>\n<|im_end|>\n") != std::string::npos);
    CHECK(out.find("<|im_start|>user\n<tool_response>") ==
          std::string::npos);
}

TEST_CASE("cascade assistant history preserves native think delimiters",
          "[nemotron][cascade][tool_framing]")
{
    ChatConversation conv;
    conv.messages.push_back(Msg("user", "q"));
    conv.messages.push_back(
        Msg("assistant", "<think>reasoning</think>answer"));
    conv.messages.push_back(Msg("user", "again"));
    std::string out;
    REQUIRE(NemotronCascadeModel::RenderNemotronCascadeConversation(conv,
                                                                   out));
    CHECK(out.find("<|im_start|>assistant\n<think>reasoning</think>answer"
                   "<|im_end|>\n") != std::string::npos);
}