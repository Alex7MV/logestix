// Host-only tests for TOOLSelfCheck: golden parsing, strict tool-call
// validation, loop closure and the three-run determinism contract.
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <functional>
#include <shared_mutex>
#include <string>
#include <vector>

#include <lsxcommon/tool_selfcheck.h>

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace tool = lsxcommon::tool;

namespace {

const char *kGolden = R"JSON({
  "format": "logestix-tool-golden",
  "version": 1,
  "model_type": "fake-model",
  "source": "prompt-template (TOOL contract)",
  "runtime": "unit test",
  "system": "Use tools.",
  "tools": [
    {"name": "get_current_weather", "description": "current",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    {"name": "get_hourly_forecast", "description": "hourly",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    {"name": "get_weather_alerts", "description": "alerts",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
  ],
  "prompts": [
    {"id": "TOOL-TEST-01", "kind": "schema_disambiguation",
     "body": "alerts in Paris", "input_ids": [1, 2], "max_new_tokens": 16,
     "expected_name": "get_weather_alerts",
     "expected_arguments": {"city": "Paris"}, "raw": ""}
  ]
})JSON";

class FakeToolModel : public lsxcommon::IModel {
public:
    bool Load() override { return true; }
    void Unload() override {}
    lsxcommon::SafetensorsModel Inspect() override { return {}; }

    lsxcommon::gpu::InferenceResult Infer(
        const lsxcommon::ModelRequest &) override
    {
        const std::size_t i = infer_calls++ % infer_pattern.size();
        return infer_pattern[i];
    }

    bool ParseToolCalls(
        const lsxcommon::ArrowTokenizerDb &,
        const std::vector<int32_t> &,
        std::vector<lsxcommon::ToolCall> &out_calls) const override
    {
        const std::size_t i = parse_calls++ % parse_pattern.size();
        out_calls = parse_pattern[i];
        return parse_ok;
    }

    bool BuildConversationInputIds(
        const lsxcommon::ArrowTokenizerDb &,
        const lsxcommon::ChatConversation &conv,
        std::vector<int32_t> &out_ids) const override
    {
        last_conv = conv;
        build_calls++;
        out_ids = {99};
        return build_ok;
    }

    const std::string &Type() const override
    {
        static const std::string t = "fake-model";
        return t;
    }
    lsxcommon::ArrowTokenizerDb &Tokenizer() override
    {
        static lsxcommon::ArrowTokenizerDb db{};
        return db;
    }
    std::shared_mutex &ResidencyMutex() override { return mutex_; }

    std::vector<lsxcommon::gpu::InferenceResult> infer_pattern = {
        [] {
            lsxcommon::gpu::InferenceResult r;
            r.ok = true;
            r.gen_tokens = {1};
            r.eos_terminated = true;
            return r;
        }()};
    std::vector<std::vector<lsxcommon::ToolCall>> parse_pattern = {
        {lsxcommon::ToolCall{"call_0", "get_weather_alerts",
                             "{\"city\":\"Paris\"}"}}};
    bool parse_ok = true;
    bool build_ok = true;
    mutable std::size_t infer_calls = 0;
    mutable std::size_t parse_calls = 0;
    mutable std::size_t build_calls = 0;
    mutable lsxcommon::ChatConversation last_conv;

private:
    std::shared_mutex mutex_;
};

std::string DecodeIds(const std::vector<int32_t> &ids)
{
    if (ids == std::vector<int32_t>{20}) return "It is sunny, 18 C.";
    if (ids == std::vector<int32_t>{1}) return "calling";
    return "final";
}

tool::ToolGolden OneCase(tool::ToolCaseKind kind)
{
    tool::ToolGolden g;
    g.model_type = "fake-model";
    g.system = "Use tools.";
    g.tools = {
        {"get_current_weather", "current", "{\"type\":\"object\"}"},
        {"get_hourly_forecast", "hourly", "{\"type\":\"object\"}"},
        {"get_weather_alerts", "alerts", "{\"type\":\"object\"}"}};
    tool::ToolGoldenCase c;
    c.id = "TOOL-TEST-01";
    c.kind = kind;
    c.body = "weather in Paris";
    c.input_ids = {1, 2};
    c.max_new_tokens = 16;
    c.expected_name = "get_weather_alerts";
    c.expected_arguments_json = "{\"city\":\"Paris\"}";
    c.tool_result = "{\"temperature_c\":18}";
    c.runs = 3;
    g.cases.push_back(c);
    return g;
}

} // namespace

TEST_CASE("tool: golden parses and rejects malformed input", "[tool][unit]")
{
    tool::ToolGolden g;
    std::string err;
    REQUIRE(tool::ParseToolGolden(kGolden, g, &err));
    CHECK(g.model_type == "fake-model");
    REQUIRE(g.tools.size() == 3);
    CHECK(g.tools[0].name == "get_current_weather");
    REQUIRE(g.cases.size() == 1);
    CHECK(g.cases[0].id == "TOOL-TEST-01");
    CHECK(g.cases[0].kind == tool::ToolCaseKind::kSchemaDisambiguation);
    CHECK(g.cases[0].input_ids == std::vector<int32_t>{1, 2});
    CHECK(g.cases[0].expected_arguments_json == "{\"city\":\"Paris\"}");

    CHECK_FALSE(tool::ParseToolGolden("{}", g, &err));
    CHECK_FALSE(err.empty());
}

TEST_CASE("tool: argument validation is exact about keys and types",
          "[tool][unit]")
{
    std::string diff;
    CHECK(tool::ValidateToolArguments("{\"city\":\"Paris\"}",
                                      "{\"city\":\"Paris\"}", &diff));
    CHECK(diff.empty());

    CHECK_FALSE(tool::ValidateToolArguments(
        "{\"city\":\"Paris\"}",
        "{\"city\":\"Paris\",\"units\":\"metric\"}", &diff));
    CHECK(diff.find("units") != std::string::npos);

    const std::string expected =
        "{\"city\":\"Paris\",\"hours\":12,\"units\":\"metric\"}";
    CHECK(tool::ValidateToolArguments(expected, expected, &diff));

    CHECK_FALSE(tool::ValidateToolArguments(
        expected, "{\"city\":\"Paris\",\"hours\":\"12\","
                  "\"units\":\"metric\"}", &diff));
    CHECK(diff.find("hours") != std::string::npos);

    CHECK_FALSE(tool::ValidateToolArguments(
        expected, "{\"city\":\"Paris\",\"hours\":12.0,"
                  "\"units\":\"metric\"}", &diff));
    CHECK(diff.find("hours") != std::string::npos);

    CHECK_FALSE(tool::ValidateToolArguments(
        expected, "{\"city\":\"Paris\",\"units\":\"metric\"}", &diff));
    CHECK(diff.find("hours") != std::string::npos);

    CHECK_FALSE(tool::ValidateToolArguments(expected, "not json", &diff));
    CHECK_FALSE(diff.empty());

    CHECK_FALSE(tool::ValidateToolCall(
        {"call_0", "get_current_weather", "{\"city\":\"Paris\"}"},
        "get_weather_alerts", "{\"city\":\"Paris\"}", &diff));
    CHECK(diff.find("name") != std::string::npos);
}

TEST_CASE("tool: runner enforces exact call and three-run determinism",
          "[tool][unit]")
{
    FakeToolModel model;
    const auto golden = OneCase(tool::ToolCaseKind::kSchemaDisambiguation);

    const auto result = tool::RunToolSelfCheck(model, golden, DecodeIds);
    REQUIRE(result.cases.size() == 1);
    CHECK(result.cases[0].runs == 3);
    CHECK(result.cases[0].deterministic);
    CHECK(result.cases[0].passed);
    CHECK(result.all_passed);

    FakeToolModel wrong;
    wrong.parse_pattern = {
        {lsxcommon::ToolCall{"call_0", "get_current_weather",
                             "{\"city\":\"Paris\"}"}}};
    const auto bad = tool::RunToolSelfCheck(wrong, golden, DecodeIds);
    CHECK_FALSE(bad.all_passed);

    FakeToolModel nondet;
    nondet.infer_pattern = {
        [] {
            lsxcommon::gpu::InferenceResult r;
            r.ok = true;
            r.gen_tokens = {1};
            r.eos_terminated = true;
            return r;
        }(),
        [] {
            lsxcommon::gpu::InferenceResult r;
            r.ok = true;
            r.gen_tokens = {2};
            r.eos_terminated = true;
            return r;
        }(),
        [] {
            lsxcommon::gpu::InferenceResult r;
            r.ok = true;
            r.gen_tokens = {3};
            r.eos_terminated = true;
            return r;
        }()};
    const auto unstable =
        tool::RunToolSelfCheck(nondet, golden, DecodeIds);
    CHECK_FALSE(unstable.cases[0].deterministic);
    CHECK_FALSE(unstable.all_passed);
}

TEST_CASE("tool: result loop feeds the tool result and closes the turn",
          "[tool][unit]")
{
    FakeToolModel model;
    model.infer_pattern = {
        [] {
            lsxcommon::gpu::InferenceResult r;
            r.ok = true;
            r.gen_tokens = {10};
            return r;
        }(),
        [] {
            lsxcommon::gpu::InferenceResult r;
            r.ok = true;
            r.gen_tokens = {20};
            r.eos_terminated = true;
            return r;
        }()};
    model.parse_pattern = {
        {lsxcommon::ToolCall{"call_0", "get_current_weather",
                             "{\"city\":\"Paris\",\"units\":\"metric\"}"}},
        {}};
    auto golden = OneCase(tool::ToolCaseKind::kToolResultLoop);
    golden.cases[0].id = "TOOL-TEST-03";
    golden.cases[0].expected_name = "get_current_weather";
    golden.cases[0].exact_arguments = false;
    golden.cases[0].tool_result = "{\"temperature_c\":18}";

    const auto result = tool::RunToolSelfCheck(model, golden, DecodeIds);
    REQUIRE(result.cases.size() == 1);
    CHECK(result.cases[0].passed);
    CHECK(result.cases[0].deterministic);
    CHECK(model.build_calls == 3);
    REQUIRE(model.last_conv.messages.size() == 4);
    CHECK(model.last_conv.messages[1].role == "user");
    CHECK(model.last_conv.messages[2].role == "assistant");
    REQUIRE(model.last_conv.messages[2].tool_calls.size() == 1);
    CHECK(model.last_conv.messages[2].tool_calls[0].name ==
          "get_current_weather");
    CHECK(model.last_conv.messages[3].role == "tool");
    CHECK(model.last_conv.messages[3].content == "{\"temperature_c\":18}");
    CHECK(model.last_conv.messages[3].tool_call_id == "call_0");

    FakeToolModel repeats;
    repeats.infer_pattern = model.infer_pattern;
    repeats.parse_pattern = {
        {lsxcommon::ToolCall{"call_0", "get_current_weather",
                             "{\"city\":\"Paris\",\"units\":\"metric\"}"}},
        {lsxcommon::ToolCall{"call_1", "get_current_weather",
                             "{\"city\":\"Paris\"}"}}};
    const auto again = tool::RunToolSelfCheck(repeats, golden, DecodeIds);
    CHECK_FALSE(again.all_passed);

    FakeToolModel no_eos;
    no_eos.infer_pattern = model.infer_pattern;
    no_eos.infer_pattern[1].eos_terminated = false;
    no_eos.parse_pattern = model.parse_pattern;
    const auto truncated = tool::RunToolSelfCheck(no_eos, golden, DecodeIds);
    CHECK_FALSE(truncated.all_passed);

    FakeToolModel empty_final;
    empty_final.infer_pattern = model.infer_pattern;
    empty_final.parse_pattern = model.parse_pattern;
    const auto empty = tool::RunToolSelfCheck(
        empty_final, golden,
        [](const std::vector<int32_t> &ids) {
            return ids == std::vector<int32_t>{20} ? std::string("  \n")
                                                  : std::string("calling");
        });
    CHECK_FALSE(empty.all_passed);
}

TEST_CASE("tool: every committed golden parses with three cases",
          "[tool][unit]")
{
    const std::filesystem::path dir =
        std::filesystem::path(LSX_SOURCE_DIR) / "tests" / "fixtures" / "tool";
    REQUIRE(std::filesystem::is_directory(dir));
    std::size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() != ".json") continue;
        tool::ToolGolden golden;
        std::string error;
        INFO(entry.path().string());
        REQUIRE(tool::LoadToolGoldenFile(entry.path().string(), golden,
                                         &error));
        CHECK(golden.model_type == entry.path().stem().string());
        REQUIRE(golden.cases.size() == 3);
        CHECK(golden.cases[0].id == "TOOL-TEST-01");
        CHECK(golden.cases[1].id == "TOOL-TEST-02");
        CHECK(golden.cases[2].id == "TOOL-TEST-03");
        CHECK(golden.cases[2].kind == tool::ToolCaseKind::kToolResultLoop);
        CHECK_FALSE(golden.cases[2].exact_arguments);
        ++count;
    }
    CHECK(count >= 1);
}
