// ZONOS3-Small chat-format v1 framing and bare-JSON tool parsing.
#include <catch2/catch_test_macros.hpp>

#include "test_manifest_query_root.h"

#include "lsxcommon/zonos_moe_convert.h"
#include "zonos_moe_tool_format.h"

#include <arrow/io/file.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace {

bool LoadDb(const std::filesystem::path &dir,
            lsxcommon::ArrowTokenizerDb &db)
{
    auto vf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    if (!vf.ok() || !mf.ok()) return false;
    return lsxcommon::load_tokenizer_metadata(*vf, *mf, db).ok();
}

std::vector<int32_t> Encode(const lsxcommon::ArrowTokenizerDb &db,
                            const std::string &text)
{
    std::vector<int32_t> out(text.size() * 8 + 32, 0);
    size_t cap = out.size();
    const int32_t n = lsxcommon::arrow_tokenizer_encode(
        db, text.data(), text.size(), out.data(), &cap);
    REQUIRE(n >= 0);
    out.resize(static_cast<size_t>(n));
    return out;
}

} // namespace

TEST_CASE("zonos chat framing and tool calls use the native marker ids",
          "[zonos][tool]")
{
    const auto src = manifest_query::SourceDirFor("zonos3-small");
    const auto tok_path = src / "lm" / "zonos3" / "tokenizer" /
                          "superbpe_35000_40960.json";
    if (!std::filesystem::exists(tok_path))
        SKIP("source tokenizer absent: " + tok_path.string());
    const auto out = std::filesystem::temp_directory_path() / "zonos_tool_tok";
    std::filesystem::remove_all(out);
    std::filesystem::create_directories(out);
    REQUIRE(lsxcommon::BuildTokenizerArrowFiles(
                tok_path.string(), out, lsxcommon::zonos::ZonosTokenizerPolicy())
                .ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(LoadDb(out, db));

    std::vector<int32_t> raw;
    REQUIRE(lsxcommon::zonos::BuildZonosPromptIds(db, "The capital of France is",
                                                  raw));
    REQUIRE(raw.size() > 1);
    CHECK(raw.front() == 2);

    lsxcommon::ChatConversation conv;
    conv.messages.push_back({"system", "You are terse.", "", {}});
    conv.messages.push_back({"user", "Weather in Paris?", "", {}});
    lsxcommon::ToolSpec tool;
    tool.name = "get_weather";
    tool.description = "Current weather";
    tool.parameters_json =
        R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
    conv.tools.push_back(tool);
    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::zonos::BuildZonosConversationIds(db, conv, ids));
    REQUIRE(ids.size() > 4);
    CHECK(ids[0] == 40964);
    CHECK(ids[1] == 40973);
    CHECK(ids.back() == 40966);
    bool has_user = false, has_assistant = false, has_end = false;
    for (int32_t id : ids) {
        has_user |= id == 40965;
        has_assistant |= id == 40966;
        has_end |= id == 40967;
    }
    CHECK(has_user);
    CHECK(has_assistant);
    CHECK_FALSE(has_end);  // no assistant turn in this conversation yet

    // A tool-result turn must carry the assistant call that produced it;
    // otherwise the model sees a result with no request.
    lsxcommon::ChatConversation loop;
    loop.tools = conv.tools;
    loop.messages.push_back({"system", "You are terse.", "", {}});
    loop.messages.push_back({"user", "Weather in Paris?", "", {}});
    lsxcommon::ChatMessage assistant_turn;
    assistant_turn.role = "assistant";
    assistant_turn.tool_calls.push_back(
        {"call_0", "get_weather", R"({"city":"Paris"})"});
    loop.messages.push_back(assistant_turn);
    loop.messages.push_back(
        {"tool", R"({"temperature":18})", "call_0", {}});
    std::vector<int32_t> loop_ids;
    REQUIRE(lsxcommon::zonos::BuildZonosConversationIds(db, loop, loop_ids));
    CHECK(loop_ids.size() > ids.size());
    CHECK(loop_ids.back() == 40966);

    const std::string payload =
        R"({"name":"get_weather","arguments":{"city":"Paris"}})";
    auto gen = Encode(db, payload);
    gen.push_back(40967);
    std::vector<lsxcommon::ToolCall> calls;
    REQUIRE(lsxcommon::zonos::ParseZonosToolCalls(db, gen, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_weather");
    CHECK(calls[0].arguments_json == R"({"city":"Paris"})");

    // The model's native tool surface wraps an OpenAI-style call array in
    // <tool_call> tags. The parser must unwrap both the array and the nested
    // function object; treating the payload as one bare object yields zero
    // calls even though the model selected the right tool.
    const std::string native_payload =
        "<tool_call>\n[{\"id\":\"call_1\",\"type\":\"function\","
        "\"function\":{\"name\":\"get_weather_alerts\","
        "\"arguments\":{\"city\":\"Paris\",\"units\":\"metric\"}}}]"
        "\n</tool_call>";
    auto native = Encode(db, native_payload);
    native.push_back(40967);
    calls.clear();
    REQUIRE(lsxcommon::zonos::ParseZonosToolCalls(db, native, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_weather_alerts");
    CHECK(calls[0].arguments_json ==
          R"({"city":"Paris","units":"metric"})");
}
