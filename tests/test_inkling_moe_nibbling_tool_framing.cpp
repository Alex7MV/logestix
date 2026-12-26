// Nibbling native conversation/tool codec. Expected frames are literal
// transcriptions of baselabs/nibbling's chat_template.jinja (the Nibbling
// template, not Inkling-2-Small's): tool declarations are sorted-key JSON, a
// tool call carries the function name in its header, a nameless tool result
// resolves the name from the earlier call id, and tool_choice instructions are
// appended to the first system/effort block.
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/inkling_moe_nibbling_tool_format.h>
#include <lsxcommon/tokenizer.h>

using namespace lsxcommon;

namespace {

bool HaveFixture() { return std::filesystem::exists(TOKENIZER_TEST_DATA_DIR); }

ChatConversation Sample()
{
    ChatConversation conv;
    conv.messages.push_back({"system", "Be brief.", "", {}});
    conv.messages.push_back({"user", "Weather in Paris?", "", {}});
    ToolSpec t;
    t.name = "get_weather";
    t.description = "Get the weather";
    t.parameters_json =
        R"({"properties":{"city":{"type":"string"}},"type":"object"})";
    conv.tools.push_back(t);
    ChatMessage asst;
    asst.role = "assistant";
    asst.content = "Checking.";
    ToolCall call;
    call.id = "call_0";
    call.name = "get_weather";
    call.arguments_json = R"({"city":"Paris"})";
    asst.tool_calls.push_back(call);
    conv.messages.push_back(asst);
    ChatMessage tool;
    tool.role = "tool";
    tool.content = "sunny, 20C";
    tool.tool_call_id = "call_0";
    conv.messages.push_back(tool);
    return conv;
}

}  // namespace

TEST_CASE("nibbling tool framing matches the Nibbling chat template",
          "[nibbling][tool_framing][fast]")
{
    std::vector<InklingSegment> segs;
    REQUIRE(RenderNibblingConversation(Sample(), segs));
    const std::string out = NibblingSegmentsText(segs);
    INFO(out);

    CHECK(out.rfind("<|message_system|>tool_declare<|content_xml|>"
                    "[{\"description\":\"Get the weather\","
                    "\"name\":\"get_weather\","
                    "\"parameters\":{\"properties\":{\"city\":{\"type\":"
                    "\"string\"}},\"type\":\"object\"},"
                    "\"type\":\"function\"}]"
                    "<|end_message|>",
                    0) == 0);

    CHECK(out.find("<|message_system|><|content_text|>Be brief.<|end_message|>"
                   "<|message_system|><|content_text|>Thinking effort level: "
                   "0.9<|end_message|><|message_user|>") != std::string::npos);
    CHECK(out.find("<|message_user|><|content_text|>Weather in Paris?"
                   "<|end_message|>") != std::string::npos);
    CHECK(out.find("<|message_model|><|content_text|>Checking.<|end_message|>"
                   "<|message_model|>get_weather<|content_invoke_tool_json|>"
                   "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}"
                   "<|end_message|>"
                   "<|content_model_end_sampling|>") != std::string::npos);
    CHECK(out.find("<|message_tool|>get_weather<|content_text|>sunny, 20C"
                   "<|end_message|>") != std::string::npos);
    const std::string end_marker = "<|end_message|>";
    REQUIRE(out.size() >= end_marker.size());
    CHECK(out.compare(out.size() - end_marker.size(), end_marker.size(),
                      end_marker) == 0);
}

TEST_CASE("nibbling tool framing appends tool_choice instructions",
          "[nibbling][tool_framing][fast]")
{
    ChatConversation conv;
    conv.messages.push_back({"user", "Weather?", "", {}});
    ToolSpec t;
    t.name = "get_weather";
    t.parameters_json = "{}";
    conv.tools.push_back(t);
    conv.tool_choice = "required";
    std::vector<InklingSegment> segs;
    REQUIRE(RenderNibblingConversation(conv, segs));
    const std::string out = NibblingSegmentsText(segs);
    INFO(out);
    CHECK(out.find("<|message_system|><|content_text|>Thinking effort level: "
                   "0.9\n\nCall at least one of the provided functions in "
                   "your next response.<|end_message|>") != std::string::npos);
}

TEST_CASE("nibbling tool framing sorts arguments and spells floats like Jinja",
          "[nibbling][tool_framing][fast]")
{
    ChatConversation conv;
    ChatMessage asst;
    asst.role = "assistant";
    ToolCall call;
    call.id = "c0";
    call.name = "f";
    call.arguments_json =
        R"({"z":0.000001,"a":0.00001,"nested":{"b":2,"a":1}})";
    asst.tool_calls.push_back(call);
    conv.messages.push_back(asst);
    std::vector<InklingSegment> segs;
    REQUIRE(RenderNibblingConversation(conv, segs));
    const std::string out = NibblingSegmentsText(segs);
    INFO(out);
    CHECK(out.find("{\"name\":\"f\",\"args\":{\"a\":0.00001,"
                   "\"nested\":{\"b\":2,\"a\":1},\"z\":1e-6}}") !=
          std::string::npos);
}

TEST_CASE("nibbling tool framing keeps marker text as text",
          "[nibbling][tool_framing][fast]")
{
    ChatConversation conv;
    conv.messages.push_back(
        {"user", "literal <|message_model|> token", "", {}});
    std::vector<InklingSegment> segs;
    REQUIRE(RenderNibblingConversation(conv, segs));
    bool saw_literal = false;
    for (const auto &s : segs) {
        if (!s.is_control && s.text == "literal <|message_model|> token")
            saw_literal = true;
    }
    CHECK(saw_literal);
}

TEST_CASE("nibbling tool parse reads native payloads",
          "[nibbling][tool_framing][fast]")
{
    std::vector<ToolCall> calls;
    const std::string text =
        "Sure.<|content_invoke_tool_json|>"
        "{\"name\":\"lookup\",\"args\":{\"q\":\"x\",\"nested\":{\"a\":1}}}"
        "<|end_message|>";
    REQUIRE(ParseNibblingToolCalls(text, calls) == 1);
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "lookup");
    CHECK(calls[0].arguments_json == R"({"q":"x","nested":{"a":1}})");
}

TEST_CASE("nibbling tool framing marker ids round-trip through the tokenizer",
          "[nibbling][tool_framing][fast]")
{
    namespace fs = std::filesystem;
    REQUIRE(HaveFixture());
    const auto pinned = fs::temp_directory_path() / "lsx_nibbling_tool_tok";
    fs::remove_all(pinned);
    fs::create_directories(pinned);
    REQUIRE(BuildTokenizerArrowFiles(
                TOKENIZER_TEST_DATA_DIR "/synthetic_nibbling_tok.json", pinned)
                .ok());
    ArrowTokenizerDb db;
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    REQUIRE(load_tokenizer_metadata(*v, *m, db).ok());
    for (const char *marker : {"<|message_user|>", "<|message_model|>",
                               "<|message_system|>", "<|message_tool|>",
                               "<|content_text|>", "<|content_thinking|>",
                               "<|end_message|>",
                               "<|content_model_end_sampling|>",
                               "<|content_xml|>",
                               "<|content_invoke_tool_json|>"}) {
        CAPTURE(marker);
        CHECK(NibblingMarkerId(db, marker) >= 0);
    }
    std::vector<InklingSegment> segs;
    REQUIRE(RenderNibblingConversation(Sample(), segs));
    std::vector<int32_t> ids;
    REQUIRE(AppendNibblingIds(db, segs, ids));
    CHECK(ids.size() > 20);
}