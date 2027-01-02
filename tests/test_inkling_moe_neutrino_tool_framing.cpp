// Neutrino-2 native conversation/tool codec (host-only, synthetic tokenizer).
//
// Expected frames are the checkpoint's own `chat_template.jinja` rendered with
// jinja2 over the same conversations (generation markers stripped, tojson with
// sort_keys=true/separators=(",",":")). Neutrino's template differs from
// Inkling-2-Mini's: default identity injected (or prepended to a system turn
// that does not mention Neutrino), developer role, effort default 0.45, and
// tool-result name resolved from the newest earlier assistant turn.
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/inkling_moe_neutrino_tool_format.h>
#include <lsxcommon/tokenizer.h>

using namespace lsxcommon;
namespace nt = lsxcommon::inkling::neutrino::tools;

namespace {

constexpr const char *kTokFixture =
    TOKENIZER_TEST_DATA_DIR "/synthetic_inkling_loop_tok.json";

bool HaveFixture() { return std::filesystem::exists(kTokFixture); }

ChatConversation Sample()
{
    ChatConversation conv;
    conv.messages.push_back({"system", "Be brief.", "", {}});
    conv.messages.push_back({"user", "Weather in Paris?", "", {}});
    ChatMessage asst;
    asst.role = "assistant";
    asst.content = "Checking.";
    ToolCall call;
    call.id = "call_0";
    call.name = "get_weather";
    call.arguments_json = R"({"city":"Paris"})";
    asst.tool_calls.push_back(call);
    conv.messages.push_back(asst);
    conv.messages.push_back({"tool", "sunny, 20C", "call_0", {}});
    ToolSpec t;
    t.name = "get_weather";
    t.description = "Get the weather";
    t.parameters_json =
        R"({"properties":{"city":{"type":"string"}},"type":"object"})";
    conv.tools.push_back(t);
    return conv;
}

const char *kSampleRender =
    "<|message_system|>tool_declare<|content_xml|>"
    "[{\"description\":\"Get the weather\",\"name\":\"get_weather\","
    "\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},"
    "\"type\":\"object\"},\"type\":\"function\"}]"
    "<|end_message|>"
    "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion "
    "Research.\n\nBe brief.<|end_message|>"
    "<|message_system|><|content_text|>Thinking effort level: 0.45"
    "<|end_message|>"
    "<|message_user|><|content_text|>Weather in Paris?<|end_message|>"
    "<|message_model|><|content_text|>Checking.<|end_message|>"
    "<|message_model|>get_weather<|content_invoke_tool_json|>"
    "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}"
    "<|end_message|>"
    "<|content_model_end_sampling|>"
    "<|message_tool|>get_weather<|content_text|>sunny, 20C<|end_message|>";

const char *kDefaultIdentity =
    "You are Neutrino-2, a model by Fermion Research.";

}  // namespace

TEST_CASE("neutrino tool framing: render matches chat_template.jinja",
          "[neutrino][tool_framing][fast]")
{
    std::vector<nt::Segment> segs;
    REQUIRE(nt::RenderConversation(Sample(), segs));
    const std::string out = nt::SegmentsText(segs);
    INFO(out);
    CHECK(out == kSampleRender);
    CHECK(out.rfind("<|message_system|>tool_declare<|content_xml|>[", 0) == 0);
}

TEST_CASE("neutrino tool framing: identity and developer role rules",
          "[neutrino][tool_framing][fast]")
{
    std::vector<nt::Segment> segs;
    // No system turn: the template injects the default identity BEFORE the
    // effort line.
    ChatConversation none;
    none.messages.push_back({"user", "hi", "", {}});
    REQUIRE(nt::RenderConversation(none, segs));
    CHECK(nt::SegmentsText(segs) ==
          std::string("<|message_system|><|content_text|>") + kDefaultIdentity +
              "<|end_message|>"
              "<|message_system|><|content_text|>Thinking effort level: 0.45"
              "<|end_message|>"
              "<|message_user|><|content_text|>hi<|end_message|>");

    // Developer maps to the system role and gets the identity prepended.
    ChatConversation dev;
    dev.messages.push_back({"developer", "Be brief.", "", {}});
    dev.messages.push_back({"user", "hi", "", {}});
    REQUIRE(nt::RenderConversation(dev, segs));
    CHECK(nt::SegmentsText(segs) ==
          std::string("<|message_system|><|content_text|>") + kDefaultIdentity +
              "\n\nBe brief.<|end_message|>"
              "<|message_system|><|content_text|>Thinking effort level: 0.45"
              "<|end_message|>"
              "<|message_user|><|content_text|>hi<|end_message|>");

    // A system turn that already mentions Neutrino is kept verbatim.
    ChatConversation sys;
    sys.messages.push_back({"system", "You are Neutrino-2 helper.", "", {}});
    sys.messages.push_back({"user", "hi", "", {}});
    REQUIRE(nt::RenderConversation(sys, segs));
    CHECK(nt::SegmentsText(segs) ==
          "<|message_system|><|content_text|>You are Neutrino-2 helper."
          "<|end_message|>"
          "<|message_system|><|content_text|>Thinking effort level: 0.45"
          "<|end_message|>"
          "<|message_user|><|content_text|>hi<|end_message|>");

    // All-system conversation still gets exactly one effort line, at the end.
    ChatConversation all_sys;
    all_sys.messages.push_back({"system", "only system", "", {}});
    REQUIRE(nt::RenderConversation(all_sys, segs));
    CHECK(nt::SegmentsText(segs) ==
          std::string("<|message_system|><|content_text|>") + kDefaultIdentity +
              "\n\nonly system<|end_message|>"
              "<|message_system|><|content_text|>Thinking effort level: 0.45"
              "<|end_message|>");
}

TEST_CASE("neutrino tool framing: tool-result name follows the newest call id",
          "[neutrino][tool_framing][fast]")
{
    ChatConversation conv;
    conv.messages.push_back({"user", "a", "", {}});
    ChatMessage a1;
    a1.role = "assistant";
    a1.tool_calls.push_back(ToolCall{"call_1", "foo", "{}"});
    conv.messages.push_back(a1);
    conv.messages.push_back({"tool", "x", "call_1", {}});
    ChatMessage a2;
    a2.role = "assistant";
    a2.tool_calls.push_back(ToolCall{"call_1", "bar", "{}"});
    conv.messages.push_back(a2);
    conv.messages.push_back({"tool", "y", "call_1", {}});
    std::vector<nt::Segment> segs;
    REQUIRE(nt::RenderConversation(conv, segs));
    const std::string out = nt::SegmentsText(segs);
    CHECK(out.find("<|message_tool|>foo<|content_text|>x<|end_message|>") !=
          std::string::npos);
    CHECK(out.find("<|message_tool|>bar<|content_text|>y<|end_message|>") !=
          std::string::npos);

    ChatConversation unknown;
    unknown.messages.push_back({"user", "hi", "", {}});
    unknown.messages.push_back({"tool", "42", "call_unknown", {}});
    REQUIRE(nt::RenderConversation(unknown, segs));
    CHECK(nt::SegmentsText(segs).find(
              "<|message_tool|><|content_text|>42<|end_message|>") !=
          std::string::npos);
}

TEST_CASE("neutrino tool parse: native JSON payloads",
          "[neutrino][tool_framing][fast]")
{
    std::vector<ToolCall> calls;
    const std::string text =
        "Sure.<|content_invoke_tool_json|>"
        "{\"name\":\"lookup\",\"args\":{\"q\":\"x\",\"nested\":{\"a\":1}}}"
        "<|end_message|>";
    REQUIRE(nt::ParseToolCalls(text, calls) == 1);
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "lookup");
    CHECK(calls[0].arguments_json == R"({"q":"x","nested":{"a":1}})");
}

TEST_CASE("neutrino tool framing: ids round-trip through the marker table",
          "[neutrino][tool_framing][fast]")
{
    namespace fs = std::filesystem;
    REQUIRE(HaveFixture());
    const auto pinned = fs::temp_directory_path() / "lsx_neutrino_tool_tok";
    fs::remove_all(pinned);
    fs::create_directories(pinned);
    REQUIRE(BuildTokenizerArrowFiles(kTokFixture, pinned).ok());
    ArrowTokenizerDb db;
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    REQUIRE(load_tokenizer_metadata(*v, *m, db).ok());

    for (const char *spelling :
         {"<|message_user|>", "<|message_model|>", "<|message_system|>",
          "<|message_tool|>", "<|content_text|>", "<|content_thinking|>",
          "<|end_message|>", "<|content_model_end_sampling|>",
          "<|content_xml|>", "<|content_invoke_tool_json|>"}) {
        CAPTURE(spelling);
        CHECK(nt::MarkerId(db, spelling) >= 0);
    }
    std::vector<nt::Segment> segs;
    REQUIRE(nt::RenderConversation(Sample(), segs));
    std::vector<int32_t> ids;
    REQUIRE(nt::AppendIds(db, segs, ids));
    REQUIRE_FALSE(ids.empty());
    CHECK(ids.front() == nt::MarkerId(db, "<|message_system|>"));
    fs::remove_all(pinned);
}
