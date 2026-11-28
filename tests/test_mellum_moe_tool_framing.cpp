// Mellum2 native ChatML + tool codec (Model Ingestion Protocol step 4b).
//
// Every expectation is derived from the checkpoint's OWN chat_template.jinja and
// tokenizer.json, both read at stage 0:
//
//   <|im_start|>{role}\n{content}<|im_end|>\n
//   <|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n
//   <|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n
//   add_generation_prompt -> <|im_start|>assistant\n
//
// Two facts the assertions encode, both verified against the real tokenizer:
//   * `{role}` is ORDINARY TEXT — the reference encodes
//     "<|im_start|>user\nhi<|im_end|>\n" as [27, 1397, 233, 808, 28, 233],
//     where 1397 is BPE("user"). The `<user>`/`<system>` added tokens belong to
//     other templates in the vocabulary and are NOT used by this frame.
//   * <|im_start|>/<|im_end|> are `special: true`, so they are DROPPED by
//     arrow_tokenizer_decode. The test therefore asserts on IDS, and decodes
//     only regions where no special marker intervenes.
//
// The fixture carries the checkpoint's control markers above its base table (the
// real ones live inside a 98304-token vocabulary); the codec resolves markers by
// CONTENT via arrow_tokenizer_lookup, which is what makes both work.
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/mellum_moe_tool_format.h>
#include <lsxcommon/tokenizer.h>
#include <lsxcommon/tokenizer_arrows.h>

#ifndef TOKENIZER_TEST_DATA_DIR
#define TOKENIZER_TEST_DATA_DIR "tests/data"
#endif

using namespace lsxcommon;
using namespace lsxcommon::mellum;

namespace {

namespace fs = std::filesystem;

const ArrowTokenizerDb &MellumTokenizer()
{
    static ArrowTokenizerDb db;
    static bool built = false;
    if (!built) {
        const fs::path dir =
            fs::temp_directory_path() / "lsx_mellum_tok_fixture";
        const fs::path pinned = dir / "pinned";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(pinned, ec);
        TokenizerSpecialPolicy policy;
        policy.bos_id = -1;        // the reference tokenizer prepends nothing
        policy.eos_id = 28;
        policy.pad_id = 0;
        policy.pretokenizer = 12;  // tokenizer_kind 14
        const auto st = BuildTokenizerArrowFiles(
            (fs::path(TOKENIZER_TEST_DATA_DIR) / "synthetic_mellum_tok.json")
                .string(),
            pinned, policy);
        INFO("build tokenizer: " << st.ToString());
        REQUIRE(st.ok());
        const bool loaded = LoadTokenizerArrows(dir.string(), db);
        INFO("tokenizer load: " << db.error_msg);
        REQUIRE(loaded);
        built = true;
    }
    return db;
}

int32_t Marker(const ArrowTokenizerDb &tok, const char *text)
{
    const int32_t id = arrow_tokenizer_lookup(tok, text, std::strlen(text));
    REQUIRE(id >= 0);
    return id;
}

std::vector<int32_t> Enc(const ArrowTokenizerDb &tok, std::string_view text)
{
    std::vector<int32_t> buf(text.size() + 16);
    size_t n = buf.size();
    const int32_t rc =
        arrow_tokenizer_encode(tok, text.data(), text.size(), buf.data(), &n);
    REQUIRE(rc >= 0);
    buf.resize(n);
    return buf;
}

std::vector<int32_t> Cat(std::initializer_list<std::vector<int32_t>> parts)
{
    std::vector<int32_t> out;
    for (const auto &p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

std::string Decode(const ArrowTokenizerDb &tok, const std::vector<int32_t> &ids,
                   size_t hint = 8192)
{
    std::string text(hint, '\0');
    for (int attempt = 0; attempt < 6; ++attempt) {
        size_t cap = text.size();
        const int32_t rc =
            arrow_tokenizer_decode(tok, ids.data(), ids.size(), text.data(), &cap);
        if (rc == 0) {
            text.resize(cap);
            return text;
        }
        if (rc != -2 || cap <= text.size()) break;
        text.resize(cap);
    }
    return {};
}

std::vector<ToolSpec> WeatherTool()
{
    ToolSpec t;
    t.name = "get_weather";
    t.description = "Get the weather for a city";
    t.parameters_json =
        R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
    return {t};
}

} // namespace

TEST_CASE("mellum frame renders the checkpoint's ChatML transcript",
          "[mellum][tool]")
{
    const auto &tok = MellumTokenizer();
    const int32_t IM_START = Marker(tok, "<|im_start|>");
    const int32_t IM_END = Marker(tok, "<|im_end|>");
    const int32_t THINK_BEGIN = Marker(tok, "<think>");
    const int32_t THINK_END = Marker(tok, "</think>");
    const int32_t TOOL_CALL_BEGIN = Marker(tok, "<tool_call>");
    const int32_t TOOL_CALL_END = Marker(tok, "</tool_call>");
    const int32_t TOOL_RESP_BEGIN = Marker(tok, "<tool_response>");

    SECTION("a plain user turn is <|im_start|>user\\n…<|im_end|>")
    {
        ChatConversation conv;
        conv.messages.push_back({"user", "hi", "", {}});
        std::vector<int32_t> ids;
        REQUIRE(RenderMellumConversation(tok, conv, /*enable_thinking=*/true,
                                         ids));
        // The role is ordinary text, exactly as the reference tokenizer encodes
        // it; then the generation prompt, which no <|im_end|> closes.
        CHECK(ids == Cat({{IM_START}, Enc(tok, "user\n"), Enc(tok, "hi"),
                          {IM_END}, Enc(tok, "\n"), {IM_START},
                          Enc(tok, "assistant\n")}));
    }

    SECTION("the system turn comes first and closes with <|im_end|>")
    {
        ChatConversation conv;
        conv.messages.push_back({"system", "terse", "", {}});
        conv.messages.push_back({"user", "hi", "", {}});
        std::vector<int32_t> ids;
        REQUIRE(RenderMellumConversation(tok, conv, true, ids));
        CHECK(ids == Cat({{IM_START}, Enc(tok, "system\n"), Enc(tok, "terse"),
                          {IM_END}, Enc(tok, "\n"), {IM_START},
                          Enc(tok, "user\n"), Enc(tok, "hi"), {IM_END},
                          Enc(tok, "\n"), {IM_START}, Enc(tok, "assistant\n")}));
    }

    SECTION("tools land inside the system turn between <tools> tags")
    {
        ChatConversation conv;
        conv.messages.push_back({"system", "sys", "", {}});
        conv.messages.push_back({"user", "weather?", "", {}});
        conv.tools = WeatherTool();
        std::vector<int32_t> ids;
        REQUIRE(RenderMellumConversation(tok, conv, true, ids));
        // <tools> is NOT an added token: it is plain text, so it survives decode
        // together with the tool JSON and the template's instruction.
        const std::string text = Decode(tok, ids);
        CHECK(text.find("# Tools") != std::string::npos);
        CHECK(text.find("<tools>") != std::string::npos);
        CHECK(text.find("</tools>") != std::string::npos);
        CHECK(text.find("get_weather") != std::string::npos);
        CHECK(text.find("For each function call") != std::string::npos);
        // The system turn opens with the caller's content and the tool section
        // follows it inside the SAME turn.
        const size_t sys = text.find("sys");
        const size_t tools = text.find("<tools>");
        REQUIRE(sys != std::string::npos);
        REQUIRE(tools != std::string::npos);
        CHECK(sys < tools);
    }

    SECTION("assistant reasoning renders as think, then the answer")
    {
        ChatConversation conv;
        conv.messages.push_back({"user", "q", "", {}});
        ChatMessage a;
        a.role = "assistant";
        a.content = "<think>\nbecause\n</think>\n\nanswer";
        conv.messages.push_back(a);
        conv.messages.push_back({"user", "next", "", {}});
        std::vector<int32_t> ids;
        REQUIRE(RenderMellumConversation(tok, conv, true, ids));
        const std::vector<int32_t> want = Cat(
            {{IM_START}, Enc(tok, "user\n"), Enc(tok, "q"), {IM_END},
             Enc(tok, "\n"), {IM_START}, Enc(tok, "assistant\n"), {THINK_BEGIN},
             Enc(tok, "\n"), Enc(tok, "because"), Enc(tok, "\n"), {THINK_END},
             Enc(tok, "\n\n"), Enc(tok, "answer"), {IM_END}, Enc(tok, "\n"),
             {IM_START}, Enc(tok, "user\n"), Enc(tok, "next"), {IM_END},
             Enc(tok, "\n"), {IM_START}, Enc(tok, "assistant\n")});
        CHECK(ids == want);
    }

    SECTION("an assistant tool call renders inside <tool_call> tags")
    {
        ChatConversation conv;
        conv.messages.push_back({"user", "weather?", "", {}});
        ChatMessage a;
        a.role = "assistant";
        a.content = "";
        a.tool_calls.push_back({"call_0", "get_weather", R"({"city":"Paris"})"});
        conv.messages.push_back(a);
        std::vector<int32_t> ids;
        REQUIRE(RenderMellumConversation(tok, conv, true, ids));
        // The call block: <tool_call>\n{"name": …, "arguments": …}\n</tool_call>
        const auto at = std::find(ids.begin(), ids.end(), TOOL_CALL_BEGIN);
        REQUIRE(at != ids.end());
        CHECK(std::find(ids.begin(), ids.end(), TOOL_CALL_END) != ids.end());
        const std::string text = Decode(tok, ids);
        CHECK(text.find("{\"name\": \"get_weather\", \"arguments\": "
                        "{\"city\":\"Paris\"}}") != std::string::npos);
    }

    SECTION("two consecutive tool results share ONE user turn")
    {
        ChatConversation conv;
        conv.messages.push_back({"user", "two cities", "", {}});
        ChatMessage a;
        a.role = "assistant";
        a.content = "";
        a.tool_calls.push_back({"call_0", "get_weather", R"({"city":"Paris"})"});
        a.tool_calls.push_back({"call_1", "get_weather", R"({"city":"Oslo"})"});
        conv.messages.push_back(a);
        conv.messages.push_back({"tool", "18C", "call_0", {}});
        conv.messages.push_back({"tool", "-3C", "call_1", {}});
        std::vector<int32_t> ids;
        REQUIRE(RenderMellumConversation(tok, conv, true, ids));

        // Exactly two user turns: the question and the MERGED tool responses.
        // Count by "<|im_start|>" immediately followed by BPE("user\n").
        const std::vector<int32_t> user_head = Enc(tok, "user\n");
        size_t user_turns = 0;
        for (size_t i = 0; i + 1 + user_head.size() <= ids.size(); ++i) {
            if (ids[i] != IM_START) continue;
            bool match = true;
            for (size_t j = 0; j < user_head.size(); ++j)
                if (ids[i + 1 + j] != user_head[j]) match = false;
            if (match) ++user_turns;
        }
        CHECK(user_turns == 2);

        // Both responses, and no <|im_start|> between them.
        const std::string text = Decode(tok, ids);
        const size_t first = text.find("<tool_response>");
        const size_t second = text.find("<tool_response>", first + 1);
        REQUIRE(first != std::string::npos);
        REQUIRE(second != std::string::npos);
        CHECK(text.find("18C") != std::string::npos);
        CHECK(text.find("-3C") != std::string::npos);
        // The two responses sit inside one turn: the closing tag of the first is
        // directly followed by the opening tag of the second.
        const std::string joined = "</tool_response>\n<tool_response>\n";
        CHECK(text.find(joined) != std::string::npos);
    }

    SECTION("enable_thinking=false appends the empty think block")
    {
        ChatConversation conv;
        conv.messages.push_back({"user", "hi", "", {}});
        std::vector<int32_t> on, off;
        REQUIRE(RenderMellumConversation(tok, conv, true, on));
        REQUIRE(RenderMellumConversation(tok, conv, false, off));
        CHECK(off == Cat({on, {THINK_BEGIN}, Enc(tok, "\n\n"), {THINK_END},
                          Enc(tok, "\n\n")}));
    }
}

TEST_CASE("mellum parser recovers the checkpoint's tool_call objects",
          "[mellum][tool]")
{
    const auto &tok = MellumTokenizer();

    SECTION("single call with a JSON object")
    {
        const std::string text =
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
            "{\"city\": \"Paris\"}}\n</tool_call>";
        const std::vector<ToolCall> calls =
            ParseMellumToolCalls(tok, Enc(tok, text));
        REQUIRE(calls.size() == 1);
        CHECK(calls[0].name == "get_weather");
        CHECK(calls[0].arguments_json == R"({"city":"Paris"})");
    }

    SECTION("two parallel calls")
    {
        const std::string text =
            "<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>\n"
            "<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>";
        const std::vector<ToolCall> calls =
            ParseMellumToolCalls(tok, Enc(tok, text));
        REQUIRE(calls.size() == 2);
        CHECK(calls[0].name == "a");
        CHECK(calls[1].name == "b");
        CHECK(calls[0].id == "call_0");
        CHECK(calls[1].id == "call_1");
    }

    SECTION("a bare object with no wrapper is recovered")
    {
        const std::string text = R"({"name":"solo","arguments":{"k":"v"}})";
        const std::vector<ToolCall> calls =
            ParseMellumToolCalls(tok, Enc(tok, text));
        REQUIRE(calls.size() == 1);
        CHECK(calls[0].name == "solo");
    }

    SECTION("plain prose yields no calls")
    {
        const std::vector<ToolCall> calls = ParseMellumToolCalls(
            tok, Enc(tok, "The capital of France is Paris."));
        CHECK(calls.empty());
    }

    SECTION("arguments delivered as a JSON string stay verbatim")
    {
        const std::string text =
            "<tool_call>\n{\"name\": \"f\", \"arguments\": \"{\\\"a\\\":1}\"}"
            "\n</tool_call>";
        const std::vector<ToolCall> calls =
            ParseMellumToolCalls(tok, Enc(tok, text));
        REQUIRE(calls.size() == 1);
        CHECK(calls[0].name == "f");
        CHECK(calls[0].arguments_json == R"({"a":1})");
    }
}
