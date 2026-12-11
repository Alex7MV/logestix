// ZAYA native chat/tool codec (Model Ingestion Protocol stage 4b).
//
// The goldens in tests/fixtures/zaya/chat_framing.jsonl are produced by
// tools/zaya_chat_framing_capture.py, which renders the checkpoint's own
// chat_template.jinja through transformers. The engine's renderer must
// reproduce them byte-for-byte, and the native parser must recover the calls
// from the wire the model was told to emit (including a multi-line value and a
// JSON-object value) so that a parsed turn re-renders identically.
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <string>
#include <vector>

#include <simdjson.h>

#include <lsxcommon/converter.h>
#include <lsxcommon/tokenizer.h>
#include <lsxcommon/zaya_moe_tool_format.h>

#ifndef TOKENIZER_TEST_DATA_DIR
#define TOKENIZER_TEST_DATA_DIR "tests/data"
#endif
#ifndef LSX_ZAYA_FIXTURE_DIR
#define LSX_ZAYA_FIXTURE_DIR "tests/fixtures/zaya"
#endif

using namespace lsxcommon;

namespace {

struct GoldenCase {
    std::string name;
    ChatConversation conv;
    std::string text;
    std::string enable_thinking;  // "hybrid" | "true" | "false"
};

// Compact JSON for a dom element, the same normalisation the capture script's
// `json.dumps` round trip produces for the conversation records.
std::string CompactJson(const simdjson::dom::element &v)
{
    switch (v.type())
    {
    case simdjson::dom::element_type::OBJECT:
    {
        std::string out = "{";
        bool first = true;
        for (auto [k, val] : v.get_object())
        {
            if (!first) out += ",";
            first = false;
            out += "\"" + std::string(k) + "\":" + CompactJson(val);
        }
        return out + "}";
    }
    case simdjson::dom::element_type::ARRAY:
    {
        std::string out = "[";
        bool first = true;
        for (auto e : v.get_array())
        {
            if (!first) out += ",";
            first = false;
            out += CompactJson(e);
        }
        return out + "]";
    }
    case simdjson::dom::element_type::STRING:
    {
        std::string_view s;
        if (v.get_string().get(s) != simdjson::SUCCESS) s = {};
        std::string out = "\"";
        for (char ch : s)
        {
            const unsigned char c = static_cast<unsigned char>(ch);
            switch (c)
            {
            case '"': out += "\\\""; continue;
            case '\\': out += "\\\\"; continue;
            case '\n': out += "\\n"; continue;
            case '\r': out += "\\r"; continue;
            case '\t': out += "\\t"; continue;
            default: break;
            }
            if (c < 0x20)
            {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            }
            else
            {
                out += ch;
            }
        }
        return out + "\"";
    }
    case simdjson::dom::element_type::INT64:
    {
        int64_t x = 0;
        const auto rc = v.get_int64().get(x);
        (void)rc;
        return std::to_string(x);
    }
    case simdjson::dom::element_type::BOOL:
    {
        bool b = false;
        const auto rc = v.get_bool().get(b);
        (void)rc;
        return b ? "true" : "false";
    }
    default: return "null";
    }
}

std::vector<GoldenCase> LoadCases()
{
    std::ifstream f(LSX_ZAYA_FIXTURE_DIR "/chat_framing.jsonl", std::ios::binary);
    REQUIRE(f.good());
    std::vector<GoldenCase> cases;
    std::string line;
    while (std::getline(f, line))
    {
        if (line.empty() || line[0] == '#') continue;
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        REQUIRE(parser.parse(line).get(doc) == simdjson::SUCCESS);
        GoldenCase c;
        std::string_view sv;
        REQUIRE(doc["name"].get_string().get(sv) == simdjson::SUCCESS);
        c.name = std::string(sv);
        REQUIRE(doc["text"].get_string().get(sv) == simdjson::SUCCESS);
        c.text = std::string(sv);
        if (doc["enable_thinking"].get_string().get(sv) == simdjson::SUCCESS)
            c.enable_thinking = std::string(sv);
        else
        {
            bool flag = true;
            if (doc["enable_thinking"].get_bool().get(flag) ==
                simdjson::SUCCESS)
                c.enable_thinking = flag ? "true" : "false";
        }
        for (auto t : doc["tools"].get_array())
        {
            ToolSpec spec;
            auto fn = t["function"];
            REQUIRE(fn["name"].get_string().get(sv) == simdjson::SUCCESS);
            spec.name = std::string(sv);
            if (fn["description"].get_string().get(sv) == simdjson::SUCCESS)
                spec.description = std::string(sv);
            simdjson::dom::element params;
            if (fn["parameters"].get(params) == simdjson::SUCCESS)
                spec.parameters_json = CompactJson(params);
            c.conv.tools.push_back(std::move(spec));
        }
        for (auto m : doc["messages"].get_array())
        {
            ChatMessage msg;
            REQUIRE(m["role"].get_string().get(sv) == simdjson::SUCCESS);
            msg.role = std::string(sv);
            std::string_view content;
            if (m["content"].get_string().get(content) == simdjson::SUCCESS)
                msg.content = std::string(content);
            if (m["reasoning_content"].get_string().get(content) ==
                simdjson::SUCCESS)
            {
                // ChatMessage carries reasoning inside `content` (the template's
                // own `content` slot), exactly as a replayed turn arrives.
                std::string answer = msg.content;
                if (answer.rfind("\n\n", 0) == 0) answer.erase(0, 2);
                msg.content = "<think>\n" + std::string(content) +
                              "\n</think>\n\n" + answer;
            }
            if (m["tool_calls"].get_array().error() == simdjson::SUCCESS)
            {
                for (auto tc : m["tool_calls"].get_array())
                {
                    auto fn = tc["function"];
                    ToolCall call;
                    REQUIRE(fn["name"].get_string().get(sv) ==
                            simdjson::SUCCESS);
                    call.name = std::string(sv);
                    simdjson::dom::element args;
                    if (fn["arguments"].get(args) == simdjson::SUCCESS)
                        call.arguments_json = CompactJson(args);
                    msg.tool_calls.push_back(std::move(call));
                }
            }
            c.conv.messages.push_back(std::move(msg));
        }
        cases.push_back(std::move(c));
    }
    return cases;
}

bool LoadSyntheticTokenizer(ArrowTokenizerDb &db)
{
    const std::filesystem::path pinned =
        std::filesystem::temp_directory_path() / "lsx_zaya_tool";
    std::filesystem::remove_all(pinned);
    std::filesystem::create_directories(pinned);
    // The artifact's tokenizer has no auto-BOS: the template spells <bos>, and
    // the checkpoint's post-processor would otherwise add a second one.
    TokenizerSpecialPolicy policy;
    policy.bos_id = -1;
    policy.pretokenizer = 9;  // same family as the converted tree (kind 11)
    // The fixtures' 256-entry byte vocabulary is complete on purpose: the real
    // checkpoint's 262144-entry vocabulary covers all 256 bytes, and an
    // incomplete toy vocab silently turned this test into a warning-only no-op
    // for one run (its builder rejected the borrowed Flint fixture).
    const auto st = BuildTokenizerArrowFiles(
        std::string(TOKENIZER_TEST_DATA_DIR) +
            "/synthetic_zaya_tok_notools.json",
        pinned, policy);
    INFO(st.ToString());
    if (!st.ok()) return false;
    auto vf = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    if (!vf.ok() || !mf.ok()) return false;
    const auto loaded = load_tokenizer_metadata(*vf, *mf, db);
    INFO(loaded.ToString());
    return loaded.ok();
}

// The engine's decode path drops SPECIAL tokens (they are framed as ids, never
// as text), so a rendered frame decodes back to the text with its markers
// removed. Comparing against that form is what makes the id-level round trip
// meaningful without re-implementing the marker table in the assertion.
std::string WithoutMarkers(std::string text)
{
    // Every marker the fixture carries as an ADDED token: the decode drops
    // those. `<tools>` / `</tools>` are deliberately absent — the real
    // checkpoint encodes them as ordinary text, so they must survive.
    for (const char *m : {"<bos>", "<|im_start|>", "<|im_end|>", "<think>",
                          "</think>", "<zyphra_tool_call>",
                          "</zyphra_tool_call>", "<zyphra_tool_response>",
                          "</zyphra_tool_response>", "<|endoftext|>"})
    {
        const std::string needle(m);
        size_t at = 0;
        while ((at = text.find(needle, at)) != std::string::npos)
            text.erase(at, needle.size());
    }
    return text;
}

lsxcommon::zaya::ZayaRenderOptions OptionsFor(const GoldenCase &c)
{
    lsxcommon::zaya::ZayaRenderOptions opts;
    opts.enable_thinking = c.enable_thinking != "false";
    return opts;
}

} // namespace

TEST_CASE("zaya renders the checkpoint's chat template byte-for-byte",
          "[zaya][framing]")
{
    const auto cases = LoadCases();
    REQUIRE(cases.size() >= 5);
    for (const auto &c : cases)
    {
        INFO("case " << c.name);
        std::string text;
        REQUIRE(lsxcommon::zaya::RenderZayaConversation(c.conv, "", OptionsFor(c),
                                                       text));
        CHECK(text == c.text);
    }
}

TEST_CASE("zaya framing tokenizes with one bos and every control marker",
          "[zaya][framing]")
{
    ArrowTokenizerDb tok;
    // A fixture that cannot build is a FAILURE, not a warning: this test
    // silently no-opped for one run because the builder rejected the toy vocab.
    REQUIRE(LoadSyntheticTokenizer(tok));
    REQUIRE(lsxcommon::zaya::ZayaChatSentinelsPresent(tok));
    const auto cases = LoadCases();
    for (const auto &c : cases)
    {
        INFO("case " << c.name);
        std::vector<int32_t> ids;
        REQUIRE(lsxcommon::zaya::RenderZayaConversationIds(
            tok, c.conv, "", OptionsFor(c), ids));
        REQUIRE_FALSE(ids.empty());

        // Exactly one BOS, and it is first: the template's literal <bos> must
        // not be joined by an auto-prepended one.
        const int32_t bos = arrow_tokenizer_lookup(tok, "<bos>", 5);
        REQUIRE(bos >= 0);
        CHECK(ids.front() == bos);
        CHECK(std::count(ids.begin(), ids.end(), bos) == 1);

        // The ids decode back to the rendered text once the SPECIAL markers
        // are dropped, which is what the engine's decode does.
        std::vector<char> buf(ids.size() * 8 + 64);
        size_t cap = buf.size();
        REQUIRE(arrow_tokenizer_decode(tok, ids.data(), ids.size(), buf.data(),
                                       &cap) == 0);
        const std::string decoded(buf.data(), cap);
        const std::string want = WithoutMarkers(c.text);
        if (decoded != want)
        {
            size_t i = 0;
            while (i < decoded.size() && i < want.size() && decoded[i] == want[i])
                ++i;
            INFO("first difference at " << i << " decoded[..]="
                 << decoded.substr(i, 80) << " want[..]=" << want.substr(i, 80));
        }
        CHECK(decoded == want);

        // The generation prompt ends where the template says it does: an OPEN
        // thinking block for the default `hybrid` frame, a CLOSED one (whose
        // markers are then followed by a blank line) for enable_thinking=false.
        const int32_t think = arrow_tokenizer_lookup(tok, "<think>", 7);
        const int32_t end_think = arrow_tokenizer_lookup(tok, "</think>", 8);
        REQUIRE(think >= 0);
        REQUIRE(end_think >= 0);
        if (c.enable_thinking == "false")
        {
            CHECK(std::count(ids.begin(), ids.end(), end_think) >= 1);
            const size_t at = static_cast<size_t>(
                std::find(ids.begin(), ids.end(), end_think) - ids.begin());
            std::vector<char> tail(64);
            size_t cap2 = tail.size();
            REQUIRE(arrow_tokenizer_decode(tok, ids.data() + at + 1,
                                           ids.size() - at - 1, tail.data(),
                                           &cap2) == 0);
            const std::string rest(tail.data(), cap2);
            CHECK(rest.find_first_not_of('\n') == std::string::npos);
        }
        else
        {
            CHECK(ids.back() == think);
        }
    }
}

TEST_CASE("zaya tool-schema JSON follows Python scalar formatting",
          "[zaya][framing]")
{
    // `tojson` is json.dumps: shortest-round-trip doubles (with Python's
    // fixed/scientific threshold and trailing `.0`) and the short JSON escapes.
    ToolSpec spec;
    spec.name = "numeric";
    spec.description = "Numeric edge cases.";
    spec.parameters_json =
        R"({"type":"object","properties":{)"
        R"("ratio":{"type":"number","enum":[1.0,1e-5,1e15,1e16,0.0001,1.25,)"
        R"(1.2345678901234567,-0.0,1e20,1e21,0.001],"default":1.0},)"
        R"("esc":{"type":"string","enum":["a\b\f"]}}})";
    ChatConversation conv;
    conv.tools.push_back(spec);
    conv.messages.push_back({"user", "Exercise the schema.", "", {}});
    zaya::ZayaRenderOptions opts;
    std::string text;
    REQUIRE(zaya::RenderZayaConversation(conv, "", opts, text));
    CHECK(text.find("<enum>[1.0, 1e-05, 1000000000000000.0, 1e+16, 0.0001, "
                    "1.25, 1.2345678901234567, -0.0, 1e+20, 1e+21, "
                    "0.001]</enum>") != std::string::npos);
    CHECK(text.find("<default>1.0</default>") != std::string::npos);
    CHECK(text.find("<enum>[\"a\\b\\f\"]</enum>") != std::string::npos);
}

TEST_CASE("zaya native tool calls survive decode outputs above 8 bytes per token",
          "[zaya][framing]")
{
    // The public parser receives token ids, not text. Its decode buffer must
    // not assume a token is at most eight bytes: the real vocabulary has
    // 124,968 tokens above that (max 93). Keep the tokenizer mmaps from the
    // fixture, but replace the vocab with a small non-special tool-call one.
    ArrowTokenizerDb tok;
    REQUIRE(LoadSyntheticTokenizer(tok));
    std::vector<int64_t> offsets = {0};
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> special;
    auto add = [&](const std::string &piece) {
        bytes.insert(bytes.end(), piece.begin(), piece.end());
        offsets.push_back(static_cast<int64_t>(bytes.size()));
        special.push_back(0);
    };
    add("<zyphra_tool_call>");                  // 0
    add("\n<function=f>\n<parameter=p>\n");    // 1
    const std::string long_value(48, 'x');
    add(long_value);                              // 2
    add("\n</parameter>\n</function>\n");       // 3
    add("</zyphra_tool_call>");                  // 4
    tok.vocab_size = 5;
    tok.token_offsets = offsets.data();
    tok.token_bytes = bytes.data();
    tok.is_special = special.data();

    std::vector<int32_t> ids = {0, 1};
    for (int i = 0; i < 32; ++i) ids.push_back(2);
    ids.push_back(3);
    ids.push_back(4);
    std::vector<ToolCall> calls;
    REQUIRE(lsxcommon::zaya::ParseZayaToolCalls(tok, ids, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "f");
    CHECK(calls[0].arguments_json.find(long_value) != std::string::npos);
}

TEST_CASE("zaya encodes a marker the tokenizer lacks as text, not as failure",
          "[zaya][framing]")
{
    // The REAL checkpoint carries `<|im_start|>`, `<think>` and
    // `<zyphra_tool_call>` as added tokens but NOT `<tools>` / `</tools>`,
    // which are plain vocabulary text. A renderer that treats an absent marker
    // as an error returns false for every tools conversation, and the model
    // then receives the generic Hermes frame instead of its own: measured
    // 2026-12-11 on the real weights, where the tool round-trip degenerated
    // into a repetition loop. This fixture drops `<tools>` from the tokenizer
    // to keep that case covered without the checkpoint.
    // The shared fixture already omits `<tools>` / `</tools>`, because that is
    // what the real checkpoint looks like (those two markers are plain
    // vocabulary text there — measured: `arrow_tokenizer_lookup` returns -1 for
    // both on the converted tree).
    const std::filesystem::path pinned =
        std::filesystem::temp_directory_path() / "lsx_zaya_tool_nomarkers";
    std::filesystem::remove_all(pinned);
    std::filesystem::create_directories(pinned);
    const std::string stripped_path = std::string(TOKENIZER_TEST_DATA_DIR) +
                                      "/synthetic_zaya_tok_notools.json";
    TokenizerSpecialPolicy policy;
    policy.bos_id = -1;
    policy.pretokenizer = 9;
    const auto st = BuildTokenizerArrowFiles(stripped_path, pinned, policy);
    INFO(st.ToString());
    REQUIRE(st.ok());
    auto vf = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(vf.ok());
    REQUIRE(mf.ok());
    ArrowTokenizerDb tok;
    REQUIRE(load_tokenizer_metadata(*vf, *mf, tok).ok());
    // The dropped markers really are gone, and the structural ones remain.
    CHECK(arrow_tokenizer_lookup(tok, "<tools>", 7) < 0);
    CHECK(arrow_tokenizer_lookup(tok, "<zyphra_tool_call>", 18) >= 0);
    REQUIRE(lsxcommon::zaya::ZayaChatSentinelsPresent(tok));

    ChatConversation conv;
    conv.messages.push_back({"system", "Be terse.", "", {}});
    conv.messages.push_back({"user", "Weather in Lisbon?", "", {}});
    ToolSpec spec;
    spec.name = "get_weather";
    spec.parameters_json =
        R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
    conv.tools.push_back(spec);

    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::zaya::RenderZayaConversationIds(tok, conv, "", {}, ids));
    // The tools block is present in the decoded text even though its markers
    // were BPE-encoded, which is what the source's own encode does.
    std::vector<char> buf(ids.size() * 8 + 64);
    size_t cap = buf.size();
    REQUIRE(arrow_tokenizer_decode(tok, ids.data(), ids.size(), buf.data(),
                                   &cap) == 0);
    const std::string decoded(buf.data(), cap);
    // `<tools>` was BPE-encoded (it is NOT an added token here), so it survives
    // in the decoded text; the system frame's marker is a special token and is
    // dropped, leaving the role word.
    CHECK(decoded.find("<tools>") != std::string::npos);
    CHECK(decoded.find("get_weather") != std::string::npos);
    CHECK(decoded.find("system") != std::string::npos);
    CHECK(decoded.find("Be terse.") != std::string::npos);
}

TEST_CASE("zaya parses its native tool-call wire and round-trips it",
          "[zaya][framing]")
{
    const auto cases = LoadCases();
    const GoldenCase *calls_case = nullptr;
    for (const auto &c : cases)
        if (c.name == "assistant_reasoning_and_tool_calls") calls_case = &c;
    REQUIRE(calls_case != nullptr);

    // Parse the GENERATED turn, not the prompt: the tool preamble contains the
    // template's own example call, and a decode never sees the prompt again.
    auto assistant_turn = [](const std::string &text) {
        const std::string begin = "<|im_start|>assistant\n";
        const size_t at = text.find(begin);
        REQUIRE(at != std::string::npos);
        const size_t end = text.find("<|im_end|>", at);
        REQUIRE(end != std::string::npos);
        return text.substr(at, end + 10 - at);
    };
    std::vector<ToolCall> calls;
    REQUIRE(lsxcommon::zaya::ParseZayaToolCallText(
        assistant_turn(calls_case->text), calls));
    REQUIRE(calls.size() == 2);
    CHECK(calls[0].name == "get_weather");
    CHECK(calls[1].name == "noop");
    // The wire is untyped text: a multi-line value and a JSON object both come
    // back verbatim, which is what makes the re-render exact.
    CHECK(calls[0].arguments_json.find("Lisbon") != std::string::npos);
    CHECK(calls[0].arguments_json.find("{\\\"lang\\\": \\\"pt\\\"}") !=
          std::string::npos);
    CHECK(calls[1].arguments_json.find("line one\\nline two") !=
          std::string::npos);
    CHECK(calls[1].arguments_json.find("true") != std::string::npos);

    // Re-render the parsed calls: the assistant turn must be identical to the
    // golden's, so a parsed request can be continued without corrupting the
    // model's context.
    ChatConversation replay;
    ChatMessage assistant = calls_case->conv.messages[2];
    assistant.tool_calls = calls;
    replay.messages.push_back(assistant);
    std::string rendered;
    lsxcommon::zaya::ZayaRenderOptions opts;
    opts.add_generation_prompt = false;
    REQUIRE(lsxcommon::zaya::RenderZayaConversation(replay, "", opts, rendered));

    CHECK(assistant_turn(rendered) == assistant_turn(calls_case->text));

    // Malformed input is rejected rather than half-parsed.
    const std::string unterminated =
        "<zyphra_tool_call>\n<function=x>\n<parameter=a>\n1\n</parameter>\n";
    std::vector<ToolCall> none;
    REQUIRE(lsxcommon::zaya::ParseZayaToolCallText(unterminated, none));
    CHECK(none.empty());
    const std::string textual = "No call here, just prose.";
    REQUIRE(lsxcommon::zaya::ParseZayaToolCallText(textual, none));
    CHECK(none.empty());
}
