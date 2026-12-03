// Amazon-FMR/Ergo stage 4b: the tool-calling bridge. Renders the checkpoint's
// `Label<ctrl0>body<ctrl100>` turn format with `<ctrl3>{json}<ctrl4>` tool
// calls, and parses calls back out of the generated token IDS (the control
// markers are `special: true`, so they never survive `arrow_tokenizer_decode`).
//
// Host-only, label `fast`: the vocabulary is the synthetic fixture in
// tests/data/synthetic_ergo_tok.json, which carries the REAL tokenizer's shape
// (raw-text pieces with U+2581 word markers, 256 <0xXX> byte-fallback pieces,
// every control marker as a special added token), so the test needs no
// checkpoint.
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/ergo_tool_format.h>
#include <lsxcommon/tokenizer.h>

namespace fs = std::filesystem;

using lsxcommon::ArrowTokenizerDb;
using lsxcommon::ChatConversation;
using lsxcommon::ChatMessage;
using lsxcommon::ToolCall;
using lsxcommon::ToolSpec;

namespace {

struct DbFiles {
    fs::path pinned;
    ArrowTokenizerDb db;
};

DbFiles BuildDb()
{
    DbFiles out;
    out.pinned = fs::temp_directory_path() / "lsx_ergo_tool";
    fs::remove_all(out.pinned);
    fs::create_directories(out.pinned);
    // pretokenizer = 9 is the raw-text BPE bridge (kind 11) the Ergo converter
    // uses: vocabulary and merges verbatim, byte fallback, no dummy prefix.
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 9;
    policy.bos_id = -1;  // add_bos_token = false in the checkpoint
    auto st = lsxcommon::BuildTokenizerArrowFiles(
        TOKENIZER_TEST_DATA_DIR "/synthetic_ergo_tok.json", out.pinned, policy);
    if (!st.ok()) WARN(st.ToString());
    REQUIRE(st.ok());
    auto v = arrow::io::MemoryMappedFile::Open(
        (out.pinned / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    auto m = arrow::io::MemoryMappedFile::Open(
        (out.pinned / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(m.ok());
    REQUIRE(lsxcommon::load_tokenizer_metadata(*v, *m, out.db).ok());
    return out;
}

int32_t IdOf(const ArrowTokenizerDb &db, const char *text)
{
    return lsxcommon::arrow_tokenizer_lookup(db, text, std::strlen(text));
}

std::string Decode(const ArrowTokenizerDb &db, const std::vector<int32_t> &ids)
{
    std::vector<char> buf(ids.size() * 16 + 64);
    size_t cap = buf.size();
    REQUIRE(lsxcommon::arrow_tokenizer_decode(db, ids.data(), ids.size(),
                                              buf.data(), &cap) == 0);
    return std::string(buf.data(), cap);
}

void EncodeInto(const ArrowTokenizerDb &db, const std::string &text,
                std::vector<int32_t> &ids)
{
    std::vector<int32_t> buf(text.size() * 8 + 64, 0);
    size_t cap = buf.size();
    const int32_t n =
        lsxcommon::arrow_tokenizer_encode(db, text.data(), text.size(),
                                          buf.data(), &cap);
    REQUIRE(n >= 0);
    ids.insert(ids.end(), buf.begin(), buf.begin() + n);
}

}  // namespace

TEST_CASE("Ergo chat markers resolve in the vocabulary", "[ergo][tool]")
{
    auto f = BuildDb();
    for (const char *m : {"<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>",
                          "<ctrl100>"})
        CHECK(IdOf(f.db, m) >= 0);
    CHECK(lsxcommon::ergo::ErgoChatMarkersPresent(f.db));
    // The turn labels are plain text, not markers: they must be BPE-encodable.
    std::vector<int32_t> ids;
    EncodeInto(f.db, "Assistant", ids);
    CHECK_FALSE(ids.empty());
    // No auto-BOS: the first id must not be <bos>.
    CHECK(ids[0] != IdOf(f.db, "<bos>"));
}

TEST_CASE("Ergo conversation frames the generation prompt", "[ergo][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"user", "Hello", "", {}});
    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::ergo::RenderErgoConversation(f.db, conv, ids));
    REQUIRE(ids.size() > 4);

    // The default system turn is injected when the caller supplies none, and
    // the turn labels are spelled out as text.
    const std::string text = Decode(f.db, ids);
    CHECK(text.find("You are Ergo, a model built by Amazon.") != std::string::npos);
    CHECK(text.find("System") != std::string::npos);
    CHECK(text.find("User") != std::string::npos);
    CHECK(text.find("Hello") != std::string::npos);

    // Structural markers live in the ID stream: a system turn, a user turn and
    // the generation prompt "\nAssistant<ctrl0><ctrl1>".
    const int id_ctrl0 = IdOf(f.db, "<ctrl0>");
    const int id_ctrl1 = IdOf(f.db, "<ctrl1>");
    const int id_ctrl100 = IdOf(f.db, "<ctrl100>");
    CHECK(std::count(ids.begin(), ids.end(), id_ctrl0) == 3);
    CHECK(std::count(ids.begin(), ids.end(), id_ctrl100) == 2);
    CHECK(ids.back() == id_ctrl1);
    CHECK(ids[ids.size() - 2] == id_ctrl0);
    CHECK(std::count(ids.begin(), ids.end(), IdOf(f.db, "<bos>")) == 0);
}

TEST_CASE("Ergo conversation renders an assistant turn with reasoning and calls",
          "[ergo][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"system", "Be terse.", "", {}});
    conv.messages.push_back({"user", "Weather in Paris?", "", {}});
    ChatMessage a;
    a.role = "assistant";
    a.content = "On it.";
    a.tool_calls.push_back({"call_0", "weather", "{\"city\":\"Paris\"}"});
    conv.messages.push_back(a);
    conv.messages.push_back({"tool", "sunny", "call_0", {}});

    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::ergo::RenderErgoConversation(f.db, conv, ids));
    const std::string text = Decode(f.db, ids);
    CHECK(text.find("Be terse.") != std::string::npos);
    CHECK(text.find("On it.") != std::string::npos);
    // The tool result is its own CodeExecutor turn.
    CHECK(text.find("CodeExecutor") != std::string::npos);
    CHECK(text.find("sunny") != std::string::npos);
    // Reasoning open+close bracket every assistant turn, even an empty one.
    CHECK(std::count(ids.begin(), ids.end(), IdOf(f.db, "<ctrl1>")) >= 2);
    CHECK(std::count(ids.begin(), ids.end(), IdOf(f.db, "<ctrl2>")) >= 1);
    // The call body is JSON between <ctrl3> and <ctrl4>.
    const int id3 = IdOf(f.db, "<ctrl3>");
    const int id4 = IdOf(f.db, "<ctrl4>");
    CHECK(std::count(ids.begin(), ids.end(), id3) == 1);
    CHECK(std::count(ids.begin(), ids.end(), id4) == 1);
    const auto p3 = std::find(ids.begin(), ids.end(), id3);
    const auto p4 = std::find(ids.begin(), ids.end(), id4);
    REQUIRE(p3 != ids.end());
    REQUIRE(p4 != ids.end());
    CHECK(p3 < p4);
    std::vector<int32_t> body(p3 + 1, p4);
    CHECK(Decode(f.db, body) == "{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}");
}

TEST_CASE("Ergo conversation appends the tool definitions to the system turn",
          "[ergo][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"user", "Hi", "", {}});
    ToolSpec t;
    t.name = "weather";
    t.description = "Get the weather";
    t.parameters_json = "{\"type\":\"object\",\"properties\":{}}";
    conv.tools.push_back(t);
    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::ergo::RenderErgoConversation(f.db, conv, ids));
    const std::string text = Decode(f.db, ids);
    CHECK(text.find("\nThe tool definition is:\n\n```json\n") != std::string::npos);
    {
        // The template's tojson shape: compact separators and the schema
        // preserved verbatim.
        const std::string def =
            "{\"type\":\"function\",\"function\":{\"name\":\"weather\","
            "\"description\":\"Get the weather\",\"parameters\":"
            "{\"type\":\"object\",\"properties\":{}}}}";
        INFO("rendered: " << text);
        CHECK(text.find(def) != std::string::npos);
    }
    CHECK(text.find("```") != std::string::npos);
    // The definitions belong to the injected System turn, i.e. before "User".
    const auto def = text.find("The tool definition is:");
    const auto user = text.find("Hi");
    REQUIRE(def != std::string::npos);
    REQUIRE(user != std::string::npos);
    CHECK(def < user);
}

TEST_CASE("Ergo tool call renders and parses back through the id stream",
          "[ergo][tool]")
{
    auto f = BuildDb();
    ToolCall in;
    in.name = "weather";
    in.arguments_json = "{\"city\":\"Paris\",\"days\":2}";
    const std::string rendered = lsxcommon::ergo::RenderErgoToolCallText(in);
    CHECK(rendered.rfind("<ctrl3>", 0) == 0);
    CHECK(rendered.size() > std::strlen("<ctrl4>"));
    CHECK(rendered.compare(rendered.size() - std::strlen("<ctrl4>"),
                           std::strlen("<ctrl4>"), "<ctrl4>") == 0);
    // The text form round-trips on its own.
    const auto direct = lsxcommon::ergo::ParseErgoToolCallText(rendered);
    REQUIRE(direct.size() == 1);
    CHECK(direct[0].name == "weather");
    CHECK(direct[0].arguments_json == "{\"city\":\"Paris\",\"days\":2}");

    // ... and so does the id form, which is what a served model produces: the
    // markers are ids and only the JSON span is decoded.
    std::vector<int32_t> gen;
    EncodeInto(f.db, "Calling. ", gen);
    gen.push_back(IdOf(f.db, "<ctrl3>"));
    EncodeInto(f.db, "{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}",
               gen);
    gen.push_back(IdOf(f.db, "<ctrl4>"));
    std::vector<ToolCall> calls;
    REQUIRE(lsxcommon::ergo::ParseErgoToolCalls(f.db, gen, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "weather");
    CHECK(calls[0].arguments_json == "{\"city\":\"Paris\"}");
}

TEST_CASE("Ergo parse handles two calls and ignores the reasoning text",
          "[ergo][tool]")
{
    auto f = BuildDb();
    std::vector<int32_t> gen;
    gen.push_back(IdOf(f.db, "<ctrl1>"));
    EncodeInto(f.db, "Thinking about the weather. ", gen);
    gen.push_back(IdOf(f.db, "<ctrl2>"));
    for (const char *body : {"{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}",
                             "{\"name\":\"time\",\"arguments\":{}}"}) {
        gen.push_back(IdOf(f.db, "<ctrl3>"));
        EncodeInto(f.db, body, gen);
        gen.push_back(IdOf(f.db, "<ctrl4>"));
    }
    std::vector<ToolCall> calls;
    REQUIRE(lsxcommon::ergo::ParseErgoToolCalls(f.db, gen, calls));
    REQUIRE(calls.size() == 2);
    CHECK(calls[0].name == "weather");
    CHECK(calls[0].arguments_json == "{\"city\":\"Paris\"}");
    CHECK(calls[1].name == "time");
    CHECK(calls[1].arguments_json == "{}");
    CHECK(calls[0].id != calls[1].id);
}

TEST_CASE("Ergo render refuses an unsupported role", "[ergo][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"narrator", "once upon a time", "", {}});
    std::vector<int32_t> ids;
    CHECK_FALSE(lsxcommon::ergo::RenderErgoConversation(f.db, conv, ids));
    CHECK(ids.empty());
}
