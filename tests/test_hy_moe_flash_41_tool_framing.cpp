// Hy4.1-flash native chat/tool codec (Model Ingestion Protocol step 4b): the
// 2026-12-26 chat_template.jinja keeps the Hunyuan frame but adds consecutive
// tool-response clustering (with call-id ordering), reasoning_mode only on the
// leading system turn, and empty think tags around assistant history. Host-only
// (label fast).
#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

#include "lsxcommon/hy_moe_flash_tool_format.h"

namespace {

constexpr const char *kStart = "<\xEF\xBD\x9Chy_start:opensource\xEF\xBD\x9C>";
constexpr const char *kMiddle = "<\xEF\xBD\x9Chy_middle:opensource\xEF\xBD\x9C>";
constexpr const char *kEnd = "<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>";
constexpr const char *kReasoningMode =
    "<\xEF\xBD\x9Creasoning_mode:opensource\xEF\xBD\x9C>";

size_t Count(const std::string &hay, const std::string &needle)
{
    size_t n = 0;
    for (size_t at = hay.find(needle); at != std::string::npos;
         at = hay.find(needle, at + needle.size()))
        ++n;
    return n;
}

} // namespace

TEST_CASE("hy4.1 tool framing: reasoning_mode rides only on the leading system",
          "[hy41][fast]")
{
    using lsxcommon::ChatMessage;
    using lsxcommon::ChatConversation;
    using lsxcommon::hy4::RenderHy4ConversationText;

    ChatConversation conv;
    conv.messages.push_back(ChatMessage{"system", "First.", "", {}});
    conv.messages.push_back(ChatMessage{"user", "Hi", "", {}});
    conv.messages.push_back(ChatMessage{"system", "Mid-conversation rule.", "", {}});
    const std::string text =
        RenderHy4ConversationText(conv, true, "no_think");
    // The template attaches tools/reasoning_mode to loop.first only.
    CHECK(Count(text, kReasoningMode) == 1);
    CHECK(text.find(std::string(kStart) + "system" + kMiddle + "First." +
                    kReasoningMode) != std::string::npos);
    CHECK(text.find(std::string(kStart) + "system" + kMiddle +
                    "Mid-conversation rule." + kEnd) != std::string::npos);
}

TEST_CASE("hy4.1 tool framing: consecutive tool responses merge and reorder",
          "[hy41][fast]")
{
    using lsxcommon::ChatMessage;
    using lsxcommon::ChatConversation;
    using lsxcommon::hy4::RenderHy4ConversationText;

    ChatConversation conv;
    conv.messages.push_back(ChatMessage{"user", "Weather?", "", {}});
    ChatMessage a;
    a.role = "assistant";
    a.tool_calls.push_back({"call_a", "get_a", R"({"city":"Paris"})"});
    a.tool_calls.push_back({"call_b", "get_b", R"({"city":"Paris"})"});
    conv.messages.push_back(a);
    // Out-of-order ids: the template reorders to follow the assistant calls.
    conv.messages.push_back(ChatMessage{"tool", "result_b", "call_b", {}});
    conv.messages.push_back(ChatMessage{"tool", "result_a", "call_a", {}});

    const std::string text =
        RenderHy4ConversationText(conv, true, "no_think");
    const std::string tool_turn = std::string(kStart) + "tool" + kMiddle;
    CHECK(Count(text, tool_turn) == 1);
    CHECK(Count(text, "<tool_response:opensource>") == 2);
    const size_t ra = text.find("result_a");
    const size_t rb = text.find("result_b");
    REQUIRE(ra != std::string::npos);
    REQUIRE(rb != std::string::npos);
    CHECK(ra < rb);
    CHECK(text.find(tool_turn) < ra);
    CHECK(text.find("</tool_response:opensource></tool_response:opensource>") ==
          std::string::npos);
}

TEST_CASE("hy4.1 tool framing: unmatched tool ids keep original order",
          "[hy41][fast]")
{
    using lsxcommon::ChatMessage;
    using lsxcommon::ChatConversation;
    using lsxcommon::hy4::RenderHy4ConversationText;

    ChatConversation conv;
    conv.messages.push_back(ChatMessage{"user", "Weather?", "", {}});
    ChatMessage a;
    a.role = "assistant";
    a.tool_calls.push_back({"call_a", "get_a", "{}"});
    conv.messages.push_back(a);
    conv.messages.push_back(ChatMessage{"tool", "first", "call_x", {}});
    conv.messages.push_back(ChatMessage{"tool", "second", "call_y", {}});
    const std::string text =
        RenderHy4ConversationText(conv, true, "no_think");
    CHECK(text.find("first") < text.find("second"));
    CHECK(Count(text, std::string(kStart) + "tool" + kMiddle) == 1);
    CHECK(Count(text, kReasoningMode) == 1);
}

TEST_CASE("hy4.1 tool framing: assistant history wraps empty think tags",
          "[hy41][fast]")
{
    using lsxcommon::ChatMessage;
    using lsxcommon::ChatConversation;
    using lsxcommon::hy4::RenderHy4ConversationText;

    ChatConversation conv;
    conv.messages.push_back(ChatMessage{"user", "2+2?", "", {}});
    // ChatMessage carries no reasoning field, so the template's reasoning_text
    // is empty and it always emits the empty think block before content_body.
    conv.messages.push_back(
        ChatMessage{"assistant", "<think:opensource>old</think:opensource>4",
                    "", {}});
    const std::string text = RenderHy4ConversationText(conv, false, "high");
    CHECK(text.find(std::string(kStart) + "assistant" + kMiddle +
                    "<think:opensource></think:opensource>"
                    "<think:opensource>old</think:opensource>4") !=
          std::string::npos);
}

// ── Tokenizer-backed round trip on a synthetic Hy4 tokenizer fixture ────────
#include <arrow/io/file.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/tokenizer.h>
#include <lsxcommon/tool_format.h>

#ifndef TOKENIZER_TEST_DATA_DIR
#define TOKENIZER_TEST_DATA_DIR "tests/data"
#endif

namespace {

struct Tok {
    std::shared_ptr<arrow::io::MemoryMappedFile> v, m;
    lsxcommon::ArrowTokenizerDb db;
};

bool BuildTok(Tok &out)
{
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "lsx_hy41_tok_framing";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.bos_id = -1;
    policy.pretokenizer = 11;
    policy.eos_id = 270;
    policy.pad_id = 272;
    auto st = lsxcommon::BuildTokenizerArrowFiles(
        std::string(TOKENIZER_TEST_DATA_DIR) + "/synthetic_hy4_tok.json", dir,
        policy);
    if (!st.ok()) return false;
    auto v = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    if (!v.ok() || !m.ok()) return false;
    out.v = *v;
    out.m = *m;
    return lsxcommon::load_tokenizer_metadata(out.v, out.m, out.db).ok();
}

} // namespace

TEST_CASE("hy4.1 tool framing: the synthetic tokenizer carries every sentinel",
          "[hy41][fast]")
{
    Tok t;
    REQUIRE(BuildTok(t));
    CHECK(t.db.tokenizer_kind == 13);
    CHECK(lsxcommon::hy4::Hy4ChatSentinelsPresent(t.db));
    for (const char *s : {"<｜hy_start:opensource｜>",
                          "<｜reasoning_mode:opensource｜>",
                          "<arg_value:opensource>"}) {
        CHECK(lsxcommon::arrow_tokenizer_lookup(t.db, s, std::strlen(s)) >= 0);
    }
}

TEST_CASE("hy4.1 tool framing: ParseToolCalls reports plain text as no call",
          "[hy41][fast]")
{
    // TOOL-TEST-03's second turn is the model ANSWERING after a tool result:
    // no tool call is the pass condition, so the parser must return true with
    // empty out_calls instead of "failed".
    Tok t;
    REQUIRE(BuildTok(t));
    std::vector<int32_t> text_ids;
    {
        std::vector<int32_t> buf(64, 0);
        size_t cap = buf.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            t.db, "The weather is sunny.", 21, buf.data(), &cap);
        REQUIRE(n > 0);
        text_ids.assign(buf.begin(), buf.begin() + n);
    }
    std::vector<lsxcommon::ToolCall> calls;
    calls.push_back(lsxcommon::ToolCall{"stale", "x", "{}"});
    const bool ok = lsxcommon::hy4::ParseHy4ToolCalls(t.db, text_ids, calls);
    CHECK(ok);
    CHECK(calls.empty());
}

TEST_CASE("hy4.1 tool framing: a rendered frame round-trips through the ids",
          "[hy41][fast]")
{
    Tok t;
    REQUIRE(BuildTok(t));
    lsxcommon::ChatConversation conv;
    conv.messages.push_back({"user", "Hello", "", {}});
    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::hy4::RenderHy4Conversation(t.db, conv, ids));
    REQUIRE(ids.size() >= 7);
    // The role markers are injected as their own vocab ids.
    CHECK(ids[0] == lsxcommon::arrow_tokenizer_lookup(
                       t.db, "<｜hy_start:opensource｜>",
                       std::strlen("<｜hy_start:opensource｜>")));
    std::string decoded(ids.size() * 16 + 64, '\0');
    size_t cap = decoded.size();
    REQUIRE(lsxcommon::arrow_tokenizer_decode(t.db, ids.data(), ids.size(),
                                              decoded.data(), &cap) == 0);
    decoded.resize(cap);
    CHECK(decoded.find("Hello") != std::string::npos);
}
