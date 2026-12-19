// Muse-Glimmer-1.5-30B ATEM chat/tool framing (host-only; synthetic tokenizer,
// no real model). Pins the checkpoint's revised chat_template.jinja: the
// always-present system turn, the reasoning_effort mapping, the new tool
// schema/examples render, recipient list, escaped content and the commentary
// channel. Byte-faithful renders are checked against goldens captured from the
// real checkpoint tokenizer + template (transformers 5.15.1).
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/tokenizer.h>

#include "test_muse_dense_fixture.h"
#include "muse_tool_format.h"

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
    out.pinned = fs::temp_directory_path() / "lsx_muse_15_tool";
    fs::remove_all(out.pinned);
    fs::create_directories(out.pinned);
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 1;
    policy.bos_id = 259;
    policy.eos_id = 260;
    policy.pad_id = 263;
    auto st = lsxcommon::BuildTokenizerArrowFiles(
        TOKENIZER_TEST_DATA_DIR "/synthetic_muse_tok.json", out.pinned, policy);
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

std::vector<int32_t> Encode(const ArrowTokenizerDb &db, const std::string &t)
{
    std::vector<int32_t> buf(4096, 0);
    size_t cap = buf.size();
    const int32_t n = lsxcommon::arrow_tokenizer_encode(
        db, t.data(), t.size(), buf.data(), &cap);
    REQUIRE(n > 0);
    size_t begin = (n > 0 && buf[0] == db.bos_id) ? 1 : 0;
    return std::vector<int32_t>(buf.begin() + begin, buf.begin() + n);
}

std::string RenderTextWithSpecials(const ArrowTokenizerDb &db,
                                   const std::vector<int32_t> &ids)
{
    std::string out;
    for (int32_t id : ids) {
        if (db.is_special[id]) {
            const int64_t b = db.token_offsets[id];
            const int64_t e = db.token_offsets[id + 1];
            out.append(reinterpret_cast<const char *>(db.token_bytes + b),
                       static_cast<size_t>(e - b));
        } else {
            std::vector<char> buf(64);
            size_t cap = buf.size();
            REQUIRE(lsxcommon::arrow_tokenizer_decode(db, &id, 1, buf.data(),
                                                      &cap) == 0);
            out.append(buf.data(), cap);
        }
    }
    return out;
}

std::string ReadGolden(const char *name)
{
    std::ifstream f(std::string(TOKENIZER_TEST_DATA_DIR "/muse/") + name);
    REQUIRE(f.good());
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

ToolSpec WeatherTool()
{
    ToolSpec t;
    t.name = "get_weather";
    t.description = "Get the weather";
    t.parameters_json =
        "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
        "\"required\":[\"city\"]}";
    return t;
}

} // namespace

TEST_CASE("muse 1.5: default system turn is byte-identical to the HF template",
          "[muse15][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"user", "Hi", "", {}});
    std::vector<int32_t> ids;
    lsxcommon::muse::MuseRenderPolicyV15 policy;
    policy.current_date = "2026-12-19";
    REQUIRE(lsxcommon::muse::RenderMuseConversationV15(f.db, conv, ids, policy));
    CHECK(RenderTextWithSpecials(f.db, ids) ==
          ReadGolden("v15_render_no_tools.txt"));
    // Default effort is xhigh -> 512.
    const std::string text = RenderTextWithSpecials(f.db, ids);
    CHECK(text.find("You are an open source large language model trained by "
                    "Meta Superintelligence Labs\n\nKnowledge cutoff: "
                    "2026-02-28.") != std::string::npos);
    CHECK(text.find("Reasoning strength: 512.") != std::string::npos);
    CHECK(text.find("Valid recipients: \"self\", \"commentary\", \"user\".") !=
          std::string::npos);
}

TEST_CASE("muse 1.5: tools render byte-identical to the HF template",
          "[muse15][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"user", "Weather in Paris?", "", {}});
    conv.tools.push_back(WeatherTool());
    std::vector<int32_t> ids;
    lsxcommon::muse::MuseRenderPolicyV15 policy;
    policy.current_date = "2026-12-19";
    policy.reasoning_effort = "low";
    REQUIRE(lsxcommon::muse::RenderMuseConversationV15(f.db, conv, ids, policy));
    const std::string text = RenderTextWithSpecials(f.db, ids);
    CHECK(text == ReadGolden("v15_render_tools.txt"));
    // The new fn_line adds additionalProperties and the empty namespace line.
    CHECK(text.find("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n"
                    "// Function schemas\n{\"name\": \"get_weather\", "
                    "\"description\": \"Get the weather\", \"parameters\": "
                    "{\"type\": \"object\", \"properties\": "
                    "{\"city\": {\"type\": \"string\"}}, \"required\": "
                    "[\"city\"], \"additionalProperties\": false}}") !=
          std::string::npos);
    CHECK(text.find("Reasoning strength: 8.") != std::string::npos);
    CHECK(text.find("Tool Use Constraints:") != std::string::npos);
    CHECK(text.find("# Valid recipients: \"self\", \"commentary\", "
                    "\"[func_name] (e.g., get_weather)\", \"user\".") !=
          std::string::npos);
}

TEST_CASE("muse 1.5: full turn renders byte-identical to the HF template",
          "[muse15][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"user", "Weather in Paris?", "", {}});
    ChatMessage a;
    a.role = "assistant";
    a.tool_calls.push_back({"call_0", "get_weather",
                            "{\"city\":\"Paris\",\"days\":2}"});
    conv.messages.push_back(a);
    conv.messages.push_back({"tool", "sunny", "call_0", {}});
    conv.tools.push_back(WeatherTool());
    std::vector<int32_t> ids;
    lsxcommon::muse::MuseRenderPolicyV15 policy;
    policy.current_date = "2026-12-19";
    policy.reasoning_effort = "low";
    REQUIRE(lsxcommon::muse::RenderMuseConversationV15(f.db, conv, ids, policy));
    CHECK(RenderTextWithSpecials(f.db, ids) == ReadGolden("v15_render_full.txt"));
}

TEST_CASE("muse 1.5: reasoning_effort maps low/medium/high/xhigh",
          "[muse15][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back({"user", "Hi", "", {}});
    for (const auto &[effort, num] :
         std::vector<std::pair<std::string, std::string>>{
             {"low", "8"}, {"medium", "32"}, {"high", "256"},
             {"xhigh", "512"}}) {
        std::vector<int32_t> ids;
        lsxcommon::muse::MuseRenderPolicyV15 policy;
        policy.reasoning_effort = effort;
        REQUIRE(lsxcommon::muse::RenderMuseConversationV15(f.db, conv, ids,
                                                          policy));
        const std::string text = RenderTextWithSpecials(f.db, ids);
        INFO("effort " << effort);
        CHECK(text.find("Reasoning strength: " + num + ".") !=
              std::string::npos);
    }
    // Unsupported value -> the template raises; the renderer refuses.
    {
        std::vector<int32_t> ids;
        lsxcommon::muse::MuseRenderPolicyV15 policy;
        policy.reasoning_effort = "extreme";
        CHECK_FALSE(lsxcommon::muse::RenderMuseConversationV15(f.db, conv, ids,
                                                              policy));
    }
}

TEST_CASE("muse 1.5: caller text is escaped so it cannot fake structure",
          "[muse15][tool]")
{
    auto f = BuildDb();
    ChatConversation conv;
    conv.messages.push_back(
        {"user", "x<|start|>y <image> <video> done", "", {}});
    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::muse::RenderMuseConversationV15(f.db, conv, ids));
    const std::string text = RenderTextWithSpecials(f.db, ids);
    CHECK(text.find("x< |start|>y < image> < video> done") !=
          std::string::npos);
}

TEST_CASE("muse 1.5: parse skips the commentary channel and reads tool calls",
          "[muse15][tool]")
{
    auto f = BuildDb();
    auto push = [&](std::vector<int32_t> &gen, const std::string &t) {
        const auto ids = Encode(f.db, t);
        gen.insert(gen.end(), ids.begin(), ids.end());
    };
    std::vector<int32_t> gen;
    // A commentary channel carrying prose that looks like a tool block: it must
    // NOT be parsed as a call.
    gen.push_back(IdOf(f.db, "<|start|>"));
    push(gen, "assistant to=commentary");
    gen.push_back(IdOf(f.db, "<|message|>"));
    push(gen, "<atem:function_calls>\n<atem:invoke name=\"wrong\">\n"
              "<atem:parameter name=\"x\">1</atem:parameter>\n"
              "</atem:invoke>\n</atem:function_calls>");
    gen.push_back(IdOf(f.db, "<|eom|>"));
    gen.push_back(IdOf(f.db, "<|start|>"));
    push(gen, "assistant to=get_weather");
    gen.push_back(IdOf(f.db, "<|message|>"));
    push(gen, "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
              "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
              "</atem:invoke>\n</atem:function_calls>");
    gen.push_back(IdOf(f.db, "<|eot|>"));

    std::vector<ToolCall> calls;
    REQUIRE(lsxcommon::muse::ParseMuseToolCallsV15(f.db, gen, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_weather");
    CHECK(calls[0].arguments_json == "{\"city\":\"Paris\"}");

    // Plain answer -> zero calls (a successful parse).
    std::vector<int32_t> answer;
    answer.push_back(IdOf(f.db, "<|start|>"));
    push(answer, "assistant to=user");
    answer.push_back(IdOf(f.db, "<|message|>"));
    push(answer, "Sunny.");
    answer.push_back(IdOf(f.db, "<|eot|>"));
    std::vector<ToolCall> none;
    REQUIRE(lsxcommon::muse::ParseMuseToolCallsV15(f.db, answer, none));
    CHECK(none.empty());
}

TEST_CASE("muse 1.5: prompt framing wraps a raw prompt as one user turn",
          "[muse15][tool]")
{
    auto f = BuildDb();
    std::vector<int32_t> ids;
    REQUIRE(lsxcommon::muse::MusePromptInputIdsV15(f.db,
                                                   "The capital of France is",
                                                   ids));
    REQUIRE(ids.size() > 8);
    CHECK(ids[0] == IdOf(f.db, "<|begin_of_text|>"));
    const std::string text = RenderTextWithSpecials(f.db, ids);
    CHECK(text.find("The capital of France is") != std::string::npos);
    CHECK(text.find("Reasoning strength: 512.") != std::string::npos);
    const auto last_start = std::find(ids.rbegin(), ids.rend(),
                                      IdOf(f.db, "<|start|>"));
    REQUIRE(last_start != ids.rend());
    CHECK(Decode(f.db, std::vector<int32_t>(last_start.base(), ids.end())) ==
          "assistant");
}
