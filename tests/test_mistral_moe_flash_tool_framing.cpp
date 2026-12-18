// Mistral 5 Flash (tekken v15) native tool framing + token-bridge round-trip
// (host-only, Model Ingestion Protocol step 4b). The frame is mistral-common
// 1.13.0 InstructTokenizerV15: <s>, [AVAILABLE_TOOLS]<python json>[/
// AVAILABLE_TOOLS], an always-present [MODEL_SETTINGS]{"reasoning_effort":
// "high"}[/MODEL_SETTINGS], [INST]...[/INST], [TOOL_CALLS]name[ARGS]{"k": v}
// and [TOOL_RESULTS]content[/TOOL_RESULTS] (no call id, direct content).
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/mistral_moe_tool_format.h"

#include "mistral_moe_flash_model.h"

#include <lsxcommon/converter.h>
#include <lsxcommon/tokenizer.h>

#include <arrow/io/file.h>

#include <filesystem>
#include <string>
#include <vector>

#ifndef LSX_LARGE4_TOK_FIXTURE
#define LSX_LARGE4_TOK_FIXTURE "tests/data/synthetic_mistral_large4_tok.json"
#endif

using lsxcommon::ChatConversation;
using lsxcommon::ChatMessage;
using lsxcommon::ToolCall;
using lsxcommon::ToolSpec;
namespace tf = lsxcommon::mistral_moe::tool_format;

namespace {
tf::RenderOptions V15(const char *effort = "high")
{
    tf::RenderOptions o;
    o.format = tf::MistralFormat::kMistral5;
    o.reasoning_effort = effort;
    return o;
}
} // namespace

TEST_CASE("Mistral 5 RenderText matches mistral-common v15 transcripts",
          "[mistral_flash][tool]")
{
    {
        ChatConversation conv;
        conv.messages.push_back({"user", "Hello?", "", {}});
        conv.messages.push_back({"assistant", "Hi there", "", {}});
        conv.messages.push_back({"user", "Weather?", "", {}});
        std::string text;
        REQUIRE(tf::RenderText(conv, text, true, V15()));
        CHECK(text ==
              "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}"
              "[/MODEL_SETTINGS][INST]Hello?[/INST]Hi there</s>"
              "[INST]Weather?[/INST]");
    }
    {
        // reasoning_effort values are validated against the v15 builder enum.
        ChatConversation conv;
        conv.messages.push_back({"user", "Hi", "", {}});
        std::string text;
        REQUIRE(tf::RenderText(conv, text, true, V15("low")));
        CHECK(text.find("\"reasoning_effort\": \"low\"") != std::string::npos);
        CHECK_FALSE(tf::RenderText(conv, text, true, V15("medium")));
    }
    {
        ChatConversation conv;
        conv.messages.push_back({"system", "You are helpful.", "", {}});
        ToolSpec t;
        t.name = "get_weather";
        t.description = "Get the weather";
        t.parameters_json =
            "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
            "\"required\":[\"city\"]}";
        conv.tools.push_back(t);
        conv.messages.push_back({"user", "Weather?", "", {}});
        ChatMessage a;
        a.role = "assistant";
        a.tool_calls.push_back({"abcdefghi", "get_weather", "{\"city\":\"Paris\"}"});
        conv.messages.push_back(a);
        ChatMessage tm;
        tm.role = "tool";
        tm.content = "Sunny";
        tm.tool_call_id = "abcdefghi";
        conv.messages.push_back(tm);
        conv.messages.push_back({"user", "Thanks", "", {}});

        std::string text;
        REQUIRE(tf::RenderText(conv, text, true, V15()));
        CHECK(text ==
              "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
              "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": "
              "{\"name\": \"get_weather\", \"description\": \"Get the weather\", "
              "\"parameters\": {\"type\": \"object\", \"properties\": "
              "{\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/"
              "AVAILABLE_TOOLS]"
              "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}"
              "[/MODEL_SETTINGS][INST]Weather?[/INST]"
              "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
              "[TOOL_RESULTS]Sunny[/TOOL_RESULTS][INST]Thanks[/INST]");
    }
}

TEST_CASE("Mistral 5 token bridge injects markers and parses tool calls",
          "[mistral_flash][tool]")
{
    const std::filesystem::path tok_path = LSX_LARGE4_TOK_FIXTURE;
    if (!std::filesystem::exists(tok_path)) SKIP("synthetic tokenizer absent");
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "lsx_flash_tool_tok";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 10;
    policy.bos_id = 1;
    policy.eos_id = 2;
    policy.pad_id = 11;
    auto st = lsxcommon::BuildTokenizerArrowFiles(tok_path.string(), dir,
                                                  policy);
    INFO(st.ToString());
    REQUIRE(st.ok());
    auto vf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(vf.ok());
    REQUIRE(mf.ok());
    lsxcommon::ArrowTokenizerDb db;
    auto meta = lsxcommon::load_tokenizer_metadata(*vf, *mf, db);
    INFO(meta.ToString());
    REQUIRE(meta.ok());
    REQUIRE(tf::SentinelsPresent(db));

    ChatConversation conv;
    ToolSpec tool;
    tool.name = "get_weather";
    tool.description = "Get the weather";
    tool.parameters_json = "{\"type\":\"object\"}";
    conv.tools.push_back(tool);
    conv.messages.push_back({"user", "Weather?", "", {}});
    std::vector<int32_t> ids;
    REQUIRE(tf::Render(db, conv, ids, true, V15("max")));
    REQUIRE(!ids.empty());
    CHECK(ids[0] == 1);  // <s>
    CHECK(ids[1] == 5);  // [AVAILABLE_TOOLS]
    CHECK(std::find(ids.begin(), ids.end(), 3) != ids.end());  // [INST]
    CHECK(std::find(ids.begin(), ids.end(), 36) != ids.end());  // settings
    CHECK(std::find(ids.begin(), ids.end(), 37) != ids.end());

    // Parse a native tool call from generated tokens (never the full prompt:
    // its instructions embed an example call the parser would match).
    ChatConversation call;
    ChatMessage a;
    a.role = "assistant";
    a.tool_calls.push_back({"", "get_weather", "{\"city\":\"Paris\"}"});
    call.messages.push_back(a);
    std::vector<int32_t> call_ids;
    REQUIRE(tf::Render(db, call, call_ids, false, V15()));
    std::vector<ToolCall> parsed;
    REQUIRE(tf::Parse(db, call_ids, parsed));
    REQUIRE(parsed.size() == 1);
    CHECK(parsed[0].name == "get_weather");
    // The rendered history uses Python json.dumps spacing; parsing preserves it.
    CHECK(parsed[0].arguments_json == "{\"city\": \"Paris\"}");

    // Native text parser (multiple parallel calls).
    const auto multi = tf::ParseToolCallText(
        "x[TOOL_CALLS]a[ARGS]{\"q\": 1}[TOOL_CALLS]b[ARGS]{}");
    REQUIRE(multi.size() == 2);
    CHECK(multi[0].name == "a");
    CHECK(multi[0].arguments_json == "{\"q\": 1}");
    CHECK(multi[1].name == "b");
}

// The model class itself must route its conversation/tool virtuals through the
// shared tekken-v15 codec (stage 4b): the API is exercised without loading
// weights, so a model that left the generic Hermes default fails here.
TEST_CASE("Mistral 5 Flash model overrides use the native v15 codec",
          "[mistral_flash][tool]")
{
    const std::filesystem::path tok_path = LSX_LARGE4_TOK_FIXTURE;
    if (!std::filesystem::exists(tok_path)) SKIP("synthetic tokenizer absent");
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "lsx_flash_tool_model_tok";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 10;
    policy.bos_id = 1;
    policy.eos_id = 2;
    policy.pad_id = 11;
    REQUIRE(lsxcommon::BuildTokenizerArrowFiles(tok_path.string(), dir, policy)
                .ok());
    auto vf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(vf.ok());
    REQUIRE(mf.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*vf, *mf, db).ok());

    lsxcommon::ModelInitConfig cfg;
    cfg.model_type = "mistral-5-flash-422b";
    lsxcommon::Mistral5FlashMoeModel model(cfg);

    ChatConversation conv;
    ToolSpec tool;
    tool.name = "get_weather";
    tool.description = "Get the weather";
    tool.parameters_json = "{\"type\":\"object\"}";
    conv.tools.push_back(tool);
    conv.messages.push_back({"user", "Weather?", "", {}});
    std::vector<int32_t> ids;
    REQUIRE(model.BuildConversationInputIds(db, conv, ids));
    std::vector<int32_t> want;
    REQUIRE(tf::Render(db, conv, want, true, V15()));
    CHECK(ids == want);
    CHECK(ids[0] == 1);
    CHECK(std::find(ids.begin(), ids.end(), 3) != ids.end());

    ChatConversation call;
    ChatMessage a;
    a.role = "assistant";
    a.tool_calls.push_back({"", "get_weather", "{\"city\":\"Paris\"}"});
    call.messages.push_back(a);
    std::vector<int32_t> call_ids;
    REQUIRE(tf::Render(db, call, call_ids, false, V15()));
    std::vector<ToolCall> parsed;
    REQUIRE(model.ParseToolCalls(db, call_ids, parsed));
    REQUIRE(parsed.size() == 1);
    CHECK(parsed[0].name == "get_weather");
}
