// TDD — GigaChat3.5-Omni tool bridge (Model Ingestion Protocol stage 4b).
//
// The Omni checkpoint speaks the SAME chatml-v5 / GCML wire format as its
// Reasoning sibling — the template diff between the two is multimodal plumbing
// (`<|file|>` parts, a Jinja dialect change in tool-schema rendering), not the
// tool grammar. What IS different is the tokenizer: `<think>` (128014) and
// `</think>` (128015) are `special: true` here, while the sibling leaves them
// non-special.
//
// That matters in exactly one place. `arrow_tokenizer_decode` does not emit
// special ids, so a marker the model emits as a special id never reaches the
// parser as text. `AppendGigaChatIds` resolves the markers through
// `arrow_tokenizer_lookup`, which must find them in BOTH regimes — if it does not,
// the renderer falls back to an unframed prompt and tool calling quietly stops
// working. Both directions are pinned here.
#include <catch2/catch_test_macros.hpp>

#include "test_gigachat_moe_fixture.h"

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/gigachat_moe_omni_model.h"
#include "lsxcommon/gigachat_tool_format.h"
#include "lsxcommon/tokenizer.h"

#include <arrow/io/file.h>

#include <algorithm>
#include <string>
#include <vector>

using namespace lsxcommon;

namespace {

struct TokFixture {
    ArrowTokenizerDb db;
};

// A synthetic tokenizer carrying the omni checkpoint's special ids.
TokFixture MakeTokenizer()
{
    TokFixture out;
    const auto dir = gigachattest::MakeTempDir("gc_omni_tok");
    const auto pinned = dir / "pinned";
    gigachattest::WriteTokenizerArrows(pinned, /*omni_markers=*/true);
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    REQUIRE(load_tokenizer_metadata(*v, *m, out.db).ok());
    return out;
}

ChatConversation WeatherConversation()
{
    ChatConversation conv;
    conv.messages.push_back({"system", "You are a helpful assistant.", {}, {}});
    conv.messages.push_back({"user", "What is the weather in Paris?", {}, {}});
    ToolSpec tool;
    tool.name = "get_weather";
    tool.description = "Get the current weather for a city";
    tool.parameters_json =
        R"({"type":"object","properties":{"city":{"type":"string"}},)"
        R"("required":["city"]})";
    conv.tools.push_back(tool);
    return conv;
}

ModelInitConfig OmniCfg()
{
    ModelInitConfig cfg;
    cfg.model_type = GigaChat35OmniModel::kType;
    cfg.synthetic = true;
    return cfg;
}

} // namespace

TEST_CASE("omni framing renders the chatml-v5 GCML frame", "[gigachat][model]")
{
    const auto fx = MakeTokenizer();
    const auto &tok = fx.db;
    // The markers must be resolvable even though this checkpoint declares them
    // special: a lookup miss silently degrades the frame to a raw encoding.
    REQUIRE(arrow_tokenizer_lookup(tok, "<think>", 7) == 128014);
    REQUIRE(arrow_tokenizer_lookup(tok, "</think>", 8) == 128015);

    GigaChat35OmniModel model(OmniCfg());
    std::vector<int32_t> ids;
    REQUIRE(model.BuildConversationInputIds(tok, WeatherConversation(), ids));
    REQUIRE(ids.size() > 8);

    // Exactly one BOS, at the front (a second BOS is the classic double-prefix).
    CHECK(ids.front() == 1);
    CHECK(std::count(ids.begin(), ids.end(), 1) == 1);
    // It IS the chatml-v5 frame and not the raw-encoding fallback: the role and
    // message separators are there, the assistant turn is left open mid-`<think>`
    // (the codec's generation prompt), and the sequence differs from what an
    // unframed prompt of the same words would encode to.
    CHECK(std::find(ids.begin(), ids.end(), 128000) != ids.end());
    CHECK(std::find(ids.begin(), ids.end(), 128001) != ids.end());
    CHECK(ids.back() == 128014);

    std::vector<int32_t> raw;
    REQUIRE(model.BuildPromptInputIds(tok, "What is the weather in Paris?", raw));
    CHECK(ids != raw);

    // The tool DEFINITIONS reach the frame as text, i.e. the tool section is
    // rendered rather than dropped.
    std::string rendered;
    REQUIRE(RenderGigaChatConversation(WeatherConversation(), rendered));
    CHECK(rendered.find("namespace functions") != std::string::npos);
    CHECK(rendered.find("get_weather") != std::string::npos);
}

TEST_CASE("omni parser reads a GCML call out of generated ids",
          "[gigachat][model]")
{
    const auto fx = MakeTokenizer();
    const auto &db = fx.db;

    // `｜GCML｜<|function_call|>{"name": ..., "arguments": ...}` wrapped in the
    // think markers a reasoning model emits around them.
    const std::string call =
        "\xEF\xBD\x9CGCML\xEF\xBD\x9C"
        "<|function_call|>{\"name\": \"get_weather\", "
        "\"arguments\": {\"city\": \"Paris\"}}";
    std::vector<int32_t> ids{128014};
    REQUIRE(AppendGigaChatIds(db, call, ids));
    ids.push_back(128015);

    GigaChat35OmniModel model(OmniCfg());
    std::vector<ToolCall> calls;
    REQUIRE(model.ParseToolCalls(db, ids, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_weather");
    CHECK(calls[0].arguments_json.find("Paris") != std::string::npos);
    // The reasoning delimiters never reach the arguments.
    CHECK(calls[0].arguments_json.find("think") == std::string::npos);
}

TEST_CASE("omni parser tolerates think ids interleaved with prose",
          "[gigachat][model]")
{
    const auto fx = MakeTokenizer();
    const auto &db = fx.db;

    std::vector<int32_t> ids{128014};
    REQUIRE(AppendGigaChatIds(db, "The user wants the weather. ", ids));
    REQUIRE(AppendGigaChatIds(
        db,
        "\xEF\xBD\x9CGCML\xEF\xBD\x9C<|function_call|>"
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}",
        ids));
    ids.push_back(128015);

    GigaChat35OmniModel model(OmniCfg());
    std::vector<ToolCall> calls;
    REQUIRE(model.ParseToolCalls(db, ids, calls));
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_weather");
}
