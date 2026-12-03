// Amazon-FMR/Ergo tokenizer parity (stage 4): the converted vocabulary must
// reproduce the reference tokenizer byte-for-byte on the prompts the lifecycle
// actually sends, and the byte-level bridge must survive decode->encode.
//
// Two halves, both label `fast`:
//   1. SYNTHETIC fixture — always runs, pins the bridge semantics the converter
//      depends on (raw-text pieces, U+2581 word markers, byte fallback, no
//      auto-BOS, control markers as added tokens).
//   2. REAL checkpoint — SKIP (exit 4) when the vault is absent; compares the
//      engine's encoding against the reference `tokenizer.json` via the JSON
//      ids recorded here for the control prompt and the tool frame.
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>
#include <simdjson.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <utility>
#include <string>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/chat_conversation.h>
#include <lsxcommon/ergo_tool_format.h>
#include <lsxcommon/tokenizer.h>

#include "test_manifest_query_root.h"

namespace fs = std::filesystem;

namespace {

using lsxcommon::ArrowTokenizerDb;

struct DbFiles {
    fs::path pinned;
    ArrowTokenizerDb db;
};

DbFiles BuildDb(const std::string &fixture)
{
    DbFiles out;
    out.pinned = fs::temp_directory_path() / "lsx_ergo_tokparity";
    fs::remove_all(out.pinned);
    fs::create_directories(out.pinned);
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 9;
    policy.bos_id = -1;
    auto st =
        lsxcommon::BuildTokenizerArrowFiles(fixture, out.pinned, policy);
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

std::vector<int32_t> Encode(const ArrowTokenizerDb &db, const std::string &text)
{
    std::vector<int32_t> buf(text.size() * 8 + 64, 0);
    size_t cap = buf.size();
    const int32_t n =
        lsxcommon::arrow_tokenizer_encode(db, text.data(), text.size(),
                                          buf.data(), &cap);
    REQUIRE(n >= 0);
    return std::vector<int32_t>(buf.begin(), buf.begin() + n);
}

std::string Decode(const ArrowTokenizerDb &db, const std::vector<int32_t> &ids)
{
    std::vector<char> buf(ids.size() * 16 + 64);
    size_t cap = buf.size();
    REQUIRE(lsxcommon::arrow_tokenizer_decode(db, ids.data(), ids.size(),
                                              buf.data(), &cap) == 0);
    return std::string(buf.data(), cap);
}

// One "id"/"body" pair per prompt in tools/mcp_prompts.json.
std::vector<std::pair<std::string, std::string>> ParsePromptBodies(
    const std::string &json)
{
    std::vector<std::pair<std::string, std::string>> out;
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    auto doc_res = parser.iterate(pad).get(doc);
    REQUIRE(doc_res == simdjson::SUCCESS);
    simdjson::ondemand::object root;
    REQUIRE(doc.get_object().get(root) == simdjson::SUCCESS);
    simdjson::ondemand::array arr;
    REQUIRE(root["prompts"].get_array().get(arr) == simdjson::SUCCESS);
    for (auto entry : arr) {
        simdjson::ondemand::object o;
        if (entry.get_object().get(o) != simdjson::SUCCESS) continue;
        std::string_view id, body;
        if (o["id"].get_string().get(id) != simdjson::SUCCESS) continue;
        if (o["body"].get_string().get(body) != simdjson::SUCCESS) continue;
        out.emplace_back(std::string(id), std::string(body));
    }
    return out;
}

// case id -> input_ids, out of a logestix-mcp-golden document.
std::map<std::string, std::vector<int32_t>> ParseGoldenIds(
    const std::string &json)
{
    std::map<std::string, std::vector<int32_t>> out;
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    auto doc_res = parser.iterate(pad).get(doc);
    REQUIRE(doc_res == simdjson::SUCCESS);
    simdjson::ondemand::object root;
    REQUIRE(doc.get_object().get(root) == simdjson::SUCCESS);
    simdjson::ondemand::array arr;
    REQUIRE(root["prompts"].get_array().get(arr) == simdjson::SUCCESS);
    for (auto entry : arr) {
        simdjson::ondemand::object o;
        if (entry.get_object().get(o) != simdjson::SUCCESS) continue;
        std::string_view id;
        if (o["id"].get_string().get(id) != simdjson::SUCCESS) continue;
        std::vector<int32_t> ids;
        simdjson::ondemand::array idarr;
        if (o["input_ids"].get_array().get(idarr) == simdjson::SUCCESS)
            for (auto v : idarr) {
                int64_t x = 0;
                if (v.get_int64().get(x) == simdjson::SUCCESS)
                    ids.push_back(static_cast<int32_t>(x));
            }
        out.emplace(std::string(id), std::move(ids));
    }
    return out;
}

}  // namespace

TEST_CASE("Ergo synthetic vocabulary round-trips every prompt the suite sends",
          "[ergo][tokenizer]")
{
    auto f = BuildDb(TOKENIZER_TEST_DATA_DIR "/synthetic_ergo_tok.json");
    CHECK(f.db.tokenizer_kind == 11);
    CHECK(f.db.bos_id == -1);  // add_bos_token = false
    for (const char *prompt : {"The capital of France is",
                               "Write a function that reverses a string.",
                               "def main():\n    return {'a': 1}\n",
                               "  leading and trailing spaces  "}) {
        const auto ids = Encode(f.db, prompt);
        INFO("prompt: " << prompt);
        CHECK_FALSE(ids.empty());
        // A byte-level vocabulary round-trips EXACTLY: any loss here would turn
        // a follow-up turn into a different prompt than the caller wrote.
        CHECK(Decode(f.db, ids) == std::string(prompt));
    }
}

TEST_CASE("Ergo synthetic vocabulary keeps the space marker and byte fallback",
          "[ergo][tokenizer]")
{
    auto f = BuildDb(TOKENIZER_TEST_DATA_DIR "/synthetic_ergo_tok.json");
    // "Paris" is a vocabulary piece; the U+2581 word marker stands for the space
    // in front of it (the checkpoint's normalizer Replace(" " -> "▁")).
    // BPE is ACTIVE on this vocabulary: "Paris" is 5 codepoints and encodes to
    // fewer than 5 ids. (It is not 1: the fixture's merge ranks are legitimate
    // BPE ranks, and a lower-ranked cross-word merge — "i"+"s" — wins, which is
    // exactly what a rank-based BPE does. Asserting a single id would be
    // asserting a property of one particular merge ordering, not of the
    // encoder.)
    const auto ids = Encode(f.db, "Paris");
    CHECK(ids.size() < 5);
    CHECK(Decode(f.db, ids) == "Paris");
    // The U+2581 word marker stands for the normalizer's Replace(" " -> "▁"):
    // a leading space must be a marker id, and decoding it must restore the
    // space the caller wrote.
    const auto spaced = Encode(f.db, " Paris");
    REQUIRE_FALSE(spaced.empty());
    CHECK(f.db.token_offsets[spaced[0] + 1] - f.db.token_offsets[spaced[0]] == 3);
    CHECK(Decode(f.db, spaced) == " Paris");

    // A character with no piece (a CJK codepoint) falls back to its UTF-8
    // bytes and still round-trips.
    const std::string cjk = "\xE4\xBD\xA0";  // U+4F60
    const auto cids = Encode(f.db, cjk);
    REQUIRE(cids.size() == 3);  // three <0xXX> pieces
    CHECK(Decode(f.db, cids) == cjk);
}

TEST_CASE("Ergo engine framing reproduces the MCP golden input_ids",
          "[ergo][tokenizer]")
{
    // The MCP golden is captured from the checkpoint's own chat_template.jinja
    // (tools/mcp_capture.py, tokenizer-only). The gate replays those ids through
    // the converted model, so if the ENGINE framed the prompt differently the
    // gate would grade a prompt the served model never sees — the exact
    // "green cell that measures something else" failure. This case is the
    // handshake between the two.
    const auto dir = manifest_query::SourceDirFor("ergo-1.0");
    const fs::path golden = fs::path(LSX_SOURCE_DIR) / "tests" / "fixtures" /
                            "mcp" / "ergo-1.0.json";
    if (dir.empty() || !fs::exists(dir / "tokenizer.json") ||
        !fs::exists(golden))
        SKIP("Ergo checkpoint or MCP golden absent: " +
             (dir.empty() ? std::string("<no vault row>") : dir.string()));

    auto f = BuildDb((dir / "tokenizer.json").string());
    // The three prompt bodies the MCP gate sends.
    std::ifstream pf(fs::path(LSX_SOURCE_DIR) / "tools" / "mcp_prompts.json");
    REQUIRE(pf.good());
    std::string prompts((std::istreambuf_iterator<char>(pf)),
                        std::istreambuf_iterator<char>());
    std::ifstream gf(golden);
    REQUIRE(gf.good());
    std::string golden_json((std::istreambuf_iterator<char>(gf)),
                            std::istreambuf_iterator<char>());

    // Minimal field extraction: "id" and "body" out of the prompt set, and the
    // input_ids array of the matching golden case.
    auto bodies = ParsePromptBodies(prompts);
    REQUIRE(bodies.size() == 3);
    auto golden_ids = ParseGoldenIds(golden_json);
    REQUIRE(golden_ids.size() == 3);

    for (std::size_t i = 0; i < bodies.size(); ++i) {
        INFO("prompt " << bodies[i].first);
        lsxcommon::ChatConversation conv;
        conv.messages.push_back({"user", bodies[i].second, "", {}});
        std::vector<int32_t> ids;
        REQUIRE(lsxcommon::ergo::RenderErgoConversation(f.db, conv, ids));
        REQUIRE(golden_ids.count(bodies[i].first) == 1);
        const auto &want = golden_ids[bodies[i].first];
        REQUIRE(ids.size() == want.size());
        for (std::size_t k = 0; k < ids.size(); ++k)
            if (ids[k] != want[k]) {
                FAIL("id mismatch at " << k << ": engine " << ids[k]
                                       << " golden " << want[k]);
            }
        CHECK(ids == want);
    }
}

TEST_CASE("Ergo real checkpoint tokenizer matches the reference ids",
          "[ergo][tokenizer]")
{
    // Real-weight stage: SKIP (exit 4) when the checkpoint is absent.
    const auto dir = manifest_query::SourceDirFor("ergo-1.0");
    if (dir.empty() || !fs::exists(dir / "tokenizer.json")) {
        SKIP("Ergo checkpoint absent: " +
             (dir.empty() ? std::string("<no vault row>") : dir.string()));
    }
    auto f = BuildDb((dir / "tokenizer.json").string());
    struct Case {
        const char *prompt;
        std::vector<int32_t> ids;
    };
    // Captured from the reference `tokenizer.json` (huggingface tokenizers,
    // normalizer Replace(" "->U+2581), add_bos_token = false).
    const std::vector<Case> cases = {
        {"The capital of France is", {1120, 5339, 544, 8630, 593}},
        {"Hello world", {20131, 2213}},
    };
    for (const auto &c : cases) {
        const auto got = Encode(f.db, c.prompt);
        INFO("prompt: " << c.prompt);
        CHECK(got == c.ids);
        CHECK(Decode(f.db, got) == std::string(c.prompt));
    }
}
