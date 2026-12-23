// ZONOS3-Small SuperBPE bridge (tokenizer_kind 16).
//
// The checkpoint's tokenizer.json stores BPE ranks 0..40959 while the model
// consumes ids 4..40963; chat-format v1 adds control ids 40964..41087 and the
// text pad is 41088. This test builds the arrows from the SOURCE tokenizer and
// checks the exact ids captured from the vendor SuperBPE implementation.
#include <catch2/catch_test_macros.hpp>

#include "test_manifest_query_root.h"

#include <arrow/io/file.h>
#include <simdjson.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <lsxcommon/converter.h>
#include <lsxcommon/tokenizer.h>

#ifndef LSX_ZONOS_FIXTURE_DIR
#define LSX_ZONOS_FIXTURE_DIR "tests/fixtures/zonos"
#endif

namespace {

struct Case {
    std::string text;
    std::vector<int32_t> ids;
};

std::vector<Case> LoadCases(const char *field)
{
    std::ifstream f(std::string(LSX_ZONOS_FIXTURE_DIR) +
                    "/tokenizer_cases.json");
    REQUIRE(f.good());
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(json).get(doc) == simdjson::SUCCESS);
    std::vector<Case> out;
    for (auto c : doc["cases"].get_array()) {
        Case tc;
        std::string_view text;
        REQUIRE(c["text"].get_string().get(text) == simdjson::SUCCESS);
        tc.text = std::string(text);
        for (auto v : c[field].get_array()) {
            int64_t id = 0;
            REQUIRE(v.get_int64().get(id) == simdjson::SUCCESS);
            tc.ids.push_back(static_cast<int32_t>(id));
        }
        out.push_back(std::move(tc));
    }
    return out;
}

void AddToken(lsxcommon::TokenizerSpecialPolicy &policy, int32_t id,
              const std::string &content)
{
    lsxcommon::TokenizerExtraToken t;
    t.id = id;
    t.content = content;
    t.special = true;
    policy.extra_tokens.push_back(std::move(t));
}

void AddZonosChatTokens(lsxcommon::TokenizerSpecialPolicy &policy)
{
    AddToken(policy, 2, "<|bos|>");
    AddToken(policy, 3, "<|eos|>");
    const std::pair<int32_t, const char *> named[] = {
        {40964, "<|system|>"}, {40965, "<|user|>"},
        {40966, "<|assistant|>"}, {40967, "<|end|>"},
        {40968, "<|audio|>"}, {40969, "<|tts|>"},
        {40970, "<|asr|>"}, {40971, "<|generate|>"},
        {40972, "<|caption|>"}, {40973, "<|chat|>"},
        {40991, "<|stream|>"}, {40992, "<|more|>"},
        {40993, "<|eot|>"}, {40994, "<|ahead|>"},
        {40995, "<|skip|>"}, {41022, "<|pauses|>"},
        {41087, "<|context_audio|>"}, {41088, "<|text_pad|>"},
    };
    for (const auto &[id, text] : named) AddToken(policy, id, text);
    for (int k = 1; k <= 16; ++k) {
        AddToken(policy, 40974 + k,
                 "<|speaker:" + std::to_string(k) + "|>");
        AddToken(policy, 40995 + k,
                 "<|backchannel:" + std::to_string(k) + "|>");
    }
    for (int k = 1; k <= 10; ++k)
        AddToken(policy, 41011 + k,
                 "<|pause:" + std::to_string(k) + "|>");
    // Fill holes in the control range so the vocab is dense.
    bool present[41089] = {};
    for (int id = 4; id <= 40963; ++id) present[id] = true;
    for (const auto &t : policy.extra_tokens) present[t.id] = true;
    present[0] = present[1] = true;
    for (int id = 0; id <= 41088; ++id) {
        if (!present[id])
            AddToken(policy, id,
                     "<|zonos_unused_" + std::to_string(id) + "|>");
    }
}

bool LoadDb(const std::filesystem::path &dir,
            lsxcommon::ArrowTokenizerDb &db)
{
    auto vf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    if (!vf.ok() || !mf.ok()) return false;
    return lsxcommon::load_tokenizer_metadata(*vf, *mf, db).ok();
}

std::vector<int32_t> Encode(const lsxcommon::ArrowTokenizerDb &db,
                            const std::string &text)
{
    std::vector<int32_t> out(text.size() * 8 + 32, 0);
    size_t cap = out.size();
    const int32_t n = lsxcommon::arrow_tokenizer_encode(
        db, text.data(), text.size(), out.data(), &cap);
    REQUIRE(n >= 0);
    out.resize(static_cast<size_t>(n));
    return out;
}

std::string Join(const std::vector<int32_t> &v)
{
    std::string s;
    for (int32_t x : v) s += std::to_string(x) + " ";
    return s;
}

} // namespace

TEST_CASE("ZONOS SuperBPE bridge matches the vendor tokenizer",
          "[zonos][tokenizer]")
{
    const auto src = manifest_query::SourceDirFor("zonos3-small");
    const auto tok = src / "lm" / "zonos3" / "tokenizer" /
                     "superbpe_35000_40960.json";
    if (!std::filesystem::exists(tok))
        SKIP("source tokenizer absent: " + tok.string());

    const auto out = std::filesystem::temp_directory_path() / "zonos_tok_test";
    std::filesystem::remove_all(out);
    std::filesystem::create_directories(out);

    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 13;       // SuperBPE -> tokenizer_kind 16
    policy.vocab_id_offset = 4;
    policy.bos_id = 2;
    policy.eos_id = 3;
    policy.pad_id = 41088;
    AddZonosChatTokens(policy);

    REQUIRE(lsxcommon::BuildTokenizerArrowFiles(tok.string(), out, policy).ok());

    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(LoadDb(out, db));
    CHECK(db.tokenizer_kind == 16);
    CHECK(db.bos_id == 2);
    CHECK(db.eos_id == 3);
    CHECK(db.pad_id == 41088);
    CHECK(lsxcommon::arrow_tokenizer_lookup(db, "<|user|>", 8) == 40965);
    CHECK(lsxcommon::arrow_tokenizer_lookup(db, "<|end|>", 7) == 40967);

    for (const auto &c : LoadCases("text_ids")) {
        const auto got = Encode(db, c.text);
        INFO("text: " << c.text);
        INFO("want: " << Join(c.ids) << "\n got: " << Join(got));
        CHECK(got == c.ids);
    }
}
