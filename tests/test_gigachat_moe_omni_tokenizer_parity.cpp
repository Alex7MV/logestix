// GigaChat3.5-Omni tokenizer parity for the Llama-3/o200k byte-level BPE bridge
// (tokenizer_kind 3). The golden
// (tests/fixtures/gigachat/tokenizer_parity_omni.jsonl) is captured by
// tools/gigachat_tokenizer_capture.py from THIS checkpoint's own tokenizer.json —
// the file is not byte-identical to the Reasoning sibling's (the `<think>` markers
// carry `special: true` here), so the sibling's golden is not evidence for this
// member. SKIPs when the source or the golden is absent.
#include <catch2/catch_test_macros.hpp>

#include "test_manifest_query_root.h"

#include <arrow/io/file.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <simdjson.h>

#include <lsxcommon/converter.h>
#include <lsxcommon/tokenizer.h>

#ifndef LSX_GIGACHAT_OMNI_FIXTURE_DIR
#define LSX_GIGACHAT_OMNI_FIXTURE_DIR "tests/fixtures/gigachat"
#endif
#ifndef LSX_GIGACHAT_OMNI_TOKENIZER_PATH
#define LSX_GIGACHAT_OMNI_TOKENIZER_PATH \
    (manifest_query::SourceDirFor("gigachat3.5-432b-a28b-omni") / \
     "tokenizer.json")
#endif

namespace {

struct Case {
    std::string text;
    std::vector<int32_t> ids;
};

std::string Join(const std::vector<int32_t> &v)
{
    std::string s;
    for (auto x : v) s += std::to_string(x) + " ";
    return s;
}

std::vector<Case> LoadCases()
{
    std::ifstream f(LSX_GIGACHAT_OMNI_FIXTURE_DIR
                    "/tokenizer_parity_omni.jsonl",
                    std::ios::binary);
    REQUIRE(f.good());
    std::string line;
    std::vector<Case> cases;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        REQUIRE(parser.parse(line).get(doc) == simdjson::SUCCESS);
        Case c;
        std::string_view text;
        REQUIRE(doc["text"].get_string().get(text) == simdjson::SUCCESS);
        c.text = std::string(text);
        for (auto e : doc["ids"].get_array()) {
            int64_t v = 0;
            REQUIRE(e.get_int64().get(v) == simdjson::SUCCESS);
            c.ids.push_back(static_cast<int32_t>(v));
        }
        cases.push_back(std::move(c));
    }
    return cases;
}

} // namespace

TEST_CASE("GigaChat-Omni o200k tokenizer reproduces the checkpoint ids exactly",
          "[gigachat][tokenizer]")
{
    const std::filesystem::path golden =
        std::filesystem::path(LSX_GIGACHAT_OMNI_FIXTURE_DIR) /
        "tokenizer_parity_omni.jsonl";
    manifest_query::RequireSourceRoot();
    if (!std::filesystem::exists(golden))
        SKIP("omni tokenizer golden absent: " << golden.string());

    const char *env = std::getenv("LSX_GIGACHAT_OMNI_TOKENIZER");
    const std::filesystem::path tok =
        env ? std::filesystem::path(env)
            : std::filesystem::path(LSX_GIGACHAT_OMNI_TOKENIZER_PATH);
    if (!std::filesystem::exists(tok))
        SKIP("omni source tokenizer.json absent: " << tok.string());

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "lsx_gigachat_omni_tok";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    // The checkpoint's pre-tokenizer is the o200k 7-alternative case-run pattern
    // (contraction suffix, \p{N}{1,3}, no CJK isolation) — the same kind 3 the
    // sibling uses.
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 1;
    auto st = lsxcommon::BuildTokenizerArrowFiles(tok.string(), dir, policy);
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
    CHECK(db.tokenizer_kind == 3);
    CHECK(db.bos_id == 1);
    CHECK(db.eos_id == 2);
    CHECK(db.pad_id == 2);
    // The omni checkpoint's markers, resolvable as ids.
    CHECK(lsxcommon::arrow_tokenizer_lookup(db, "<think>", 7) == 128014);
    CHECK(lsxcommon::arrow_tokenizer_lookup(db, "</think>", 8) == 128015);
    CHECK(lsxcommon::arrow_tokenizer_lookup(db, "<|function_call|>", 17) ==
          128012);

    const auto cases = LoadCases();
    REQUIRE(cases.size() >= 20);
    for (const auto &c : cases) {
        std::vector<int32_t> out(c.text.size() * 4 + 32, 0);
        size_t cap = out.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, c.text.data(), c.text.size(), out.data(), &cap);
        INFO("text: " << c.text);
        REQUIRE(n >= 0);
        out.resize(static_cast<size_t>(n));
        INFO("want: " << Join(c.ids) << "\n got: " << Join(out));
        CHECK(out == c.ids);
    }
    std::filesystem::remove_all(dir, ec);
}
