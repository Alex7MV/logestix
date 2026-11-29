// Mellum2 tokenizer parity against the CHECKPOINT'S OWN tokenizer.
//
// The golden is captured from the reference `tokenizers` pipeline
// (tools/mellum_tokenizer_capture.py) and asserts EXACT id equality, not
// "decodes back to the same text": a composite pre-tokenizer that isolates
// digits in the wrong order still round-trips, while every number costs the
// model a different context.
//
// The engine encoder is pure BPE (`arrow_tokenizer_encode` never resolves
// added_tokens), so the golden cases deliberately exclude control markers as
// standalone strings; the codec's marker handling is covered by
// tests/test_mellum_moe_tool_framing.cpp.
#include <catch2/catch_test_macros.hpp>

#include "test_manifest_query_root.h"

#include <arrow/io/file.h>
#include <simdjson.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <lsxcommon/tokenizer.h>

#ifndef LSX_MELLUM_FIXTURE_DIR
#define LSX_MELLUM_FIXTURE_DIR "tests/fixtures/mellum"
#endif
#ifndef LSX_MELLUM_MODEL
#define LSX_MELLUM_MODEL "mellum2-12b-a2.5b-thinking"
#endif

namespace {

namespace fs = std::filesystem;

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
    std::ifstream f(LSX_MELLUM_FIXTURE_DIR "/tokenizer_parity.jsonl",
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

TEST_CASE("mellum tokenizer reproduces the checkpoint's ids exactly",
          "[mellum][tokenizer]")
{
    // The converted tokenizer, resolved by model_type through the manifest —
    // never a hand-spelled vault path.
    const fs::path root = manifest_query::ConvertedDirFor(LSX_MELLUM_MODEL);
    const fs::path pinned = root / "pinned";
    if (!fs::exists(pinned / "tokenizer_vocab.arrow"))
        SKIP(std::string(LSX_MELLUM_MODEL) +
             " converted tokenizer absent at " + pinned.string());

    auto vf = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(vf.ok());
    REQUIRE(mf.ok());
    lsxcommon::ArrowTokenizerDb db;
    const auto meta = lsxcommon::load_tokenizer_metadata(*vf, *mf, db);
    INFO(meta.ToString());
    REQUIRE(meta.ok());

    // The bridge wrote the composite family this checkpoint needs.
    CHECK(db.tokenizer_kind == 14);

    const auto cases = LoadCases();
    REQUIRE(cases.size() >= 200);
    for (const auto &c : cases) {
        std::vector<int32_t> out(c.text.size() + 16);
        size_t n = out.size();
        const int32_t rc = lsxcommon::arrow_tokenizer_encode(
            db, c.text.data(), c.text.size(), out.data(), &n);
        INFO("text: " << c.text);
        INFO("reference: " << Join(c.ids));
        REQUIRE(rc >= 0);
        out.resize(n);
        INFO("engine:    " << Join(out));
        CHECK(out == c.ids);
    }
}
