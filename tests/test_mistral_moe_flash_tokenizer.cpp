// Mistral 5 Flash tekken v15 tokenizer bridge (host-only, label fast).
//
// The checkpoint ships only tekken.json (no tokenizer.json): 1000 special
// tokens occupying ids 0..999 and 261144 byte-level BPE ranks starting at id
// 1000, with the grouped-number Mistral pattern. The bridge writes the same
// tokenizer_vocab/tokenizer_merges Arrow pair every other family uses.
//
// The synthetic case pins the bridge mechanics (special ids, rank offset,
// merge derivation, round-trip); the real-weights case (when the checkpoint is
// present) pins encode parity against mistral-common 1.13.0 tekken v15.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/converter.h"
#include "lsxcommon/tokenizer.h"
#include "test_manifest_query.h"
#include "test_manifest_query_root.h"

#include <arrow/io/file.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string B64(const std::string &bytes)
{
    static const char *tbl =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int val = 0, bits = -6;
    for (unsigned char c : bytes) {
        val = (val << 8) + c;
        bits += 8;
        while (bits >= 0) {
            out.push_back(tbl[(val >> bits) & 0x3F]);
            bits -= 6;
        }
    }
    if (bits > -6) out.push_back(tbl[((val << 8) >> (bits + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

void WriteSyntheticTekken(const fs::path &path)
{
    std::string j = "{\n  \"config\": {\n"
                    "    \"pattern\": \"x\",\n"
                    "    \"num_vocab_tokens\": 263,\n"
                    "    \"default_vocab_size\": 271,\n"
                    "    \"default_num_special_tokens\": 8,\n"
                    "    \"version\": \"v15\"\n"
                    "  },\n  \"vocab\": [\n";
    struct Entry { std::string bytes; };
    std::vector<std::string> vocab;
    for (int b = 0; b < 256; ++b)
        vocab.push_back(std::string(1, static_cast<char>(b)));
    vocab.push_back("12");      // rank 256
    vocab.push_back("123");     // rank 257
    vocab.push_back("ab");      // rank 258
    vocab.push_back("abc");     // rank 259
    vocab.push_back("cd");      // rank 260
    vocab.push_back(" ab");     // rank 261
    vocab.push_back(" 1");      // rank 262
    for (size_t i = 0; i < vocab.size(); ++i)
    {
        if (i) j += ",\n";
        j += "    {\"rank\": " + std::to_string(i) + ", \"token_bytes\": \"" +
             B64(vocab[i]) + "\", \"token_str\": \"\"}";
    }
    j += "\n  ],\n  \"special_tokens\": [\n";
    const char *specials[8] = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]",
                               "[TOOL_CALLS]", "[ARGS]", "<pad>"};
    for (int i = 0; i < 8; ++i)
    {
        if (i) j += ",\n";
        j += "    {\"rank\": " + std::to_string(i) + ", \"token_str\": \"" +
             specials[i] + "\", \"is_control\": true}";
    }
    j += "\n  ]\n}\n";
    std::ofstream f(path, std::ios::binary);
    f << j;
}

} // namespace

TEST_CASE("tekken bridge builds arrows with rank-offset ids and specials",
          "[mistral_flash][tokenizer]")
{
    const fs::path dir =
        fs::temp_directory_path() / "lsx_flash_tok_fixture";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const fs::path tk = dir / "tekken.json";
    WriteSyntheticTekken(tk);

    auto st = lsxcommon::BuildTokenizerArrowFilesTekken(tk.string(), dir);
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
    CHECK(db.tokenizer_kind == 15);
    CHECK(db.bos_id == 1);
    CHECK(db.eos_id == 2);
    CHECK(db.pad_id == 7);
    CHECK(db.vocab_size == 271);
    CHECK(lsxcommon::arrow_tokenizer_lookup(db, "[INST]", 6) == 3);
    CHECK(db.byte_to_token_id['a'] == 8 + 'a');

    auto enc = [&](const char *s) {
        std::vector<int32_t> out(64, 0);
        size_t cap = out.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, s, std::strlen(s), out.data(), &cap);
        REQUIRE(n >= 0);
        out.resize(static_cast<size_t>(n));
        return out;
    };
    auto dec = [&](const std::vector<int32_t> &ids) {
        std::string text(256, '\0');
        size_t cap = text.size();
        REQUIRE(lsxcommon::arrow_tokenizer_decode(db, ids.data(), ids.size(),
                                                  text.data(), &cap) == 0);
        text.resize(cap);
        return text;
    };

    // "abc" merges via ab + c to the abc token.
    const auto ids = enc("abc");
    REQUIRE(ids.size() == 1);
    CHECK(ids[0] == 8 + 259);
    CHECK(dec(ids) == "abc");

    // Rank order: "123" is one grouped-digit pretoken -> 8+257.
    const auto nums = enc("123");
    REQUIRE(nums.size() == 1);
    CHECK(nums[0] == 8 + 257);
    CHECK(dec(nums) == "123");

    // Specals are not matched from free text (reference tekken encode does not
    // scan for special markers); "[INST]" is BPE bytes.
    const auto raw = enc("[INST]");
    CHECK(raw.size() > 1);
    CHECK(std::find(raw.begin(), raw.end(), 3) == raw.end());
}

TEST_CASE("tekken bridge matches mistral-common v15 on the real checkpoint",
          "[mistral_flash][tokenizer]")
{
    fs::path src = manifest_query::SourceDirFor("mistral-5-flash-422b");
    if (src.empty())
        if (const char *env = std::getenv("LSX_TEST_MISTRAL_5_FLASH_SOURCE"))
            src = env;
    const fs::path tk = src / "tekken.json";
    if (src.empty() || !fs::exists(tk))
        SKIP("Mistral 5 Flash checkpoint not present: " + tk.string());

    const fs::path dir = fs::temp_directory_path() / "lsx_flash_tok_real";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    auto st = lsxcommon::BuildTokenizerArrowFilesTekken(tk.string(), dir);
    INFO(st.ToString());
    REQUIRE(st.ok());

    auto vf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto mf = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(vf.ok());
    REQUIRE(mf.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*vf, *mf, db).ok());
    CHECK(db.tokenizer_kind == 15);
    CHECK(db.bos_id == 1);
    CHECK(db.eos_id == 2);
    CHECK(db.pad_id == 11);
    CHECK(db.vocab_size == 262144);

    struct Case { const char *text; std::vector<int32_t> oracle; };
    const std::vector<Case> cases = {
        {"The capital of France is", {2599, 9056, 1398, 10188, 1460}},
        {"Hello, world!", {21424, 1044, 7451, 1033}},
        {" 1234567", {1032, 1049, 16557, 28299}},
        {"\u041f\u0440\u0438\u0432\u0435\u0442\u0020\u043c\u0438\u0440", {18705, 3118, 1891, 41964}},
    };
    for (const auto &c : cases)
    {
        std::vector<int32_t> out(256, 0);
        size_t cap = out.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, c.text, std::strlen(c.text), out.data(), &cap);
        INFO(c.text);
        REQUIRE(n >= 0);
        out.resize(static_cast<size_t>(n));
        CHECK(out == c.oracle);
    }
}
