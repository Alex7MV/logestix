#include <catch2/catch_test_macros.hpp>
#include <arrow/io/file.h>
#include <algorithm>
#include <fstream>
#include <iterator>
#include <lsxcommon/tokenizer.h>
#include <lsxcommon/unicode.h>

TEST_CASE("unicode classification spot checks", "[tokenizer][unicode]")
{
    using lsxcommon::unicode::CharClass;
    CHECK(lsxcommon::unicode::classify(0x41) == CharClass::Letter);       // 'A'
    CHECK(lsxcommon::unicode::classify(0x61) == CharClass::Letter);       // 'a'
    CHECK(lsxcommon::unicode::classify(0x4E2D) == CharClass::Letter);     // 中
    CHECK(lsxcommon::unicode::classify(0x9FA6) == CharClass::Letter);     // 龦 (L, outside CJK split range)
    CHECK(lsxcommon::unicode::classify(0x0301) == CharClass::Mark);       // combining acute
    CHECK(lsxcommon::unicode::classify(0x30) == CharClass::Number);       // '0'
    CHECK(lsxcommon::unicode::classify(0x00B2) == CharClass::Number);     // ² (No)
    CHECK(lsxcommon::unicode::classify(0x21) == CharClass::Punct);        // '!'
    CHECK(lsxcommon::unicode::classify(0x20AC) == CharClass::Symbol);     // €
    CHECK(lsxcommon::unicode::classify(0x20) == CharClass::Whitespace);   // space
    CHECK(lsxcommon::unicode::classify(0x00A0) == CharClass::Whitespace); // NBSP
    CHECK(lsxcommon::unicode::classify(0x0A) == CharClass::Whitespace);   // \n
    CHECK(lsxcommon::unicode::classify(0x09) == CharClass::Whitespace);   // \t
    CHECK(lsxcommon::unicode::classify(0x0001) == CharClass::Other);      // control char
}

#include <lsxcommon/schema.h>
#include <arrow/api.h>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

TEST_CASE("TokenizerVocabSchema round-trip", "[tokenizer][schema]")
{
    std::vector<lsxcommon::VocabRow> rows;
    rows.push_back({0, {'<', '|', 'b', 'o', 's', '|', '>'}, 1});
    rows.push_back({1, {}, 1});
    rows.push_back({2, {}, 1});
    for (int b = 3; b < 259; ++b)
        rows.push_back({b, {static_cast<uint8_t>(b - 3)}, 0});

    lsxcommon::TokenizerVocabMeta meta;
    meta.bos_id = 0; meta.eos_id = 1; meta.pad_id = 2; meta.vocab_size = 259;
    meta.prepend_bos = 1;
    for (int i = 0; i < 256; ++i) meta.byte_to_token_id[i] = i + 3;

    auto batch_res = lsxcommon::TokenizerVocabSchema::MakeBatch(rows, meta);
    REQUIRE(batch_res.ok());
    auto batch = *batch_res;
    REQUIRE(batch->ValidateFull().ok());

    auto unpack_res = lsxcommon::TokenizerVocabSchema::UnpackBatch(batch);
    REQUIRE(unpack_res.ok());
    auto &out = *unpack_res;
    REQUIRE(out.size() == 259);
    CHECK(out[0].is_special == 1);
    CHECK(out[35].token_id == 35);
    CHECK(out[35].is_special == 0);
    REQUIRE(out[35].token_bytes.size() == 1);
    CHECK(out[35].token_bytes[0] == 0x20);

    auto path = fs::temp_directory_path() / "logestix_tok_vocab_test.arrow";
    REQUIRE(lsxcommon::WriteRecordBatchToFile(batch, path).ok());
    auto read_res = lsxcommon::ReadRecordBatchFromFile(path);
    REQUIRE(read_res.ok());
    auto meta2 = (*read_res)->schema()->metadata();
    REQUIRE(meta2 != nullptr);
    auto bos_res = meta2->Get("bos_id");
    REQUIRE(bos_res.ok());
    CHECK(*bos_res == "0");
    auto btt_res = meta2->Get("byte_to_token_id");
    REQUIRE(btt_res.ok());
    CHECK(btt_res->rfind("3,", 0) == 0);
    auto prepend_res = meta2->Get("prepend_bos");
    REQUIRE(prepend_res.ok());
    CHECK(*prepend_res == "1");
    fs::remove(path);
}

#include <lsxcommon/converter.h>

TEST_CASE("BuildTokenizerArrowFiles from synthetic fixture", "[tokenizer][convert]")
{
    auto pinned = fs::temp_directory_path() / "logestix_tok_synth";
    fs::remove_all(pinned);
    fs::create_directories(pinned);

    auto st = lsxcommon::BuildTokenizerArrowFiles(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json", pinned);
    REQUIRE(st.ok());
    REQUIRE(fs::exists(pinned / "tokenizer_vocab.arrow"));
    REQUIRE(fs::exists(pinned / "tokenizer_merges.arrow"));

    auto v = lsxcommon::ReadRecordBatchFromFile(pinned / "tokenizer_vocab.arrow");
    REQUIRE(v.ok());
    CHECK((*v)->num_rows() == 268);

    auto m = lsxcommon::ReadRecordBatchFromFile(pinned / "tokenizer_merges.arrow");
    REQUIRE(m.ok());
    CHECK((*m)->num_rows() == 9);

    auto meta = (*v)->schema()->metadata();
    REQUIRE(meta != nullptr);
    REQUIRE(meta->Get("vocab_size").ok());
    CHECK(*meta->Get("vocab_size") == "268");
    REQUIRE(meta->Get("bos_id").ok());
    CHECK(*meta->Get("bos_id") == "0");
    REQUIRE(meta->Get("byte_to_token_id").ok());
    CHECK(meta->Get("byte_to_token_id")->rfind("3,", 0) == 0);

    auto merges = lsxcommon::TokenizerMergesSchema::UnpackBatch(*m);
    REQUIRE(merges.ok());
    REQUIRE(merges->size() == 9);
    for (size_t i = 1; i < merges->size(); ++i) {
        auto &a = (*merges)[i - 1];
        auto &b = (*merges)[i];
        CHECK((a.merge_left < b.merge_left ||
               (a.merge_left == b.merge_left && a.merge_right < b.merge_right)));
    }
    // "h e" (ids 107/104) -> "he" = 259, ranks follow input order
    bool found_he = false;
    for (auto &r : *merges) {
        if (r.merge_left == 107 && r.merge_right == 104) {
            CHECK(r.merge_token_id == 259);
            CHECK(r.merge_rank == 0);
            found_he = true;
        }
    }
    CHECK(found_he);
    fs::remove_all(pinned);
}

TEST_CASE("pretokenizer policies map to the documented tokenizer kinds",
          "[tokenizer][convert]")
{
    // 0 = three-stage WordStream, 5..8 = the single-stage GPT-2-family
    // patterns (kinds 7..10). Pin the mapping so a converter and the encoder
    // can never drift apart, and pin that an added special marker resolves to
    // its own id on every path (the reference AddedVocabulary does this).
    const struct { int32_t policy; int32_t kind; } cases[] = {
        {0, 0}, {5, 7}, {6, 8}, {7, 9}, {8, 10}};
    for (const auto &c : cases) {
        auto pinned = fs::temp_directory_path() /
                      ("logestix_tok_kind_" + std::to_string(c.policy));
        fs::remove_all(pinned);
        fs::create_directories(pinned);
        lsxcommon::TokenizerSpecialPolicy policy;
        policy.pretokenizer = c.policy;
        REQUIRE(lsxcommon::BuildTokenizerArrowFiles(
                    TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json", pinned,
                    policy)
                    .ok());
        auto v = arrow::io::MemoryMappedFile::Open(
            (pinned / "tokenizer_vocab.arrow").string(),
            arrow::io::FileMode::READ);
        auto m = arrow::io::MemoryMappedFile::Open(
            (pinned / "tokenizer_merges.arrow").string(),
            arrow::io::FileMode::READ);
        REQUIRE(v.ok());
        REQUIRE(m.ok());
        lsxcommon::ArrowTokenizerDb db;
        REQUIRE(lsxcommon::load_tokenizer_metadata(*v, *m, db).ok());
        CHECK(db.tokenizer_kind == c.kind);

        std::vector<int32_t> ids(32, -7);
        size_t cap = ids.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, "<|bos|>", 7, ids.data(), &cap);
        REQUIRE(n > 0);
        ids.resize(static_cast<size_t>(n));
        // kind 0 is the legacy path, which still auto-prepends BOS; the
        // single-stage kinds do not. Either way the marker resolves to id 0.
        CHECK(ids.back() == db.bos_id);
        db = lsxcommon::ArrowTokenizerDb{};
        fs::remove_all(pinned);
    }
}

TEST_CASE("tokenizer post-processor can prepend BOS once", "[tokenizer][convert]")
{
    auto pinned = fs::temp_directory_path() / "logestix_tok_prepend_bos";
    fs::remove_all(pinned);
    fs::create_directories(pinned);
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 7;
    policy.prepend_bos = 1;
    REQUIRE(lsxcommon::BuildTokenizerArrowFiles(
                TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json", pinned, policy)
                .ok());
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*v, *m, db).ok());
    REQUIRE(db.bos_id == 0);
    CHECK(db.prepend_bos == 1);

    auto encode = [&](const char *text) {
        std::vector<int32_t> ids(64, -7);
        size_t cap = ids.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, text, std::strlen(text), ids.data(), &cap);
        REQUIRE(n > 1);
        ids.resize(static_cast<size_t>(n));
        return ids;
    };
    const auto hello = encode("hello");
    const auto world = encode("world");
    CHECK(hello.front() == db.bos_id);
    CHECK(world.front() == db.bos_id);
    CHECK(std::count(hello.begin(), hello.end(), db.bos_id) == 1);
    CHECK(std::count(world.begin(), world.end(), db.bos_id) == 1);

    std::vector<int32_t> exact(hello.size(), -7);
    size_t exact_cap = exact.size();
    const int32_t exact_n = lsxcommon::arrow_tokenizer_encode(
        db, "hello", 5, exact.data(), &exact_cap);
    CHECK(exact_n == static_cast<int32_t>(hello.size()));
    CHECK(exact_cap == hello.size());
    CHECK(exact == hello);

    db = lsxcommon::ArrowTokenizerDb{};
    fs::remove_all(pinned);
}

TEST_CASE("tokenizer post-processor BOS does not duplicate a legacy BOS",
          "[tokenizer][convert]")
{
    auto pinned = fs::temp_directory_path() / "logestix_tok_prepend_bos_k0";
    fs::remove_all(pinned);
    fs::create_directories(pinned);
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 0;  // legacy encoder already auto-prepends BOS
    policy.prepend_bos = 1;
    REQUIRE(lsxcommon::BuildTokenizerArrowFiles(
                TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json", pinned, policy)
                .ok());
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*v, *m, db).ok());
    std::vector<int32_t> ids(64, -7);
    size_t cap = ids.size();
    const int32_t n = lsxcommon::arrow_tokenizer_encode(
        db, "hello", 5, ids.data(), &cap);
    REQUIRE(n > 0);
    ids.resize(static_cast<size_t>(n));
    CHECK(std::count(ids.begin(), ids.end(), db.bos_id) == 1);
    std::vector<int32_t> exact(ids.size(), -7);
    size_t exact_cap = exact.size();
    const int32_t exact_n = lsxcommon::arrow_tokenizer_encode(
        db, "hello", 5, exact.data(), &exact_cap);
    CHECK(exact_n == static_cast<int32_t>(ids.size()));
    CHECK(exact_cap == ids.size());
    CHECK(exact == ids);
    db = lsxcommon::ArrowTokenizerDb{};
    fs::remove_all(pinned);
}

TEST_CASE("BuildTokenizerArrowFiles parses array-format merges", "[tokenizer][convert]")
{
    // Regression: GLM-5.2 (and modern HF tokenizers) store "model.merges" as
    // arrays of two strings (["h","e"]) instead of DeepSeek's "h e" strings.
    // The converter must accept both; array merges were silently dropped.
    auto pinned = fs::temp_directory_path() / "logestix_tok_synth_arr";
    fs::remove_all(pinned);
    fs::create_directories(pinned);

    auto st = lsxcommon::BuildTokenizerArrowFiles(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok_arr.json", pinned);
    REQUIRE(st.ok());
    REQUIRE(fs::exists(pinned / "tokenizer_vocab.arrow"));
    REQUIRE(fs::exists(pinned / "tokenizer_merges.arrow"));

    auto m = lsxcommon::ReadRecordBatchFromFile(pinned / "tokenizer_merges.arrow");
    REQUIRE(m.ok());
    CHECK((*m)->num_rows() == 9);

    auto merges = lsxcommon::TokenizerMergesSchema::UnpackBatch(*m);
    REQUIRE(merges.ok());
    REQUIRE(merges->size() == 9);
    // "h e" (ids 107/104) -> "he" = 259, rank 0, same as the string form.
    bool found_he = false;
    for (auto &r : *merges) {
        if (r.merge_left == 107 && r.merge_right == 104) {
            CHECK(r.merge_token_id == 259);
            CHECK(r.merge_rank == 0);
            found_he = true;
        }
    }
    CHECK(found_he);

    fs::remove_all(pinned);
}

TEST_CASE("BuildTokenizerArrowFiles with FIM control tokens", "[tokenizer][convert]")
{
    // DeepSeek ships FIM tokens ("<|fim▁hole|>" etc.) in added_tokens with
    // "special": false and chars outside the GPT-2 byte table (U+FF5C/U+2581).
    // Regression: converter must succeed. They can never be produced by the
    // byte-level encoder, so they are kept as ordinary tokens carrying their
    // raw UTF-8 text — decode must emit them verbatim, never strip them.
    auto pinned = fs::temp_directory_path() / "logestix_tok_synth_fim";
    fs::remove_all(pinned);
    fs::create_directories(pinned);

    auto st = lsxcommon::BuildTokenizerArrowFiles(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok_fim.json", pinned);
    REQUIRE(st.ok());
    REQUIRE(fs::exists(pinned / "tokenizer_vocab.arrow"));
    REQUIRE(fs::exists(pinned / "tokenizer_merges.arrow"));

    auto rows = lsxcommon::TokenizerVocabSchema::UnpackBatch(
        *lsxcommon::ReadRecordBatchFromFile(pinned / "tokenizer_vocab.arrow"));
    REQUIRE(rows.ok());
    REQUIRE(rows->size() == 271);
    // FIM ids 268/269/270 are non-byte-level but NOT real specials; they must
    // keep their literal text and be decodable (is_special == 0).
    for (int32_t fid : {268, 269, 270}) {
        CHECK((*rows)[fid].is_special == 0);
        CHECK_FALSE((*rows)[fid].token_bytes.empty());
    }
    const std::string fim_hole(reinterpret_cast<const char *>(u8"\u003C\uFF5Cfim\u2581hole\uFF5C\u003E"));
    CHECK(std::string(reinterpret_cast<const char *>((*rows)[268].token_bytes.data()),
                      (*rows)[268].token_bytes.size()) == fim_hole);
    // Byte-level ids still map through the GPT-2 table.
    CHECK((*rows)[35].is_special == 0);
    CHECK((*rows)[35].token_bytes == std::vector<uint8_t>{0x20});
    // True specials (bos/eos/pad) stay marked.
    CHECK((*rows)[0].is_special == 1);
    CHECK((*rows)[1].is_special == 1);
    CHECK((*rows)[2].is_special == 1);

    auto m = lsxcommon::ReadRecordBatchFromFile(pinned / "tokenizer_merges.arrow");
    REQUIRE(m.ok());
    CHECK((*m)->num_rows() == 9);

    fs::remove_all(pinned);
}

#include <lsxcommon/tokenizer.h>
#include <arrow/io/file.h>

TEST_CASE("FIM control tokens decode verbatim", "[tokenizer][decode]")
{
    // Regression: non-byte-level control tokens must NOT be stripped from the
    // decoded text. Decoding the FIM ids must reproduce their literal UTF-8.
    auto pinned = fs::temp_directory_path() / "logestix_tok_synth_fim_db";
    fs::remove_all(pinned);
    fs::create_directories(pinned);
    auto st = lsxcommon::BuildTokenizerArrowFiles(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok_fim.json", pinned);
    REQUIRE(st.ok());
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(m.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*v, *m, db).ok());

    const int32_t ids[] = {268, 269, 270};
    std::string buf(64, '\0');
    size_t cap = buf.size();
    int32_t r = lsxcommon::arrow_tokenizer_decode(db, ids, 3, buf.data(), &cap);
    const std::string expect(
        reinterpret_cast<const char *>(u8"\u003C\uFF5Cfim\u2581hole\uFF5C\u003E"
                                       u8"\u003C\uFF5Cfim\u2581begin\uFF5C\u003E"
                                       u8"\u003C\uFF5Cfim\u2581end\uFF5C\u003E"));
    CHECK(r == 0);
    CHECK(cap == expect.size());
    CHECK(std::string(buf.data(), cap) == expect);

    v = nullptr;
    m = nullptr;
    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}

static fs::path BuildSyntheticDb(lsxcommon::ArrowTokenizerDb &db)
{
    auto pinned = fs::temp_directory_path() / "logestix_tok_synth_db";
    fs::remove_all(pinned);
    fs::create_directories(pinned);
    auto st = lsxcommon::BuildTokenizerArrowFiles(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json", pinned);
    REQUIRE(st.ok());
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(m.ok());
    auto lst = lsxcommon::load_tokenizer_metadata(*v, *m, db);
    REQUIRE(lst.ok());
    return pinned;
}

TEST_CASE("load_tokenizer_metadata from synthetic files", "[tokenizer][load]")
{
    lsxcommon::ArrowTokenizerDb db;
    auto pinned = BuildSyntheticDb(db);

    CHECK(db.valid());
    CHECK(db.vocab_size == 268);
    CHECK(db.merge_count == 9);
    CHECK(db.bos_id == 0);
    CHECK(db.eos_id == 1);
    CHECK(db.pad_id == 2);

    CHECK(db.byte_to_token_id[0x20] == 35);
    CHECK(db.byte_to_token_id[0x78] == 123);
    CHECK(db.byte_to_token_id[0x68] == 107);

    CHECK(db.token_offsets != nullptr);
    CHECK(db.token_bytes != nullptr);
    CHECK(db.token_offsets[35 + 1] - db.token_offsets[35] == 1);
    CHECK(db.token_bytes[db.token_offsets[35]] == 0x20);

    CHECK(db.is_special[0] == 1);
    CHECK(db.is_special[1] == 1);
    CHECK(db.is_special[2] == 1);
    CHECK(db.is_special[35] == 0);

    CHECK(db.merge_left != nullptr);
    CHECK(db.merge_right != nullptr);
    CHECK(db.merge_rank != nullptr);
    CHECK(db.merge_token_id != nullptr);
    // merges sorted by (left,right): row 0 is "\u0120 w" = (35,122), rank 4
    // (fixture merge #5); "h e" = (107,104) is rank 0 (fixture merge #1)
    CHECK(db.merge_left[0] == 35);
    CHECK(db.merge_right[0] == 122);
    CHECK(db.merge_rank[0] == 4);
    CHECK(db.merge_token_id[0] == 263);
    int he_idx = -1;
    for (int i = 0; i < db.merge_count; ++i) {
        if (db.merge_left[i] == 107 && db.merge_right[i] == 104) { he_idx = i; break; }
    }
    REQUIRE(he_idx >= 0);
    CHECK(db.merge_rank[he_idx] == 0);
    CHECK(db.merge_token_id[he_idx] == 259);

    lsxcommon::ArrowTokenizerDb bad;
    CHECK_FALSE(bad.valid());

    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}

#include <lsxcommon/pretokenizer.h>
#include <vector>
#include <string>

namespace {

std::vector<std::string> SplitWords(const std::string &text)
{
    lsxcommon::WordStream ws(text.data(), text.size());
    std::vector<std::string> out;
    lsxcommon::WordSpan w;
    while (ws.next(w))
        out.emplace_back(w.begin, w.length);
    CHECK(ws.error() == 0);
    return out;
}

} // namespace

TEST_CASE("WordStream GPT-2 word splits", "[tokenizer][pretokenizer]")
{
    using V = std::vector<std::string>;
    CHECK(SplitWords("hello world") == V{"hello", " world"});
    CHECK(SplitWords("  x") == V{" ", " x"});
    CHECK(SplitWords("a  b") == V{"a", " ", " b"});
    CHECK(SplitWords(" a") == V{" a"});
    CHECK(SplitWords("a ") == V{"a", " "});
    CHECK(SplitWords("trailing  ") == V{"trailing", "  "});
    CHECK(SplitWords("x  y  z") == V{"x", " ", " y", " ", " z"});
    CHECK(SplitWords("  leading spaces") == V{" ", " leading", " spaces"});
    CHECK(SplitWords("a b") == V{"a", " b"});
}

TEST_CASE("WordStream CRLF, numbers, CJK, gaps", "[tokenizer][pretokenizer]")
{
    using V = std::vector<std::string>;
    CHECK(SplitWords("\r\n") == V{"\r\n"});
    CHECK(SplitWords("\n\n") == V{"\n\n"});
    CHECK(SplitWords("1abc") == V{"1", "abc"});
    CHECK(SplitWords("a中b") == V{"a", "中", "b"});
    CHECK(SplitWords("12345") == V{"123", "45"});
    CHECK(SplitWords("a\x01") == V{"a", "\x01"});
    CHECK(SplitWords("a\x01\x02b") == V{"a", "\x01", "\x02b"});
    CHECK(SplitWords("!abc") == V{"!abc"});
    CHECK(SplitWords("a?x") == V{"a", "?x"});
    CHECK(SplitWords("a !") == V{"a", " !"});
}

TEST_CASE("WordStream applies the digit/CJK split before the main regex",
          "[tokenizer][pretokenizer]")
{
    using V = std::vector<std::string>;
    // The reference DeepSeek pre-tokenizer is a Sequence of three Split
    // stages: \p{N}{1,3} and CJK runs are isolated FIRST and the main regex
    // runs on the gaps between them. The gap therefore ends where the next
    // isolated run begins, so the whitespace lookahead sees EOF and keeps a
    // run of spaces whole ("a  1" -> ["a", "  ", "1"]); running the main
    // matcher against the whole buffer instead splits it into two spaces.
    CHECK(SplitWords("a  1") == V{"a", "  ", "1"});
    CHECK(SplitWords("x   9") == V{"x", "   ", "9"});
    CHECK(SplitWords("1  2") == V{"1", "  ", "2"});
    CHECK(SplitWords("a  中") == V{"a", "  ", "中"});
    CHECK(SplitWords("x  中  1") == V{"x", "  ", "中", "  ", "1"});
    // A newline still terminates the whitespace run at the newline itself.
    CHECK(SplitWords("a  \n1") == V{"a", "  \n", "1"});
}

TEST_CASE("Llama3WordStream keeps a contraction suffix before more letters",
          "[tokenizer][pretokenizer]")
{
    auto split = [](const char *text) {
        lsxcommon::Llama3WordStream ws(text, std::strlen(text));
        lsxcommon::WordSpan w;
        std::vector<std::string> out;
        while (ws.next(w)) out.emplace_back(w.begin, w.length);
        REQUIRE(ws.error() == 0);
        return out;
    };
    // The o200k/Llama-3 pattern's optional contraction is greedy and has no
    // "not followed by a letter" constraint.
    CHECK(split("majnf'mpRKP") ==
          std::vector<std::string>{"majnf'm", "p", "RKP"});
    CHECK(split("we'll") == std::vector<std::string>{"we'll"});
}

TEST_CASE("WordStream single-stage mode keeps the whole whitespace run split",
          "[tokenizer][pretokenizer]")
{
    // tiktoken/Kimi apply ONE combined pattern: no digit/CJK isolation stage,
    // so "  " before a digit is two pieces, unlike the three-stage check above.
    lsxcommon::WordStream ws("a  1", 4, /*three_stage_split=*/false);
    lsxcommon::WordSpan w;
    std::vector<std::string> out;
    while (ws.next(w)) out.emplace_back(w.begin, w.length);
    REQUIRE(ws.error() == 0);
    CHECK(out == std::vector<std::string>{"a", " ", " ", "1"});
}

TEST_CASE("QwenWordStream single-stage splits", "[tokenizer][pretokenizer]")
{
    auto split = [](const char *text) {
        lsxcommon::QwenWordStream ws(text, std::strlen(text));
        lsxcommon::WordSpan w;
        std::vector<std::string> out;
        while (ws.next(w)) out.emplace_back(w.begin, w.length);
        REQUIRE(ws.error() == 0);
        return out;
    };
    using V = std::vector<std::string>;
    // Reference pieces from Qwen3.5-9B tokenizer.json.
    CHECK(split("a  1") == V{"a", " ", " ", "1"});
    CHECK(split("a  中") == V{"a", " ", " 中"});
    CHECK(split("getUserName") == V{"getUserName"});
    CHECK(split("DON'T it's") == V{"DON", "'T", " it", "'s"});
    CHECK(split("12345") == V{"1", "2", "3", "4", "5"});
    CHECK(split("snake_case") == V{"snake", "_case"});
    CHECK(split("a/b/c") == V{"a", "/b", "/c"});
    CHECK(split("it'something") == V{"it", "'s", "omething"});
    CHECK(split(" 1") == V{" ", "1"});
    CHECK(split("x   9") == V{"x", "  ", " ", "9"});
}

TEST_CASE("KimiWordStream isolates Han and takes the contraction",
          "[tokenizer][pretokenizer]")
{
    auto split = [](const char *text) {
        lsxcommon::KimiWordStream ws(text, std::strlen(text));
        lsxcommon::WordSpan w;
        std::vector<std::string> out;
        while (ws.next(w)) out.emplace_back(w.begin, w.length);
        REQUIRE(ws.error() == 0);
        return out;
    };
    using V = std::vector<std::string>;
    CHECK(split("majnf'mpRKP") == V{"majnf'm", "p", "RKP"});
    CHECK(split("中文ab") == V{"中文", "ab"});
    CHECK(split("a  1") == V{"a", " ", " ", "1"});
    CHECK(split("getUserName") == V{"get", "User", "Name"});
}

TEST_CASE("Gpt2WordStream single-stage splits", "[tokenizer][pretokenizer]")
{
    auto split = [](const char *text) {
        lsxcommon::Gpt2WordStream ws(text, std::strlen(text));
        lsxcommon::WordSpan w;
        std::vector<std::string> out;
        while (ws.next(w)) out.emplace_back(w.begin, w.length);
        REQUIRE(ws.error() == 0);
        return out;
    };
    using V = std::vector<std::string>;
    // Reference pieces from GLM-5.3-Flash / phi-4 tokenizer.json.
    CHECK(split("a  1") == V{"a", " ", " ", "1"});
    CHECK(split("getUserName") == V{"getUserName"});
    CHECK(split("DON'T it's") == V{"DON", "'T", " it", "'s"});
    CHECK(split("12345") == V{"123", "45"});
    CHECK(split("snake_case") == V{"snake", "_case"});
    CHECK(split("a/b/c") == V{"a", "/b", "/c"});
    CHECK(split("it'something") == V{"it", "'s", "omething"});
}

TEST_CASE("MistralWordStream single-stage splits", "[tokenizer][pretokenizer]")
{
    auto split = [](const char *text) {
        lsxcommon::MistralWordStream ws(text, std::strlen(text));
        lsxcommon::WordSpan w;
        std::vector<std::string> out;
        while (ws.next(w)) out.emplace_back(w.begin, w.length);
        REQUIRE(ws.error() == 0);
        return out;
    };
    using V = std::vector<std::string>;
    // Reference pieces from Mistral-Small-4 tokenizer.json.
    CHECK(split("a  1") == V{"a", " ", " ", "1"});
    CHECK(split("getUserName") == V{"get", "User", "Name"});
    CHECK(split("DON'T it's") == V{"DON", "'T", " it", "'s"});
    CHECK(split("12345") == V{"1", "2", "3", "4", "5"});
    CHECK(split("snake_case") == V{"snake", "_case"});
    CHECK(split("it'something") == V{"it", "'something"});
}

TEST_CASE("Gpt2OriginalWordStream single-stage splits",
          "[tokenizer][pretokenizer]")
{
    auto split = [](const char *text) {
        lsxcommon::Gpt2OriginalWordStream ws(text, std::strlen(text));
        lsxcommon::WordSpan w;
        std::vector<std::string> out;
        while (ws.next(w)) out.emplace_back(w.begin, w.length);
        REQUIRE(ws.error() == 0);
        return out;
    };
    using V = std::vector<std::string>;
    // Reference pieces from granite-4.2-30b tokenizer.json (original GPT-2
    // ByteLevel pattern: case-sensitive contractions, literal space prefix).
    CHECK(split("a  1") == V{"a", " ", " 1"});
    CHECK(split("a  中") == V{"a", " ", " 中"});
    CHECK(split("getUserName") == V{"getUserName"});
    CHECK(split("DON'T it's") == V{"DON", "'", "T", " it", "'s"});
    CHECK(split("12345") == V{"12345"});
    CHECK(split("snake_case") == V{"snake", "_", "case"});
    CHECK(split("a/b/c") == V{"a", "/", "b", "/", "c"});
    CHECK(split("a\n\nb") == V{"a", "\n", "\n", "b"});
    CHECK(split("'mp") == V{"'m", "p"});
}

TEST_CASE("NfcNormalize canonical composition", "[tokenizer][unicode]")
{
    auto nfc = [](const char *s, size_t n) {
        return lsxcommon::unicode::NfcNormalize(std::string_view(s, n));
    };
    CHECK(nfc("e\xCC\x81", 3) == "\xC3\xA9");            // e + acute -> é
    CHECK(nfc("A\xCC\x8A", 3) == "\xC3\x85");            // A + ring -> Å
    CHECK(nfc("\xE2\x84\xAB", 3) == "\xC3\x85");         // ÅNGSTRÖM -> Å
    CHECK(nfc("\xE1\x84\x80\xE1\x85\xA1", 6) ==
          "\xEA\xB0\x80");                              // Hangul L + V -> 가
    CHECK(nfc("\xEA\xB0\x80\xE1\x86\xA8", 6) ==
          "\xEA\xB0\x81");                              // Hangul LV + T -> 각
    // Canonical ordering: ccc(0315)=232 > ccc(0300)=230, so 0300 moves first
    // and composes with 'a'; 0315 stays.
    CHECK(nfc("a\xCC\x95\xCC\x80", 5) == "\xC3\xA0\xCC\x95");
    // Blocked composition: e + acute + dot-below reorders dot-below (220)
    // before acute (230); e+dot composes, the acute does not.
    CHECK(nfc("e\xCC\x81\xCC\xA3", 5) == "\xE1\xBA\xB9\xCC\x81");
    // Composition exclusion (U+0915 + U+093C must NOT recompose).
    CHECK(nfc("\xE0\xA4\x95\xE0\xA4\xBC", 6) ==
          "\xE0\xA4\x95\xE0\xA4\xBC");
    // Already-composed input is unchanged.
    CHECK(nfc("\xE1\xB8\x94", 3) == "\xE1\xB8\x94");
    CHECK(nfc("plain ASCII", 11) == "plain ASCII");
    // Malformed UTF-8 is returned untouched (the encoder rejects it later).
    CHECK(nfc("a\xFF", 2) == "a\xFF");
    // Idempotence.
    const std::string once = nfc("e\xCC\x81\xCC\xA3", 5);
    CHECK(nfc(once.data(), once.size()) == once);
}

TEST_CASE("raw-text BPE bridge (tokenizer_kind 11, Gemma-4)",
          "[tokenizer][convert]")
{
    auto dir = fs::temp_directory_path() / "logestix_tok_gemma_raw";
    fs::remove_all(dir);
    fs::create_directories(dir);
    lsxcommon::TokenizerSpecialPolicy policy;
    policy.pretokenizer = 9;
    policy.bos_id = 1;
    REQUIRE(lsxcommon::BuildTokenizerArrowFiles(
                TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json", dir,
                policy)
                .ok());
    auto v = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*v, *m, db).ok());
    CHECK(db.tokenizer_kind == 11);
    CHECK(db.byte_fallback == 1);
    CHECK(db.add_dummy_prefix == 0);

    auto encode = [&](const char *text, size_t n) {
        std::vector<int32_t> ids(64, 0);
        size_t cap = ids.size();
        const int32_t rc =
            lsxcommon::arrow_tokenizer_encode(db, text, n, ids.data(), &cap);
        REQUIRE(rc >= 0);
        ids.resize(static_cast<size_t>(rc));
        return ids;
    };
    auto decode = [&](std::vector<int32_t> ids) {
        std::string out(64, '\0');
        size_t cap = out.size();
        REQUIRE(lsxcommon::arrow_tokenizer_decode(db, ids.data(), ids.size(),
                                                  out.data(), &cap) == 0);
        out.resize(cap);
        return out;
    };
    CHECK(encode(" ab", 3) == std::vector<int32_t>{9});   // ▁ab, one piece
    CHECK(encode("a b", 3) == std::vector<int32_t>{5, 4, 6});
    CHECK(encode("<|bos|>a", 8) == std::vector<int32_t>{1, 5});
    // U+00E9 has no piece: UTF-8 bytes C3 A9 fall back to <0xC3>/<0xA9>.
    CHECK(encode("\xC3\xA9", 2) == std::vector<int32_t>{205, 179});
    CHECK(decode({9}) == " ab");
    CHECK(decode({1, 5}) == "a");

    db = lsxcommon::ArrowTokenizerDb{};
    fs::remove_all(dir);
}

TEST_CASE("NFC normalizer is recorded and applied by the encoder",
          "[tokenizer][convert]")
{
    // The reference pipeline normalizes before pre-tokenization: a decomposed
    // accent must encode exactly like its composed form.
    std::ifstream in(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json");
    REQUIRE(in.good());
    std::string json((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    const std::string empty_norm =
        "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[]}";
    REQUIRE(json.find(empty_norm) != std::string::npos);
    json.replace(json.find(empty_norm), empty_norm.size(),
                 "\"normalizer\":{\"type\":\"NFC\"}");

    auto dir = fs::temp_directory_path() / "logestix_tok_nfc";
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream out(dir / "tok.json");
        out << json;
    }
    REQUIRE(lsxcommon::BuildTokenizerArrowFiles((dir / "tok.json").string(),
                                                dir)
                .ok());
    auto v = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (dir / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*v, *m, db).ok());
    CHECK(db.normalize_nfc == 1);

    auto encode = [&](const char *text, size_t n) {
        std::vector<int32_t> ids(64, 0);
        size_t cap = ids.size();
        const int32_t rc =
            lsxcommon::arrow_tokenizer_encode(db, text, n, ids.data(), &cap);
        REQUIRE(rc >= 0);
        ids.resize(static_cast<size_t>(rc));
        return ids;
    };
    CHECK(encode("e\xCC\x81", 3) == encode("\xC3\xA9", 2));
    CHECK(encode("A\xCC\x8A", 3) == encode("\xC3\x85", 2));

    // The unmodified fixture has no NFC normalizer.
    auto dir2 = fs::temp_directory_path() / "logestix_tok_no_nfc";
    fs::remove_all(dir2);
    fs::create_directories(dir2);
    REQUIRE(lsxcommon::BuildTokenizerArrowFiles(
                TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json", dir2)
                .ok());
    auto v2 = arrow::io::MemoryMappedFile::Open(
        (dir2 / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto m2 = arrow::io::MemoryMappedFile::Open(
        (dir2 / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(v2.ok());
    REQUIRE(m2.ok());
    lsxcommon::ArrowTokenizerDb db2;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*v2, *m2, db2).ok());
    CHECK(db2.normalize_nfc == 0);

    db = lsxcommon::ArrowTokenizerDb{};
    db2 = lsxcommon::ArrowTokenizerDb{};
    fs::remove_all(dir);
    fs::remove_all(dir2);
}

TEST_CASE("WordStream rejects malformed UTF-8", "[tokenizer][pretokenizer]")
{
    lsxcommon::WordStream ws("a\xffz", 3);
    lsxcommon::WordSpan w;
    REQUIRE(ws.next(w));                     // "a"
    CHECK(std::string(w.begin, w.length) == "a");
    CHECK_FALSE(ws.next(w));                 // stops at bad byte
    CHECK(ws.error() != 0);
}

TEST_CASE("arrow_tokenizer_encode synthetic goldens", "[tokenizer][encode]")
{
    lsxcommon::ArrowTokenizerDb db;
    auto pinned = BuildSyntheticDb(db);

    struct Case { const char *text; std::vector<int32_t> ids; };
    const Case cases[] = {
        {"hello world", {0, 262, 267}},
        {"hello", {0, 262}},
        {"  x", {0, 35, 35, 123}},
        {" a", {0, 35, 100}},
        {"a ", {0, 100, 35}},
        {"a b", {0, 100, 35, 101}},
        {"a  b", {0, 100, 35, 35, 101}},
        {"x  y  z", {0, 123, 35, 35, 124, 35, 35, 125}},
        {"trailing  ", {0, 119, 117, 100, 108, 111, 108, 113, 106, 35, 35}},
        {"  leading spaces",
         {0, 35, 35, 111, 104, 100, 103, 108, 113, 106, 35, 118, 115, 100, 102, 104, 118}},
    };
    for (const auto &c : cases) {
        std::vector<int32_t> out(64, -7);
        size_t cap = out.size();
        int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, c.text, std::strlen(c.text), out.data(), &cap);
        REQUIRE(n == static_cast<int32_t>(c.ids.size()));
        CHECK(cap == c.ids.size());
        CHECK(std::equal(out.begin(), out.begin() + n, c.ids.begin()));
    }

    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}

TEST_CASE("arrow_tokenizer_decode round-trip and specials", "[tokenizer][decode]")
{
    lsxcommon::ArrowTokenizerDb db;
    auto pinned = BuildSyntheticDb(db);

    // round-trip: bos (special) is skipped, raw bytes come back
    {
        std::vector<int32_t> ids(64, -7);
        size_t cap = ids.size();
        int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, "hello world", 11, ids.data(), &cap);
        REQUIRE(n == 3);
        std::string buf(64, '\0');
        size_t ocap = buf.size();
        int32_t r = lsxcommon::arrow_tokenizer_decode(
            db, ids.data(), static_cast<size_t>(n), buf.data(), &ocap);
        CHECK(r == 0);
        CHECK(ocap == 11);
        CHECK(std::string(buf.data(), ocap) == "hello world");
    }

    // special token in the middle is skipped
    {
        const int32_t ids[] = {100, 0, 101};
        std::string buf(64, '\0');
        size_t ocap = buf.size();
        int32_t r = lsxcommon::arrow_tokenizer_decode(db, ids, 3, buf.data(), &ocap);
        CHECK(r == 0);
        CHECK(ocap == 2);
        CHECK(std::string(buf.data(), ocap) == "ab");
    }

    // two spaces decode back to "  x"
    {
        const int32_t ids[] = {0, 35, 35, 123};
        std::string buf(64, '\0');
        size_t ocap = buf.size();
        int32_t r = lsxcommon::arrow_tokenizer_decode(db, ids, 4, buf.data(), &ocap);
        CHECK(r == 0);
        CHECK(ocap == 3);
        CHECK(std::string(buf.data(), ocap) == "  x");
    }

    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}

// A byte-level vocabulary maps every raw byte to a token whose value IS that
// byte, so the model can legitimately emit a token that decodes to a lone lead
// or continuation byte — measured on gemma-4-26B-A4B-it: 125 such entries,
// byte_to_token_id[0xE9] pointing at the one-byte 0xE9 token. Answer text like
// that cannot be framed again: arrow_tokenizer_encode rejects it with rc=-1 and
// BuildConversationInputIds fails, which is what silently drops every follow-up
// question of a chat. Decode must therefore always hand back valid UTF-8.
TEST_CASE("arrow_tokenizer_decode never emits undecodable bytes",
          "[tokenizer][decode]")
{
    lsxcommon::ArrowTokenizerDb db;
    auto pinned = BuildSyntheticDb(db);   // real mmaps, so valid() holds

    static const uint8_t kBytes[] = {'a', 0xE9, 'b'};
    static const int64_t kOffsets[] = {0, 1, 2, 3};
    static const uint8_t kSpecial[] = {0, 0, 0};
    static const int32_t kMergeL[] = {0}, kMergeR[] = {1};
    static const int32_t kMergeRank[] = {0}, kMergeTok[] = {0};
    db.token_bytes = kBytes;
    db.token_offsets = kOffsets;
    db.is_special = kSpecial;
    db.merge_left = kMergeL;
    db.merge_right = kMergeR;
    db.merge_rank = kMergeRank;
    db.merge_token_id = kMergeTok;
    db.merge_count = 1;
    db.vocab_size = 3;
    db.tokenizer_kind = 0;
    // Real byte-level vocabs expose all 256 bytes (measured on
    // gemma-4-26B-A4B-it: byte_to_token_id populated 256/256), so the encoder
    // can frame any byte sequence the decoder may emit. Without full coverage
    // the round-trip check below would fail on the fixture, not on the decoder.
    for (int b = 0; b < 256; ++b) db.byte_to_token_id[b] = 0;
    db.byte_to_token_id[0x61] = 0;
    db.byte_to_token_id[0xE9] = 1;
    db.byte_to_token_id[0x62] = 2;
    REQUIRE(db.valid());

    const auto decode = [&db](std::vector<int32_t> ids, std::string& out) {
        out.assign(256, '\0');
        size_t ocap = out.size();
        const int32_t r = lsxcommon::arrow_tokenizer_decode(
            db, ids.data(), ids.size(), out.data(), &ocap);
        if (r != 0) return r;
        out.resize(ocap);
        return 0;
    };

    // Regression (Debug-only stack-smashing abort): a byte that ends a pending
    // sequence AND is itself undecodable makes one Feed() emit two replacement
    // characters. [0xE9, 'a'] is that case - the lead byte opens a sequence, the
    // ASCII byte cannot continue it, so the decoder must emit U+FFFD and then
    // reprocess 'a' from a clean state. The counting pass used to size its
    // scratch at one replacement and overflowed it.
    {
        std::string text;
        REQUIRE(decode({1, 0}, text) == 0);   // 0xE9 then 'a'
        CHECK(text == "\xEF\xBF\xBD" "a");
        REQUIRE(decode({1, 1}, text) == 0);   // two undecodable bytes
        CHECK(text == "\xEF\xBF\xBD\xEF\xBF\xBD");
        REQUIRE(decode({1, 0, 2}, text) == 0); // lead, ASCII, 'b'
        CHECK(text == "\xEF\xBF\xBD" "ab");
    }

    // A lone 0xE9 is not a UTF-8 sequence: it must be replaced, not passed on.
    {
        std::string text;
        REQUIRE(decode({1}, text) == 0);
        INFO("decoded " << text.size() << " byte(s)");
        CHECK(text == "\xEF\xBF\xBD");            // U+FFFD
        // And the chat invariant: whatever decode emits must frame again.
        std::vector<int32_t> ids(64);
        size_t cap = ids.size();
        CHECK(lsxcommon::arrow_tokenizer_encode(db, text.data(), text.size(),
                                               ids.data(), &cap) >= 0);
    }

    // Same byte surrounded by real text — the text must survive intact.
    {
        std::string text;
        REQUIRE(decode({0, 1, 2}, text) == 0);
        CHECK(text == "a\xEF\xBF\xBD" "b");
    }

    // A codepoint split across two byte tokens is NOT an error: byte-fallback
    // pieces legitimately assemble multi-byte sequences and must pass through.
    {
        static const uint8_t kSplit[] = {0xC3, 0xA9};
        static const int64_t kSplitOff[] = {0, 1, 2};
        db.token_bytes = kSplit;
        db.token_offsets = kSplitOff;
        std::string text;
        REQUIRE(decode({0, 1}, text) == 0);
        CHECK(text == "\xC3\xA9");                // "é" intact
    }

    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}

// Same contract for the SentencePiece-BPE branch (tokenizer_kind == 1, the
// bridge the alice family uses). There the decode step deliberately expands a
// <0xHH> piece to the raw byte it stands for, so it can emit lone lead and
// continuation bytes exactly like the byte-level branch did — and the framing
// round-trip breaks in the same way. Byte-fallback pieces that legitimately
// assemble a codepoint must still survive.
TEST_CASE("sp-bpe decode never emits undecodable bytes", "[tokenizer][decode]")
{
    lsxcommon::ArrowTokenizerDb db;
    auto pinned = BuildSyntheticDb(db);

    // id0 "a", id1 "<0x97>" (byte-fallback piece), id2 "b", id3 "<0xC3>",
    // id4 "<0xA9>" — the last two assemble "é" across two pieces.
    static const char kPieces[] = "a" "<0x97>" "b" "<0xC3>" "<0xA9>";
    static const int64_t kOff[] = {0, 1, 7, 8, 14, 20};
    static const uint8_t kSpecial[] = {0, 0, 0, 0, 0};
    db.token_bytes = reinterpret_cast<const uint8_t *>(kPieces);
    db.token_offsets = kOff;
    db.is_special = kSpecial;
    db.vocab_size = 5;
    db.tokenizer_kind = 1;
    for (int b = 0; b < 256; ++b) db.byte_to_token_id[b] = 0;
    REQUIRE(db.valid());

    const auto decode = [&db](std::vector<int32_t> ids, std::string& out) {
        out.assign(256, '\0');
        size_t ocap = out.size();
        const int32_t r = lsxcommon::arrow_tokenizer_decode(
            db, ids.data(), ids.size(), out.data(), &ocap);
        if (r != 0) return r;
        out.resize(ocap);
        return 0;
    };

    {
        std::string text;
        REQUIRE(decode({1}, text) == 0);
        CHECK(text == "\xEF\xBF\xBD");            // U+FFFD, not a lone 0x97
    }
    {
        std::string text;
        REQUIRE(decode({0, 1, 2}, text) == 0);
        CHECK(text == "a\xEF\xBF\xBD" "b");
    }
    {
        std::string text;                          // "é" from two pieces
        REQUIRE(decode({3, 4}, text) == 0);
        CHECK(text == "\xC3\xA9");
    }

    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}

TEST_CASE("arrow_tokenizer_decode error codes", "[tokenizer][decode]")
{
    lsxcommon::ArrowTokenizerDb db;
    auto pinned = BuildSyntheticDb(db);

    // capacity too small -> -2, reports required count
    {
        const int32_t ids[] = {0, 262, 267};
        std::string buf(2, '\0');
        size_t ocap = buf.size();
        int32_t r = lsxcommon::arrow_tokenizer_decode(db, ids, 3, buf.data(), &ocap);
        CHECK(r == -2);
        CHECK(ocap == 11);
    }

    // out-of-range id -> -1
    {
        const int32_t ids[] = {999};
        char buf[16];
        size_t ocap = 16;
        CHECK(lsxcommon::arrow_tokenizer_decode(db, ids, 1, buf, &ocap) == -1);
    }

    // default-constructed db -> -1
    {
        lsxcommon::ArrowTokenizerDb bad;
        const int32_t ids[] = {0};
        char buf[16];
        size_t ocap = 16;
        CHECK(lsxcommon::arrow_tokenizer_decode(bad, ids, 1, buf, &ocap) == -1);
    }

    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}

TEST_CASE("arrow_tokenizer_encode error codes", "[tokenizer][encode]")
{
    lsxcommon::ArrowTokenizerDb db;
    auto pinned = BuildSyntheticDb(db);

    // capacity too small -> -2, *max_out_len reports the required count
    std::vector<int32_t> small(2, -7);
    size_t cap = small.size();
    int32_t r = lsxcommon::arrow_tokenizer_encode(db, "hello world", 11, small.data(), &cap);
    CHECK(r == -2);
    CHECK(cap == 3);

    // A 600-byte run is ordinary input (long identifiers, base64, minified
    // code) and the reference tokenizer has no such limit: it must encode.
    std::string long_word(600, 'a');
    std::vector<int32_t> big(700, -7);
    cap = big.size();
    r = lsxcommon::arrow_tokenizer_encode(db, long_word.data(), long_word.size(), big.data(), &cap);
    CHECK(r > 0);
    // Only a run beyond kMaxWordBytes is rejected -> -3.
    std::string huge(lsxcommon::kMaxWordBytes + 1, 'a');
    std::vector<int32_t> huge_out(lsxcommon::kMaxWordBytes + 16, -7);
    cap = huge_out.size();
    r = lsxcommon::arrow_tokenizer_encode(db, huge.data(), huge.size(), huge_out.data(), &cap);
    CHECK(r == -3);

    // default-constructed db -> -1
    lsxcommon::ArrowTokenizerDb bad;
    std::vector<int32_t> out(16, -7);
    cap = out.size();
    r = lsxcommon::arrow_tokenizer_encode(bad, "x", 1, out.data(), &cap);
    CHECK(r == -1);

    // active-db overload
    lsxcommon::set_active_tokenizer_db(&db);
    std::vector<int32_t> out2(16, -7);
    cap = out2.size();
    r = lsxcommon::arrow_tokenizer_encode("hello", 5, out2.data(), &cap);
    CHECK(r == 2);
    CHECK(out2[0] == 0);
    CHECK(out2[1] == 262);
    lsxcommon::set_active_tokenizer_db(nullptr);
    cap = out2.size();
    r = lsxcommon::arrow_tokenizer_encode("hello", 5, out2.data(), &cap);
    CHECK(r == -1);

    db = lsxcommon::ArrowTokenizerDb{};   // release mmap handles before deleting files
    fs::remove_all(pinned);
}
