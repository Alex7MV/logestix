// Qwen4-35B-A3B loader tests: the converted artifact's PLE row space, shard
// mapping and index round-trip, on a synthetic tree (no vault loads — loader
// stages never touch real weights).
#include <catch2/catch_test_macros.hpp>

#include "test_qwen_moe_v4_fixture.h"

#include "lsxcommon/qwen_moe_exp_load.h"
#include "lsxcommon/qwen_moe_v4_convert.h"
#include "qwen_moe_v4_constants.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;
using namespace lsxcommon::qwen_moe_exp;

namespace {

struct Tree {
    fs::path in;
    fs::path out;
    Tree()
        : in(fs::temp_directory_path() / "lsx_q4_load_in"),
          out(fs::temp_directory_path() / "lsx_q4_load_out")
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
        fs::create_directories(out);
        qwen_moe_v4_test::SetEnv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1");
        qwen_moe_v4_test::BuildCheckpoint(in);
        auto st = lsxcommon::qwen_moe_v4::ConvertQwen4MoeModel(in.string(),
                                                              out.string());
        qwen_moe_v4_test::UnsetEnv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        REQUIRE(st.ok());
    }
    ~Tree()
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
    }
};

} // namespace

TEST_CASE("v4 loader reproduces the row space the converter wrote",
          "[qwen-v4-loader]")
{
    Tree t;
    ExpPinnedWeights pw;
    std::string err;
    {
        REQUIRE(LoadQwen4ExpDenseWeights(t.out.string(), pw, nullptr, err));
    }
    const auto &c = qwen_moe_v4_test::V4Cfg();
    // Row-space inputs survive the index round-trip: these two are what the
    // shard arithmetic depends on.
    REQUIRE(pw.exp_top.make_ngram_divisor == 512);
    REQUIRE(pw.exp_top.ple_seed == c.seed);
    // PLE geometry at this member's head shape.
    const int heads = (c.ngram_size - 1) * c.heads_per_ngram;
    REQUIRE(pw.ple_meta.num_heads == heads);
    REQUIRE(pw.ple_meta.head_dim == c.ple_embed_dim / heads);
    REQUIRE(pw.ple_meta.split_parts == c.split_ngram_parts);
    REQUIRE(pw.ple_meta.padded_vocab % 512 == 0);
    // The padded row space is the smallest multiple of 512 covering the primes.
    int64_t total = 0;
    for (int h = 0; h < heads; ++h)
        total += FindNthPrimeAfter(c.ngram_vocab_size_base - 1, h + 1);
    REQUIRE(pw.ple_meta.padded_vocab >= total);
    REQUIRE(pw.ple_meta.padded_vocab - total < 512);
    pw.Free();
}

TEST_CASE("v4 loader maps every PLE shard row into the padded space",
          "[qwen-v4-loader]")
{
    Tree t;
    ExpPinnedWeights pw;
    std::string err;
    REQUIRE(LoadQwen4ExpDenseWeights(t.out.string(), pw, nullptr, err));

    std::vector<ExpPleShardView> shards(
        static_cast<size_t>(pw.exp_top.split_ngram_parts));
    REQUIRE(LoadQwen4ExpPleShards(t.out.string(), pw, shards.data(), err));

    const auto &meta = pw.ple_meta;
    REQUIRE(meta.split_parts == static_cast<int>(shards.size()));
    // Every shard is mapped and non-empty, and every flat padded row resolves
    // to a shard that holds it.
    for (const auto &s : shards) {
        REQUIRE(s.data != nullptr);
        REQUIRE(s.bytes > 0);
    }
    const int64_t rows_per = meta.padded_vocab / meta.split_parts;
    REQUIRE(rows_per > 0);
    for (int64_t flat : {int64_t{0}, rows_per - 1, rows_per,
                         meta.padded_vocab - 1}) {
        const auto loc = PleLocateRow(flat, meta.padded_vocab, meta.split_parts);
        INFO("flat " << flat);
        REQUIRE(loc.shard >= 0);
        REQUIRE(loc.shard < static_cast<int>(shards.size()));
        REQUIRE(loc.row >= 0);
        REQUIRE(loc.row < rows_per);
        // The row must fit inside the mapped shard at this head width.
        REQUIRE((loc.row + 1) * meta.head_dim * 2 <=
                static_cast<int64_t>(shards[static_cast<size_t>(loc.shard)].bytes));
    }
    pw.Free();
}

TEST_CASE("v4 loader sizes the LRU from this member's context footprint",
          "[qwen-v4-loader]")
{
    Tree t;
    ExpPinnedWeights pw;
    std::string err;
    REQUIRE(LoadQwen4ExpDenseWeights(t.out.string(), pw, nullptr, err));

    // The reserve is charged on every Load and decides how many experts stay
    // resident, so it must describe THIS model's arena. A member with a
    // 2048-wide gather must reserve less than one with 2560.
    auto wide = pw.exp_top;
    wide.ple_embed_dim = 2560;
    const int seq = 2688;
    REQUIRE(GenContextBytes(pw.exp_top, seq) > 0);
    REQUIRE(GenContextBytes(pw.exp_top, seq) < GenContextBytes(wide, seq));

    // And the slot count it produces is at least 1 for a plausible card.
    const int slots = SizeExpertCacheSlots(/*free=*/8ull << 30,
                                          /*per_expert=*/2ull << 20,
                                          /*total=*/256, seq, /*pct=*/100,
                                          /*resident=*/0, &pw.exp_top);
    REQUIRE(slots >= 1);
    REQUIRE(slots <= 256);
    pw.Free();
}

TEST_CASE("v4 loader refuses a tree whose index declares another divisor",
          "[qwen-v4-loader]")
{
    // The index is the artifact's own record of the row space. If it disagrees
    // with the shard layout the loader would read the wrong embeddings, which
    // looks like a bad model rather than a bad artifact, so the plan rejects it.
    Tree t;
    const fs::path idx = t.out / "model.index.json";
    {
        std::ifstream in(idx);
        std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
        const std::string from = "\"make_ngram_vocab_size_divisible_by\": 512";
        const std::string to = "\"make_ngram_vocab_size_divisible_by\": 0";
        const auto pos = text.find(from);
        REQUIRE(pos != std::string::npos);
        text.replace(pos, from.size(), to);
        std::ofstream out(idx, std::ios::trunc);
        out << text;
    }
    ExpPinnedWeights pw;
    std::string err;
    REQUIRE_FALSE(LoadQwen4ExpDenseWeights(t.out.string(), pw, nullptr, err));
    REQUIRE_FALSE(err.empty());
    pw.Free();
}
