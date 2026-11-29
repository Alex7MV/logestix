// Cosmos3-Edge loader (label `load`, synthetic converted tree).
//
// Two things this file exists to catch, both of which load "successfully" as
// silent wrongness otherwise: a fused q|k|v record whose row order is not
// [q | k | v], and an untied lm_head aliased onto embed_tokens.
#include <catch2/catch_all.hpp>

#include <lsxcommon/cosmos_dense_convert.h>
#include <lsxcommon/cosmos_dense_load.h>

#include "test_cosmos_dense_fixture.h"

#include <cstdlib>
#include <filesystem>
#include <string>

using namespace lsxcommon;

namespace {

namespace fs = std::filesystem;

fs::path ConvertFixture(const std::string &tag, int num_layers = 2)
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(num_layers);
    const fs::path out =
        fs::temp_directory_path() / ("cosmos_load_" + tag + "_" +
                                     std::to_string(::getpid()));
    fs::remove_all(out);
    fs::create_directories(out);
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    REQUIRE(st.ok());
    return out;
}

} // namespace

TEST_CASE("cosmos loader uploads every plate and reports the resident bytes",
          "[load][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto &c = cosmotest::TestCfg();
    const auto tree = ConvertFixture("ok");

    cosmos::CosmosPinnedWeights pw;
    std::string err;
    REQUIRE(cosmos::LoadCosmosPinnedWeights(tree.string(), pw, nullptr, &err));
    INFO(err);
    REQUIRE(pw.layers.size() == 2);

    // Shapes come from the artifact, and the fused record must be [Q | K | V].
    CHECK(pw.embed.rows == c.vocab_size);
    CHECK(pw.embed.cols == c.hidden_size);
    CHECK(pw.head.rows == c.vocab_size);
    CHECK(pw.head.cols == c.hidden_size);
    // Untied: two distinct device buffers, not one plane named twice.
    CHECK(pw.embed.d_data != pw.head.d_data);
    CHECK(pw.final_norm_size == c.hidden_size);
    CHECK(pw.embed.dtype == gemv::LxDtype::kF16);
    CHECK(pw.head.dtype == gemv::LxDtype::kF16);

    const int q = cosmotest::QSize();
    const int kv = cosmotest::KVSize();
    for (const auto &lw : pw.layers) {
        CHECK(lw.qkv.rows == q + 2 * kv);
        CHECK(lw.qkv.cols == c.hidden_size);
        CHECK(lw.o.rows == c.hidden_size);
        CHECK(lw.o.cols == q);
        CHECK(lw.up.rows == c.intermediate_size);
        CHECK(lw.up.cols == c.hidden_size);
        CHECK(lw.down.rows == c.hidden_size);
        CHECK(lw.down.cols == c.intermediate_size);
        CHECK(lw.norm_size == c.hidden_size);
        CHECK(lw.d_input_norm != nullptr);
        CHECK(lw.d_post_norm != nullptr);
    }

    // Resident accounting counts every uploaded plate: embed + head + final
    // gain + per layer (qkv + o + up + down + 2 gains).
    const std::uint64_t per_layer =
        static_cast<std::uint64_t>(q + 2 * kv) * c.hidden_size +
        static_cast<std::uint64_t>(c.hidden_size) * q +
        static_cast<std::uint64_t>(c.intermediate_size) * c.hidden_size +
        static_cast<std::uint64_t>(c.hidden_size) * c.intermediate_size +
        2ull * c.hidden_size;
    const std::uint64_t globals =
        2ull * c.vocab_size * c.hidden_size + c.hidden_size;
    CHECK(pw.resident_bytes == (globals + 2 * per_layer) * 2ull);

    pw.Free();
    CHECK(pw.layers.empty());
    CHECK(pw.resident_bytes == 0);
}

TEST_CASE("cosmos loader refuses a tree that disagrees with the passport",
          "[load][cosmos]")
{
    // Production mode (the synthetic escape UNSET): the loader is the second
    // half of the frozen-geometry gate, because an artifact may have been built
    // by an older binary. The fixture's 96-token vocabulary must be reported
    // against the passport's 131072 — a refusal that names neither number is a
    // refusal nobody can act on.
    const auto tree = ConvertFixture("count");
    unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");

    cosmos::CosmosPinnedWeights pw;
    std::string err;
    const bool ok = cosmos::LoadCosmosPinnedWeights(tree.string(), pw, nullptr, &err);
    CHECK_FALSE(ok);
    INFO(err);
    CHECK(err.find("131072") != std::string::npos);
    pw.Free();
    CHECK(pw.resident_bytes == 0);
}
