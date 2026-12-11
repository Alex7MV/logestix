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

// Same fixture at a chosen codec profile: the two profiles differ only in how
// the layer linears are stored, so the loader cases below can be run against
// both from one synthetic checkpoint shape.
fs::path ConvertFixtureWith(const std::string &tag, CodecProfile profile,
                            int num_layers = 2)
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(num_layers);
    const fs::path out =
        fs::temp_directory_path() / ("cosmos_load_" + tag + "_" +
                                     std::to_string(::getpid()));
    fs::remove_all(out);
    fs::create_directories(out);
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               profile);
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
        // Cosmos' GEMV consumes FP16 dense planes. A bf16 tree stores the
        // checkpoint's BF16 bits; the loader must convert them to F16 instead
        // of passing a kBF16 handle to a path that reads fp16.
        CHECK(lw.qkv.dtype == gemv::LxDtype::kF16);
        CHECK(lw.o.dtype == gemv::LxDtype::kF16);
        CHECK(lw.up.dtype == gemv::LxDtype::kF16);
        CHECK(lw.down.dtype == gemv::LxDtype::kF16);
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

// ── The `nvfp4` profile (RTX 5090 / sm_120) ───────────────────────────────
//
// A converted nvfp4 tree stores its four layer projections as 4-bit planes in a
// separate `layer_N_nvfp4.arrow` batch, and its raw per-layer batch holds only
// the two RMSNorm gains. Three failure modes this case exists to catch, all of
// which load "successfully" as silent wrongness or as an out-of-memory one model
// later:
//
//   * the loader uploading the raw batch's projections anyway (there are none:
//     it must not treat the absence as a broken artifact, and it must not abort);
//   * the plane being uploaded but NOT handed to the GEMV (a resident 4-bit tree
//     that decodes through a null dense handle);
//   * a plane uploaded and never released in Free().
TEST_CASE("cosmos loader uploads the nvfp4 layer planes and counts them",
          "[load][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto &c = cosmotest::TestCfg();

    const auto nv_tree = ConvertFixtureWith("nv", CodecProfile::kNvFp4);
    cosmos::CosmosPinnedWeights nv;
    std::string err;
    REQUIRE(cosmos::LoadCosmosPinnedWeights(nv_tree.string(), nv, nullptr, &err));
    INFO(err);
    REQUIRE(nv.layers.size() == 2);

    // Edges are FP16 in both profiles: they came from global.arrow.
    CHECK(nv.embed.dtype == gemv::LxDtype::kF16);
    CHECK(nv.embed.rows == c.vocab_size);
    CHECK(nv.head.rows == c.vocab_size);
    CHECK(nv.embed.d_data != nv.head.d_data);

    const int q = cosmotest::QSize();
    const int kv = cosmotest::KVSize();
    std::uint64_t nv_planes = 0;
    for (const auto &lw : nv.layers) {
        // The projections are 4-bit: the NVFP4 handle is populated with the
        // record's own shape, and the dense handle stays EMPTY (uploading both
        // would double the resident tree for one encoding).
        CHECK(lw.qkv_nv.d_packed != nullptr);
        CHECK(lw.qkv_nv.rows == q + 2 * kv);
        CHECK(lw.qkv_nv.cols == c.hidden_size);
        CHECK(lw.o_nv.rows == c.hidden_size);
        CHECK(lw.o_nv.cols == q);
        CHECK(lw.up_nv.rows == c.intermediate_size);
        CHECK(lw.up_nv.cols == c.hidden_size);
        CHECK(lw.down_nv.rows == c.hidden_size);
        CHECK(lw.down_nv.cols == c.intermediate_size);
        CHECK_FALSE(lw.qkv.valid());
        CHECK_FALSE(lw.o.valid());
        CHECK_FALSE(lw.up.valid());
        CHECK_FALSE(lw.down.valid());
        // Norms are never quantized.
        CHECK(lw.norm_size == c.hidden_size);
        CHECK(lw.d_input_norm != nullptr);
        CHECK(lw.d_post_norm != nullptr);
        for (const auto *w : {&lw.qkv_nv, &lw.o_nv, &lw.up_nv, &lw.down_nv})
            nv_planes += static_cast<std::uint64_t>(w->packed_bytes) +
                         static_cast<std::uint64_t>(w->scale_bytes);
    }

    // Resident accounting is the allocation-site sum: FP16 edges and gains, plus
    // exactly the nibble+scale bytes of the four planes per layer. A partial
    // count here is what the governor lease and the `resident:` line read.
    //
    // 4-bit density, spelled out: numel/2 bytes of E2M1 nibbles + numel/16 bytes
    // of per-block E4M3 scales. That is 28.1% of the FP16 plane it replaces, and
    // it is the number the whole profile switch is about.
    const std::uint64_t layer_elems =
        static_cast<std::uint64_t>(q + 2 * kv) * c.hidden_size +  // qkv
        static_cast<std::uint64_t>(c.hidden_size) * q +           // o
        2ull * c.intermediate_size * c.hidden_size;               // up + down
    const std::uint64_t nv_expected = 2ull * (layer_elems / 2 + layer_elems / 16);
    INFO("plane bytes " << nv_planes << " expected " << nv_expected);
    CHECK(nv_planes == nv_expected);

    const std::uint64_t globals =
        2ull * c.vocab_size * c.hidden_size * 2ull +      // embed + untied head
        static_cast<std::uint64_t>(c.hidden_size) * 2ull; // final gain
    const std::uint64_t expected =
        globals + nv_planes + 2ull * 2ull * c.hidden_size * 2ull;
    INFO("resident " << nv.resident_bytes << " expected " << expected);
    CHECK(nv.resident_bytes == expected);

    // And it is really smaller than the bf16 tree of the same geometry (the
    // point of the profile). The edges stay FP16 in both, so only the linear
    // share shrinks: the 4-bit planes must be under a third of the FP16 ones.
    const auto bf_tree = ConvertFixtureWith("bf", CodecProfile::kBf16);
    cosmos::CosmosPinnedWeights bf;
    REQUIRE(cosmos::LoadCosmosPinnedWeights(bf_tree.string(), bf, nullptr, &err));
    const std::uint64_t bf_planes = 2ull * layer_elems * 2ull;  // FP16, 2 layers
    INFO("nvfp4 planes " << nv_planes << " bf16 planes " << bf_planes);
    CHECK(nv.resident_bytes < bf.resident_bytes);
    CHECK(nv_planes * 3ull < bf_planes);

    // A bf16 tree keeps its raw planes and gains no NVFP4 handle.
    for (const auto &lw : bf.layers) {
        CHECK(lw.qkv.valid());
        CHECK(lw.qkv_nv.d_packed == nullptr);
        CHECK(lw.o_nv.d_packed == nullptr);
        CHECK(lw.up_nv.d_packed == nullptr);
        CHECK(lw.down_nv.d_packed == nullptr);
    }

    // Every plane is released: a leaked plane survives one Load and shows up as
    // an out-of-memory on the NEXT model, not as a leak report.
    nv.Free();
    CHECK(nv.layers.empty());
    CHECK(nv.resident_bytes == 0);
    bf.Free();
    CHECK(bf.resident_bytes == 0);
}

// The residual plane must reach the device, and it must reach it as a SEPARATE
// handle: a loader that uploaded `w.res` into the same member as `w` would leave
// the decode with one of the two planes and no error anywhere. A 4-bit-only tree
// must leave those handles null, because the accumulate pass is skipped there.
TEST_CASE("cosmos loader uploads the residual plane beside the base",
          "[load][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto &c = cosmotest::TestCfg();
    fs::path out = fs::temp_directory_path() /
                   ("cosmos_load_res_" + std::to_string(::getpid()));
    fs::remove_all(out);
    fs::create_directories(out);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(c.num_layers);
    cosmos::CosmosConvertOptions opts;
    opts.residual_plane = cosmos::CosmosResidualPlacement::kAttnAndMlp;
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kNvFp4, opts);
    INFO(st.ToString());
    REQUIRE(st.ok());

    cosmos::CosmosPinnedWeights pw;
    std::string err;
    REQUIRE(cosmos::LoadCosmosPinnedWeights(out.string(), pw, nullptr, &err));
    INFO(err);
    REQUIRE(pw.layers.size() == 2);

    const int q = cosmotest::QSize();
    const int kv = cosmotest::KVSize();
    std::uint64_t res_bytes = 0;
    for (const auto &lw : pw.layers) {
        // Base AND residual resident, on distinct allocations.
        REQUIRE(lw.qkv_res.d_packed != nullptr);
        REQUIRE(lw.o_res.d_packed != nullptr);
        REQUIRE(lw.up_res.d_packed != nullptr);
        REQUIRE(lw.down_res.d_packed != nullptr);
        CHECK(lw.qkv_res.d_packed != lw.qkv_nv.d_packed);
        CHECK(lw.qkv_res.rows == q + 2 * kv);
        CHECK(lw.qkv_res.cols == c.hidden_size);
        CHECK(lw.up_res.rows == c.intermediate_size);
        for (const auto *w : {&lw.qkv_res, &lw.o_res, &lw.up_res, &lw.down_res})
            res_bytes += static_cast<std::uint64_t>(w->packed_bytes) +
                         static_cast<std::uint64_t>(w->scale_bytes);
    }
    // The planes are resident and counted: exactly the doubled share of the
    // linears, on top of everything the 4-bit tree already counted.
    std::uint64_t base_bytes = 0;
    for (const auto &lw : pw.layers)
        for (const auto *w : {&lw.qkv_nv, &lw.o_nv, &lw.up_nv, &lw.down_nv})
            base_bytes += static_cast<std::uint64_t>(w->packed_bytes) +
                          static_cast<std::uint64_t>(w->scale_bytes);
    INFO("base planes " << base_bytes << " residual " << res_bytes);
    CHECK(res_bytes == base_bytes);
    CHECK(pw.resident_bytes >= base_bytes + res_bytes);

    // Free() releases them: a leaked plane survives one Load and surfaces as an
    // out-of-memory on the next model, which reads as a different model's bug.
    pw.Free();
    for (const auto &lw : pw.layers) {
        CHECK(lw.qkv_res.d_packed == nullptr);
        CHECK(lw.up_res.d_packed == nullptr);
    }
    CHECK(pw.resident_bytes == 0);

    // A residual set exists on disk but a 4-bit-only tree must leave the handles
    // null, so the decode's accumulate pass is skipped rather than reading
    // uninitialised device memory.
    const auto four_bit = ConvertFixtureWith("nores", CodecProfile::kNvFp4);
    cosmos::CosmosPinnedWeights plain;
    REQUIRE(cosmos::LoadCosmosPinnedWeights(four_bit.string(), plain, nullptr, &err));
    for (const auto &lw : plain.layers) {
        CHECK(lw.qkv_res.d_packed == nullptr);
        CHECK(lw.o_res.d_packed == nullptr);
        CHECK(lw.up_res.d_packed == nullptr);
        CHECK(lw.down_res.d_packed == nullptr);
    }
    plain.Free();
}

// A residual STACK must arrive as distinct handles, one per plane. A loader that
// uploaded `.res2` over `.res` would leave the decode accumulating the same plane
// twice — arithmetically plausible, measurably worse, and invisible anywhere but
// a numeric gate on real weights.
TEST_CASE("cosmos loader uploads each residual plane into its own handle",
          "[load][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto &c = cosmotest::TestCfg();
    fs::path out = fs::temp_directory_path() /
                   ("cosmos_load_res2_" + std::to_string(::getpid()));
    fs::remove_all(out);
    fs::create_directories(out);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(c.num_layers);
    cosmos::CosmosConvertOptions opts;
    opts.residual_plane = cosmos::CosmosResidualPlacement::kAttnAndMlp;
    opts.residual_planes = 2;
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kNvFp4, opts);
    INFO(st.ToString());
    REQUIRE(st.ok());

    cosmos::CosmosPinnedWeights pw;
    std::string err;
    REQUIRE(cosmos::LoadCosmosPinnedWeights(out.string(), pw, nullptr, &err));
    INFO(err);
    REQUIRE(pw.layers.size() == 2);

    const int q = cosmotest::QSize();
    const int kv = cosmotest::KVSize();
    std::uint64_t base_b = 0, res_b = 0, res2_b = 0;
    for (const auto &lw : pw.layers) {
        REQUIRE(lw.qkv_res.d_packed != nullptr);
        REQUIRE(lw.qkv_res2.d_packed != nullptr);
        REQUIRE(lw.down_res2.d_packed != nullptr);
        // Three distinct allocations for three planes of one projection.
        CHECK(lw.qkv_res.d_packed != lw.qkv_nv.d_packed);
        CHECK(lw.qkv_res2.d_packed != lw.qkv_nv.d_packed);
        CHECK(lw.qkv_res2.d_packed != lw.qkv_res.d_packed);
        CHECK(lw.qkv_res2.rows == q + 2 * kv);
        CHECK(lw.qkv_res2.cols == c.hidden_size);
        for (const auto *w : {&lw.qkv_nv, &lw.o_nv, &lw.up_nv, &lw.down_nv})
            base_b += static_cast<std::uint64_t>(w->packed_bytes) +
                      static_cast<std::uint64_t>(w->scale_bytes);
        for (const auto *w : {&lw.qkv_res, &lw.o_res, &lw.up_res, &lw.down_res})
            res_b += static_cast<std::uint64_t>(w->packed_bytes) +
                     static_cast<std::uint64_t>(w->scale_bytes);
        for (const auto *w :
             {&lw.qkv_res2, &lw.o_res2, &lw.up_res2, &lw.down_res2})
            res2_b += static_cast<std::uint64_t>(w->packed_bytes) +
                      static_cast<std::uint64_t>(w->scale_bytes);
    }
    INFO("base " << base_b << " res " << res_b << " res2 " << res2_b);
    CHECK(res_b == base_b);
    CHECK(res2_b == base_b);
    CHECK(pw.resident_bytes >= base_b + res_b + res2_b);

    pw.Free();
    for (const auto &lw : pw.layers) {
        CHECK(lw.qkv_res2.d_packed == nullptr);
        CHECK(lw.down_res2.d_packed == nullptr);
    }
    CHECK(pw.resident_bytes == 0);
}
