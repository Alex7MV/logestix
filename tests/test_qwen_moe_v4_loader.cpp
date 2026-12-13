// Qwen4-35B-A3B loader tests: the converted artifact's PLE row space, shard
// mapping and index round-trip, on a synthetic tree (no vault loads — loader
// stages never touch real weights).
#include <catch2/catch_test_macros.hpp>

#include "test_qwen_moe_v4_fixture.h"

#include "lsxcommon/qwen_moe_exp_load.h"
#include "lsxcommon/qwen_moe_v4_convert.h"
#include "qwen_moe_v4_constants.h"
#include "nvfp4_codec.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/schema.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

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

// The residual plane must actually buy precision. This is the assertion that
// makes the remedy a fix rather than a bigger file: `base + res` has to
// reconstruct the SOURCE tensor at least 2x better than `base` alone, the
// documented base ~0.09 / base+res ~0.009 pair.
TEST_CASE("a residual plane reconstructs the source at least 2x better",
          "[qwen-v4-loader]")
{
    Tree t;
    // The source tensor, straight from the synthetic checkpoint.
    const std::string target =
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
    auto model = lsxcommon::scan_directory(t.in.string());
    REQUIRE(!model.shards.empty());
    std::vector<uint8_t> src;
    std::vector<int64_t> shape;
    for (const auto &shard : model.shards) {
        for (const auto &ti : shard.tensors) {
            if (ti.name != target) continue;
            src = lsxcommon::ReadTensorData(t.in.string(), shard, ti);
            shape = ti.shape;
        }
    }
    REQUIRE(!src.empty());
    REQUIRE(shape.size() == 2);
    const int64_t rows = shape[0], cols = shape[1];

    // Both planes' records, decoded on the host.
    auto batch = lsxcommon::ReadRecordBatchFromFile(
        t.out / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(batch.ok());
    const auto tbl = batch.ValueOrDie();
    auto col = [&](const char *n) { return tbl->GetColumnByName(n); };
    auto find_row = [&](const std::string &name) {
        auto names = col("name");
        for (int64_t i = 0; i < names->length(); ++i)
            if (names->GetScalar(i).ValueOrDie()->ToString() == name) return i;
        return int64_t{-1};
    };

    struct Plane {
        std::vector<uint8_t> packed, scales;
        float gs = 0.f;
    };
    auto plane_of = [&](int64_t row) {
        Plane p;
        auto packed = col("packed")->GetScalar(row).ValueOrDie();
        auto scales = col("scales")->GetScalar(row).ValueOrDie();
        auto buf = std::static_pointer_cast<arrow::LargeBinaryScalar>(packed)
                       ->value->ToString();
        p.packed.assign(buf.begin(), buf.end());
        auto list = std::static_pointer_cast<arrow::ListScalar>(scales)->value;
        auto u8 = std::static_pointer_cast<arrow::UInt8Array>(list);
        p.scales.assign(u8->raw_values(), u8->raw_values() + u8->length());
        // `global_scale` is an Arrow FLOAT column: casting it to
        // DoubleScalar is UB and yielded 0, which silently turned the whole
        // reconstruction into zero. Go through the text form, which is
        // type-agnostic.
        p.gs = std::stof(
            col("global_scale")->GetScalar(row).ValueOrDie()->ToString());
        return p;
    };

    const int64_t row_base = find_row(target);
    const int64_t row_res = find_row(target + ".res");
    REQUIRE(row_base >= 0);
    REQUIRE(row_res >= 0);
    const Plane base = plane_of(row_base);
    const Plane res = plane_of(row_res);

    // Dequantize both into fp64 accumulators (A + B) and compare with the bf16
    // source, which is what the converter quantized in the first place.
    REQUIRE(static_cast<int64_t>(base.packed.size()) == rows * cols / 2);
    // The CANONICAL codecs, not a local copy of the tables: a hand-copied host
    // reference is how a family silently diverges from the runtime (see
    // nvfp4_codec.h, guarded by tests/test_nvfp4_scale.cpp).
    auto e4m3 = [](uint8_t b) {
        return static_cast<double>(lsxcommon::nvfp4::E4m3ToFloat(b));
    };
    auto e2m1 = [](uint8_t nib) {
        return static_cast<double>(lsxcommon::gpu::nvfp4::E2M1Value(nib));
    };
    double num_base = 0, num_sum = 0, den = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t byte = r * (cols / 2) + (c >> 1);
            const uint8_t nib = (c & 1) ? (base.packed[static_cast<size_t>(byte)] >> 4)
                                        : (base.packed[static_cast<size_t>(byte)] & 0x0F);
            const uint8_t rnib = (c & 1) ? (res.packed[static_cast<size_t>(byte)] >> 4)
                                         : (res.packed[static_cast<size_t>(byte)] & 0x0F);
            const int64_t sbyte = r * (cols / 16) + (c >> 4);
            const double b = e2m1(nib) *
                             e4m3(base.scales[static_cast<size_t>(sbyte)]) * base.gs;
            const double rr = e2m1(rnib) *
                              e4m3(res.scales[static_cast<size_t>(sbyte)]) * res.gs;
            const uint16_t bits = static_cast<uint16_t>(src[static_cast<size_t>(2 * (r * cols + c))]) |
                                  (static_cast<uint16_t>(src[static_cast<size_t>(2 * (r * cols + c) + 1)]) << 8);
            const uint32_t f = static_cast<uint32_t>(bits) << 16;
            float ref;
            std::memcpy(&ref, &f, 4);
            const double d = static_cast<double>(ref);
            num_base += (d - b) * (d - b);
            num_sum += (d - (b + rr)) * (d - (b + rr));
            den += d * d;
        }
    }
    const double rel_base = std::sqrt(num_base / den);
    const double rel_sum = std::sqrt(num_sum / den);
    INFO("base relL2 " << rel_base << " base+res relL2 " << rel_sum);
    // The valid 4-bit band, then the improvement the plane must buy. The
    // fixture's weights are small synthetic values, so its base error (0.046)
    // sits below the real checkpoint's measured 0.093; both are "genuinely
    // quantized" and neither is a codec defect.
    REQUIRE(rel_base > 0.02);            // genuinely quantized, not a copy
    REQUIRE(rel_base < 0.15);            // not a broken codec
    REQUIRE(rel_sum < rel_base * 0.5);   // >= 2x better
}

TEST_CASE("v4 expert store maps views instead of pinning the whole tree",
          "[qwen-v4-loader]")
{
    // The routed-expert set is 32.2 B parameters: 18.1 GB at NVFP4 and 32.2 GB
    // at int8. A pinned arena holding all of it costs the tree in host RAM,
    // which is why this family must reach its experts through the neutral mmap
    // store (docs/OPEN_TASKS.md §V; the arena class is what the expert-store
    // guard's legacy list used to hold for qwen3.8-flash-next).
    Tree tree;
    ExpExpertStore store;
    std::string error;
    REQUIRE(LoadQwen4ExpExpertStore(tree.out.string(), store, error));

    // Geometry is the loaded tree's, not a second copy of the passport.
    REQUIRE(store.num_layers == qwen_moe_v4_test::V4Cfg().num_layers);
    REQUIRE(store.num_experts == qwen_moe_v4_test::V4Cfg().num_experts);
    // Payload lives in the neutral store as mmap views...
    const size_t flats = static_cast<size_t>(store.num_layers) *
                         static_cast<size_t>(store.num_experts);
    REQUIRE(store.experts.entries.size() == flats);
    REQUIRE(store.experts.entries[0].host_w1 != nullptr);
    REQUIRE(store.experts.entries[flats - 1].host_w1 != nullptr);
    // ...bounded by the cap, not by the model...
    REQUIRE(store.experts.max_open > 0);
    // ...and the records keep only geometry plus the scales the kernels read.
    REQUIRE(store.records.size() == static_cast<size_t>(store.num_layers));
    REQUIRE(store.records[0].size() ==
            static_cast<size_t>(store.num_experts));
    REQUIRE(store.records[0][0].w1_bytes > 0);
    store.Free();
}

TEST_CASE("v4 expert staging works from a view-backed store",
          "[qwen-v4-loader]")
{
    Tree tree;
    ExpExpertStore store;
    std::string error;
    REQUIRE(LoadQwen4ExpExpertStore(tree.out.string(), store, error));
    lsxcommon::gpu::ExpertDeviceCache cache{};
    REQUIRE(AllocateQwen4ExpExpertCache(store, 6, cache, error));
    bool missed = false;
    const int slot = EnsureQwen4ExpExpertResident(store, 1, 3, cache, nullptr,
                                                  error, nullptr, &missed);
    REQUIRE(slot >= 0);
    CHECK(missed);
    // A second request is a hit: the payload is in a device slot, not re-mapped.
    bool missed2 = true;
    const int slot2 = EnsureQwen4ExpExpertResident(store, 1, 3, cache, nullptr,
                                                   error, nullptr, &missed2);
    CHECK(slot2 == slot);
    CHECK_FALSE(missed2);
    FreeQwen4ExpExpertCache(cache);
    store.Free();
}

namespace {

// A synthetic `int8-w8a16` tree: same checkpoint, int8 profile.
struct Int8Tree {
    fs::path in;
    fs::path out;
    Int8Tree()
        : in(fs::temp_directory_path() / "lsx_q4_i8_in"),
          out(fs::temp_directory_path() / "lsx_q4_i8_out")
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
        fs::create_directories(out);
        qwen_moe_v4_test::SetEnv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1");
        qwen_moe_v4_test::BuildCheckpoint(in);
        auto st = lsxcommon::qwen_moe_v4::ConvertQwen4MoeModel(
            in.string(), out.string(), lsxcommon::CodecProfile::kInt8W8A16);
        qwen_moe_v4_test::UnsetEnv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        REQUIRE(st.ok());
    }
    ~Int8Tree()
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
    }
};

std::string ReadIndex(const fs::path &dir)
{
    std::ifstream f(dir / "model.index.json");
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

} // namespace

TEST_CASE("v4 loader reads an int8 tree into the stored-plane handles",
          "[qwen-v4-loader]")
{
    Int8Tree tree;
    ExpPinnedWeights pw;
    std::string error;
    const bool loaded = LoadQwen4ExpDenseWeights(tree.out.string(), pw,
                                                nullptr, error);
    INFO("loader error: " << error);
    REQUIRE(loaded);

    // The tree says what it is, and the loader agrees.
    REQUIRE(pw.is_int8);
    // Attention projections land on the stored handles, scales included, and
    // the NVFP4 handle stays empty: ONE encoding per projection.
    const auto &lw0 = pw.layers[0];
    REQUIRE(lw0.attn.qkv_bf16.is_int8());
    REQUIRE(lw0.attn.qkv_bf16.d_scale != nullptr);
    REQUIRE(lw0.attn.qkv.d_packed == nullptr);
    REQUIRE(lw0.attn.out_bf16.is_int8());
    // qwen4-local projections have their own int8 handles.
    REQUIRE(lw0.shared_w1_i8.is_int8());
    REQUIRE(lw0.shared_w2_i8.is_int8());
    REQUIRE(lw0.shared_w3_i8.is_int8());
    REQUIRE(lw0.attn_hc_down_i8.is_int8());
    REQUIRE(lw0.mlp_hc_up_i8.is_int8());
    // Globals: the embedding is an int8 gather source; the head stays BF16.
    REQUIRE(pw.embed_i8.is_int8());
    REQUIRE(pw.embed.d_packed == nullptr);
    REQUIRE(pw.d_head_f16 != nullptr);
    REQUIRE(pw.mixer_down_i8.is_int8());
    // No residual plane is possible on this profile.
    REQUIRE(lw0.attn.qkv_res.d_packed == nullptr);
    // Resident accounting is reported and counted once per plane.
    REQUIRE(pw.resident_bytes > 0);
    pw.Free();
}

TEST_CASE("v4 loader refuses an incomplete or mixed int8 tree",
          "[qwen-v4-loader]")
{
    // (a) A missing `<name>.scale` companion: the pair is uploaded together, so
    // a loader that fell back to a null scale would multiply codes by garbage.
    {
        Int8Tree tree;
        std::error_code ec;
        fs::remove(tree.out / "pinned" / "layer_0.arrow", ec);
        REQUIRE_FALSE(ec);
        ExpPinnedWeights pw;
        std::string error;
        REQUIRE_FALSE(
            LoadQwen4ExpDenseWeights(tree.out.string(), pw, nullptr, error));
        REQUIRE_FALSE(error.empty());
        pw.Free();
    }
    // (b) A residual file beside an I8 plane: int8 has no residual semantics.
    {
        Int8Tree tree;
        fs::copy_file(tree.out / "pinned" / "layer_0.arrow",
                      tree.out / "pinned" / "layer_0_res.arrow");
        ExpPinnedWeights pw;
        std::string error;
        REQUIRE_FALSE(
            LoadQwen4ExpDenseWeights(tree.out.string(), pw, nullptr, error));
        REQUIRE(error.find("residual") != std::string::npos);
        pw.Free();
    }
}
