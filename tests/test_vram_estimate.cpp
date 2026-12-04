#include <catch2/catch_test_macros.hpp>
#include <lsxcommon/vram_estimate.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using lsxcommon::VramGeometry;
using lsxcommon::VramProfile;
using lsxcommon::VramTensorClass;
using lsxcommon::VramTensorInfo;
using lsxcommon::VramTensorPolicy;

namespace {

// Capture-free lambdas convert implicitly to the plain function pointers
// stored in VramTensorPolicy.
constexpr auto kAllNvfp4 = +[](const std::string &) { return true; };
constexpr auto kNoneNvfp4 = +[](const std::string &) { return false; };
constexpr auto kAllRouted = +[](const std::string &) {
    return VramTensorClass::RoutedExpert;
};
constexpr auto kAllResident = +[](const std::string &) {
    return VramTensorClass::Resident;
};

VramGeometry BaseGeom()
{
    VramGeometry g;
    g.hidden_dim = 4096;
    g.kv_dim = 512;
    g.num_attn_layers = 1;
    g.num_moe_layers = 1;
    g.experts_per_layer = 1;
    g.context_length = 2048;
    return g;
}

} // namespace

TEST_CASE("NVFP4 packing math: numel/2 packed + numel/16 scales", "[vram]")
{
    // 16384 elements: 8192 bytes packed E2M1 + 1024 bytes E4M3 scales.
    std::vector<VramTensorInfo> tensors = {
        {"layers.0.ffn.experts.0.w1.weight", 16384, 32768},
    };
    auto p = lsxcommon::EstimateVram(tensors, {kAllNvfp4, kAllRouted}, BaseGeom());
    CHECK(p.min_bytes == 0);          // routed expert -> not resident
    CHECK(p.optimal_bytes == p.min_bytes + 37748736ull); // kv+ws @ ctx=2048, 1 attn layer
    CHECK(p.max_bytes == 9216ull + 37748736ull);         // 16384/2 + 16384/16
}

TEST_CASE("NVFP4 scale block 32 (DeepSeek fp4 passthrough)", "[vram]")
{
    std::vector<VramTensorInfo> tensors = {
        {"layers.0.ffn.experts.0.w1.weight", 16384, 0},
    };
    auto g = BaseGeom();
    g.nvfp4_scale_block = 32;
    auto p = lsxcommon::EstimateVram(tensors, {kAllNvfp4, kAllRouted}, g);
    // 16384/2 packed + ceil(16384/32) scales = 8192 + 512 = 8704.
    CHECK(p.max_bytes - p.optimal_bytes == 8704ull);

    // Scale tensors themselves stay raw byte-sized.
    std::vector<VramTensorInfo> with_scales = {
        {"layers.0.ffn.experts.0.w1.weight", 16384, 0},
        {"layers.0.ffn.experts.0.w1.scale", 512, 512},
    };
    auto g2 = BaseGeom();
    g2.nvfp4_scale_block = 32;
    auto p2 = lsxcommon::EstimateVram(with_scales,
        {+[](const std::string &n) {
             return n.find(".weight") != std::string::npos;
         }, kAllRouted}, g2);
    CHECK(p2.max_bytes - p2.optimal_bytes == 8704ull + 512ull);
}

TEST_CASE("Non-quantized tensors keep raw dtype size", "[vram]")
{
    std::vector<VramTensorInfo> tensors = {
        {"model.embed_tokens.weight", 1000, 2000}, // BF16, resident
    };
    auto p = lsxcommon::EstimateVram(tensors, {kNoneNvfp4, kAllResident}, BaseGeom());
    CHECK(p.min_bytes == 2000);
    CHECK(p.max_bytes == p.optimal_bytes); // no routed experts
}

TEST_CASE("Hierarchy invariant min <= optimal <= max", "[vram]")
{
    std::vector<VramTensorInfo> tensors = {
        {"model.embed_tokens.weight", 1000, 2000},
        {"layers.0.ffn.experts.0.w1.weight", 16384, 32768},
    };
    auto p = lsxcommon::EstimateVram(tensors, {kAllNvfp4, kAllRouted}, BaseGeom());
    CHECK(p.min_bytes <= p.optimal_bytes);
    CHECK(p.optimal_bytes <= p.max_bytes);
}

TEST_CASE("KV cache scales with context, workspace stays chunk-bounded", "[vram]")
{
    std::vector<VramTensorInfo> tensors = {
        {"model.embed_tokens.weight", 1000, 2000},
    };
    auto g = BaseGeom();
    g.context_length = 2048;
    auto p1 = lsxcommon::EstimateVram(tensors, {kNoneNvfp4, kAllResident}, g);
    g.context_length = 4096;
    auto p2 = lsxcommon::EstimateVram(tensors, {kNoneNvfp4, kAllResident}, g);
    // kv = ctx*attn*kv_dim*2*2 scales linearly with ctx; the workspace is
    // computed from a fixed 2048-token prefill chunk and does not grow.
    // kv delta: 2048 extra tokens * 1 attn layer * 512 kv_dim * 2(K+V) * 2(FP16)
    constexpr std::uint64_t kKvDelta =
        2048ull * 1 * 512 * 2 * 2;   // 4 MiB
    CHECK(p2.optimal_bytes - p1.optimal_bytes == kKvDelta);
    CHECK(p2.context_tokens == 4096);

    // Workspace component (fixed): 2048 * hidden(4096) * 1 * 2 * 2 = 32 MiB.
    CHECK(p1.optimal_bytes - p1.min_bytes - kKvDelta ==
          2048ull * 4096 * 1 * 2 * 2);
}

TEST_CASE("Empty inventory yields zero profile", "[vram]")
{
    std::vector<VramTensorInfo> empty;
    auto p = lsxcommon::EstimateVram(empty, {kAllNvfp4, kAllRouted}, BaseGeom());
    CHECK(p.min_bytes == 0);
    CHECK(p.optimal_bytes == 0);
    CHECK(p.max_bytes == 0);
}

TEST_CASE("Zero context_length falls back to 2048", "[vram]")
{
    auto g = BaseGeom();
    g.context_length = 0;
    std::vector<VramTensorInfo> empty;
    auto p = lsxcommon::EstimateVram(empty, {kNoneNvfp4, kAllResident}, g);
    CHECK(p.context_tokens == 2048);
}

TEST_CASE("Compressed KV ratios shrink the stored token count", "[vram]")
{
    std::vector<VramTensorInfo> tensors = {
        {"model.embed_tokens.weight", 1000, 2000},
    };
    auto g = BaseGeom();   // kv_dim=512, 1 attn layer, ctx=2048
    // Full-context layer + /4 layer + /128 layer:
    // tokens = 2048 + 512 + 16 = 2576; KV bytes = tokens*512*2*2.
    g.kv_compress_ratios = {0, 4, 128};
    auto p = lsxcommon::EstimateVram(tensors, {kNoneNvfp4, kAllResident}, g);
    const std::uint64_t kv =
        (2048ull + 2048ull / 4 + 2048ull / 128) * 512 * 2 * 2;
    const std::uint64_t ws = 2048ull * 4096 * 1 * 2 * 2;
    CHECK(p.optimal_bytes - p.min_bytes == kv + ws);

    // Empty ratios keep the legacy full-context behavior for all layers.
    auto g2 = BaseGeom();
    auto p2 = lsxcommon::EstimateVram(tensors, {kNoneNvfp4, kAllResident}, g2);
    CHECK(p2.optimal_bytes - p2.min_bytes ==
          2048ull * 1 * 512 * 2 * 2 + ws);
}

TEST_CASE("kEmptyVramProfile is all zeros", "[vram]")
{
    CHECK(lsxcommon::kEmptyVramProfile.min_bytes == 0);
    CHECK(lsxcommon::kEmptyVramProfile.context_tokens == 0);
}

namespace {

fs::path WriteTempConfig(const std::string &json)
{
    static int counter = 0;   // portable unique-enough temp name per process
    auto p = fs::temp_directory_path() /
             ("logestix_vram_cfg_" + std::to_string(counter++) + ".json");
    std::ofstream f(p, std::ios::trunc);
    f << json;
    return p;
}

} // namespace

TEST_CASE("ReadContextLength: max_position_embeddings at root", "[vram]")
{
    auto p = WriteTempConfig(R"({"hidden_size": 4096,
        "max_position_embeddings": 163840})");
    CHECK(lsxcommon::ReadContextLength(p.string()) == 163840);
    fs::remove(p);
}

TEST_CASE("ReadContextLength: nested under text_config (Qwen)", "[vram]")
{
    auto p = WriteTempConfig(R"({"text_config": {
        "max_position_embeddings": 262144}})");
    CHECK(lsxcommon::ReadContextLength(p.string()) == 262144);
    fs::remove(p);
}

TEST_CASE("ReadContextLength: context_length / seq_length fallbacks", "[vram]")
{
    auto p1 = WriteTempConfig(R"({"context_length": 4096})");
    CHECK(lsxcommon::ReadContextLength(p1.string()) == 4096);
    fs::remove(p1);

    auto p2 = WriteTempConfig(R"({"seq_length": 8192})");
    CHECK(lsxcommon::ReadContextLength(p2.string()) == 8192);
    fs::remove(p2);
}

TEST_CASE("ReadContextLength: missing field / missing file -> 2048", "[vram]")
{
    auto p = WriteTempConfig(R"({"hidden_size": 4096})");
    CHECK(lsxcommon::ReadContextLength(p.string()) == 2048);
    fs::remove(p);

    CHECK(lsxcommon::ReadContextLength("Z:/definitely/not/here.json") == 2048);
}

TEST_CASE("FormatVramJson / ParseVramBlock round-trip", "[vram]")
{
    VramProfile in;
    in.min_bytes = 8734629888ull;
    in.optimal_bytes = 9126804480ull;
    in.max_bytes = 412316860416ull;
    in.context_tokens = 163840;

    std::string json = "{" + lsxcommon::FormatVramJson(in) + "}";

    VramProfile out;
    std::string err;
    REQUIRE(lsxcommon::ParseVramBlock(json, out, err));
    CHECK(err.empty());
    CHECK(out.min_bytes == in.min_bytes);
    CHECK(out.optimal_bytes == in.optimal_bytes);
    CHECK(out.max_bytes == in.max_bytes);
    CHECK(out.context_tokens == in.context_tokens);
}

TEST_CASE("ParseVramBlock rejects missing vram block", "[vram]")
{
    VramProfile out;
    std::string err;
    REQUIRE_FALSE(lsxcommon::ParseVramBlock(
        R"({"format": "logestix-glm", "num_layers": 79})", out, err));
    CHECK(err.find("vram") != std::string::npos);
}

TEST_CASE("ParseVramBlock rejects malformed vram block", "[vram]")
{
    VramProfile out;
    std::string err;
    REQUIRE_FALSE(lsxcommon::ParseVramBlock(
        R"({"vram": {"min_bytes": 1}})", out, err));
    CHECK(err.find("malformed") != std::string::npos);
}

TEST_CASE("ParseVramBlock rejects inconsistent values", "[vram]")
{
    VramProfile out;
    std::string err;
    // max < optimal
    REQUIRE_FALSE(lsxcommon::ParseVramBlock(
        R"({"vram": {"min_bytes": 10, "optimal_bytes": 30,
            "max_bytes": 20, "context_tokens": 2048}})", out, err));
    CHECK(err.find("inconsistent") != std::string::npos);

    // context_tokens <= 0
    REQUIRE_FALSE(lsxcommon::ParseVramBlock(
        R"({"vram": {"min_bytes": 10, "optimal_bytes": 20,
            "max_bytes": 30, "context_tokens": 0}})", out, err));
}

TEST_CASE("ParseVramBlock rejects invalid JSON document", "[vram]")
{
    VramProfile out;
    std::string err;
    REQUIRE_FALSE(lsxcommon::ParseVramBlock("not json {{{", out, err));
    CHECK_FALSE(err.empty());
}

// ── Residual DEPTH (Model Ingestion Protocol stage 2) ─────────────────────
//
// A residual plane is a second full NVFP4 record; a STACK of them is one record
// per plane. The estimate is what bills the governor and gates a conversion on
// free VRAM, so a tree that carries two planes must not be priced as if it
// carried one: that under-reports by exactly the projection set, which is the
// difference between "fits" and an out-of-memory at load.
//
// `has_residual` alone implied a depth of one (a doubled tensor). The depth is
// now explicit and a policy that leaves it unset keeps the old arithmetic
// byte-for-byte — that is what every existing family relies on.
TEST_CASE("Residual stack depth scales the NVFP4 bytes", "[vram]")
{
    std::vector<VramTensorInfo> tensors = {
        {"layers.0.self_attn.o_proj.weight", 16384, 32768},
    };
    auto on = [](const std::string &) { return true; };
    const std::uint64_t one_plane = 16384ull / 2 + 16384ull / 16;  // 9216

    // No residual: the bare 4-bit record.
    {
        VramTensorPolicy p;
        p.is_nvfp4 = kAllNvfp4;
        auto v = lsxcommon::EstimateVram(tensors, p, BaseGeom());
        CHECK(v.max_bytes == one_plane + 37748736ull);
    }
    // A policy that sets has_residual and says nothing about depth is depth ONE:
    // the pre-existing semantics, byte-identical.
    {
        VramTensorPolicy p;
        p.is_nvfp4 = kAllNvfp4;
        p.has_residual = on;
        auto v = lsxcommon::EstimateVram(tensors, p, BaseGeom());
        CHECK(v.max_bytes == 2 * one_plane + 37748736ull);
    }
    // Explicit depths.
    for (int depth : {1, 2}) {
        VramTensorPolicy p;
        p.is_nvfp4 = kAllNvfp4;
        p.has_residual = on;
        p.residual_planes = depth;
        auto v = lsxcommon::EstimateVram(tensors, p, BaseGeom());
        INFO("depth " << depth << " -> " << v.max_bytes);
        CHECK(v.max_bytes ==
              static_cast<std::uint64_t>(1 + depth) * one_plane + 37748736ull);
    }
    // A depth on a tensor the policy does not mark residual changes nothing: the
    // planes are placed by has_residual, the depth only sizes them.
    {
        VramTensorPolicy p;
        p.is_nvfp4 = kAllNvfp4;
        p.residual_planes = 2;
        auto v = lsxcommon::EstimateVram(tensors, p, BaseGeom());
        CHECK(v.max_bytes == one_plane + 37748736ull);
    }
}

TEST_CASE("the int8-w8a16 plane is numel codes plus one fp32 scale per row",
          "[vram]")
{
    // The profile stores a 2-D weight as `rows*cols` int8 codes plus `rows` fp32
    // scales (lsxcommon/int8_quant.h). The estimate must say so: reporting the
    // SOURCE bytes for an int8 tree over-books a Jetson Orin NX's 10.55 GiB
    // allocatable pool by 2x and can refuse a conversion that fits, and reporting
    // NVFP4 bytes (numel/2 + numel/16) under-books it by ~40%.
    constexpr auto kAllInt8 = +[](const std::string &) { return true; };
    constexpr auto kNoneInt8 = +[](const std::string &) { return false; };

    // 2048 rows x 4096 cols: 8 388 608 codes (8 MiB) + 2048 scales (8 KiB).
    VramTensorInfo t{"layers.0.self_attn.qkv_proj.weight",
                     2048LL * 4096, 2LL * 2048 * 4096};
    t.rows = 2048;
    std::vector<VramTensorInfo> tensors = {t};

    VramTensorPolicy p;
    p.is_nvfp4 = kNoneNvfp4;
    p.is_int8 = kAllInt8;
    auto v = lsxcommon::EstimateVram(tensors, p, BaseGeom());
    const std::uint64_t want = 2048ull * 4096 + 2048ull * 4;
    CHECK(v.min_bytes == want);

    // The same inventory without the predicate is the BF16 passthrough, which is
    // what a policy that forgot the plane would report.
    VramTensorPolicy forgetful;
    forgetful.is_nvfp4 = kNoneNvfp4;
    forgetful.is_int8 = kNoneInt8;
    auto bf = lsxcommon::EstimateVram(tensors, forgetful, BaseGeom());
    CHECK(bf.min_bytes == 2ull * 2048 * 4096);
    CHECK(v.min_bytes < bf.min_bytes);

    // An int8 tensor never doubles for a residual plane: 8 bits do not need one,
    // and the converter writes none.
    VramTensorPolicy with_res;
    with_res.is_nvfp4 = kNoneNvfp4;
    with_res.is_int8 = kAllInt8;
    with_res.has_residual = kAllNvfp4;
    auto r = lsxcommon::EstimateVram(tensors, with_res, BaseGeom());
    CHECK(r.min_bytes == want);
}
