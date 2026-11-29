// Mellum2 loader stage (Model Ingestion Protocol stage 3): the index reader and
// its geometry gates. Task 4 extends this TU with the weight-upload assertions.
//
// A loader test never touches the real vault: the topology comes from a
// synthetic model.index.json written here.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <string>

#include "lsxcommon/mellum_moe_load.h"

namespace fs = std::filesystem;
using namespace lsxcommon::mellum;

namespace {

std::string IndexJson(int layers, int window, const char *tag)
{
    std::string lt = "[";
    for (int l = 0; l < layers; ++l) {
        if (l) lt += ",";
        lt += ((l + 1) % 4 == 0) ? "\"full_attention\"" : "\"sliding_attention\"";
    }
    lt += "]";
    return std::string(R"({
  "format_tag": ")") + tag + R"(",
  "layout": 2,
  "model": "Mellum2-12B-A2.5B-Thinking",
  "num_layers": )" + std::to_string(layers) + R"(,
  "layer_types": )" + lt + R"(,
  "hidden_size": 2304,
  "intermediate_size": 7168,
  "moe_intermediate_size": 896,
  "vocab_size": 98304,
  "num_attention_heads": 32,
  "num_key_value_heads": 4,
  "head_dim": 128,
  "num_experts": 64,
  "num_experts_per_tok": 8,
  "sliding_window": )" + std::to_string(window) + R"(,
  "rms_norm_eps": 1e-06,
  "rope_theta_sliding": 500000.0,
  "rope_theta_full": 500000.0,
  "yarn_factor": 16.0,
  "yarn_original_max_position_embeddings": 8192,
  "yarn_attention_factor": 1.2772588722239782,
  "eos_token_id": 28,
  "bos_token_id": -1,
  "pad_token_id": 0
})";
}

fs::path WriteIndex(const std::string &json)
{
    fs::path dir = fs::temp_directory_path() / "lsx_mellum_index";
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::ofstream(dir / "model.index.json") << json;
    return dir;
}

} // namespace

TEST_CASE("LoadMellumTopology reads the passport fields out of the index",
          "[mellum][loader]")
{
    const fs::path dir = WriteIndex(IndexJson(4, 8, "logestix-mellum-nvfp4"));
    auto top = LoadMellumTopology(dir.string());
    REQUIRE(top.num_layers == 4);
    CHECK(top.hidden_size == 2304);
    CHECK(top.num_experts == 64);
    CHECK(top.num_experts_per_tok == 8);
    CHECK(top.sliding_window == 8);
    CHECK(top.num_full_attn_layers == 1);
    CHECK(top.layer_types[3] == "full_attention");
    CHECK(top.full_rope.attention_factor == Catch::Approx(1.2772588722239782));
    CHECK(top.eos_token_id == 28);
    CHECK(top.bos_token_id == -1);
    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST_CASE("LoadMellumTopology refuses a foreign schema generation",
          "[mellum][loader]")
{
    // The index `layout` is the schema contract; a tree written by a different
    // generation must be refused rather than half-read.
    std::string json = IndexJson(4, 8, "logestix-mellum-nvfp4");
    const auto at = json.find("\"layout\": 2");
    REQUIRE(at != std::string::npos);
    json.replace(at, std::string("\"layout\": 2").size(), "\"layout\": 1");
    const fs::path dir = WriteIndex(json);
    auto top = LoadMellumTopology(dir.string());
    CHECK(top.num_layers == 0);
    CHECK_FALSE(top.error_msg.empty());
    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST_CASE("LoadMellumTopology reports a missing index", "[mellum][loader]")
{
    auto top = LoadMellumTopology("/nonexistent_dir_lsx_mellum_index");
    CHECK(top.num_layers == 0);
    CHECK_FALSE(top.error_msg.empty());
}

TEST_CASE("MellumKvGeometry is pos-major and size-stable", "[mellum][loader]")
{
    const fs::path dir = WriteIndex(IndexJson(28, 1024, "logestix-mellum-nvfp4"));
    auto top = LoadMellumTopology(dir.string());
    REQUIRE(top.num_layers == 28);
    const auto g = MellumKvGeometry(top, 2048);
    CHECK(g.capacity == 2048);
    CHECK(g.kv_heads == 4);
    CHECK(g.head_dim == 128);
    CHECK(g.layers == 28);
    // pos-major: pos_stride = kv_heads*head_dim, head_stride = head_dim
    CHECK(g.pos_stride == 4 * 128);
    CHECK(g.head_stride == 128);
    CHECK(g.LayerStride() == 4LL * 2048 * 128);
    CHECK(g.Elements() == 28LL * 4 * 2048 * 128);
    // 28 * 2 (K and V) * 2048 * 4 * 128 * 2 bytes = 117 MiB, the spec's number.
    CHECK(g.Elements() * 2 * 2 == 28LL * 2 * 2048 * 4 * 128 * 2);
    std::error_code ec;
    fs::remove_all(dir, ec);
}

// ── Weight upload (Task 4) ─────────────────────────────────────────────────
//
// Runs on the synthetic converted tree the family converter wrote, never on the
// real vault: a loader test that needs the 24 GB checkpoint is a test nobody
// runs.
#include "test_mellum_moe_fixture.h"

#include <lsxcommon/mellum_moe_convert.h>
#include <lsxcommon/schema.h>

#include <cuda_runtime.h>

#include <lsxcommon/lsx_inference_nvfp4.h>

using lsxcommon::lsx_nvfp4::LsxExpertPtrRow;

#include <cstdlib>
#include <set>

namespace {

struct Tree {
    std::filesystem::path in;
    std::filesystem::path out;
};

Tree BuildConverted()
{
    Tree t;
    t.in = fs::temp_directory_path() / "lsx_mellum_loader_in";
    t.out = fs::temp_directory_path() / "lsx_mellum_loader_out";
    std::error_code ec;
    fs::remove_all(t.in, ec);
    fs::remove_all(t.out, ec);
    REQUIRE(mellum_test::BuildSyntheticCheckpoint(t.in) > 0);
    auto st = lsxcommon::mellum::ConvertMellumModel(t.in.string(), t.out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());
    return t;
}

} // namespace

TEST_CASE("LoadMellumWeights uploads every layer, expert and edge",
          "[mellum][loader]")
{
    const auto t = BuildConverted();
    const auto &cfg = mellum_test::TestCfg();

    MellumPinnedWeights pw;
    std::string error;
    REQUIRE(LoadMellumWeights(t.out.string(), pw, /*stream=*/nullptr, error));
    INFO(error);

    // Layers, and the per-layer attention kind that selects the rope table.
    REQUIRE(pw.layers.size() == static_cast<size_t>(cfg.layers));
    CHECK_FALSE(pw.layers[0].is_full_attn);
    CHECK(pw.layers[0].window == cfg.window);
    CHECK(pw.layers[3].is_full_attn);
    CHECK(pw.layers[3].window == 0);   // full attention: no bound

    // Attention projections are NVFP4 with the checkpoint's own shapes.
    CHECK(pw.layers[0].attn.q.rows == cfg.heads * cfg.head_dim);
    CHECK(pw.layers[0].attn.q.cols == cfg.hidden);
    CHECK(pw.layers[0].attn.k.rows == cfg.kv_heads * cfg.head_dim);
    CHECK(pw.layers[0].attn.o.cols == cfg.heads * cfg.head_dim);
    CHECK(pw.layers[0].attn.d_q_norm != nullptr);
    CHECK(pw.layers[0].attn.d_k_norm != nullptr);

    // The residual plane is uploaded beside the base for every attention
    // projection, and the expert slab carries NO plane (R1's read-volume rule:
    // the experts are the bytes the decode streams for every token).
    CHECK(pw.layers[0].attn.q_res.d_packed != nullptr);
    CHECK(pw.layers[0].attn.k_res.d_packed != nullptr);
    CHECK(pw.layers[0].attn.v_res.d_packed != nullptr);
    CHECK(pw.layers[0].attn.o_res.d_packed != nullptr);
    CHECK(pw.layers[0].attn.q_res.rows == pw.layers[0].attn.q.rows);
    CHECK(pw.layers[0].attn.q_res.cols == pw.layers[0].attn.q.cols);
    CHECK(pw.layers[0].attn.q_res.packed_bytes ==
          pw.layers[0].attn.q.packed_bytes);
    CHECK(pw.layers[0].attn.q_res.global_scale > 0.0f);
    CHECK(pw.layers[0].attn.q_res.global_scale !=
          pw.layers[0].attn.q.global_scale);

    // The expert residual plane: a SECOND slab beside the base one, with the
    // same per-expert record layout, and its own pointer tables. A tree without
    // it must still load (legacy single-plane), so the loader treats it as
    // optional — but when the converter wrote it, it is resident.
    for (int l = 0; l < cfg.layers; ++l) {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        REQUIRE(lw.expert_res_slab != nullptr);
        REQUIRE(lw.experts_res.size() == static_cast<size_t>(cfg.experts));
        CHECK(lw.slab_res_bytes > 0);
        // A plane is written for a SUBSET of the projections (the converter
        // writes the cheapest set that clears the gates), so the loader must
        // report exactly what the tree carries — and every present projection
        // must point inside the residual slab. At least one must be present, or
        // the file would be pointless.
        CHECK((lw.has_res_gate || lw.has_res_up || lw.has_res_down));
        for (bool present : {lw.has_res_gate, lw.has_res_up, lw.has_res_down})
            CHECK(present == true);   // the fixture converter writes all three
        REQUIRE(lw.packed_gate_res.size() == static_cast<size_t>(cfg.experts));
        CHECK(lw.packed_gate_res[0] >= lw.expert_res_slab);
        CHECK(lw.packed_gate_res[0] < lw.expert_res_slab + lw.slab_res_bytes);
        CHECK(lw.gs_gate_res[0] > 0.0f);
        // The residual slab tiles exactly like the base one.
        int64_t covered = 0;
        for (const auto &r : lw.experts_res)
            covered += r.w1_bytes + r.w2_bytes + r.w3_bytes + r.s1_bytes +
                       r.s2_bytes + r.s3_bytes;
        CHECK(covered == static_cast<int64_t>(lw.slab_res_bytes));
        // Base and residual planes carry different scales (the residual's own
        // dynamic range), so they cannot be swapped silently.
        CHECK(lw.gs_gate_res[0] != lw.gs_gate[0]);
    }

    // The router is raw BF16 (it decides the top-k SELECTION), never NVFP4.
    CHECK(pw.layers[0].router_bytes ==
          static_cast<int64_t>(cfg.experts) * cfg.hidden * 2);

    // The expert slab tiles exactly: no gap, no overlap, nothing outside.
    for (int l = 0; l < cfg.layers; ++l) {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        REQUIRE(lw.experts.size() == static_cast<size_t>(cfg.experts));
        REQUIRE(lw.expert_slab != nullptr);
        std::vector<std::pair<int64_t, int64_t>> spans;
        int64_t covered = 0;
        for (const auto &r : lw.experts) {
            for (const auto [off, bytes] :
                 {std::pair{r.w1_off, r.w1_bytes},
                  std::pair{r.w2_off, r.w2_bytes},
                  std::pair{r.w3_off, r.w3_bytes},
                  std::pair{r.s1_off, r.s1_bytes},
                  std::pair{r.s2_off, r.s2_bytes},
                  std::pair{r.s3_off, r.s3_bytes}}) {
                CHECK(off >= 0);
                CHECK(bytes > 0);
                CHECK(off + bytes <= static_cast<int64_t>(lw.slab_bytes));
                spans.emplace_back(off, off + bytes);
                covered += bytes;
            }
            // gate/down/up all have the same element count in this geometry.
            const int64_t elems = int64_t{cfg.moe_inter} * cfg.hidden;
            CHECK(r.w1_bytes == elems / 2);
            CHECK(r.s1_bytes == elems / 16);
            CHECK(r.gs1 > 0.0f);
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            CHECK(spans[i - 1].second <= spans[i].first);
        CHECK(covered == static_cast<int64_t>(lw.slab_bytes));

        // Host pointer tables point INTO the slab (no second copy).
        REQUIRE(lw.packed_gate.size() == static_cast<size_t>(cfg.experts));
        CHECK(lw.packed_gate[0] >= lw.expert_slab);
        CHECK(lw.packed_gate[0] < lw.expert_slab + lw.slab_bytes);
        CHECK(lw.d_row_table != nullptr);
    }

    // The edges stay FP16: the head's per-row error multiplies every logit.
    CHECK(pw.embed_elems == static_cast<int64_t>(cfg.vocab) * cfg.hidden);
    CHECK(pw.head_elems == pw.embed_elems);
    CHECK(pw.d_embed != nullptr);
    CHECK(pw.d_head != nullptr);
    CHECK(pw.d_final_norm != nullptr);

    // resident_bytes is counted at the allocation sites: recount here rather
    // than trusting a formula the loader could drift from.
    std::uint64_t recount = 0;
    recount += static_cast<std::uint64_t>(pw.embed_elems) * 2;
    recount += static_cast<std::uint64_t>(pw.head_elems) * 2;
    recount += static_cast<std::uint64_t>(cfg.hidden) * 2;
    for (const auto &lw : pw.layers) {
        recount += static_cast<std::uint64_t>(lw.slab_bytes);
        recount += static_cast<std::uint64_t>(lw.slab_res_bytes);
        recount += static_cast<std::uint64_t>(lw.router_bytes);
        recount += static_cast<std::uint64_t>(lw.attn.arena_bytes);
        for (const auto *w : {&lw.attn.q, &lw.attn.k, &lw.attn.v, &lw.attn.o,
                             &lw.attn.q_res, &lw.attn.k_res, &lw.attn.v_res,
                             &lw.attn.o_res})
            recount += static_cast<std::uint64_t>(w->packed_bytes + w->scale_bytes);
        // The device pointer row table: 3E rows, one per (projection, expert).
        recount += static_cast<std::uint64_t>(3 * cfg.experts) *
                   sizeof(LsxExpertPtrRow);
    }
    CHECK(pw.resident_bytes == recount);

    // Free() must release every plane, then a second Load must succeed (a leak
    // shows up as an OOM on the NEXT load, not on this one).
    pw.Free();
    CHECK(pw.d_embed == nullptr);
    CHECK(pw.d_head == nullptr);
    CHECK(pw.d_final_norm == nullptr);
    CHECK(pw.resident_bytes == 0);
    CHECK(pw.layers.empty());

    MellumPinnedWeights second;
    std::string second_error;
    REQUIRE(LoadMellumWeights(t.out.string(), second, /*stream=*/nullptr,
                              second_error));
    INFO(second_error);
    CHECK(second.layers.size() == static_cast<size_t>(cfg.layers));
    second.Free();

    std::error_code ec;
    fs::remove_all(t.in, ec);
    fs::remove_all(t.out, ec);
}

TEST_CASE("LoadMellumWeights refuses a tree whose geometry drifted",
          "[mellum][loader]")
{
    const auto t = BuildConverted();
    // Rewrite hidden_size in the index: the frozen passport gate must catch it
    // and say which field.
    const fs::path idx = t.out / "model.index.json";
    std::ifstream f(idx);
    std::stringstream ss;
    ss << f.rdbuf();
    f.close();
    std::string json = ss.str();
    const auto at = json.find("\"hidden_size\": 64");
    REQUIRE(at != std::string::npos);
    json.replace(at, std::string("\"hidden_size\": 64").size(),
                 "\"hidden_size\": 128");
    std::ofstream(idx) << json;

    MellumPinnedWeights pw;
    std::string error;
    // The synthetic escape hatch is ON for this stage, so the loader itself must
    // still refuse shapes it cannot execute: q_proj would be [64,128] against a
    // 64-wide activation stream.
    const bool loaded = LoadMellumWeights(t.out.string(), pw, nullptr, error);
    CHECK_FALSE(loaded);
    CHECK_FALSE(error.empty());
    pw.Free();

    std::error_code ec;
    fs::remove_all(t.in, ec);
    fs::remove_all(t.out, ec);
}
