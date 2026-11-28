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
