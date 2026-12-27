// Ling-3.3-flash converter stage (Model Ingestion Protocol stages 1/2):
// VL-wrapper config parsing, tensor classification, FP8 tile handling, the
// second resident NVFP4 residual plane and a synthetic end-to-end conversion
// (label `convert`, bounded TIMEOUT). The frozen passport gate is relaxed with
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY so the fixture never touches the real
// 528 GB checkpoint.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "ling_moe_flash_constants.h"
#include "lsxcommon/ling_moe_flash_convert.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/schema.h"
#include "test_ling_moe_flash_fixture.h"

#include "../libs/lsxcommon/src/nvfp4_codec.h"
#include "../libs/lsxcommon/src/nvfp4_scale.h"

#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

using namespace lsxcommon::ling_flash;
namespace fs = std::filesystem;

namespace {

std::string ReadAll(const fs::path &p)
{
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

const lsxcommon::DenseNvfp4View *FindNvfp4(
    const lsxcommon::DenseNvfp4BatchViews &nv, const std::string &name)
{
    for (const auto &r : nv.records)
        if (r.name == name) return &r;
    return nullptr;
}

std::vector<float> DecodeNvfp4(const lsxcommon::DenseNvfp4View &v)
{
    size_t n = 1;
    for (int64_t i = 0; i < v.rank; ++i) n *= static_cast<size_t>(v.shape[i]);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const int nib = (v.packed[i / 2] >> ((i & 1u) * 4)) & 0xF;
        const float scale = lsxcommon::nvfp4::E4m3ToFloat(v.scales[i / 16]);
        out[i] = lsxcommon::gpu::nvfp4::E2M1Value(nib) * scale *
                 v.global_scale;
    }
    return out;
}

// Host decode of the synthetic fixture's FP8 block-128 source for one tensor
// name (the fixture's Fp8Bytes pattern + its scale pattern).
std::vector<float> SourceFp8F32(const fs::path &in,
                                const std::string &name, int rows, int cols)
{
    auto model = lsxcommon::scan_directory(in.string());
    const lsxcommon::TensorInfo *wi = nullptr;
    const lsxcommon::TensorInfo *si = nullptr;
    const lsxcommon::SafetensorsModel::Shard *ws = nullptr;
    const lsxcommon::SafetensorsModel::Shard *ss = nullptr;
    for (const auto &sh : model.shards)
        for (const auto &t : sh.tensors) {
            if (t.name == name) { wi = &t; ws = &sh; }
            if (t.name == name + "_scale_inv") { si = &t; ss = &sh; }
        }
    REQUIRE(wi != nullptr);
    REQUIRE(si != nullptr);
    auto wdata = lsxcommon::ReadTensorData(in.string(), *ws, *wi);
    auto sdata = lsxcommon::ReadTensorData(in.string(), *ss, *si);
    const int sr = (rows + 127) / 128;
    const int sc = (cols + 127) / 128;
    REQUIRE(si->shape == std::vector<int64_t>{sr, sc});
    std::vector<float> scale(static_cast<size_t>(sr) * sc);
    std::memcpy(scale.data(), sdata.data(), scale.size() * sizeof(float));
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const uint8_t bits =
                wdata[static_cast<size_t>(r) * cols + static_cast<size_t>(c)];
            out[static_cast<size_t>(r) * cols + static_cast<size_t>(c)] =
                LingFlashFp8E4m3Decode(bits) *
                scale[static_cast<size_t>(r / 128) * sc + c / 128];
        }
    return out;
}

double RelL2(const std::vector<float> &want, const std::vector<float> &got)
{
    REQUIRE(want.size() == got.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = static_cast<double>(want[i]) - got[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

} // namespace

TEST_CASE("ParseLingFlashConfig reads the nested text_config geometry",
          "[ling-flash-convert]")
{
    fs::path dir = fs::temp_directory_path() / "lsx_ling_flash_cfg";
    fs::remove_all(dir);
    fs::create_directories(dir);
    lingflash_test::WriteConfig(dir);
    auto top = ParseLingFlashConfig((dir / "config.json").string());
    INFO(top.error_msg);
    REQUIRE(top.error_msg.empty());
    const auto &c = lingflash_test::TestCfg();
    CHECK(top.hidden == c.hidden);
    CHECK(top.layers == c.layers);
    CHECK(top.vocab == c.vocab);
    CHECK(top.heads == c.heads);
    CHECK(top.kv_heads == c.kv_heads);
    CHECK(top.head_dim == c.head_dim);
    CHECK(top.qk_head_dim == c.qk_head_dim);
    CHECK(top.qk_nope == c.qk_nope);
    CHECK(top.qk_rope == c.qk_rope);
    CHECK(top.v_head == c.v_head);
    CHECK(top.q_lora == c.q_lora);
    CHECK(top.kv_lora == c.kv_lora);
    CHECK(top.conv_kernel == c.conv);
    CHECK(top.num_experts == c.experts);
    CHECK(top.top_k == c.top_k);
    CHECK(top.n_group == c.n_group);
    CHECK(top.topk_group == c.topk_group);
    CHECK(top.moe_intermediate == c.moe_inter);
    CHECK(top.shared_intermediate == c.shared_inter);
    CHECK(top.dense_intermediate == c.dense_inter);
    CHECK(top.first_k_dense == c.first_k_dense);
    CHECK(top.layer_group_size == 0);  // per-layer list form
    CHECK(top.rope_theta == Catch::Approx(20000000.0));
    CHECK(top.routed_scale == Catch::Approx(2.5));
    CHECK(top.index_ratio == c.index_ratio);
    CHECK(top.index_heads == c.index_heads);
    CHECK(top.index_head_dim == c.index_head_dim);
    CHECK(top.index_topk == c.index_topk);
    CHECK(top.index_k_norm_eps == Catch::Approx(1e-6));
    CHECK(top.num_nextn == 0);
    CHECK(top.eos_id == c.eos);
    CHECK(top.pad_id == c.pad);
    REQUIRE(top.mla_layers.size() == 1);
    CHECK(top.mla_layers[0] == 7);
    CHECK(top.kda_layers.size() == 7);
    CHECK(top.moe_layers.size() == 7);
    CHECK(top.dense_layers.size() == 1);
    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST_CASE("ParseLingFlashConfig fails on a missing config",
          "[ling-flash-convert]")
{
    auto top = ParseLingFlashConfig("/nonexistent_dir_lsx_ling_flash");
    REQUIRE_FALSE(top.error_msg.empty());
}

TEST_CASE("ParseLingFlashConfig rejects semantics drift the kernels cannot express",
          "[ling-flash-convert]")
{
    const auto rewrite = [](const char *needle, const char *replacement) {
        fs::path dir = fs::temp_directory_path() / "lsx_ling_flash_cfg_drift";
        fs::remove_all(dir);
        fs::create_directories(dir);
        lingflash_test::WriteConfig(dir);
        std::string j = ReadAll(dir / "config.json");
        const auto at = j.find(needle);
        REQUIRE(at != std::string::npos);
        j.replace(at, std::char_traits<char>::length(needle), replacement);
        std::ofstream(dir / "config.json") << j;
        auto top = ParseLingFlashConfig((dir / "config.json").string());
        std::error_code ec;
        fs::remove_all(dir, ec);
        return top;
    };
    CHECK_FALSE(rewrite("\"no_kda_lora\":true", "\"no_kda_lora\":false")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"kda_safe_gate\":true", "\"kda_safe_gate\":false")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"rope_interleave\":true",
                        "\"rope_interleave\":false")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"norm_topk_prob\":true",
                        "\"norm_topk_prob\":false")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"tie_word_embeddings\":false",
                        "\"tie_word_embeddings\":true")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"topk_method\":\"noaux_tc\"",
                        "\"topk_method\":\"greedy\"")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"use_attention_residual\":false",
                        "\"use_attention_residual\":true")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"use_latent_moe\":false", "\"use_latent_moe\":true")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"use_power_adaptive_activation\":false",
                        "\"use_power_adaptive_activation\":true")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"index_weighted_pooling\":true",
                        "\"index_weighted_pooling\":false")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"index_k_norm_type\":\"LayerNorm\"",
                        "\"index_k_norm_type\":\"RMSNorm\"")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"hidden_act\":\"silu\"", "\"hidden_act\":\"gelu\"")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"partial_rotary_factor\":0.5",
                        "\"partial_rotary_factor\":1.0")
                    .error_msg.empty());
    CHECK_FALSE(rewrite("\"num_nextn_predict_layers\":0",
                        "\"num_nextn_predict_layers\":1")
                    .error_msg.empty());
}

TEST_CASE("LingFlashDequantFp8Block128 clamps the partial last tile",
          "[ling-flash-convert]")
{
    // 130 rows -> two scale rows; the second tile only covers 2 rows.
    const std::vector<int64_t> shape{130, 128};
    const std::vector<int64_t> sshape{2, 1};
    std::vector<uint8_t> fp8(130 * 128, 0x38);  // E4M3 1.0
    std::vector<uint8_t> scale(synthtest::MakeF32Values(
        2, [](int64_t i) { return i == 0 ? 1.0f : 0.25f; }));
    std::vector<uint8_t> bf16;
    auto st = LingFlashDequantFp8Block128ToBf16Gpu(fp8, shape, scale, sshape,
                                                   bf16);
    REQUIRE(st.ok());
    REQUIRE(bf16.size() == static_cast<size_t>(130 * 128 * 2));
    const auto read_bf16 = [&](int64_t i) {
        uint16_t b = static_cast<uint16_t>(bf16[static_cast<size_t>(i) * 2]) |
                     (static_cast<uint16_t>(
                          bf16[static_cast<size_t>(i) * 2 + 1])
                      << 8);
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float v;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    };
    CHECK(read_bf16(0) == Catch::Approx(1.0f));
    CHECK(read_bf16(127 * 128) == Catch::Approx(1.0f));
    CHECK(read_bf16(128 * 128) == Catch::Approx(0.25f));
    CHECK(read_bf16(129 * 128 + 127) == Catch::Approx(0.25f));
}

TEST_CASE("ConvertLingFlashModel synthetic end to end with residual planes",
          "[ling-flash-convert]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    fs::path in = fs::temp_directory_path() / "lsx_ling_flash_convert_in";
    fs::path out = fs::temp_directory_path() / "lsx_ling_flash_convert_out";
    fs::remove_all(in);
    fs::remove_all(out);
    lingflash_test::WriteCheckpoint(in);
    LingFlashConvertOptions opts;
    opts.residual_plane = true;
    auto st = ConvertLingFlashModel(in.string(), out.string(), opts);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const fs::path base = out;
    const std::string idx = ReadAll(base / "model.index.json");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(idx).get(doc) == simdjson::SUCCESS);
    std::string_view model;
    REQUIRE(doc["model"].get_string().get(model) == simdjson::SUCCESS);
    CHECK(model == "Ling-3.3-flash");
    std::string_view mt;
    REQUIRE(doc["model_type"].get_string().get(mt) == simdjson::SUCCESS);
    CHECK(mt == "ling-3.3-flash");
    int64_t layout = 0;
    REQUIRE(doc["layout"].get_int64().get(layout) == simdjson::SUCCESS);
    CHECK(layout == 2);
    bool residual = false;
    REQUIRE(doc["residual"].get_bool().get(residual) == simdjson::SUCCESS);
    CHECK(residual);
    int64_t skipped_visual = 0;
    REQUIRE(doc["skipped_visual_tensors"].get_int64().get(skipped_visual) ==
            simdjson::SUCCESS);
    CHECK(skipped_visual == 7);
    int64_t total_experts = 0;
    REQUIRE(doc["total_experts"].get_int64().get(total_experts) ==
            simdjson::SUCCESS);
    CHECK(total_experts == 56);
    int64_t deferred_mtp = 0;
    REQUIRE(doc["deferred"]["mtp"].get_int64().get(deferred_mtp) ==
            simdjson::SUCCESS);
    CHECK(deferred_mtp == 2);
    int64_t idx_ratio = 0;
    REQUIRE(doc["index_compress_ratio"].get_int64().get(idx_ratio) ==
            simdjson::SUCCESS);
    CHECK(idx_ratio == 4);
    // mla_layers is an array; the synthetic tree has only layer 7.
    simdjson::dom::array mla_arr;
    REQUIRE(doc["mla_layers"].get_array().get(mla_arr) == simdjson::SUCCESS);
    REQUIRE(mla_arr.size() == 1);

    auto global =
        synthtest::TensorNamesIn(base / "pinned" / "global.arrow");
    CHECK(global.size() == 3);

    // KDA layer 0: every projection has a base + residual plane; the raw
    // tensors stay in the raw batch.
    auto kda = lsxcommon::LoadDenseNvfp4BatchViews(base / "pinned" /
                                                   "layer_0_nvfp4.arrow");
    REQUIRE(kda.ok());
    for (const char *n : {"attention.q_proj.weight",
                          "attention.k_proj.weight",
                          "attention.v_proj.weight",
                          "attention.o_proj.weight",
                          "attention.f_proj.weight", "attention.g_proj.weight",
                          "mlp.gate_proj.weight", "mlp.up_proj.weight",
                          "mlp.down_proj.weight"}) {
        const std::string full = std::string("model.layers.0.") + n;
        INFO(full);
        CHECK(FindNvfp4(*kda, full) != nullptr);
        CHECK(FindNvfp4(*kda, full + ".res") != nullptr);
    }
    auto raw0 = synthtest::TensorNamesIn(base / "pinned" / "layer_0.arrow");
    for (const char *n : {"attention.q_conv1d.weight",
                          "attention.A_log", "attention.dt_bias",
                          "attention.b_proj.weight",
                          "attention.o_norm.weight"}) {
        const std::string full = std::string("model.layers.0.") + n;
        INFO(full);
        CHECK(std::find(raw0.begin(), raw0.end(), full) != raw0.end());
    }

    // Sparse-MLA layer 7: absorbed projections + indexer weights stay RAW;
    // q_a/q_b/kv_a/dense get base + residual.
    auto mla = lsxcommon::LoadDenseNvfp4BatchViews(base / "pinned" /
                                                   "layer_7_nvfp4.arrow");
    REQUIRE(mla.ok());
    for (const char *n : {"attention.q_a_proj.weight",
                          "attention.q_b_proj.weight",
                          "attention.kv_a_proj_with_mqa.weight",
                          "attention.dense.weight"}) {
        const std::string full = std::string("model.layers.7.") + n;
        INFO(full);
        CHECK(FindNvfp4(*mla, full) != nullptr);
        CHECK(FindNvfp4(*mla, full + ".res") != nullptr);
    }
    for (const char *n : {"attention.g_proj.weight", "attention.w_kc",
                          "attention.w_vc",
                          "attention.indexer.wq_b.weight",
                          "attention.indexer.wk.weight",
                          "attention.indexer.wk_gate.weight",
                          "attention.indexer.wk_gate_ape",
                          "attention.indexer.weights_proj.weight",
                          "attention.indexer.k_norm.weight",
                          "attention.indexer.k_norm.bias"}) {
        const std::string full = std::string("model.layers.7.") + n;
        INFO(full);
        CHECK(FindNvfp4(*mla, full) == nullptr);
        CHECK(std::find(raw0.begin(), raw0.end(), full) == raw0.end());
    }
    auto raw7 = synthtest::TensorNamesIn(base / "pinned" / "layer_7.arrow");
    CHECK(std::find(raw7.begin(), raw7.end(),
                    "model.layers.7.attention.indexer.wq_b.weight") !=
          raw7.end());
    CHECK(std::find(raw7.begin(), raw7.end(),
                    "model.layers.7.attention.w_kc") != raw7.end());

    // Shared experts: base + residual.
    auto shared = lsxcommon::LoadDenseNvfp4BatchViews(
        base / "shared" / "layer_1_nvfp4.arrow");
    REQUIRE(shared.ok());
    CHECK(FindNvfp4(*shared,
                    "model.layers.1.mlp.shared_experts.gate_proj.weight") !=
          nullptr);
    CHECK(FindNvfp4(*shared, "model.layers.1.mlp.shared_experts.gate_proj.weight.res") !=
          nullptr);

    // Routed experts: single NVFP4 plane, no residual companion.
    CHECK(fs::exists(base / "experts" / "layer_1" / "exp_0.arrow"));
    CHECK(fs::exists(base / "experts" / "layer_7" / "exp_7.arrow"));
    auto pe_batch = lsxcommon::ReadRecordBatchFromFile(base / "experts" /
                                                       "layer_1" / "exp_0.arrow");
    REQUIRE(pe_batch.ok());
    auto pe = lsxcommon::ExpertSchema::UnpackBatch(*pe_batch, 16);
    REQUIRE(pe.ok());
    CHECK(pe->dtype == "NVFP4");
    CHECK(pe->w1_packed.size() == static_cast<size_t>(128 * 256 / 2));
    CHECK(pe->w1_scales.size() == static_cast<size_t>(128 * 256 / 16));
    CHECK(pe->w1_global_scale != 1.0f);

    // The residual is a REAL second plane: base+res reconstructs the FP8
    // source at least 2x better than base alone.
    const std::string wq = "model.layers.0.attention.q_proj.weight";
    const auto *base_v = FindNvfp4(*kda, wq);
    const auto *res_v = FindNvfp4(*kda, wq + ".res");
    REQUIRE(base_v != nullptr);
    REQUIRE(res_v != nullptr);
    CHECK(base_v->packed_bytes == res_v->packed_bytes);
    CHECK_FALSE(std::equal(base_v->packed,
                           base_v->packed + base_v->packed_bytes,
                           res_v->packed));
    const auto &c = lingflash_test::TestCfg();
    const auto src = SourceFp8F32(in, wq, c.heads * c.head_dim, c.hidden);
    const auto bv = DecodeNvfp4(*base_v);
    const auto rv = DecodeNvfp4(*res_v);
    REQUIRE(src.size() == bv.size());
    std::vector<float> both(src.size());
    for (size_t i = 0; i < src.size(); ++i) both[i] = bv[i] + rv[i];
    const double base_err = RelL2(src, bv);
    const double both_err = RelL2(src, both);
    INFO("base relL2=" << base_err << " base+res relL2=" << both_err);
    CHECK(both_err * 2.0 < base_err);

    // layer_8 (past kLayers ... synthetic layers) is absent from pinned/.
    CHECK_FALSE(fs::exists(base / "pinned" / "layer_8.arrow"));
    CHECK_FALSE(fs::exists(base / "pinned" / "layer_8_nvfp4.arrow"));

    // Residual OFF: legacy 4-bit-only tree, no `.res` records anywhere.
    fs::path out2 = fs::temp_directory_path() / "lsx_ling_flash_convert_out2";
    fs::remove_all(out2);
    LingFlashConvertOptions off;
    auto st2 = ConvertLingFlashModel(in.string(), out2.string(), off);
    INFO(st2.ToString());
    REQUIRE(st2.ok());
    const std::string idx2 = ReadAll(out2 / "model.index.json");
    CHECK(idx2.find("\"residual\": false") != std::string::npos);
    auto nv2 = lsxcommon::LoadDenseNvfp4BatchViews(out2 / "pinned" /
                                                   "layer_0_nvfp4.arrow");
    REQUIRE(nv2.ok());
    for (const auto &r : nv2->records)
        CHECK(r.name.find(".res") == std::string::npos);

    std::error_code ec;
    fs::remove_all(in, ec);
    fs::remove_all(out, ec);
    fs::remove_all(out2, ec);
}
