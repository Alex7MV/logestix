// ZAYA loader stage: synthetic NVFP4 tree -> device weights.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/schema.h"
#include "lsxcommon/zaya_moe_convert.h"
#include "lsxcommon/zaya_moe_load.h"
#include "test_zaya_moe_fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct Converted {
    fs::path in;
    fs::path out;
    explicit Converted(
        lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kNvFp4)
    {
        in = fs::temp_directory_path() / "lsx_zaya_load_in";
        out = fs::temp_directory_path() / "lsx_zaya_load_out";
        fs::remove_all(in);
        fs::remove_all(out);
        REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
        auto st = lsxcommon::zaya::ConvertZayaModel(in.string(),
                                                     out.string(), profile);
        INFO(st.ToString());
        REQUIRE(st.ok());
    }
    ~Converted()
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
    }
};

std::vector<uint8_t> ReadBytes(const fs::path &p)
{
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

} // namespace

TEST_CASE("load zaya synthetic tree uploads every raw and expert plane",
          "[zaya-moe-loader]")
{
    Converted fx;
    lsxcommon::zaya::ZayaPinnedWeights pw;
    std::string error;
    const bool loaded =
        lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw, nullptr, error);
    INFO(error);
    REQUIRE(loaded);
    CHECK(pw.embed != nullptr);
    CHECK(pw.final_norm != nullptr);
    CHECK(pw.input_scale != nullptr);
    CHECK(pw.input_bias != nullptr);
    REQUIRE(pw.layers.size() == static_cast<size_t>(zayatest::TestCfg().layers));
    REQUIRE(pw.top.num_experts == zayatest::TestCfg().experts);

    for (const auto &lw : pw.layers) {
        CHECK(lw.input_norm != nullptr);
        CHECK(lw.post_attention_norm != nullptr);
        CHECK(lw.q_proj != nullptr);
        CHECK(lw.k_proj != nullptr);
        CHECK(lw.v_current != nullptr);
        CHECK(lw.v_delayed != nullptr);
        CHECK(lw.o_proj != nullptr);
        CHECK(lw.conv_depthwise_w != nullptr);
        CHECK(lw.conv_depthwise_b != nullptr);
        CHECK(lw.conv_grouped_w != nullptr);
        CHECK(lw.conv_grouped_b != nullptr);
        CHECK(lw.qk_temp != nullptr);
        CHECK(lw.post_attn_residual_scale != nullptr);
        CHECK(lw.post_attn_hidden_scale != nullptr);
        CHECK(lw.post_mlp_residual_scale != nullptr);
        CHECK(lw.post_mlp_hidden_scale != nullptr);
        CHECK(lw.router_down_w != nullptr);
        CHECK(lw.router_down_b != nullptr);
        CHECK(lw.router_norm_w != nullptr);
        CHECK(lw.router_fc1_w != nullptr);
        CHECK(lw.router_fc1_b != nullptr);
        CHECK(lw.router_fc2_w != nullptr);
        CHECK(lw.router_fc2_b != nullptr);
        CHECK(lw.router_out_w != nullptr);
        CHECK(lw.router_balancing != nullptr);
        REQUIRE(lw.experts.size() ==
                static_cast<size_t>(zayatest::TestCfg().experts));
        for (const auto &ew : lw.experts) {
            CHECK(ew.gate.rows == zayatest::TestCfg().intermediate);
            CHECK(ew.gate.cols == zayatest::TestCfg().hidden);
            CHECK(ew.up.rows == zayatest::TestCfg().intermediate);
            CHECK(ew.up.cols == zayatest::TestCfg().hidden);
            CHECK(ew.down.rows == zayatest::TestCfg().hidden);
            CHECK(ew.down.cols == zayatest::TestCfg().intermediate);
            CHECK(ew.gate.packed_bytes ==
                  static_cast<int64_t>(zayatest::TestCfg().intermediate) *
                      zayatest::TestCfg().hidden / 2);
            CHECK(ew.gate.scale_bytes ==
                  static_cast<int64_t>(zayatest::TestCfg().intermediate) *
                      zayatest::TestCfg().hidden / 16);
            CHECK(ew.gate.d_packed != nullptr);
            CHECK(ew.gate.d_scales != nullptr);
            CHECK(ew.down.d_packed != nullptr);
            CHECK(ew.up.d_packed != nullptr);
            CHECK(ew.gate_res.d_packed != nullptr);
            CHECK(ew.gate_res.d_scales != nullptr);
            CHECK(ew.down_res.d_packed != nullptr);
            CHECK(ew.up_res.d_packed != nullptr);
            CHECK(ew.gate_res.rows == ew.gate.rows);
            CHECK(ew.gate_res.cols == ew.gate.cols);
            CHECK(ew.down_res.rows == ew.down.rows);
            CHECK(ew.up_res.rows == ew.up.rows);
        }
        // Layer 0 has no cross-layer router-state input in the source;
        // every later layer must have one.
        if (&lw == &pw.layers.front())
            CHECK(lw.router_state_scale == nullptr);
        else
            CHECK(lw.router_state_scale != nullptr);
        CHECK(lw.d_gate_rows != nullptr);
        CHECK(lw.d_up_rows != nullptr);
        CHECK(lw.d_down_rows != nullptr);
        CHECK(lw.d_gate_res_rows != nullptr);
        CHECK(lw.d_up_res_rows != nullptr);
        CHECK(lw.d_down_res_rows != nullptr);
    }

    // Verify the device tables point at the same allocations as the named
    // records and carry the per-tensor global scales.
    std::vector<lsxcommon::lsx_nvfp4::LsxExpertPtrRow> rows(
        static_cast<size_t>(zayatest::TestCfg().experts));
    REQUIRE(cudaMemcpy(rows.data(), pw.layers[1].d_gate_rows,
                       rows.size() * sizeof(rows[0]),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t e = 0; e < rows.size(); ++e) {
        CHECK(rows[e].packed == pw.layers[1].experts[e].gate.d_packed);
        CHECK(rows[e].scales == pw.layers[1].experts[e].gate.d_scales);
        CHECK(rows[e].gs == pw.layers[1].experts[e].gate.global_scale);
    }

    // The raw plane is the source bytes, not a re-quantized or reordered copy.
    auto raw = lsxcommon::ReadRecordBatchFromFile(
        fx.out / "pinned" / "layer_0.arrow");
    REQUIRE(raw.ok());
    auto records = lsxcommon::PinnedSchema::UnpackBatch(*raw);
    REQUIRE(records.ok());
    const lsxcommon::TensorRecord *source = nullptr;
    for (const auto &r : *records)
        if (r.name == "model.layers.0.input_layernorm.weight") source = &r;
    REQUIRE(source != nullptr);
    std::vector<uint8_t> got(source->data.size());
    REQUIRE(cudaMemcpy(got.data(), pw.layers[0].input_norm, got.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(got == source->data);
    CHECK(pw.resident_bytes > 0);
    pw.Free();
    CHECK(pw.embed == nullptr);
    CHECK(pw.layers.empty());
}

TEST_CASE("load zaya refuses a missing layer file", "[zaya-moe-loader]")
{
    Converted fx;
    std::filesystem::remove(fx.out / "pinned" / "layer_0.arrow");
    lsxcommon::zaya::ZayaPinnedWeights pw;
    std::string error;
    CHECK_FALSE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw, nullptr,
                                                 error));
    CHECK_FALSE(error.empty());
    CHECK(error.find("layer_0") != std::string::npos);
}

TEST_CASE("load zaya refuses a truncated expert payload", "[zaya-moe-loader]")
{
    Converted fx;
    const auto path = fx.out / "experts" / "layer_0" / "exp_0.arrow";
    auto bytes = ReadBytes(path);
    REQUIRE(bytes.size() > 32);
    bytes.resize(17);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    f.close();

    lsxcommon::zaya::ZayaPinnedWeights pw;
    std::string error;
    CHECK_FALSE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw, nullptr,
                                                 error));
    CHECK_FALSE(error.empty());
}

TEST_CASE("load zaya accepts a legacy base-only tree", "[zaya-moe-loader]")
{
    Converted fx;
    for (int l = 0; l < zayatest::TestCfg().layers; ++l)
        for (int e = 0; e < zayatest::TestCfg().experts; ++e)
            REQUIRE(std::filesystem::remove(
                lsxcommon::zaya::ZayaExpertResidualArrowPath(fx.out, l, e)));
    lsxcommon::zaya::ZayaPinnedWeights pw;
    std::string error;
    REQUIRE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw, nullptr,
                                             error));
    for (const auto &lw : pw.layers)
    {
        CHECK(lw.d_gate_res_rows == nullptr);
        CHECK(lw.d_up_res_rows == nullptr);
        CHECK(lw.d_down_res_rows == nullptr);
        for (const auto &ew : lw.experts)
        {
            CHECK(ew.gate_res.d_packed == nullptr);
            CHECK(ew.up_res.d_packed == nullptr);
            CHECK(ew.down_res.d_packed == nullptr);
        }
    }
    pw.Free();
}

TEST_CASE("load zaya refuses a mixed residual tree", "[zaya-moe-loader]")
{
    Converted fx;
    REQUIRE(std::filesystem::remove(
        lsxcommon::zaya::ZayaExpertResidualArrowPath(fx.out, 1, 0)));
    lsxcommon::zaya::ZayaPinnedWeights pw;
    std::string error;
    CHECK_FALSE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw, nullptr,
                                                 error));
    CHECK(error.find("residual") != std::string::npos);
}

TEST_CASE("load zaya refuses an index that names a different geometry",
          "[zaya-moe-loader]")
{
    Converted fx;
    const auto path = fx.out / "model.index.json";
    std::string text;
    {
        std::ifstream f(path);
        text.assign(std::istreambuf_iterator<char>(f),
                    std::istreambuf_iterator<char>());
    }
    const std::string needle = "\"hidden_size\": 64";
    const auto at = text.find(needle);
    REQUIRE(at != std::string::npos);
    text.replace(at, needle.size(), "\"hidden_size\": 65");
    std::ofstream(path) << text;

    lsxcommon::zaya::ZayaPinnedWeights pw;
    std::string error;
    CHECK_FALSE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw, nullptr,
                                                 error));
    CHECK_FALSE(error.empty());
}

TEST_CASE("load zaya int8-w8a16 synthetic tree", "[zaya-moe-loader]")
{
    Converted fx(lsxcommon::CodecProfile::kInt8W8A16);
    lsxcommon::zaya::ZayaPinnedWeights pw;
    std::string error;
    const bool loaded =
        lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw, nullptr, error);
    INFO(error);
    REQUIRE(loaded);
    CHECK(pw.embed == nullptr);
    CHECK(pw.embed_i8.valid());
    CHECK(pw.embed_i8.is_int8());
    REQUIRE(pw.layers.size() ==
            static_cast<size_t>(zayatest::TestCfg().layers));
    for (const auto &lw : pw.layers) {
        CHECK(lw.q_proj == nullptr);
        CHECK(lw.q_proj_i8.valid());
        CHECK(lw.k_proj == nullptr);
        CHECK(lw.k_proj_i8.valid());
        CHECK(lw.v_current == nullptr);
        CHECK(lw.v_current_i8.valid());
        CHECK(lw.v_delayed == nullptr);
        CHECK(lw.v_delayed_i8.valid());
        CHECK(lw.o_proj == nullptr);
        CHECK(lw.o_proj_i8.valid());
        CHECK(lw.d_gate_rows == nullptr);
        CHECK(lw.d_up_rows == nullptr);
        CHECK(lw.d_down_rows == nullptr);
        CHECK(lw.d_gate_res_rows == nullptr);
        CHECK(lw.d_gate_i8_rows != nullptr);
        CHECK(lw.d_up_i8_rows != nullptr);
        CHECK(lw.d_down_i8_rows != nullptr);
        for (const auto &ew : lw.experts) {
            CHECK(ew.gate.d_packed == nullptr);
            CHECK(ew.gate_i8.valid());
            CHECK(ew.gate_i8.is_int8());
            CHECK(ew.gate_i8.rows == zayatest::TestCfg().intermediate);
            CHECK(ew.gate_i8.cols == zayatest::TestCfg().hidden);
            CHECK(ew.down_i8.rows == zayatest::TestCfg().hidden);
            CHECK(ew.down_i8.cols == zayatest::TestCfg().intermediate);
            CHECK(ew.up_i8.rows == zayatest::TestCfg().intermediate);
            CHECK(ew.up_i8.cols == zayatest::TestCfg().hidden);
        }
    }
    // Device tables reference the same allocations as the named handles.
    std::vector<lsxcommon::gemv::Int8WeightPtrRow> rows(
        static_cast<size_t>(zayatest::TestCfg().experts));
    REQUIRE(cudaMemcpy(rows.data(), pw.layers[1].d_gate_i8_rows,
                       rows.size() * sizeof(rows[0]),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t e = 0; e < rows.size(); ++e) {
        CHECK(rows[e].w == pw.layers[1].experts[e].gate_i8.d_data);
        CHECK(rows[e].scale == pw.layers[1].experts[e].gate_i8.d_scale);
    }
    CHECK(pw.resident_bytes > 0);
    pw.Free();
    CHECK(pw.layers.empty());
    CHECK(pw.embed_i8.d_data == nullptr);
}

TEST_CASE("zaya int8 loader refuses malformed or mixed trees",
          "[zaya-moe-loader]")
{
    namespace fs = std::filesystem;
    {
        Converted fx(lsxcommon::CodecProfile::kInt8W8A16);
        // Remove one dense scale companion.
        const fs::path path = fx.out / "pinned" / "layer_0.arrow";
        auto batch = lsxcommon::ReadRecordBatchFromFile(path);
        REQUIRE(batch.ok());
        auto records = lsxcommon::PinnedSchema::UnpackBatch(*batch);
        REQUIRE(records.ok());
        const std::string scale =
            "model.layers.0.self_attn.qkv_proj.q_proj.weight.scale";
        records->erase(
            std::remove_if(records->begin(), records->end(),
                           [&](const lsxcommon::TensorRecord &r) {
                               return r.name == scale;
                           }),
            records->end());
        auto rewritten = lsxcommon::PinnedSchema::MakeBatch(*records);
        REQUIRE(rewritten.ok());
        REQUIRE(lsxcommon::WriteRecordBatchToFile(*rewritten, path).ok());
        lsxcommon::zaya::ZayaPinnedWeights pw;
        std::string error;
        CHECK_FALSE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw,
                                                     nullptr, error));
        CHECK(error.find("scale") != std::string::npos);
    }
    {
        Converted fx(lsxcommon::CodecProfile::kInt8W8A16);
        const fs::path path =
            fx.out / "experts" / "layer_0" / "exp_1.arrow";
        auto batch = lsxcommon::ReadRecordBatchFromFile(path);
        REQUIRE(batch.ok());
        auto pe = lsxcommon::ExpertSchema::UnpackBatch(*batch);
        REQUIRE(pe.ok());
        pe->dtype = "NVFP4";
        auto rewritten = lsxcommon::ExpertSchema::MakeBatch(*pe);
        REQUIRE(rewritten.ok());
        REQUIRE(lsxcommon::WriteRecordBatchToFile(*rewritten, path).ok());
        lsxcommon::zaya::ZayaPinnedWeights pw;
        std::string error;
        CHECK_FALSE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw,
                                                     nullptr, error));
        CHECK(error.find("encoding") != std::string::npos);
    }
    {
        Converted fx(lsxcommon::CodecProfile::kInt8W8A16);
        const fs::path src =
            fx.out / "experts" / "layer_0" / "exp_0.arrow";
        const fs::path dst =
            lsxcommon::zaya::ZayaExpertResidualArrowPath(fx.out, 0, 0);
        std::error_code ec;
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
        REQUIRE_FALSE(ec);
        lsxcommon::zaya::ZayaPinnedWeights pw;
        std::string error;
        CHECK_FALSE(lsxcommon::zaya::LoadZayaWeights(fx.out.string(), pw,
                                                     nullptr, error));
        CHECK(error.find("residual") != std::string::npos);
    }
}
