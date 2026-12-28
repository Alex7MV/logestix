// Kimi-K2.6 loader test for the resident NVFP4 base+residual planes.
#include <catch2/catch_test_macros.hpp>

#include <cuda_runtime.h>

#include <filesystem>
#include <string>

#include "test_kimi_moe_fixture.h"
#include "lsxcommon/kimi_moe_convert.h"
#include "lsxcommon/kimi_moe_load.h"

namespace fs = std::filesystem;

namespace {

std::string ConvertFixture(const char *name, bool residual)
{
    const fs::path in = fs::temp_directory_path() / (std::string(name) + "_in");
    const fs::path out = fs::temp_directory_path() / (std::string(name) + "_out");
    std::error_code ec;
    fs::remove_all(in, ec);
    fs::remove_all(out, ec);
    fs::create_directories(in);
    kimitest::WriteKimiConfig(in);
    kimitest::WriteSafetensors(in, "model-00001-of-00001.safetensors",
                               kimitest::BuildSyntheticKimiModel(3));
    kimitest::WriteKimiTokenizerFiles(in);
    lsxcommon::kimi::KimiConvertOptions opts;
    opts.residual_plane = residual;
    REQUIRE(lsxcommon::kimi::ConvertKimiModel(in.string(), out, opts).ok());
    return out.string();
}

} // namespace

TEST_CASE("Kimi-K2.6 loader uploads both resident NVFP4 planes",
          "[kimi_k26][loader][residual]")
{
    const std::string model = ConvertFixture("kimi_k26_load_res", true);
    lsxcommon::kimi::KimiPinnedWeights pw;
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    REQUIRE(lsxcommon::kimi::LoadKimiPinnedWeights(model, pw, stream) ==
            cudaSuccess);
    REQUIRE(pw.layers.size() == 3);
    for (size_t l = 0; l < pw.layers.size(); ++l) {
        const auto &lw = pw.layers[l];
        INFO("layer " << l);
        REQUIRE(lw.d_q_a_packed != nullptr);
        REQUIRE(lw.d_q_b_packed != nullptr);
        REQUIRE(lw.d_kv_a_packed != nullptr);
        REQUIRE(lw.d_kv_b_packed != nullptr);
        REQUIRE(lw.d_o_packed != nullptr);
        CHECK(lw.q_a_res.d_packed != nullptr);
        CHECK(lw.q_b_res.d_packed != nullptr);
        CHECK(lw.kv_a_res.d_packed != nullptr);
        CHECK(lw.kv_b_res.d_packed != nullptr);
        CHECK(lw.o_res.d_packed != nullptr);
        CHECK(lw.q_a_res.d_scale != nullptr);
        CHECK(lw.q_a_res.gs > 0.0f);
        CHECK(lw.q_a_res.packed_bytes == lw.q_a_packed_bytes);
        CHECK(lw.q_a_res.scale_bytes == lw.q_a_scale_bytes);
    }
    CHECK(pw.resident_bytes > 0);
    pw.Free();
    CHECK(pw.layers.empty());
    cudaStreamDestroy(stream);
    std::error_code ec;
    fs::remove_all(fs::temp_directory_path() / "kimi_k26_load_res_in", ec);
    fs::remove_all(fs::temp_directory_path() / "kimi_k26_load_res_out", ec);
}

TEST_CASE("Kimi-K2.6 loader leaves residual planes null on a legacy tree",
          "[kimi_k26][loader][residual]")
{
    const std::string model = ConvertFixture("kimi_k26_load_legacy", false);
    lsxcommon::kimi::KimiPinnedWeights pw;
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    REQUIRE(lsxcommon::kimi::LoadKimiPinnedWeights(model, pw, stream) ==
            cudaSuccess);
    REQUIRE(pw.layers.size() == 3);
    for (const auto &lw : pw.layers) {
        CHECK(lw.q_a_res.d_packed == nullptr);
        CHECK(lw.q_b_res.d_packed == nullptr);
        CHECK(lw.kv_a_res.d_packed == nullptr);
        CHECK(lw.kv_b_res.d_packed == nullptr);
        CHECK(lw.o_res.d_packed == nullptr);
    }
    pw.Free();
    cudaStreamDestroy(stream);
    std::error_code ec;
    fs::remove_all(fs::temp_directory_path() / "kimi_k26_load_legacy_in", ec);
    fs::remove_all(fs::temp_directory_path() / "kimi_k26_load_legacy_out", ec);
}
