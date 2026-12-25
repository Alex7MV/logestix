// GLM-5.4 absorbed-MLA head GEMV: device NVFP4 planes vs host reference.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "test_glm_moe_loop_fixture.h"

#include "lsxcommon/glm_moe_loop_convert.h"
#include "lsxcommon/glm_moe_loop_inference.h"
#include "lsxcommon/glm_moe_loop_load.h"
#include "nvfp4_scale.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;
using Catch::Approx;

namespace {

float E2m1(int nib)
{
    static const float k[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                               2.0f, 3.0f, 4.0f, 6.0f};
    const float v = k[nib & 7];
    return (nib & 8) ? -v : v;
}

float DotNvfp4(const std::vector<uint8_t> &packed,
               const std::vector<uint8_t> &scales, float gs, int row, int K,
               const std::vector<float> &x)
{
    float acc = 0.0f;
    const int blocks = K / 16;
    for (int b = 0; b < blocks; ++b) {
        const float sc =
            lsxcommon::nvfp4::E4m3ToFloat(scales[static_cast<size_t>(row) * blocks + b]) *
            gs;
        for (int j = 0; j < 16; ++j) {
            const int i = b * 16 + j;
            const uint8_t byte =
                packed[(static_cast<size_t>(row) * K + i) / 2];
            const int nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
            acc += E2m1(nib) * sc * x[static_cast<size_t>(i)];
        }
    }
    return acc;
}

}  // namespace

TEST_CASE("glm-5.4 absorbed head GEMV applies base + residual planes",
          "[kernels][glm_loop]")
{
    const fs::path src = fs::temp_directory_path() / "glm_loop_kernels_src";
    const fs::path out = fs::temp_directory_path() / "glm_loop_kernels_out";
    fs::remove_all(src);
    fs::remove_all(out);
    glmlooptest::BuildSyntheticCheckpoint(src);
    auto st = lsxcommon::glm_moe_loop::ConvertGlmLoopModel(src.string(), out);
    INFO(st.ToString());
    REQUIRE(st.ok());

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    lsxcommon::glm_moe_loop::LoopPinnedWeights pw;
    std::string error;
    REQUIRE(lsxcommon::glm_moe_loop::LoadGlmLoopDenseWeights(
        out.string(), pw, stream, error));
    const auto &w = pw.layers[0].wk_t;
    const auto &wr = pw.layers[0].wk_t_res;
    REQUIRE(w.d_packed != nullptr);
    REQUIRE(wr.d_packed != nullptr);
    REQUIRE(w.cols == 32);  // qk_nope of the tiny fixture
    const int heads = 2;
    const int K = 32;
    const int N = w.rows / heads;  // kv_lora per head
    REQUIRE(N == 32);

    std::vector<uint8_t> packed(static_cast<size_t>(w.packed_bytes));
    std::vector<uint8_t> scales(static_cast<size_t>(w.scale_bytes));
    std::vector<uint8_t> rpacked(static_cast<size_t>(wr.packed_bytes));
    std::vector<uint8_t> rscales(static_cast<size_t>(wr.scale_bytes));
    REQUIRE(cudaMemcpy(packed.data(), w.d_packed, packed.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(scales.data(), w.d_scales, scales.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(rpacked.data(), wr.d_packed, rpacked.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(rscales.data(), wr.d_scales, rscales.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    std::vector<__half> x(static_cast<size_t>(heads) * K);
    std::vector<float> xf(static_cast<size_t>(heads) * K);
    for (size_t i = 0; i < xf.size(); ++i) {
        xf[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.03125f;
        x[i] = __float2half(xf[i]);
        xf[i] = __half2float(x[i]);
    }
    __half *d_x = nullptr;
    float *d_y = nullptr;
    REQUIRE(cudaMalloc(&d_x, x.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_y, static_cast<size_t>(heads) * N * sizeof(float)) ==
            cudaSuccess);
    REQUIRE(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(__half),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess);
    REQUIRE(lsxcommon::glm_moe_loop::RunGlmLoopHeadGemv(
                stream, w, wr, d_x, nullptr, d_y, heads, K, N) ==
            cudaSuccess);
    std::vector<float> got(static_cast<size_t>(heads) * N);
    REQUIRE(cudaMemcpyAsync(got.data(), d_y, got.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    double num = 0.0, den = 0.0;
    for (int h = 0; h < heads; ++h) {
        for (int n = 0; n < N; ++n) {
            const int row = h * N + n;
            const float want =
                DotNvfp4(packed, scales, w.global_scale, row, K,
                         std::vector<float>(xf.begin() + h * K,
                                            xf.begin() + (h + 1) * K)) +
                DotNvfp4(rpacked, rscales, wr.global_scale, row, K,
                         std::vector<float>(xf.begin() + h * K,
                                            xf.begin() + (h + 1) * K));
            const double d = got[static_cast<size_t>(row)] - want;
            num += d * d;
            den += static_cast<double>(want) * want;
        }
    }
    INFO("head gemv relL2=" << std::sqrt(num / den));
    CHECK(std::sqrt(num / den) < 1e-5);
    cudaFree(d_x);
    cudaFree(d_y);
    pw.Free();
    cudaStreamDestroy(stream);
}