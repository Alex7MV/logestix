// GLM-5.4 absorbed-MLA head GEMV: device NVFP4 planes vs host reference.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "test_glm_moe_loop_fixture.h"

#include "lsxcommon/glm_moe_loop_convert.h"
#include "lsxcommon/glm_moe_loop_inference.h"
#include "lsxcommon/glm_moe_loop_load.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "nvfp4_scale.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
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

TEST_CASE("glm-5.4 host placement resolves neutral expert views",
          "[kernels][glm_loop][cpu_moe]")
{
    const fs::path src = fs::temp_directory_path() / "glm_loop_host_src";
    const fs::path out = fs::temp_directory_path() / "glm_loop_host_out";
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

    lsxcommon::moe::MoEExpertStore store;
    store.experts.first_moe_layer = pw.top.first_dense;
    REQUIRE(lsxcommon::moe::LoadMoEExpertStore(out.string(), store, error));

    const auto spec = lsxcommon::glm_moe_loop::GlmLoopHybridSpec(pw.top);
    CHECK(spec.shape.in == pw.top.hidden);
    CHECK(spec.shape.inter == pw.top.moe_inter);
    CHECK(spec.shape.out == pw.top.hidden);
    CHECK(spec.topk == pw.top.top_k);
    CHECK(spec.experts_per_layer == pw.top.experts);

    lsxcommon::glm_moe_loop::GlmLoopPlacementCtx ctx{
        &store, nullptr, pw.top.hidden, pw.top.moe_inter, pw.top.experts};
    lsxcommon::cpu::moe::Placement p;
    REQUIRE(lsxcommon::glm_moe_loop::GlmLoopResolvePlacement(&ctx, 1, 3, &p));
    CHECK(p.view.gate.rows == pw.top.moe_inter);
    CHECK(p.view.gate.cols == pw.top.hidden);
    CHECK(p.view.up.rows == pw.top.moe_inter);
    CHECK(p.view.up.cols == pw.top.hidden);
    CHECK(p.view.down.rows == pw.top.hidden);
    CHECK(p.view.down.cols == pw.top.moe_inter);
    CHECK(p.view.gate.packed != nullptr);
    CHECK(p.view.up.packed != nullptr);
    CHECK(p.view.down.packed != nullptr);
    CHECK_FALSE(p.on_device);
    CHECK_FALSE(
        lsxcommon::glm_moe_loop::GlmLoopResolvePlacement(&ctx, 1, -1, &p));
    CHECK_FALSE(
        lsxcommon::glm_moe_loop::GlmLoopResolvePlacement(&ctx, 1, 99, &p));

    pw.Free();
    store.Free();
    cudaStreamDestroy(stream);
}

TEST_CASE("glm-5.4 all-cpu seam computes every routed expert deterministically",
          "[kernels][glm_loop][cpu_moe]")
{
    if (!lsxcommon::cpu::moe::HostHasAvx512())
        SKIP("host AVX-512 expert path unavailable");
    setenv("LSX_CPU_MOE", "all-cpu", 1);
    const fs::path src = fs::temp_directory_path() / "glm_loop_seam_src";
    const fs::path out = fs::temp_directory_path() / "glm_loop_seam_out";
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
    lsxcommon::moe::MoEExpertStore store;
    store.experts.first_moe_layer = pw.top.first_dense;
    REQUIRE(lsxcommon::moe::LoadMoEExpertStore(out.string(), store, error));

    std::string why;
    auto *h = lsxcommon::glm_moe_loop::CreateGlmLoopHybrid(pw, store, nullptr,
                                                           &why);
    INFO(why);
    REQUIRE(h != nullptr);

    const int K = pw.top.top_k;
    std::vector<lsxcommon::moe::MoERoutedSlot> slots(K);
    for (int k = 0; k < K; ++k) {
        slots[k].eid = 3 - k;
        slots[k].coeff = 1.0f / K;
    }
    std::vector<__half> hx(pw.top.hidden);
    for (size_t i = 0; i < hx.size(); ++i)
        hx[i] = __float2half((static_cast<int>(i % 7) - 3) * 0.03125f);
    __half *d_x = nullptr;
    float *d_routed = nullptr;
    REQUIRE(cudaMalloc(&d_x, hx.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_routed, pw.top.hidden * sizeof(float)) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    std::string err;
    REQUIRE(lsxcommon::glm_moe_loop::RunGlmLoopRoutedExperts(
                h, stream, 1, slots.data(), K, hx.data(), d_x, d_routed,
                err) == cudaSuccess);
    std::vector<float> a(pw.top.hidden), b(pw.top.hidden);
    REQUIRE(cudaMemcpy(a.data(), d_routed, a.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(lsxcommon::glm_moe_loop::RunGlmLoopRoutedExperts(
                h, stream, 1, slots.data(), K, hx.data(), d_x, d_routed,
                err) == cudaSuccess);
    REQUIRE(cudaMemcpy(b.data(), d_routed, b.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(a == b);
    CHECK(lsxcommon::glm_moe_loop::GlmLoopHostExperts(h) == 2 * K);

    cudaFree(d_x);
    cudaFree(d_routed);
    lsxcommon::glm_moe_loop::FreeGlmLoopHybrid(h);
    pw.Free();
    store.Free();
    cudaStreamDestroy(stream);
    unsetenv("LSX_CPU_MOE");
}
