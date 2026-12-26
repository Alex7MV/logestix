// Nibbling resident projection: NVFP4 base + residual accumulation.
// The residual plane must be a real second GEMV with acc=true; a dispatcher
// that silently drops it fails the base+residual comparison.
#include <catch2/catch_test_macros.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <lsxcommon/inkling_moe_inference_pipeline.h>
#include <lsxcommon/lsx_inference_nvfp4.h>
#include <lsxcommon/safetensors_gpu.h>

#include "../libs/lsxcommon/src/nvfp4_codec.h"
#include "../libs/lsxcommon/src/nvfp4_scale.h"
#include "test_synth_checkpoint.h"

namespace {

constexpr int K = 64;
constexpr int N = 32;

float DecodeWeight(const std::vector<uint8_t> &packed,
                   const std::vector<uint8_t> &scales, float gs, size_t i)
{
    const int nib = (packed[i / 2] >> ((i & 1u) * 4)) & 0xF;
    return lsxcommon::gpu::nvfp4::E2M1Value(nib) *
           lsxcommon::nvfp4::E4m3ToFloat(scales[i / 16]) * gs;
}

}  // namespace

TEST_CASE("nibbling resident projection accumulates base then residual",
          "[nibbling][kernels]")
{
    lsxcommon::lsx_nvfp4::LsxFastMathScope fast_math(lsxcommon::FastMathMode::kOff);

    std::vector<uint16_t> raw(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < raw.size(); ++i) {
        const float v = 0.05f * std::sin(0.3f * static_cast<float>(i)) +
                        0.02f * std::cos(0.11f * static_cast<float>(i));
        raw[i] = synthtest::FloatToBf16(v);
    }
    const std::vector<int64_t> shape = {N, K};

    std::vector<uint8_t> base_packed;
    std::vector<uint8_t> base_scales;
    float base_gs = 1.0f;
    REQUIRE(lsxcommon::gpu::quantize_tensor_gpu(
        reinterpret_cast<const uint8_t *>(raw.data()),
        static_cast<int64_t>(raw.size()), "BF16", nullptr, shape, {},
        base_packed, base_scales, base_gs));

    std::vector<uint8_t> res_packed;
    std::vector<uint8_t> res_scales;
    float res_gs = 1.0f;
    REQUIRE(lsxcommon::gpu::quantize_residual_tensor_gpu(
        reinterpret_cast<const uint8_t *>(raw.data()),
        static_cast<int64_t>(raw.size()), "BF16", shape, base_packed,
        base_scales, base_gs, res_packed, res_scales, res_gs));
    REQUIRE(base_gs != 1.0f);
    REQUIRE(res_gs != 1.0f);

    std::vector<__half> x(K);
    for (int i = 0; i < K; ++i)
        x[static_cast<size_t>(i)] =
            __float2half(0.1f * std::sin(0.2f * static_cast<float>(i)));

    __half *d_x = nullptr;
    __half *d_y = nullptr;
    __half *d_y_base = nullptr;
    uint8_t *d_bp = nullptr;
    uint8_t *d_bs = nullptr;
    uint8_t *d_rp = nullptr;
    uint8_t *d_rs = nullptr;
    REQUIRE(cudaMalloc(&d_x, K * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_y, N * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_y_base, N * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_bp, base_packed.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_bs, base_scales.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_rp, res_packed.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_rs, res_scales.size()) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, x.data(), K * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_bp, base_packed.data(), base_packed.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_bs, base_scales.data(), base_scales.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_rp, res_packed.data(), res_packed.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_rs, res_scales.data(), res_scales.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    lsxcommon::lsx_nvfp4::LsxNvfp4Weight base;
    base.d_packed = d_bp;
    base.d_scales = d_bs;
    base.global_scale = base_gs;
    base.rows = N;
    base.cols = K;
    lsxcommon::lsx_nvfp4::LsxNvfp4Weight res;
    res.d_packed = d_rp;
    res.d_scales = d_rs;
    res.global_scale = res_gs;
    res.rows = N;
    res.cols = K;
    const lsxcommon::inkling::InklingDenseF16 no_f16;

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    REQUIRE(lsxcommon::inkling::RunInklingDenseProjection(
                stream, no_f16, base, res, d_x, d_y) == cudaSuccess);
    const lsxcommon::lsx_nvfp4::LsxNvfp4Weight no_res;
    REQUIRE(lsxcommon::inkling::RunInklingDenseProjection(
                stream, no_f16, base, no_res, d_x, d_y_base) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<__half> got(N);
    std::vector<__half> got_base(N);
    REQUIRE(cudaMemcpy(got.data(), d_y, N * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(got_base.data(), d_y_base, N * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    bool any_residual_effect = false;
    for (int n = 0; n < N; ++n) {
        float base_dot = 0.0f;
        float res_dot = 0.0f;
        for (int k = 0; k < K; ++k) {
            const size_t idx = static_cast<size_t>(n) * K + k;
            const float xv = __half2float(x[static_cast<size_t>(k)]);
            base_dot += xv * DecodeWeight(base_packed, base_scales, base_gs, idx);
            res_dot += xv * DecodeWeight(res_packed, res_scales, res_gs, idx);
        }
        const float base_rounded = __half2float(__float2half(base_dot));
        const float expected =
            __half2float(__float2half(base_rounded + res_dot));
        const float actual = __half2float(got[static_cast<size_t>(n)]);
        const float actual_base = __half2float(got_base[static_cast<size_t>(n)]);
        INFO("row " << n << " expected " << expected << " actual " << actual
                    << " base-only " << actual_base);
        CHECK(std::fabs(actual - expected) <= 2.0e-3f);
        CHECK(std::fabs(actual_base - base_rounded) <= 2.0e-3f);
        if (std::fabs(actual - actual_base) > 1.0e-4f)
            any_residual_effect = true;
    }
    CHECK(any_residual_effect);

    cudaStreamDestroy(stream);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_y_base);
    cudaFree(d_bp);
    cudaFree(d_bs);
    cudaFree(d_rp);
    cudaFree(d_rs);
}