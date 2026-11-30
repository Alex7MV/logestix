// Task 20 — the W8A16 prefill GEMM (RunW8A16Gemm).
//
// The GEMM exists so a prefill does not degenerate into `seq` GEMVs. Its
// numeric relation to the decode path is the thing to pin, and it has two parts:
//
//   * with EXACTLY representable weights (a power-of-two per-row scale, so
//     code*scale is exact in f16) the tile path must agree with the fp32 GEMV to
//     within fp32 accumulation-order noise — that proves the tiling, the
//     fragment layouts and the epilogue indexing are right, not just plausible;
//   * with arbitrary f32 scales the remaining difference is the f16 weight tile
//     the MMA requires (GA10x has no mixed s8 x f16 tensor core), so the bound
//     is the tile's own rounding, not the kernel's structure.
//
// Determinism is separate and stricter: two runs, and the same row computed in
// two batch shapes, must be bit-identical.
#include <catch2/catch_all.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "lsxcommon/exec_dispatch.h"
#include "lsxcommon/hardware_target.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_tc_gemm.h"

namespace gemv = lsxcommon::gemv;
namespace tc = lsxcommon::lsx_tc;
namespace hw = lsxcommon::hw;

namespace {

// The tile path's weight rounding: f16 has an 11-bit significand, so a
// dequantized weight can move by up to 2^-11 relative before it is multiplied.
// Anything above this on a random-scale problem is a structural bug.
constexpr double kF16TileBound = 1e-3;

struct DevBuf {
    void *d = nullptr;
    explicit DevBuf(size_t bytes)
    {
        REQUIRE(cudaMalloc(&d, bytes ? bytes : 1) == cudaSuccess);
    }
    ~DevBuf() { cudaFree(d); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
};

uint32_t g_seed = 424242u;
float Rand(float lo, float hi)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * (float)((g_seed >> 8) % 10000) / 10000.0f;
}

struct Problem {
    int seq = 1, K = 0, N = 0;
    std::vector<int8_t> w;         // [N, K]
    std::vector<float> scale;      // [N]
    std::vector<__half> x;         // [seq, K]
};

// `exact` picks a power-of-two scale and codes whose product is exact in f16:
// every |code| <= 127 is an integer, and 2^-7 scaling keeps 127/128 inside f16's
// exact-integer range.
Problem MakeProblem(int seq, int K, int N, bool exact)
{
    Problem p;
    p.seq = seq;
    p.K = K;
    p.N = N;
    p.w.resize((size_t)N * K);
    p.scale.resize(N);
    p.x.resize((size_t)seq * K);
    for (size_t i = 0; i < p.w.size(); ++i)
        p.w[i] = (int8_t)((int)Rand(-127.0f, 127.0f));
    for (int n = 0; n < N; ++n)
        p.scale[n] = exact ? 1.0f / 128.0f : Rand(1e-4f, 3e-2f);
    for (size_t i = 0; i < p.x.size(); ++i)
        p.x[i] = __float2half(Rand(-1.0f, 1.0f));
    return p;
}

// GEMV reference, one row at a time: the decode path at fp32 precision.
std::vector<double> GemvRows(const Problem &p, const std::vector<int8_t> &w,
                             const std::vector<float> &scale)
{
    DevBuf dw(w.size());
    DevBuf ds(scale.size() * sizeof(float));
    DevBuf dx(p.x.size() * sizeof(__half));
    DevBuf dy((size_t)p.seq * p.N * sizeof(float));
    REQUIRE(cudaMemcpy(dw.d, w.data(), w.size(), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(ds.d, scale.data(), scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dx.d, p.x.data(), p.x.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(gemv::RunLxGemmVecInt8(
                nullptr, static_cast<const int8_t *>(dw.d),
                static_cast<const float *>(ds.d), dx.d, p.seq, p.N, p.K,
                gemv::LxDtype::kF16, 1.0f, dy.d, gemv::LxDtype::kF32, 0.0f) ==
            cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> f((size_t)p.seq * p.N);
    REQUIRE(cudaMemcpy(f.data(), dy.d, f.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    return std::vector<double>(f.begin(), f.end());
}

struct GemmRun {
    std::vector<__half> y;
    cudaError_t status = cudaSuccess;
};

GemmRun CallGemm(const Problem &p, const std::vector<__half> &y0,
                 bool accumulate)
{
    DevBuf dw(p.w.size());
    DevBuf ds(p.scale.size() * sizeof(float));
    DevBuf dx(p.x.size() * sizeof(__half));
    DevBuf dy((size_t)p.seq * p.N * sizeof(__half));
    REQUIRE(cudaMemcpy(dw.d, p.w.data(), p.w.size(), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(ds.d, p.scale.data(), p.scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dx.d, p.x.data(), p.x.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    if (!y0.empty())
        REQUIRE(cudaMemcpy(dy.d, y0.data(), y0.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
    GemmRun r;
    r.status = tc::RunW8A16Gemm(nullptr, static_cast<const int8_t *>(dw.d),
                                static_cast<const float *>(ds.d), dx.d, p.seq,
                                p.K, p.N, gemv::LxDtype::kF16,
                                static_cast<__half *>(dy.d), accumulate);
    if (r.status != cudaSuccess) return r;
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    r.y.resize((size_t)p.seq * p.N);
    REQUIRE(cudaMemcpy(r.y.data(), dy.d, r.y.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    return r;
}

// y is f16, so the reference is rounded to f16 before comparing: otherwise the
// destination's own quantisation (2^-11 relative, ~2.8e-4 in L2) would be
// charged to the kernel and mask everything the test is actually pinning.
double RelL2(const std::vector<__half> &got, const std::vector<double> &ref)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = (double)__half2float(__float2half_rn((float)ref[i]));
        const double d = (double)__half2float(got[i]) - r;
        num += d * d;
        den += r * r;
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

// Worst per-element relative deviation from the f16-rounded reference. Two
// correct kernels that accumulate an fp32 sum in different orders land on
// different f16 values only when the sum sits on a rounding tie — that is one
// f16 ulp (2^-11 of the value), never more.
double MaxRelErr(const std::vector<__half> &got, const std::vector<double> &ref)
{
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = (double)__half2float(__float2half_rn((float)ref[i]));
        const double scale = std::max(1.0, std::fabs(r));
        worst = std::max(worst, std::fabs((double)__half2float(got[i]) - r) /
                                    scale);
    }
    return worst;
}

} // namespace

TEST_CASE("w8a16 gemm agrees with the gemv path when the tile is exact")
{
    // seq==1 and seq==8 on the same weights: the MMA's accumulation order is its
    // own, so "agrees" means fp32-noise, not bit-equality.
    for (int seq : {1, 8}) {
        const Problem p = MakeProblem(seq, 256, 64, /*exact=*/true);
        const auto ref = GemvRows(p, p.w, p.scale);
        const GemmRun r = CallGemm(p, {}, false);
        REQUIRE(r.status == cudaSuccess);
        const double rel = RelL2(r.y, ref);
        const double worst = MaxRelErr(r.y, ref);
        INFO("seq=" << seq << " relative L2 vs fp32 GEMV = " << rel
                    << " worst element = " << worst);
        // The tiling is exact here (power-of-two scales), so what is left is
        // accumulation order: fp32 noise in the sum, and one f16 ulp at the
        // output where a tie falls the other way.
        CHECK(rel < 2e-4);
        CHECK(worst < 1e-3);
    }
}

TEST_CASE("w8a16 gemm with arbitrary scales is inside the f16 tile bound")
{
    const Problem p = MakeProblem(8, 256, 64, /*exact=*/false);
    const auto ref = GemvRows(p, p.w, p.scale);
    const GemmRun r = CallGemm(p, {}, false);
    REQUIRE(r.status == cudaSuccess);
    const double rel = RelL2(r.y, ref);
    INFO("relative L2 vs fp32 GEMV = " << rel);
    CHECK(rel < kF16TileBound);
}

TEST_CASE("w8a16 gemm is deterministic across runs and batch shapes")
{
    const Problem p8 = MakeProblem(8, 256, 64, false);
    const GemmRun a = CallGemm(p8, {}, false);
    const GemmRun b = CallGemm(p8, {}, false);
    REQUIRE(a.status == cudaSuccess);
    REQUIRE(a.y == b.y);

    // Row s of an 8-row call must equal the 1-row call on the same row: nothing
    // in the tile's accumulation may depend on how many rows share the launch.
    for (int s = 0; s < 8; ++s) {
        Problem one = p8;
        one.seq = 1;
        one.x.assign(p8.x.begin() + (size_t)s * p8.K,
                     p8.x.begin() + (size_t)(s + 1) * p8.K);
        const GemmRun single = CallGemm(one, {}, false);
        REQUIRE(single.status == cudaSuccess);
        for (int n = 0; n < p8.N; ++n) {
            INFO("s=" << s << " n=" << n);
            REQUIRE(single.y[(size_t)n] == a.y[(size_t)s * p8.N + n]);
        }
    }
}

TEST_CASE("w8a16 gemm handles an M, N and K tail without reading past them")
{
    // 3 rows (M tail), N=40 (not a multiple of the 64-wide tile), K=48 (not a
    // multiple of the 32-deep K tile): all three padding paths in one call.
    const Problem p = MakeProblem(3, 48, 40, true);
    const auto ref = GemvRows(p, p.w, p.scale);
    const GemmRun r = CallGemm(p, {}, false);
    REQUIRE(r.status == cudaSuccess);
    REQUIRE(r.y.size() == (size_t)3 * 40);
    const double rel = RelL2(r.y, ref);
    INFO("tail-shape relative L2 vs fp32 GEMV = " << rel);
    CHECK(rel < 2e-4);
}

TEST_CASE("w8a16 gemm stages an unaligned K through the scalar path")
{
    // K = 40 makes the weight rows 40 bytes wide, so every odd row starts at an
    // address that is NOT 16-byte aligned: the cp.async path must decline those
    // segments (a misaligned 16-byte cp.async is undefined, not slow) and the
    // scalar fill must produce the same tile. N = 24 also exercises the N tail.
    const Problem p = MakeProblem(2, 40, 24, /*exact=*/true);
    const auto ref = GemvRows(p, p.w, p.scale);
    const GemmRun r = CallGemm(p, {}, false);
    REQUIRE(r.status == cudaSuccess);
    const double rel = RelL2(r.y, ref);
    INFO("unaligned-K relative L2 vs fp32 GEMV = " << rel);
    CHECK(rel < 2e-4);
}

TEST_CASE("w8a16 gemm accumulate mode adds the existing destination")
{
    const Problem p = MakeProblem(4, 128, 64, true);
    std::vector<__half> y0((size_t)p.seq * p.N);
    for (size_t i = 0; i < y0.size(); ++i) y0[i] = __float2half(Rand(-0.5f, 0.5f));
    const GemmRun plain = CallGemm(p, {}, false);
    REQUIRE(plain.status == cudaSuccess);
    const GemmRun acc = CallGemm(p, y0, true);
    REQUIRE(acc.status == cudaSuccess);
    for (size_t i = 0; i < acc.y.size(); ++i) {
        const double expect = (double)__half2float(plain.y[i]) +
                              (double)__half2float(y0[i]);
        INFO("i=" << i);
        // One f16 rounding step between the two orders of addition.
        CHECK(std::fabs((double)__half2float(acc.y[i]) - expect) <=
              2.0 * 9.77e-4 * std::max(1.0, std::fabs(expect)));
    }
}

TEST_CASE("w8a16 gemm refuses a target the dispatcher says has no such kernel")
{
    const Problem p = MakeProblem(2, 64, 64, true);
    DevBuf dw(p.w.size());
    DevBuf ds(p.scale.size() * sizeof(float));
    DevBuf dx(p.x.size() * sizeof(__half));
    DevBuf dy((size_t)p.seq * p.N * sizeof(__half));
    const auto *w = static_cast<const int8_t *>(dw.d);
    const auto *s = static_cast<const float *>(ds.d);

    const hw::HardwareTarget saved = hw::ActiveTarget();
    hw::SetActiveTargetForTesting(hw::HardwareTarget{});
    lsxcommon::exec::ResetActiveExecPlanForTesting();
    CHECK(tc::RunW8A16Gemm(nullptr, w, s, dx.d, p.seq, p.K, p.N,
                           gemv::LxDtype::kF16,
                           static_cast<__half *>(dy.d), false) ==
          cudaErrorNotSupported);
    hw::SetActiveTargetForTesting(hw::TargetFromCpuFeatures(true, true, true,
                                                            true, false, false));
    lsxcommon::exec::ResetActiveExecPlanForTesting();
    CHECK(tc::RunW8A16Gemm(nullptr, w, s, dx.d, p.seq, p.K, p.N,
                           gemv::LxDtype::kF16,
                           static_cast<__half *>(dy.d), false) ==
          cudaErrorNotSupported);
    hw::SetActiveTargetForTesting(saved);
    lsxcommon::exec::ResetActiveExecPlanForTesting();
    hw::ResetActiveTargetForTesting();
    // And the real target still runs it.
    CHECK(tc::RunW8A16Gemm(nullptr, w, s, dx.d, p.seq, p.K, p.N,
                           gemv::LxDtype::kF16,
                           static_cast<__half *>(dy.d), false) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
}

TEST_CASE("w8a16 gemm rejects null operands and f32 activations")
{
    const Problem p = MakeProblem(1, 64, 64, true);
    DevBuf dw(p.w.size());
    DevBuf ds(p.scale.size() * sizeof(float));
    DevBuf dx(p.x.size() * sizeof(__half));
    DevBuf dy((size_t)p.N * sizeof(__half));
    const auto *w = static_cast<const int8_t *>(dw.d);
    const auto *s = static_cast<const float *>(ds.d);
    CHECK(tc::RunW8A16Gemm(nullptr, nullptr, s, dx.d, 1, p.K, p.N,
                           gemv::LxDtype::kF16, static_cast<__half *>(dy.d),
                           false) == cudaErrorInvalidValue);
    CHECK(tc::RunW8A16Gemm(nullptr, w, nullptr, dx.d, 1, p.K, p.N,
                           gemv::LxDtype::kF16, static_cast<__half *>(dy.d),
                           false) == cudaErrorInvalidValue);
    CHECK(tc::RunW8A16Gemm(nullptr, w, s, dx.d, 1, p.K, p.N,
                           gemv::LxDtype::kF32, static_cast<__half *>(dy.d),
                           false) == cudaErrorInvalidValue);
}
