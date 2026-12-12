// Task 19 — the W8A16 decode GEMV (gemv::RunLxGemmVecInt8).
//
// Three properties, each of which has bitten this tree before:
//
//   1. It agrees with an independent dequantize-then-multiply reference. The
//      reference accumulates in fp64 over f32 dequantized weights, so the only
//      difference left is the kernel's f32 accumulation order.
//   2. It is bit-identical across runs (no atomics, no workspace).
//   3. It is bit-identical between launch shapes: the same row must produce the
//      same bits whether it was computed in a seq==1 launch or in a seq==8 one.
//      That is what lets a decode step run alone and inside a batch without
//      changing the answer.
#include <catch2/catch_all.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "lsxcommon/lsx_gemv.h"

namespace gemv = lsxcommon::gemv;

namespace {

constexpr int kN = 64;
constexpr int kK = 256;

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

uint32_t g_seed = 20261130u;
float Rand(float lo, float hi)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * (float)((g_seed >> 8) % 10000) / 10000.0f;
}

struct Problem {
    std::vector<int8_t> w;      // [N, K]
    std::vector<float> scale;   // [N]
    std::vector<__nv_bfloat16> x;  // [seq, K]
    int seq = 0;
};

Problem MakeProblem(int seq)
{
    Problem p;
    p.seq = seq;
    p.w.resize((size_t)kN * kK);
    p.scale.resize(kN);
    p.x.resize((size_t)seq * kK);
    for (size_t i = 0; i < p.w.size(); ++i)
        p.w[i] = (int8_t)((int)(Rand(-127.0f, 127.0f)));
    for (int n = 0; n < kN; ++n)
        p.scale[n] = Rand(1e-4f, 3e-2f) * (n % 7 == 0 ? 0.0f : 1.0f);
    for (size_t i = 0; i < p.x.size(); ++i)
        p.x[i] = __float2bfloat16(Rand(-1.0f, 1.0f));
    return p;
}

// fp64 reference over f32-dequantized weights.
std::vector<double> Reference(const Problem &p, float alpha, int row_offset,
                              int rows)
{
    std::vector<double> y((size_t)rows * kN, 0.0);
    for (int s = 0; s < rows; ++s) {
        for (int n = 0; n < kN; ++n) {
            double acc = 0.0;
            for (int k = 0; k < kK; ++k) {
                const double wf = (double)p.w[(size_t)n * kK + k] *
                                  (double)p.scale[n];
                const double xf = (double)__bfloat162float(
                    p.x[(size_t)(s + row_offset) * kK + k]);
                acc += wf * xf;
            }
            y[(size_t)s * kN + n] = (double)alpha * acc;
        }
    }
    return y;
}

struct Run {
    std::vector<float> y;
    cudaError_t status = cudaSuccess;
};

Run Call(const Problem &p, float alpha, bool acc_mode, int rows_to_use)
{
    DevBuf dw(p.w.size());
    DevBuf ds(p.scale.size() * sizeof(float));
    DevBuf dx(p.x.size() * sizeof(__nv_bfloat16));
    DevBuf dy((size_t)rows_to_use * kN * sizeof(float));
    REQUIRE(cudaMemcpy(dw.d, p.w.data(), p.w.size(), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(ds.d, p.scale.data(), p.scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dx.d, p.x.data(),
                       (size_t)rows_to_use * kK * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    Run r;
    if (acc_mode) {
        std::vector<float> zeros((size_t)rows_to_use * kN, 0.0f);
        REQUIRE(cudaMemcpy(dy.d, zeros.data(), zeros.size() * sizeof(float),
                           cudaMemcpyHostToDevice) == cudaSuccess);
    }
    r.status = gemv::RunLxGemmVecInt8(
        nullptr, static_cast<const int8_t *>(dw.d),
        static_cast<const float *>(ds.d), dx.d, rows_to_use, kN, kK,
        gemv::LxDtype::kBF16, alpha, dy.d, gemv::LxDtype::kF32,
        acc_mode ? 1.0f : 0.0f);
    REQUIRE(r.status == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    r.y.resize((size_t)rows_to_use * kN);
    REQUIRE(cudaMemcpy(r.y.data(), dy.d, r.y.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    return r;
}

} // namespace

TEST_CASE("w8a16 gemv matches a dequantized-f32 reference within 1e-4 relative")
{
    const Problem p = MakeProblem(1);
    const Run r = Call(p, 1.0f, false, 1);
    const auto ref = Reference(p, 1.0f, 0, 1);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < r.y.size(); ++i) {
        const double d = (double)r.y[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    REQUIRE(den > 0.0);
    const double rel = std::sqrt(num / den);
    INFO("relative L2 error = " << rel);
    CHECK(rel < 1e-4);
}

TEST_CASE("w8a16 gemv is bit-identical across 3 runs")
{
    const Problem p = MakeProblem(4);
    const Run a = Call(p, 1.0f, false, 4);
    const Run b = Call(p, 1.0f, false, 4);
    const Run c = Call(p, 1.0f, false, 4);
    REQUIRE(a.y == b.y);
    REQUIRE(b.y == c.y);
}

TEST_CASE("w8a16 gemv is bit-identical between two launch shapes")
{
    // The same 8 rows through one seq==8 launch and through eight seq==1
    // launches: grid.y is the only difference, so the bits must agree.
    const Problem p = MakeProblem(8);
    const Run batch = Call(p, 1.0f, false, 8);
    REQUIRE(batch.y.size() == (size_t)8 * kN);
    for (int s = 0; s < 8; ++s) {
        Problem one = p;
        one.seq = 1;
        // Point the single-row problem at row s of the batch problem.
        one.x.assign(p.x.begin() + (size_t)s * kK,
                     p.x.begin() + (size_t)(s + 1) * kK);
        const Run single = Call(one, 1.0f, false, 1);
        for (int n = 0; n < kN; ++n) {
            INFO("s=" << s << " n=" << n);
            REQUIRE(single.y[(size_t)n] == batch.y[(size_t)s * kN + n]);
        }
    }
}

TEST_CASE("w8a16 gemv honours alpha and beta exactly like the neutral gemv")
{
    const Problem p = MakeProblem(2);
    const Run plain = Call(p, 1.0f, false, 2);
    const Run scaled = Call(p, 0.5f, false, 2);
    // Scaling by a power of two is exact, so this compares bits, not tolerance.
    for (size_t i = 0; i < plain.y.size(); ++i)
        REQUIRE(scaled.y[i] == plain.y[i] * 0.5f);
    // beta == 1 (acc) on a zeroed y is the same as beta == 0.
    const Run acc = Call(p, 1.0f, true, 2);
    REQUIRE(acc.y == plain.y);
}

TEST_CASE("w8a16 gemv rejects invalid arguments instead of guessing")
{
    const Problem p = MakeProblem(1);
    DevBuf dw(p.w.size());
    DevBuf ds(p.scale.size() * sizeof(float));
    DevBuf dx(p.x.size() * sizeof(__nv_bfloat16));
    DevBuf dy((size_t)kN * sizeof(float));
    const auto *w = static_cast<const int8_t *>(dw.d);
    const auto *s = static_cast<const float *>(ds.d);
    CHECK(gemv::RunLxGemmVecInt8(nullptr, nullptr, s, dx.d, 1, kN, kK,
                                 gemv::LxDtype::kBF16, 1.f, dy.d,
                                 gemv::LxDtype::kF32, 0.f) ==
          cudaErrorInvalidValue);
    CHECK(gemv::RunLxGemmVecInt8(nullptr, w, nullptr, dx.d, 1, kN, kK,
                                 gemv::LxDtype::kBF16, 1.f, dy.d,
                                 gemv::LxDtype::kF32, 0.f) ==
          cudaErrorInvalidValue);
    CHECK(gemv::RunLxGemmVecInt8(nullptr, w, s, nullptr, 1, kN, kK,
                                 gemv::LxDtype::kBF16, 1.f, dy.d,
                                 gemv::LxDtype::kF32, 0.f) ==
          cudaErrorInvalidValue);
    CHECK(gemv::RunLxGemmVecInt8(nullptr, w, s, dx.d, 0, kN, kK,
                                 gemv::LxDtype::kBF16, 1.f, dy.d,
                                 gemv::LxDtype::kF32, 0.f) ==
          cudaErrorInvalidValue);
    CHECK(gemv::RunLxGemmVecInt8(nullptr, w, s, dx.d, 1, 0, kK,
                                 gemv::LxDtype::kBF16, 1.f, dy.d,
                                 gemv::LxDtype::kF32, 0.f) ==
          cudaErrorInvalidValue);
    CHECK(gemv::RunLxGemmVecInt8(nullptr, w, s, dx.d, 1, kN, 0,
                                 gemv::LxDtype::kBF16, 1.f, dy.d,
                                 gemv::LxDtype::kF32, 0.f) ==
          cudaErrorInvalidValue);
}

TEST_CASE("w8a16 gemv writes an f16 destination as the neutral gemv does")
{
    const Problem p = MakeProblem(1);
    std::vector<__half> h((size_t)kN);
    DevBuf dw(p.w.size());
    DevBuf ds(p.scale.size() * sizeof(float));
    DevBuf dx(p.x.size() * sizeof(__nv_bfloat16));
    DevBuf dy((size_t)kN * sizeof(__half));
    REQUIRE(cudaMemcpy(dw.d, p.w.data(), p.w.size(), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(ds.d, p.scale.data(), p.scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dx.d, p.x.data(),
                       p.x.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(gemv::RunLxGemmVecInt8(
                nullptr, static_cast<const int8_t *>(dw.d),
                static_cast<const float *>(ds.d), dx.d, 1, kN, kK,
                gemv::LxDtype::kBF16, 1.f, dy.d, gemv::LxDtype::kF16, 0.f) ==
            cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(cudaMemcpy(h.data(), dy.d, h.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const Run f32out = Call(p, 1.0f, false, 1);
    for (int n = 0; n < kN; ++n) {
        const float rounded = __half2float(__float2half_rn(f32out.y[(size_t)n]));
        INFO("n=" << n);
        REQUIRE(__half2float(h[(size_t)n]) == rounded);
    }
}

namespace {

struct ExpertFixture {
    static constexpr int kExperts = 3;
    std::vector<std::unique_ptr<DevBuf>> keep;
    std::vector<gemv::Int8WeightPtrRow> rows;
    // Three distinct matrices, each [kN, kK].
    ExpertFixture()
    {
        rows.resize(kExperts);
        for (int e = 0; e < kExperts; ++e) {
            Problem p = MakeProblem(1);
            auto w = std::make_unique<DevBuf>(p.w.size());
            auto s = std::make_unique<DevBuf>(p.scale.size() * sizeof(float));
            REQUIRE(cudaMemcpy(w->d, p.w.data(), p.w.size(),
                               cudaMemcpyHostToDevice) == cudaSuccess);
            REQUIRE(cudaMemcpy(s->d, p.scale.data(),
                               p.scale.size() * sizeof(float),
                               cudaMemcpyHostToDevice) == cudaSuccess);
            rows[e].w = static_cast<const int8_t *>(w->d);
            rows[e].scale = static_cast<const float *>(s->d);
            keep.push_back(std::move(w));
            keep.push_back(std::move(s));
        }
    }
};

} // namespace

TEST_CASE("w8a16 expert gemv matches per-expert gemv for device-side ids")
{
    ExpertFixture fx;
    const Problem x = MakeProblem(4);
    const std::vector<int32_t> ids = {2, 0, 2, 1};
    DevBuf d_rows(fx.rows.size() * sizeof(gemv::Int8WeightPtrRow));
    DevBuf d_ids(ids.size() * sizeof(int32_t));
    DevBuf d_x(x.x.size() * sizeof(__nv_bfloat16));
    DevBuf d_y(static_cast<size_t>(ids.size()) * kN * sizeof(float));
    REQUIRE(cudaMemcpy(d_rows.d, fx.rows.data(),
                       fx.rows.size() * sizeof(gemv::Int8WeightPtrRow),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_ids.d, ids.data(), ids.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x.d, x.x.data(), x.x.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(gemv::RunLxGemmVecInt8Experts(
                nullptr, static_cast<const gemv::Int8WeightPtrRow *>(d_rows.d),
                static_cast<const int32_t *>(d_ids.d), d_x.d,
                static_cast<int>(ids.size()), kN, kK, gemv::LxDtype::kBF16,
                1.0f, d_y.d, gemv::LxDtype::kF32, 0.0f) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got(static_cast<size_t>(ids.size()) * kN);
    REQUIRE(cudaMemcpy(got.data(), d_y.d, got.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    for (size_t t = 0; t < ids.size(); ++t) {
        DevBuf one_y(static_cast<size_t>(kN) * sizeof(float));
        const int e = ids[t];
        // Reuse the exact stored matrix the expert call selected.
        // (Its pointers are in fx.rows[e].)
        REQUIRE(gemv::RunLxGemmVecInt8(
                    nullptr, fx.rows[e].w, fx.rows[e].scale,
                    static_cast<const uint8_t *>(d_x.d) +
                        t * kK * sizeof(__nv_bfloat16),
                    1, kN, kK, gemv::LxDtype::kBF16, 1.0f, one_y.d,
                    gemv::LxDtype::kF32, 0.0f) == cudaSuccess);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> want(kN);
        REQUIRE(cudaMemcpy(want.data(), one_y.d, want.size() * sizeof(float),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int n = 0; n < kN; ++n) {
            INFO("token=" << t << " expert=" << e << " n=" << n);
            REQUIRE(got[t * kN + n] == want[n]);
        }
    }
}

TEST_CASE("w8a16 expert gemv rejects invalid arguments")
{
    ExpertFixture fx;
    DevBuf d_rows(fx.rows.size() * sizeof(gemv::Int8WeightPtrRow));
    DevBuf d_ids(sizeof(int32_t));
    DevBuf d_x(kK * sizeof(__nv_bfloat16));
    DevBuf d_y(kN * sizeof(float));
    const auto *rows =
        static_cast<const gemv::Int8WeightPtrRow *>(d_rows.d);
    const auto *ids = static_cast<const int32_t *>(d_ids.d);
    const auto call = [&](const gemv::Int8WeightPtrRow *r,
                          const int32_t *i, const void *x, int tokens, int n,
                          int k, void *y) {
        return gemv::RunLxGemmVecInt8Experts(
            nullptr, r, i, x, tokens, n, k, gemv::LxDtype::kBF16, 1.0f, y,
            gemv::LxDtype::kF32, 0.0f);
    };
    CHECK(call(nullptr, ids, d_x.d, 1, kN, kK, d_y.d) ==
          cudaErrorInvalidValue);
    CHECK(call(rows, nullptr, d_x.d, 1, kN, kK, d_y.d) ==
          cudaErrorInvalidValue);
    CHECK(call(rows, ids, nullptr, 1, kN, kK, d_y.d) ==
          cudaErrorInvalidValue);
    CHECK(call(rows, ids, d_x.d, 0, kN, kK, d_y.d) ==
          cudaErrorInvalidValue);
    CHECK(call(rows, ids, d_x.d, 1, 0, kK, d_y.d) ==
          cudaErrorInvalidValue);
    CHECK(call(rows, ids, d_x.d, 1, kN, 0, d_y.d) ==
          cudaErrorInvalidValue);
    CHECK(call(rows, ids, d_x.d, 1, kN, kK, nullptr) ==
          cudaErrorInvalidValue);
}
