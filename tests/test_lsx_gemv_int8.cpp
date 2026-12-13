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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_moe_inference.h"

#include "lsxcommon/lsx_gemv.h"

namespace gemv = lsxcommon::gemv;
namespace moe = lsxcommon::moe;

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

// ── Neutral int8 routed-expert FFN ─────────────────────────────────────────
//
// The qwen4 engine's routed FFN runs gate/up -> SwiGLU -> down per selected
// expert and accumulates the weighted results into a [seq, H] output. The nvfp4
// arm of that lives in moe::RunMoERoutedFFN (fused TC chain); this is its int8
// counterpart, composed from the expert GEMV above so the two profiles differ
// only by weight quantization and not by rounding structure.
namespace {

// Builds `n` int8 experts of [rows, cols] from a deterministic pattern, and the
// host reference for their FFN at one token.
struct FfnFixture {
    static constexpr int kExperts = 3;
    static constexpr int kHidden = 8;
    static constexpr int kInter = 4;
    std::vector<std::vector<int8_t>> w1, w2, w3;
    std::vector<std::vector<float>> s1, s2, s3;
    std::vector<float> x;

    FfnFixture()
    {
        w1.resize(kExperts);
        w2.resize(kExperts);
        w3.resize(kExperts);
        s1.resize(kExperts);
        s2.resize(kExperts);
        s3.resize(kExperts);
        auto pat = [](int seed, int i) {
            return static_cast<float>(((seed * 31 + i * 17) % 61) - 30) / 30.0f;
        };
        for (int e = 0; e < kExperts; ++e) {
            auto build = [&](int rows, int cols, int seed,
                             std::vector<int8_t> &q, std::vector<float> &s) {
                q.resize(static_cast<size_t>(rows) * cols);
                s.resize(rows);
                for (int r = 0; r < rows; ++r) {
                    float amax = 0.0f;
                    for (int c = 0; c < cols; ++c)
                        amax = std::max(
                            amax, std::fabs(pat(seed + r, c + r * cols)));
                    s[r] = amax > 0.0f ? amax / 127.0f : 0.0f;
                    for (int c = 0; c < cols; ++c) {
                        const float v = pat(seed + r, c + r * cols);
                        const float scaled = s[r] > 0.0f ? v / s[r] : 0.0f;
                        q[static_cast<size_t>(r) * cols + c] =
                            static_cast<int8_t>(std::lrint(fmaxf(
                                -127.0f, fminf(127.0f, scaled))));
                    }
                }
            };
            build(kInter, kHidden, 1 + e, w1[e], s1[e]);
            build(kInter, kHidden, 7 + e, w3[e], s3[e]);
            build(kHidden, kInter, 13 + e, w2[e], s2[e]);
        }
        // The kernel's activations are BF16 (W8A16 never quantizes them), so
        // the reference must round the same way or it grades the round-trip
        // rather than the arithmetic.
        x.resize(kHidden);
        for (int i = 0; i < kHidden; ++i)
            x[i] = __bfloat162float(__float2bfloat16(
                static_cast<float>((i * 7) % 13 - 6) / 6.0f));
    }

    // y[n] = sum_e coeff * down(silu(gate(x)) * up(x)) with float arithmetic.
    std::vector<float> Reference(const std::vector<int> &ids,
                                 const std::vector<float> &coeff) const
    {
        std::vector<float> y(kHidden, 0.0f);
        for (size_t t = 0; t < ids.size(); ++t) {
            const int e = ids[t];
            std::vector<float> g(kInter), u(kInter);
            for (int r = 0; r < kInter; ++r) {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (int c = 0; c < kHidden; ++c) {
                    acc_g += static_cast<float>(w1[e][r * kHidden + c]) *
                             s1[e][r] * x[c];
                    acc_u += static_cast<float>(w3[e][r * kHidden + c]) *
                             s3[e][r] * x[c];
                }
                g[r] = acc_g / (1.0f + std::exp(-acc_g));
                u[r] = acc_u;
            }
            for (int n = 0; n < kHidden; ++n) {
                float acc = 0.0f;
                for (int r = 0; r < kInter; ++r)
                    acc += static_cast<float>(w2[e][n * kInter + r]) *
                           s2[e][n] * g[r] * u[r];
                y[n] += coeff[t] * acc;
            }
        }
        return y;
    }
};

} // namespace

TEST_CASE("neutral int8 routed FFN matches a host reference over three experts")
{
    FfnFixture fx;
    // Routing: token 0 -> expert 0, token 1 -> expert 2 (two tokens, K = 1).
    const std::vector<moe::MoERoutedSlot> slots = {{0, 0.75f}, {2, 1.0f}};
    const std::vector<int> ids = {0, 2};
    const std::vector<float> coeff = {0.75f, 1.0f};

    // Upload the expert planes in the store's fused [w13][w2] shape.
    std::vector<std::vector<uint8_t>> blobs(FfnFixture::kExperts);
    std::vector<std::unique_ptr<DevBuf>> keep;
    for (int e = 0; e < FfnFixture::kExperts; ++e) {
        const int64_t w13 = 2 * FfnFixture::kInter * FfnFixture::kHidden;
        const int64_t w2 = FfnFixture::kHidden * FfnFixture::kInter;
        std::vector<uint8_t> pack(static_cast<size_t>(w13 + w2));
        int64_t off = 0;
        auto put = [&](const std::vector<int8_t> &src) {
            std::memcpy(pack.data() + off, src.data(), src.size());
            off += static_cast<int64_t>(src.size());
        };
        put(fx.w1[e]);
        put(fx.w3[e]);
        put(fx.w2[e]);
        // Row scales, 16-byte aligned like the arena.
        const int64_t s13 = 2 * FfnFixture::kInter * 4;
        const int64_t s2 = FfnFixture::kHidden * 4;
        off = (off + 15) & ~int64_t(15);
        pack.resize(static_cast<size_t>(off));
        std::vector<uint8_t> scale(static_cast<size_t>(s13 + s2));
        std::memcpy(scale.data(), fx.s1[e].data(),
                    fx.s1[e].size() * sizeof(float));
        std::memcpy(scale.data() + FfnFixture::kInter * 4, fx.s3[e].data(),
                    fx.s3[e].size() * sizeof(float));
        std::memcpy(scale.data() + s13, fx.s2[e].data(),
                    fx.s2[e].size() * sizeof(float));

        auto p = std::make_unique<DevBuf>(pack.size());
        auto s = std::make_unique<DevBuf>(scale.size());
        REQUIRE(cudaMemcpy(p->d, pack.data(), pack.size(),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(s->d, scale.data(), scale.size(),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        keep.push_back(std::move(p));
        keep.push_back(std::move(s));
    }
    // Pointers are captured after the buffers exist, so no reallocation moves
    // them out from under the kernel.
    std::vector<gemv::Int8WeightPtrRow> gate(FfnFixture::kExperts),
        up(FfnFixture::kExperts), down(FfnFixture::kExperts);
    const int64_t s13 = 2 * FfnFixture::kInter * 4;
    for (int e = 0; e < FfnFixture::kExperts; ++e) {
        const auto *pack =
            static_cast<const int8_t *>(keep[2 * e]->d);
        const auto *scale = static_cast<const float *>(keep[2 * e + 1]->d);
        gate[e] = {pack, scale};
        up[e] = {pack + FfnFixture::kInter * FfnFixture::kHidden,
                 scale + FfnFixture::kInter};
        down[e] = {pack + 2 * FfnFixture::kInter * FfnFixture::kHidden,
                   scale + s13 / 4};
    }

    std::vector<gemv::Int8WeightPtrRow> d_gate(keep.size()), d_up(keep.size()),
        d_down(keep.size());
    DevBuf b_gate(FfnFixture::kExperts * sizeof(gemv::Int8WeightPtrRow));
    DevBuf b_up(FfnFixture::kExperts * sizeof(gemv::Int8WeightPtrRow));
    DevBuf b_down(FfnFixture::kExperts * sizeof(gemv::Int8WeightPtrRow));
    REQUIRE(cudaMemcpy(b_gate.d, gate.data(),
                       gate.size() * sizeof(gemv::Int8WeightPtrRow),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(b_up.d, up.data(),
                       up.size() * sizeof(gemv::Int8WeightPtrRow),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(b_down.d, down.data(),
                       down.size() * sizeof(gemv::Int8WeightPtrRow),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    DevBuf d_slots(slots.size() * sizeof(moe::MoERoutedSlot));
    REQUIRE(cudaMemcpy(d_slots.d, slots.data(),
                       slots.size() * sizeof(moe::MoERoutedSlot),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    // One activation row PER routed slot: `d_x` is [tokens, hidden], the same
    // contract the nvfp4 arm takes. Passing one row and two slots leaves the
    // second slot reading past the buffer.
    DevBuf d_x(static_cast<size_t>(slots.size()) *
               FfnFixture::kHidden * sizeof(__nv_bfloat16));
    {
        std::vector<__nv_bfloat16> bx(slots.size() * FfnFixture::kHidden);
        for (size_t t = 0; t < slots.size(); ++t)
            for (int i = 0; i < FfnFixture::kHidden; ++i)
                bx[t * FfnFixture::kHidden + i] = __float2bfloat16(fx.x[i]);
        REQUIRE(cudaMemcpy(d_x.d, bx.data(),
                           bx.size() * sizeof(__nv_bfloat16),
                           cudaMemcpyHostToDevice) == cudaSuccess);
    }

    // The FFN entry owns its scratch: gate/up are [tokens, I], the weighted
    // accumulator is fp32 [H].
    lsxcommon::moe::MoEInt8FfnScratch scratch;
    std::string scratch_error;
    REQUIRE(lsxcommon::moe::AllocMoEInt8FfnScratch(
        scratch, static_cast<int>(slots.size()), FfnFixture::kInter,
        FfnFixture::kHidden, scratch_error));
    DevBuf d_acc(FfnFixture::kHidden * sizeof(float));
    REQUIRE(cudaMemset(d_acc.d, 0, FfnFixture::kHidden * sizeof(float)) ==
            cudaSuccess);
    REQUIRE(lsxcommon::moe::RunMoEInt8RoutedFFN(
                nullptr, static_cast<const gemv::Int8WeightPtrRow *>(b_gate.d),
                static_cast<const gemv::Int8WeightPtrRow *>(b_up.d),
                static_cast<const gemv::Int8WeightPtrRow *>(b_down.d),
                slots.data(),
                static_cast<const __nv_bfloat16 *>(d_x.d),
                static_cast<int>(slots.size()), FfnFixture::kHidden,
                FfnFixture::kInter, static_cast<float *>(d_acc.d),
                scratch) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> got(FfnFixture::kHidden);
    REQUIRE(cudaMemcpy(got.data(), d_acc.d, got.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const std::vector<float> want = fx.Reference(ids, coeff);
    for (int n = 0; n < FfnFixture::kHidden; ++n) {
        INFO("n=" << n << " got=" << got[(size_t)n] << " want=" << want[(size_t)n]);
        INFO("n=" << n << " got=" << got[(size_t)n] << " want=" << want[(size_t)n]);
        REQUIRE(std::fabs(got[n] - want[n]) <= 2e-3f * (1.0f + std::fabs(want[n])));
    }
}

TEST_CASE("neutral int8 routed FFN rejects an incomplete expert table")
{
    lsxcommon::moe::MoEInt8FfnScratch scratch;
    const auto call = [&](const gemv::Int8WeightPtrRow *gate,
                          const gemv::Int8WeightPtrRow *up,
                          const gemv::Int8WeightPtrRow *down,
                          const moe::MoERoutedSlot *slots,
                          const __nv_bfloat16 *x, int tokens, int hidden,
                          int inter, float *acc) {
        return lsxcommon::moe::RunMoEInt8RoutedFFN(
            nullptr, gate, up, down, slots, x, tokens, hidden, inter, acc,
            scratch);
    };
    CHECK(call(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 8, 4, nullptr) ==
          cudaErrorInvalidValue);
}
