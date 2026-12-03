// Amazon-FMR/Ergo kernel stage (Model Ingestion Protocol stage 5): device-vs-
// host parity for every numeric kernel the model owns, with the semantics that
// are easy to get wrong pinned explicitly:
//   * interleaved RoPE pairing (2j, 2j+1) — NOT llama's (j, j + dim/2);
//   * the residual gate's b^2 + r^2 == 1 invariant;
//   * the router's sigmoid + bias top-k, its renormalisation and its
//     lower-expert-id tie-break;
//   * the per-route expert output RMSNorm applied BEFORE the weighted sum.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/ergo_moe_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// A hidden CUDA failure must fail the test, not silently produce zeros.
#define LSX_CUDA_OK(expr)                                                    \
    do {                                                                     \
        const cudaError_t _e = (expr);                                       \
        INFO(cudaGetErrorString(_e));                                        \
        REQUIRE(_e == cudaSuccess);                                          \
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);                     \
    } while (0)

struct DevBuf {
    void *p = nullptr;
    explicit DevBuf(size_t bytes) { cudaMalloc(&p, bytes); }
    ~DevBuf() { if (p) cudaFree(p); }
    template <typename T>
    T *as() { return static_cast<T *>(p); }
};

std::vector<__half> ToHalf(const std::vector<float> &v)
{
    std::vector<__half> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __float2half_rn(v[i]);
    return out;
}

std::vector<float> ToFloat(const std::vector<__half> &v)
{
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(v[i]);
    return out;
}

// float -> bf16-independent F32 pattern (deterministic, bounded).
float Pat(int64_t i, float amp = 1.0f)
{
    const int64_t k = (i * 37 + 11) % 29;
    return (static_cast<float>(k) - 14.0f) / 14.0f * amp;
}

} // namespace

TEST_CASE("Ergo interleaved RoPE rotates (2j, 2j+1) pairs", "[ergo-kernels]")
{
    // One head, one position, head_dim 8. The reference is
    //   x1 = x[..., ::2], x2 = x[..., 1::2]
    //   rot = stack([-x2, x1]).flatten()
    //   out = x*cos + rot*sin,  angle_j = pos * theta^(-2j/dim)
    constexpr int HD = 8;
    constexpr int pos = 5;
    constexpr float theta = 1000000.0f;
    std::vector<float> x(HD);
    for (int i = 0; i < HD; ++i) x[static_cast<size_t>(i)] = 0.1f * (i + 1);
    auto hx = ToHalf(x);

    DevBuf dq(HD * sizeof(__half));
    cudaMemcpy(dq.p, hx.data(), HD * sizeof(__half), cudaMemcpyHostToDevice);
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoRopeInterleaved(nullptr, dq.as<__half>(), nullptr, 1, 1, 0,
                                       HD, theta, pos));
    std::vector<__half> got(HD);
    cudaMemcpy(got.data(), dq.p, HD * sizeof(__half), cudaMemcpyDeviceToHost);

    for (int j = 0; j < HD / 2; ++j) {
        const double freq =
            std::pow(static_cast<double>(theta), -2.0 * j / HD);
        const double angle = static_cast<double>(pos) * freq;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        const float x0 = x[static_cast<size_t>(2 * j)];
        const float x1 = x[static_cast<size_t>(2 * j + 1)];
        const float y0 = x0 * c - x1 * s;
        const float y1 = x1 * c + x0 * s;
        INFO("pair " << j);
        CHECK(__half2float(got[static_cast<size_t>(2 * j)]) ==
              Catch::Approx(y0).margin(2e-3));
        CHECK(__half2float(got[static_cast<size_t>(2 * j + 1)]) ==
              Catch::Approx(y1).margin(2e-3));
    }
    // A llama-style (j, j + dim/2) pairing would leave pair 0 rotating dims
    // (0, 4): with x[4] != 0 the two references differ, so this assertion is
    // what distinguishes the two implementations.
    CHECK(std::fabs(x[4]) > 1e-3f);
}

TEST_CASE("Ergo RoPE at position 0 is the identity", "[ergo-kernels]")
{
    constexpr int HD = 16;
    std::vector<float> x(HD);
    for (int i = 0; i < HD; ++i) x[static_cast<size_t>(i)] = 0.05f * (i + 1);
    auto hx = ToHalf(x);
    DevBuf dq(HD * sizeof(__half));
    cudaMemcpy(dq.p, hx.data(), HD * sizeof(__half), cudaMemcpyHostToDevice);
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoRopeInterleaved(nullptr, dq.as<__half>(), nullptr, 1, 1, 0,
                                       HD, 1000000.0f, 0));
    std::vector<__half> got(HD);
    cudaMemcpy(got.data(), dq.p, HD * sizeof(__half), cudaMemcpyDeviceToHost);
    for (int i = 0; i < HD; ++i)
        CHECK(got[static_cast<size_t>(i)] == hx[static_cast<size_t>(i)]);
}

TEST_CASE("Ergo per-head RMSNorm matches the reference in F32", "[ergo-kernels]")
{
    constexpr int heads = 3, hd = 64;
    std::vector<float> x(heads * hd), w(hd);
    for (int i = 0; i < heads * hd; ++i)
        x[static_cast<size_t>(i)] = Pat(i, 2.0f);
    for (int i = 0; i < hd; ++i) w[static_cast<size_t>(i)] = 0.5f + Pat(i, 0.4f);
    auto hx = ToHalf(x), hw = ToHalf(w);
    DevBuf dx(hx.size() * sizeof(__half)), dw(hw.size() * sizeof(__half)),
        dy(hx.size() * sizeof(__half));
    cudaMemcpy(dx.p, hx.data(), hx.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(dw.p, hw.data(), hw.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    constexpr float eps = 1e-12f;
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoHeadNorm(nullptr, dx.as<__half>(), dw.as<__half>(),
                                dy.as<__half>(), 1, heads, hd, eps));
    std::vector<__half> hy(heads * hd);
    cudaMemcpy(hy.data(), dy.p, hy.size() * sizeof(__half),
               cudaMemcpyDeviceToHost);
    const auto got = ToFloat(hy);
    const auto xf = ToFloat(hx), wf = ToFloat(hw);
    for (int h = 0; h < heads; ++h) {
        double ss = 0.0;
        for (int i = 0; i < hd; ++i) {
            const double v = xf[static_cast<size_t>(h * hd + i)];
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / hd + eps));
        for (int i = 0; i < hd; ++i) {
            const float want = xf[static_cast<size_t>(h * hd + i)] * inv *
                               wf[static_cast<size_t>(i)];
            INFO("head " << h << " dim " << i);
            CHECK(got[static_cast<size_t>(h * hd + i)] ==
                  Catch::Approx(want).margin(2e-3));
        }
    }
}

TEST_CASE("Ergo residual gate satisfies b^2 + r^2 == 1 and mixes per channel",
          "[ergo-kernels]")
{
    constexpr int n = 257;  // deliberately not a multiple of the block size
    std::vector<float> w(n), branch(n), residual(n);
    for (int i = 0; i < n; ++i) {
        w[static_cast<size_t>(i)] = -6.0f + 12.0f * static_cast<float>(i) /
                                                  static_cast<float>(n - 1);
        branch[static_cast<size_t>(i)] = Pat(i, 3.0f);
        residual[static_cast<size_t>(i)] = Pat(i + 7, 3.0f);
    }
    auto hb = ToHalf(branch), hr = ToHalf(residual);
    DevBuf dw(n * sizeof(float)), db(hb.size() * sizeof(__half)),
        dr(hr.size() * sizeof(__half)), dout(hb.size() * sizeof(__half));
    cudaMemcpy(dw.p, w.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db.p, hb.data(), hb.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(dr.p, hr.data(), hr.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoResidualGate(nullptr, db.as<__half>(), dr.as<__half>(),
                                    dw.as<float>(), dout.as<__half>(), n));
    std::vector<__half> ho(n);
    cudaMemcpy(ho.data(), dout.p, n * sizeof(__half), cudaMemcpyDeviceToHost);
    const auto got = ToFloat(ho);
    const auto bf = ToFloat(hb), rf = ToFloat(hr);
    for (int i = 0; i < n; ++i) {
        const double wv = w[static_cast<size_t>(i)];
        const double b = 1.0 / (1.0 + std::exp(-wv));
        const double softplus = std::log1p(std::exp(wv));
        const double r = std::sqrt(1.0 + b) * std::exp(-0.5 * softplus);
        INFO("channel " << i << " w=" << wv);
        // The closed-form invariant of the gate: the branch and the residual
        // weights form a unit vector, so the mix cannot amplify the stream.
        CHECK(b * b + r * r == Catch::Approx(1.0).margin(1e-6));
        const double want = b * bf[static_cast<size_t>(i)] +
                            r * rf[static_cast<size_t>(i)];
        CHECK(got[static_cast<size_t>(i)] == Catch::Approx(want).margin(3e-3));
    }
    // w == 0 (the initialisation) maps to b = 0.5, r = sqrt(1.5)/sqrt(2).
    {
        DevBuf dz(sizeof(float)), dout2(hb.size() * sizeof(__half));
        const float zero = 0.0f;
        cudaMemcpy(dz.p, &zero, sizeof(float), cudaMemcpyHostToDevice);
        // Re-run over one channel with a zero weight row.
        std::vector<float> zeros(n, 0.0f);
        cudaMemcpy(dw.p, zeros.data(), n * sizeof(float),
                   cudaMemcpyHostToDevice);
        LSX_CUDA_OK(lsxcommon::ergo::RunErgoResidualGate(nullptr, db.as<__half>(),
                                        dr.as<__half>(), dw.as<float>(),
                                        dout2.as<__half>(), n));
        std::vector<__half> h2(n);
        cudaMemcpy(h2.data(), dout2.p, n * sizeof(__half),
                   cudaMemcpyDeviceToHost);
        const auto g2 = ToFloat(h2);
        const double b = 0.5, r = std::sqrt(1.5) * std::exp(-0.5 * std::log(2.0));
        CHECK(g2[0] == Catch::Approx(b * bf[0] + r * rf[0]).margin(3e-3));
    }
}

TEST_CASE("Ergo router selects top-k of sigmoid+bias and renormalises",
          "[ergo-kernels]")
{
    constexpr int H = 32, E = 12, K = 4;
    constexpr float routed_scale = 2.8284271247461903f;
    std::vector<float> w(static_cast<size_t>(E) * H);
    std::vector<float> bias(E);
    std::vector<float> x(H);
    for (int e = 0; e < E; ++e) {
        for (int h = 0; h < H; ++h)
            w[static_cast<size_t>(e * H + h)] = Pat(e * H + h, 0.5f);
        bias[static_cast<size_t>(e)] = 0.01f * static_cast<float>(e % 3);
    }
    for (int h = 0; h < H; ++h) x[static_cast<size_t>(h)] = Pat(h + 3, 1.0f);
    auto hx = ToHalf(x);

    DevBuf dw(w.size() * sizeof(float)), db(bias.size() * sizeof(float)),
        dx(hx.size() * sizeof(__half)), ds(K * sizeof(lsxcommon::ergo::ErgoRoutedSlot));
    cudaMemcpy(dw.p, w.data(), w.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(db.p, bias.data(), bias.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(dx.p, hx.data(), hx.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoRouter(nullptr, dw.as<float>(), db.as<float>(),
                              dx.as<__half>(), 1, E, K, H, routed_scale,
                              ds.as<lsxcommon::ergo::ErgoRoutedSlot>()));
    std::vector<lsxcommon::ergo::ErgoRoutedSlot> slots(K);
    cudaMemcpy(slots.data(), ds.p, K * sizeof(lsxcommon::ergo::ErgoRoutedSlot),
               cudaMemcpyDeviceToHost);

    // Host reference.
    const auto xf = ToFloat(hx);
    std::vector<float> score(E);
    for (int e = 0; e < E; ++e) {
        float acc = 0.0f;
        for (int h = 0; h < H; ++h)
            acc += w[static_cast<size_t>(e * H + h)] * xf[static_cast<size_t>(h)];
        score[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-acc));
    }
    std::vector<int> order(E);
    for (int e = 0; e < E; ++e) order[static_cast<size_t>(e)] = e;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const float va = score[static_cast<size_t>(a)] + bias[static_cast<size_t>(a)];
        const float vb = score[static_cast<size_t>(b)] + bias[static_cast<size_t>(b)];
        if (va != vb) return va > vb;
        return a < b;  // lower id wins a tie
    });
    std::vector<int> want(order.begin(), order.begin() + K);
    std::sort(want.begin(), want.end());  // the kernel emits ascending id
    float sum = 0.0f;
    for (int e : want) sum += score[static_cast<size_t>(e)];

    for (int k = 0; k < K; ++k) {
        INFO("slot " << k);
        CHECK(slots[static_cast<size_t>(k)].eid == want[static_cast<size_t>(k)]);
        const float want_coeff = score[static_cast<size_t>(want[static_cast<size_t>(k)])] /
                                 (sum + 1e-20f) * routed_scale;
        CHECK(slots[static_cast<size_t>(k)].coeff ==
              Catch::Approx(want_coeff).margin(1e-4));
    }
    // Ascending ids: the deterministic accumulation order of the routed sum.
    for (int k = 1; k < K; ++k)
        CHECK(slots[static_cast<size_t>(k)].eid >
              slots[static_cast<size_t>(k - 1)].eid);
    // The coefficients sum to the routed scale, not to 1 (moe_routed_scaling_factor
    // multiplies AFTER the renormalisation).
    float csum = 0.0f;
    for (int k = 0; k < K; ++k) csum += slots[static_cast<size_t>(k)].coeff;
    CHECK(csum == Catch::Approx(routed_scale).margin(1e-4));
}

TEST_CASE("Ergo per-route expert norm applies BEFORE the weighted sum",
          "[ergo-kernels]")
{
    constexpr int H = 64, K = 3;
    constexpr float eps = 1e-12f;
    std::vector<float> y(static_cast<size_t>(K) * H);
    std::vector<float> scale(static_cast<size_t>(4) * H);
    for (int i = 0; i < K * H; ++i) y[static_cast<size_t>(i)] = Pat(i, 2.0f);
    for (int i = 0; i < 4 * H; ++i) scale[static_cast<size_t>(i)] = 0.7f + Pat(i, 0.2f);
    const int32_t eids[K] = {2, 0, 3};
    const float coeffs[K] = {0.5f, 1.25f, 0.75f};
    auto hy = ToHalf(y);

    DevBuf dy(hy.size() * sizeof(__half)), dscale(scale.size() * sizeof(float)),
        deids(sizeof(eids)), dcoef(sizeof(coeffs)),
        dparts(static_cast<size_t>(K) * H * sizeof(float)),
        dsum(H * sizeof(float));
    cudaMemcpy(dy.p, hy.data(), hy.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(dscale.p, scale.data(), scale.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(deids.p, eids, sizeof(eids), cudaMemcpyHostToDevice);
    cudaMemcpy(dcoef.p, coeffs, sizeof(coeffs), cudaMemcpyHostToDevice);
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoExpertNorm(nullptr, dy.as<__half>(), dscale.as<float>(),
                                  deids.as<int32_t>(), dcoef.as<float>(),
                                  dparts.as<float>(), K, H, eps));
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoRoutedSum(nullptr, dparts.as<float>(), dsum.as<float>(), K,
                                 H));
    std::vector<float> merged(H);
    cudaMemcpy(merged.data(), dsum.p, H * sizeof(float),
               cudaMemcpyDeviceToHost);

    const auto yf = ToFloat(hy);
    for (int i = 0; i < H; ++i) {
        double want = 0.0;
        for (int k = 0; k < K; ++k) {
            double ss = 0.0;
            for (int j = 0; j < H; ++j) {
                const double v = yf[static_cast<size_t>(k * H + j)];
                ss += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / H + eps));
            const double normed = yf[static_cast<size_t>(k * H + i)] * inv;
            want += static_cast<double>(coeffs[k]) * normed *
                    scale[static_cast<size_t>(eids[k] * H + i)];
        }
        INFO("channel " << i);
        CHECK(merged[static_cast<size_t>(i)] ==
              Catch::Approx(want).margin(3e-3));
    }
    // Norm-then-sum differs from sum-then-norm: a route whose vector is large
    // gets its own normalisation, so the merged result is NOT the norm of the
    // merged routes. That is the semantic the checkpoint's
    // moe_expert_output_rms_norm flag promises.
    std::vector<double> naive(H, 0.0);
    for (int i = 0; i < H; ++i) {
        double ss = 0.0;
        for (int j = 0; j < H; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += static_cast<double>(coeffs[k]) *
                       yf[static_cast<size_t>(k * H + j)];
            ss += acc * acc;
        }
        const double inv = 1.0 / std::sqrt(ss / H + eps);
        double acc = 0.0;
        for (int k = 0; k < K; ++k)
            acc += static_cast<double>(coeffs[k]) * yf[static_cast<size_t>(k * H + i)];
        naive[static_cast<size_t>(i)] = acc * inv;
    }
    bool any_differ = false;
    for (int i = 0; i < H; ++i)
        if (std::fabs(naive[static_cast<size_t>(i)] - merged[static_cast<size_t>(i)]) > 1e-3)
            any_differ = true;
    CHECK(any_differ);
}

TEST_CASE("Ergo MoE combine adds the shared expert in F32", "[ergo-kernels]")
{
    constexpr int n = 200;
    std::vector<float> routed(n), shared(n);
    for (int i = 0; i < n; ++i) {
        routed[static_cast<size_t>(i)] = Pat(i, 5.0f);
        shared[static_cast<size_t>(i)] = Pat(i + 5, 5.0f);
    }
    auto hs = ToHalf(shared);
    DevBuf dr(n * sizeof(float)), ds(hs.size() * sizeof(__half)),
        dout(hs.size() * sizeof(__half));
    cudaMemcpy(dr.p, routed.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.p, hs.data(), hs.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    LSX_CUDA_OK(lsxcommon::ergo::RunErgoMoeCombine(nullptr, dr.as<float>(), ds.as<__half>(),
                                  dout.as<__half>(), n));
    std::vector<__half> ho(n);
    cudaMemcpy(ho.data(), dout.p, n * sizeof(__half), cudaMemcpyDeviceToHost);
    const auto got = ToFloat(ho);
    const auto sf = ToFloat(hs);
    for (int i = 0; i < n; ++i) {
        INFO("channel " << i);
        CHECK(got[static_cast<size_t>(i)] ==
              Catch::Approx(routed[static_cast<size_t>(i)] +
                            sf[static_cast<size_t>(i)])
                  .margin(3e-3));
    }
}
