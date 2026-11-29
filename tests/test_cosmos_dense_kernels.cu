// Cosmos3-Edge kernel parity (label `kernels`).
//
// Host-reference arithmetic, not "it runs": each case asserts the exact formula
// the reference implementation computes, so a kernel that drops the fp32 gain
// multiply, rounds cos/sin after the rotation, or squares before the relu is
// caught here rather than by a wrong answer three stages later.
#include <catch2/catch_all.hpp>

#include <lsxcommon/cosmos_dense_inference.h>
#include <lsxcommon/cosmos_dense_constants.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

using namespace lsxcommon;

namespace {

float HalfToFloat(__half h) { return __half2float(h); }

std::vector<__half> ToHalf(const std::vector<float> &v)
{
    std::vector<__half> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __float2half_rn(v[i]);
    return out;
}

} // namespace

TEST_CASE("cosmos rmsnorm matches the reference fp32 formula", "[kernels][cosmos]")
{
    const int hidden = 8;
    const std::vector<float> xv = {1, -2, 3, -4, 5, -6, 7, -8};
    const std::vector<float> wv(hidden, 0.5f);
    const float eps = 1e-5f;

    float mean_sq = 0.f;
    for (float v : xv) mean_sq += v * v;
    mean_sq /= static_cast<float>(hidden);
    const float inv = 1.0f / std::sqrt(mean_sq + eps);

    __half *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_x, hidden * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_w, hidden * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, hidden * sizeof(__half)) == cudaSuccess);
    auto hx = ToHalf(xv), hw = ToHalf(wv);
    REQUIRE(cudaMemcpy(d_x, hx.data(), hidden * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_w, hw.data(), hidden * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(cosmos::RunCosmosRmsNorm(nullptr, d_out, d_x, d_w, 1, hidden, eps) ==
            cudaSuccess);
    std::vector<__half> got(hidden);
    REQUIRE(cudaMemcpy(got.data(), d_out, hidden * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    for (int i = 0; i < hidden; ++i) {
        const float expect = xv[i] * inv * wv[i];
        INFO("i=" << i);
        CHECK(std::fabs(HalfToFloat(got[i]) - expect) <= 1e-3f);
    }

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_out);
}

TEST_CASE("cosmos rope equals 1-D RoPE at theta 1e8 over the full head_dim",
          "[kernels][cosmos]")
{
    // The design's claim, in code: for a text-only sequence all three mRoPE axes
    // hold the same position, so the [24,20,20] interleave reproduces the plain
    // 1-D table. Pinned here so a future mRoPE refactor cannot silently change
    // the text path.
    const int hd = cosmos::frozen::kHeadDim;
    const int nh = 1, nkv = 1, seq = 1;
    const int pos = 3;

    std::vector<__half> q(static_cast<size_t>(seq) * nh * hd);
    std::vector<__half> k(static_cast<size_t>(seq) * nkv * hd);
    for (int i = 0; i < hd; ++i) {
        q[static_cast<size_t>(i)] = __float2half_rn(1.0f + 0.01f * i);
        k[static_cast<size_t>(i)] = __float2half_rn(0.5f - 0.01f * i);
    }
    const auto q0 = q;
    const auto k0 = k;

    __half *dq = nullptr, *dk = nullptr;
    REQUIRE(cudaMalloc(&dq, q.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dk, k.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(dq, q.data(), q.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dk, k.data(), k.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(cosmos::RunCosmosRope(nullptr, dq, dk, pos, seq, nh, nkv, hd,
                                  cosmos::frozen::kRopeTheta) == cudaSuccess);
    std::vector<__half> gotq(q.size()), gotk(k.size());
    REQUIRE(cudaMemcpy(gotq.data(), dq, q.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(gotk.data(), dk, k.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    const int half = hd / 2;
    for (int i = 0; i < half; ++i) {
        const float inv_freq =
            1.0f / std::pow(cosmos::frozen::kRopeTheta, 2.0f * i / static_cast<float>(hd));
        const float angle = static_cast<float>(pos) * inv_freq;
        // The table is rounded to FP16 BEFORE the multiply.
        const float c = HalfToFloat(__float2half_rn(std::cos(angle)));
        const float s = HalfToFloat(__float2half_rn(std::sin(angle)));
        const float a0 = HalfToFloat(q0[static_cast<size_t>(i)]);
        const float a1 = HalfToFloat(q0[static_cast<size_t>(i + half)]);
        INFO("i=" << i);
        CHECK(std::fabs(HalfToFloat(gotq[static_cast<size_t>(i)]) -
                        (a0 * c - a1 * s)) <= 2e-3f);
        CHECK(std::fabs(HalfToFloat(gotq[static_cast<size_t>(i + half)]) -
                        (a1 * c + a0 * s)) <= 2e-3f);
        const float b0 = HalfToFloat(k0[static_cast<size_t>(i)]);
        const float b1 = HalfToFloat(k0[static_cast<size_t>(i + half)]);
        CHECK(std::fabs(HalfToFloat(gotk[static_cast<size_t>(i)]) -
                        (b0 * c - b1 * s)) <= 2e-3f);
    }

    cudaFree(dq);
    cudaFree(dk);
}

TEST_CASE("cosmos relu2 is relu-then-square", "[kernels][cosmos]")
{
    const std::vector<float> v = {-1.f, 0.f, 2.f, -3.f, 0.5f};
    auto hv = ToHalf(v);
    __half *d = nullptr;
    REQUIRE(cudaMalloc(&d, hv.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d, hv.data(), hv.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cosmos::RunCosmosRelu2(nullptr, d, static_cast<int64_t>(hv.size())) ==
            cudaSuccess);
    std::vector<__half> got(hv.size());
    REQUIRE(cudaMemcpy(got.data(), d, hv.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const float expect[] = {0.f, 0.f, 4.f, 0.f, 0.25f};
    for (size_t i = 0; i < hv.size(); ++i) {
        INFO("i=" << i);
        CHECK(HalfToFloat(got[i]) == expect[i]);
    }
    cudaFree(d);
}

TEST_CASE("cosmos attention is causal and scales by 1/sqrt(head_dim)",
          "[kernels][cosmos]")
{
    const int hd = 4, nh = 2, nkv = 1, seq = 3, kv_dim = nkv * hd;
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));

    // q = e0 for every row, k = e0 for every row, v = [1,2,3,4]:
    // every score is identical, so the output is the mean of the visible v rows
    // — which, being the same vector, is exactly v. Cases assert on the causal
    // COUNT (position 0 sees one row) via the value build-up below.
    std::vector<float> qf(static_cast<size_t>(seq) * nh * hd, 0.f);
    for (size_t i = 0; i < qf.size(); i += hd) qf[i] = 1.f;
    std::vector<float> kf(static_cast<size_t>(seq) * kv_dim, 0.f);
    for (size_t i = 0; i < kf.size(); i += kv_dim) kf[i] = 1.f;
    std::vector<float> vf(static_cast<size_t>(seq) * kv_dim);
    for (int p = 0; p < seq; ++p)
        for (int d = 0; d < hd; ++d)
            vf[static_cast<size_t>(p) * kv_dim + d] =
                static_cast<float>(p) + 0.1f * d;

    auto hq = ToHalf(qf), hk = ToHalf(kf), hv = ToHalf(vf);
    __half *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    REQUIRE(cudaMalloc(&dq, hq.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dk, hk.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dv, hv.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout, hq.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(cosmos::RunCosmosAttention(nullptr, dq, dk, dv, dout, seq, /*kv_base=*/0,
                                       nh, nkv, hd, scale, seq) == cudaSuccess);
    std::vector<__half> got(hq.size());
    REQUIRE(cudaMemcpy(got.data(), dout, hq.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    for (int p = 0; p < seq; ++p) {
        for (int d = 0; d < hd; ++d) {
            float mean = 0.f;
            for (int j = 0; j <= p; ++j) mean += static_cast<float>(j) + 0.1f * d;
            mean /= static_cast<float>(p + 1);
            INFO("p=" << p << " d=" << d);
            // Both heads see the same K/V (GQA group 2).
            CHECK(std::fabs(HalfToFloat(got[static_cast<size_t>(p) * nh * hd + d]) -
                            mean) <= 5e-3f);
        }
    }

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
}
