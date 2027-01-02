// Nanbeige dense kernel-level parity tests (Model Ingestion Protocol step 5).
// The family delegates RMSNorm / RoPE / causal GQA attention to the neutral
// dense layer and SwiGLU to the shared activation primitive; the exposed
// wrappers are checked against host references, and the looped KV geometry is
// pinned to num_layers * num_loops slots.
#include <catch2/catch_all.hpp>

#include "test_kernel_budget.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <lsxcommon/nanbeige_dense_inference.h>

#include <cmath>
#include <cstring>
#include <vector>

using namespace lsxcommon::nanbeige;

namespace {

__half H(float v) { return __float2half(v); }

float lcg(int64_t &s)
{
    s = (s * 6364136223846793005LL + 1442695040888963407LL);
    return static_cast<float>((s >> 40) & 0xffff) / 65536.0f - 0.5f;
}

std::vector<__half> ToHalf(const std::vector<float> &v)
{
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}

} // namespace

TEST_CASE("nanbeige wrappers delegate norm, rope, attention and swiglu",
          "[nanbeige][kernels]")
{
    // RMSNorm
    {
        const int rows = 2, hidden = 64;
        std::vector<float> x(rows * hidden), w(hidden);
        int64_t seed = 7;
        for (auto &v : x) v = lcg(seed);
        for (auto &v : w) v = 1.0f + lcg(seed) * 0.5f;
        auto hx = ToHalf(x), hw = ToHalf(w);
        __half *dx, *dw, *dout;
        REQUIRE(cudaMalloc(&dx, hx.size() * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMalloc(&dw, hw.size() * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMalloc(&dout, hx.size() * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(RunNanbeigeRmsNormKernel(nullptr, dout, dx, dw, rows, hidden,
                                         1e-5f) == cudaSuccess);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<__half> out(rows * hidden);
        REQUIRE(cudaMemcpy(out.data(), dout, out.size() * sizeof(__half),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int j = 0; j < hidden; ++j) {
                const float v = __half2float(hx[r * hidden + j]);
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss / hidden + 1e-5);
            for (int j = 0; j < hidden; ++j) {
                const float want =
                    __half2float(hx[r * hidden + j]) * inv *
                    __half2float(hw[j]);
                CHECK(std::fabs(__half2float(out[r * hidden + j]) - want) < 2e-2f);
            }
        }
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dout);
    }

    // SwiGLU over separate gate/up buffers.
    {
        const int n = 128;
        std::vector<float> g(n), u(n);
        int64_t seed = 11;
        for (auto &v : g) v = lcg(seed) * 4.0f;
        for (auto &v : u) v = lcg(seed) * 4.0f;
        auto hg = ToHalf(g), hu = ToHalf(u);
        __half *dg, *du, *dout;
        REQUIRE(cudaMalloc(&dg, n * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMalloc(&du, n * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMalloc(&dout, n * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMemcpy(dg, hg.data(), n * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(du, hu.data(), n * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(RunNanbeigeSwiGLUKernel(nullptr, dg, du, dout, n) == cudaSuccess);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<__half> out(n);
        REQUIRE(cudaMemcpy(out.data(), dout, n * sizeof(__half),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int i = 0; i < n; ++i) {
            const float gf = __half2float(hg[i]);
            const float uf = __half2float(hu[i]);
            const float want = (gf / (1.0f + std::exp(-gf))) * uf;
            CHECK(std::fabs(__half2float(out[i]) - want) < 3e-2f);
        }
        cudaFree(dg);
        cudaFree(du);
        cudaFree(dout);
    }

    // RoPE: dims i and i+hd/2 rotate by the same angle.
    {
        const int seq = 2, nh = 2, nkv = 1, hd = 8;
        std::vector<float> q(seq * nh * hd), k(seq * nkv * hd);
        int64_t seed = 17;
        for (auto &v : q) v = lcg(seed);
        for (auto &v : k) v = lcg(seed);
        auto hq = ToHalf(q), hk = ToHalf(k);
        std::vector<int32_t> pos = {0, 1};
        __half *dq, *dk;
        int32_t *dp;
        REQUIRE(cudaMalloc(&dq, hq.size() * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMalloc(&dk, hk.size() * sizeof(__half)) == cudaSuccess);
        REQUIRE(cudaMalloc(&dp, pos.size() * sizeof(int32_t)) == cudaSuccess);
        REQUIRE(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(dp, pos.data(), pos.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        const double theta = 10000.0;
        REQUIRE(RunNanbeigeRopeKernel(nullptr, dq, dk, dp, seq, nh, nkv, hd,
                                     theta) == cudaSuccess);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<__half> oq(q.size());
        REQUIRE(cudaMemcpy(oq.data(), dq, oq.size() * sizeof(__half),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int t = 0; t < seq; ++t) {
            for (int h = 0; h < nh; ++h) {
                for (int i = 0; i < hd / 2; ++i) {
                    const float freq = std::pow(theta, -2.0 * i / hd);
                    const float ang = pos[t] * freq;
                    const float c = std::cos(ang), s = std::sin(ang);
                    const size_t base = (t * nh + h) * hd;
                    const float x1 = __half2float(hq[base + i]);
                    const float x2 = __half2float(hq[base + i + hd / 2]);
                    CHECK(std::fabs(__half2float(oq[base + i]) -
                                    (x1 * c - x2 * s)) < 2e-2f);
                    CHECK(std::fabs(__half2float(oq[base + i + hd / 2]) -
                                    (x1 * s + x2 * c)) < 2e-2f);
                }
            }
        }
        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dp);
    }

    // Causal GQA attention over a 2-row cache (kv_base = 0): row 1 attends
    // rows 0 and 1, row 0 only row 0.
    {
        const int seq = 2, nh = 2, nkv = 1, hd = 4;
        std::vector<float> q(seq * nh * hd), k(seq * nkv * hd), v(seq * nkv * hd);
        int64_t seed = 23;
        for (auto &x : q) x = lcg(seed);
        for (auto &x : k) x = lcg(seed);
        for (auto &x : v) x = lcg(seed);
        auto hq = ToHalf(q), hk = ToHalf(k), hv = ToHalf(v);
        __half *dq, *dk, *dv, *dout;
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
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        REQUIRE(RunNanbeigeAttentionKernel(nullptr, dq, dk, dv, dout, nullptr,
                                           seq, nh, nkv, hd, scale, 0) ==
                cudaSuccess);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<__half> out(seq * nh * hd);
        REQUIRE(cudaMemcpy(out.data(), dout, out.size() * sizeof(__half),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int t = 0; t < seq; ++t) {
            for (int h = 0; h < nh; ++h) {
                double mx = -1e30;
                std::vector<double> score(t + 1);
                for (int j = 0; j <= t; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        dot += __half2float(hq[(t * nh + h) * hd + d]) *
                               __half2float(hk[j * hd + d]);
                    }
                    score[j] = dot * scale;
                    mx = std::max(mx, score[j]);
                }
                double sum = 0.0;
                for (double &s : score) {
                    s = std::exp(s - mx);
                    sum += s;
                }
                for (int d = 0; d < hd; ++d) {
                    double want = 0.0;
                    for (int j = 0; j <= t; ++j)
                        want += (score[j] / sum) *
                                __half2float(hv[j * hd + d]);
                    CHECK(std::fabs(__half2float(out[(t * nh + h) * hd + d]) -
                                    want) < 3e-2f);
                }
            }
        }
        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dout);
    }
}

TEST_CASE("nanbeige looped KV cache has num_layers * num_loops slots",
          "[nanbeige][kernels]")
{
    NanbeigePinnedWeights pw;
    pw.top.num_layers = 2;
    pw.top.num_loops = 2;
    pw.top.num_key_value_heads = 2;
    pw.top.head_dim = 16;
    const int max_total = 8;
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    NanbeigeKvCache kv;
    REQUIRE(kv.Allocate(pw, max_total, stream) == cudaSuccess);
    const int slots = pw.top.num_layers * pw.top.num_loops;
    const int64_t row = static_cast<int64_t>(pw.top.num_key_value_heads) *
                        pw.top.head_dim;
    const int64_t want_bytes = static_cast<int64_t>(slots) * max_total * row *
                               sizeof(__half) * 2;
    CHECK(kv.cache_bytes == want_bytes);
    CHECK(kv.allocated());
    kv.Free();
    CHECK_FALSE(kv.allocated());
    cudaStreamDestroy(stream);
}
