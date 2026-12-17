// Nemotron-3.5-Decision-8B kernel parity (label `kernels`).
//
// Host references for the family-specific kernels: the RMSNorm rounding order
// (round normalised value to FP16 BEFORE the gain), YaRN inverse frequencies,
// the YaRN RoPE + llama_4 query scale, the bidirectional attention layouts and
// the SwiGLU activation.
#include <catch2/catch_all.hpp>

#include <lsxcommon/nemotron_dense_inference.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace lsxcommon::nemotron_decision;

namespace {

float HalfToFloat(__half h) { return __half2float(h); }

std::vector<__half> ToHalf(const std::vector<float> &v)
{
    std::vector<__half> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __float2half_rn(v[i]);
    return out;
}

std::vector<float> FromHalf(const std::vector<__half> &v)
{
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = HalfToFloat(v[i]);
    return out;
}

} // namespace

TEST_CASE("nemotron decision rmsnorm matches the reference rounding",
          "[nemotron][kernels]")
{
    const int hidden = 16;
    std::vector<float> xv(hidden), wv(hidden);
    for (int i = 0; i < hidden; ++i) {
        xv[i] = (i % 2 ? -1.0f : 1.0f) * (0.25f + 0.1f * i);
        wv[i] = 0.75f + 0.02f * i;
    }
    const float eps = 1e-5f;
    const auto hx = ToHalf(xv), hw = ToHalf(wv);

    // Reference: fp32 variance, normalise, round to FP16, then multiply gain.
    double ss = 0.0;
    for (int i = 0; i < hidden; ++i) {
        const double v = HalfToFloat(hx[i]);
        ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / hidden + eps);
    std::vector<__half> expect(hidden);
    for (int i = 0; i < hidden; ++i) {
        const float normed_f =
            static_cast<float>(HalfToFloat(hx[i]) * inv);
        const __half normed = __float2half_rn(normed_f);
        expect[i] = __float2half_rn(HalfToFloat(normed) * HalfToFloat(hw[i]));
    }

    __half *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_x, hidden * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_w, hidden * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, hidden * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, hx.data(), hidden * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_w, hw.data(), hidden * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(RunNemotronDecisionRmsNorm(nullptr, d_out, d_x, d_w, 1, hidden,
                                       eps) == cudaSuccess);
    std::vector<__half> got(hidden);
    REQUIRE(cudaMemcpy(got.data(), d_out, hidden * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < hidden; ++i) {
        INFO("i=" << i);
        CHECK(HalfToFloat(got[i]) == Catch::Approx(HalfToFloat(expect[i])).margin(2e-3));
    }
    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_out);
}

TEST_CASE("nemotron decision YaRN inverse frequencies match the reference",
          "[nemotron][kernels]")
{
    const double theta = 5000000.0;
    const int hd = 128;
    const double factor = 16.0;
    const int orig = 16384;
    const auto inv = ComputeNemotronDecisionInvFreq(theta, hd, factor, orig,
                                                    32.0, 1.0);
    REQUIRE(static_cast<int>(inv.size()) == hd / 2);

    // Independent transcription of transformers _compute_yarn_parameters.
    auto corr = [&](double rotations) {
        return (hd * std::log(static_cast<double>(orig) /
                              (rotations * 2.0 * M_PI))) /
               (2.0 * std::log(theta));
    };
    double low = std::floor(corr(32.0));
    double high = std::ceil(corr(1.0));
    low = std::max(low, 0.0);
    high = std::min(high, static_cast<double>(hd - 1));
    for (int i = 0; i < hd / 2; ++i) {
        const double pos_freq = std::pow(theta, 2.0 * i / hd);
        const double inv_extrap = 1.0 / pos_freq;
        const double inv_interp = 1.0 / (factor * pos_freq);
        double t = (static_cast<double>(i) - low) / (high - low);
        t = std::min(std::max(t, 0.0), 1.0);
        const double extrap = 1.0 - t;
        const double want = inv_interp * (1.0 - extrap) + inv_extrap * extrap;
        INFO("i=" << i << " got=" << inv[i] << " want=" << want);
        CHECK(std::fabs(static_cast<double>(inv[i]) - want) <
              1e-7 + std::fabs(want) * 1e-6);
    }
    // YaRN keeps the lowest-frequency end extrapolated (ramp 0 -> inv = 1/theta^0
    // = 1 for i = 0) and interpolates the high-frequency end by `factor`.
    CHECK(inv[0] == Catch::Approx(1.0).margin(1e-6));
    {
        const double last_extrap = 1.0 / std::pow(theta, (hd - 2.0) / hd);
        CHECK(inv[hd / 2 - 1] ==
              Catch::Approx(last_extrap / factor).margin(1e-6));
    }
}

TEST_CASE("nemotron decision rope + llama_4 q scale match the reference",
          "[nemotron][kernels]")
{
    const int seq = 3, nh = 2, nkv = 1, hd = 8;
    const float theta_f = 10000.0f;
    auto inv = ComputeNemotronDecisionInvFreq(theta_f, hd, 4.0, 8, 32.0, 1.0);
    std::vector<__half> qv(seq * nh * hd), kv(seq * nkv * hd);
    for (size_t i = 0; i < qv.size(); ++i)
        qv[i] = __float2half_rn(0.1f * ((int)i % 11) - 0.5f);
    for (size_t i = 0; i < kv.size(); ++i)
        kv[i] = __float2half_rn(0.07f * ((int)i % 13) - 0.4f);
    const auto q0 = qv, k0 = kv;
    std::vector<int32_t> pos(seq);
    for (int t = 0; t < seq; ++t) pos[t] = t;

    __half *dq = nullptr, *dk = nullptr;
    float *dinv = nullptr;
    int32_t *dpos = nullptr;
    REQUIRE(cudaMalloc(&dq, qv.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dk, kv.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dinv, inv.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dpos, seq * sizeof(int32_t)) == cudaSuccess);
    REQUIRE(cudaMemcpy(dq, qv.data(), qv.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dk, kv.data(), kv.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dinv, inv.data(), inv.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dpos, pos.data(), seq * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    const double beta = 0.1;
    const int orig = 8;
    REQUIRE(RunNemotronDecisionRopeScale(nullptr, dq, dk, dpos, seq, nh, nkv,
                                         hd, dinv, beta, orig) == cudaSuccess);
    std::vector<__half> gotq(qv.size()), gotk(kv.size());
    REQUIRE(cudaMemcpy(gotq.data(), dq, qv.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(gotk.data(), dk, kv.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    const int half = hd / 2;
    auto check_row = [&](const std::vector<__half> &in,
                         const std::vector<__half> &got, int t, int h, int heads,
                         bool scaled) {
        for (int i = 0; i < half; ++i) {
            const float angle = static_cast<float>(pos[t]) * inv[i];
            const float c =
                HalfToFloat(__float2half_rn(std::cos(angle)));
            const float s =
                HalfToFloat(__float2half_rn(std::sin(angle)));
            const float x1 = HalfToFloat(in[(t * heads + h) * hd + i]);
            const float x2 = HalfToFloat(in[(t * heads + h) * hd + i + half]);
            float y1 = x1 * c - x2 * s;
            float y2 = x2 * c + x1 * s;
            if (scaled) {
                const float sf =
                    1.0f + static_cast<float>(beta) *
                               std::log(1.0f + std::floor(static_cast<float>(
                                                  pos[t]) /
                                          static_cast<float>(orig)));
                const float qs = HalfToFloat(__float2half_rn(sf));
                y1 = HalfToFloat(__float2half_rn(y1)) * qs;
                y2 = HalfToFloat(__float2half_rn(y2)) * qs;
            }
            const float gy1 = HalfToFloat(got[(t * heads + h) * hd + i]);
            const float gy2 = HalfToFloat(got[(t * heads + h) * hd + i + half]);
            INFO("t=" << t << " h=" << h << " i=" << i);
            CHECK(std::fabs(gy1 - y1) < 5e-3f + 5e-3f * std::fabs(y1));
            CHECK(std::fabs(gy2 - y2) < 5e-3f + 5e-3f * std::fabs(y2));
        }
    };
    for (int t = 0; t < seq; ++t) {
        for (int h = 0; h < nh; ++h) check_row(q0, gotq, t, h, nh, true);
        for (int h = 0; h < nkv; ++h) check_row(k0, gotk, t, h, nkv, false);
    }

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dinv);
    cudaFree(dpos);
}

namespace {

// Host reference attention over the allowed key ranges of a layout.
std::vector<float> HostAttention(const std::vector<float> &q,
                                 const std::vector<float> &k,
                                 const std::vector<float> &v, int seq, int nh,
                                 int nkv, int hd, float scale, int t, int h,
                                 const std::vector<int> &allowed)
{
    const int kvh = h / (nh / nkv);
    std::vector<double> scores;
    double mx = -1e300;
    for (int key : allowed) {
        double dot = 0.0;
        for (int d = 0; d < hd; ++d)
            dot += static_cast<double>(q[(t * nh + h) * hd + d]) *
                   static_cast<double>(k[(key * nkv + kvh) * hd + d]);
        dot *= scale;
        scores.push_back(dot);
        mx = std::max(mx, dot);
    }
    double sum = 0.0;
    for (auto &s : scores) {
        s = std::exp(s - mx);
        sum += s;
    }
    std::vector<float> out(hd, 0.0f);
    for (size_t j = 0; j < allowed.size(); ++j) {
        const double p = scores[j] / sum;
        const int key = allowed[static_cast<size_t>(j)];
        for (int d = 0; d < hd; ++d)
            out[d] += static_cast<float>(
                p * static_cast<double>(v[(key * nkv + kvh) * hd + d]));
    }
    return out;
}

} // namespace

TEST_CASE("nemotron decision attention implements the three layout masks",
          "[nemotron][kernels]")
{
    const int seq = 8, nh = 2, nkv = 1, hd = 4;
    const int state_length = 3;
    const std::vector<int32_t> marks = {5, 8};
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<float> qv(seq * nh * hd), kv(seq * nkv * hd),
        vv(seq * nkv * hd);
    for (size_t i = 0; i < qv.size(); ++i)
        qv[i] = 0.2f * std::sin(0.7f * (float)i) + 0.05f * ((int)i % 3);
    for (size_t i = 0; i < kv.size(); ++i) {
        kv[i] = 0.15f * std::cos(0.4f * (float)i);
        vv[i] = 0.25f * std::sin(0.3f * (float)i + 0.1f);
    }
    const auto hq = ToHalf(qv), hk = ToHalf(kv), hv = ToHalf(vv);
    const auto qf = FromHalf(hq), kf = FromHalf(hk), vf = FromHalf(hv);

    __half *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    int32_t *dmarks = nullptr;
    REQUIRE(cudaMalloc(&dq, hq.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dk, hk.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dv, hv.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout, qv.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dmarks, marks.size() * sizeof(int32_t)) == cudaSuccess);
    auto upload = [&](void *dst, const std::vector<__half> &src) {
        REQUIRE(cudaMemcpy(dst, src.data(), src.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
    };
    upload(dq, hq);
    upload(dk, hk);
    upload(dv, hv);
    REQUIRE(cudaMemcpy(dmarks, marks.data(), marks.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto run = [&](int layout_mode) {
        REQUIRE(RunNemotronDecisionAttention(
                    nullptr, dq, dk, dv, dout, seq, nh, nkv, hd, scale,
                    state_length, dmarks, static_cast<int>(marks.size()),
                    layout_mode) == cudaSuccess);
        std::vector<__half> got(qv.size());
        REQUIRE(cudaMemcpy(got.data(), dout, got.size() * sizeof(__half),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        return FromHalf(got);
    };

    auto check_layout = [&](int mode, const std::vector<std::vector<int>> &rows) {
        const auto got = run(mode);
        for (int t = 0; t < seq; ++t) {
            for (int h = 0; h < nh; ++h) {
                const auto want = HostAttention(qf, kf, vf, seq, nh, nkv, hd,
                                                scale, t, h, rows[t]);
                for (int d = 0; d < hd; ++d) {
                    INFO("mode=" << mode << " t=" << t << " h=" << h
                                 << " d=" << d);
                    CHECK(std::fabs(got[(t * nh + h) * hd + d] - want[d]) <
                          2e-3f);
                }
            }
        }
    };

    // mode 0: all-to-all.
    std::vector<std::vector<int>> all(seq);
    for (int t = 0; t < seq; ++t)
        for (int k = 0; k < seq; ++k) all[t].push_back(k);
    check_layout(0, all);

    // mode 1 (state_sees_no_questions): state rows attend state only;
    // question block 0 = [3,5), block 1 = [5,8) attend state + own block.
    std::vector<std::vector<int>> no_q(seq);
    for (int t = 0; t < state_length; ++t)
        for (int k = 0; k < state_length; ++k) no_q[t].push_back(k);
    for (int k = 0; k < state_length; ++k) no_q[3].push_back(k);
    for (int k = 3; k < 5; ++k) no_q[3].push_back(k);
    no_q[4] = no_q[3];
    for (int k = 0; k < state_length; ++k) no_q[5].push_back(k);
    for (int k = 5; k < 8; ++k) no_q[5].push_back(k);
    no_q[6] = no_q[5];
    no_q[7] = no_q[5];
    check_layout(1, no_q);

    // mode 2 (state_sees_all_questions): state rows attend everything.
    std::vector<std::vector<int>> all_q = no_q;
    for (int t = 0; t < state_length; ++t) all_q[t] = all[t];
    check_layout(2, all_q);

    // The masks are observably different: a state query's mode-1 output is not
    // its all-to-all output.
    const auto g0 = run(0);
    const auto g1 = run(1);
    float diff = 0.0f;
    for (int d = 0; d < hd; ++d) diff += std::fabs(g0[d] - g1[d]);
    CHECK(diff > 1e-3f);

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
    cudaFree(dmarks);
}

TEST_CASE("nemotron decision swiglu matches the reference", "[nemotron][kernels]")
{
    const int n = 9;
    std::vector<float> gv(n), uv(n);
    for (int i = 0; i < n; ++i) {
        gv[i] = -1.3f + 0.3f * i;
        uv[i] = 0.2f * i - 0.5f;
    }
    const auto hg = ToHalf(gv), hu = ToHalf(uv);
    __half *dg = nullptr, *du = nullptr, *dout = nullptr;
    REQUIRE(cudaMalloc(&dg, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&du, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(dg, hg.data(), n * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(du, hu.data(), n * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(RunNemotronDecisionSwiGLU(nullptr, dg, du, dout, n) == cudaSuccess);
    std::vector<__half> got(n);
    REQUIRE(cudaMemcpy(got.data(), dout, n * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < n; ++i) {
        const float g = HalfToFloat(hg[i]);
        const float u = HalfToFloat(hu[i]);
        const float want = (g / (1.0f + std::exp(-g))) * u;
        INFO("i=" << i);
        CHECK(HalfToFloat(got[i]) == Catch::Approx(want).margin(4e-3));
    }
    cudaFree(dg);
    cudaFree(du);
    cudaFree(dout);
}
