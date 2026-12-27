// Ling-3.3-flash kernel stage: every device kernel against a host reference
// (label `fast`, GPU resource lock). Shapes are tiny; the point is the math
// contract, not throughput.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/ling_moe_flash_kernels.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "../libs/lsxcommon/src/nvfp4_scale.h"
#include "test_synth_checkpoint.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace lsxcommon::ling_flash;

namespace {

bool HasCuda()
{
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

struct Dev {
    template <typename T>
    T *alloc(const std::vector<T> &h)
    {
        T *d = nullptr;
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d),
                           h.size() * sizeof(T)) == cudaSuccess);
        REQUIRE(cudaMemcpy(d, h.data(), h.size() * sizeof(T),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        return d;
    }
    template <typename T>
    T *alloc(size_t n)
    {
        T *d = nullptr;
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d), n * sizeof(T)) ==
                cudaSuccess);
        REQUIRE(cudaMemset(d, 0, n * sizeof(T)) == cudaSuccess);
        return d;
    }
    template <typename T>
    std::vector<T> get(const T *d, size_t n)
    {
        std::vector<T> h(n);
        REQUIRE(cudaMemcpy(h.data(), d, n * sizeof(T),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        return h;
    }
    void free(void *p)
    {
        if (p) cudaFree(p);
    }
};

std::vector<__half> H(const std::vector<float> &v)
{
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}

std::vector<float> F(const std::vector<__half> &v)
{
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = __half2float(v[i]);
    return f;
}

float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

} // namespace

TEST_CASE("LingFlash RMSNorm matches the host reference",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    const int Hd = 16, rows = 2;
    std::vector<float> x(rows * Hd), w(Hd);
    for (int i = 0; i < rows * Hd; ++i) x[i] = 0.1f * (i % 11) - 0.3f;
    for (int i = 0; i < Hd; ++i) w[i] = 0.5f + 0.1f * i;
    Dev d;
    auto *dx = d.alloc(H(x));
    auto *dw = d.alloc(H(w));
    auto *dy = d.alloc<__half>(rows * Hd);
    REQUIRE(RunLingFlashRmsNorm(nullptr, dx, dw, dy, rows, Hd, 1e-6f) ==
            cudaSuccess);
    auto got = F(d.get(dy, rows * Hd));
    for (int r = 0; r < rows; ++r) {
        float ss = 0;
        for (int i = 0; i < Hd; ++i) ss += x[r * Hd + i] * x[r * Hd + i];
        const float inv = 1.0f / std::sqrt(ss / Hd + 1e-6f);
        for (int i = 0; i < Hd; ++i)
            CHECK(got[r * Hd + i] ==
                  Catch::Approx(x[r * Hd + i] * inv * w[i]).margin(4e-3));
    }
    d.free(dx);
    d.free(dw);
    d.free(dy);
}

TEST_CASE("LingFlash conv decode applies silu and shifts history",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    const int C = 4, K = 3, taps = K - 1;
    std::vector<float> hist(taps * C), w(C * K), cur(C);
    for (int i = 0; i < taps * C; ++i) hist[i] = 0.05f * (i + 1);
    for (int i = 0; i < C * K; ++i) w[i] = 0.1f * ((i % 5) - 2);
    for (int i = 0; i < C; ++i) cur[i] = 0.2f * (i + 1);
    Dev d;
    auto *dh = d.alloc(H(hist));
    auto *dc = d.alloc(H(cur));
    auto *dw = d.alloc(H(w));
    auto *dy = d.alloc<__half>(C);
    REQUIRE(RunLingFlashConvDecodeSilu(nullptr, dh, dc, dw, dy, C, K, true) ==
            cudaSuccess);
    auto got = F(d.get(dy, C));
    for (int c = 0; c < C; ++c) {
        float acc = 0;
        for (int i = 0; i < taps; ++i) acc += hist[i * C + c] * w[c * K + i];
        acc += cur[c] * w[c * K + taps];
        const float want = acc * sigmoidf(acc);
        CHECK(got[c] == Catch::Approx(want).margin(4e-3));
    }
    auto shifted = F(d.get(dh, taps * C));
    for (int c = 0; c < C; ++c) {
        CHECK(shifted[0 * C + c] == Catch::Approx(hist[1 * C + c]).margin(4e-3));
        CHECK(shifted[1 * C + c] == Catch::Approx(cur[c]).margin(4e-3));
    }
    d.free(dh);
    d.free(dc);
    d.free(dw);
    d.free(dy);
}

TEST_CASE("LingFlash KDA gating and delta step match the host reference",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    const int NH = 2, D = 4;
    std::vector<float> b(NH), f(NH * D), alog(NH), dtb(NH * D), q(NH * D),
        k(NH * D), v(NH * D), state(NH * D * D);
    for (int i = 0; i < NH; ++i) {
        b[i] = 0.3f * (i + 1);
        alog[i] = 0.2f * (i + 1);
    }
    for (int i = 0; i < NH * D; ++i) {
        f[i] = 0.05f * (i % 7) - 0.1f;
        dtb[i] = 0.01f * i;
        q[i] = 0.1f * (i % 5) - 0.2f;
        k[i] = 0.15f * (i % 3) - 0.1f;
        v[i] = 0.2f * (i % 4) - 0.3f;
    }
    for (int i = 0; i < NH * D * D; ++i)
        state[i] = 0.01f * ((i % 9) - 4);
    Dev d;
    auto *db = d.alloc(H(b));
    auto *df = d.alloc(H(f));
    auto *da = d.alloc(alog);
    auto *dd = d.alloc(dtb);
    auto *dq = d.alloc(H(q));
    auto *dk = d.alloc(H(k));
    auto *dv = d.alloc(H(v));
    auto *dbeta = d.alloc<float>(NH);
    auto *ddecay = d.alloc<float>(NH * D);
    auto *dstate = d.alloc(state);
    auto *dout = d.alloc<__half>(NH * D);
    REQUIRE(RunLingFlashKdaGating(nullptr, db, df, da, dd, dbeta, ddecay, NH,
                                  D, -5.0f) == cudaSuccess);
    REQUIRE(RunLingFlashKdaStep(nullptr, dq, dk, dv, dbeta, ddecay, dstate,
                                dout, NH, D) == cudaSuccess);
    std::vector<float> hb(NH), hdecay(NH * D), hstate = state, hout(NH * D);
    for (int i = 0; i < NH; ++i) hb[i] = sigmoidf(b[i]);
    for (int i = 0; i < NH * D; ++i) {
        const int h = i / D;
        const float g = f[i] + dtb[i];
        hdecay[i] = std::exp(-5.0f * sigmoidf(std::exp(alog[h]) * g));
    }
    for (int h = 0; h < NH; ++h)
        for (int dd = 0; dd < D; ++dd) {
            float col[D];
            for (int l = 0; l < D; ++l)
                col[l] = hstate[(h * D + l) * D + dd] * hdecay[h * D + l];
            float kv = 0;
            for (int l = 0; l < D; ++l) kv += col[l] * k[h * D + l];
            const float delta = hb[h] * (v[h * D + dd] - kv);
            for (int l = 0; l < D; ++l) col[l] += k[h * D + l] * delta;
            float acc = 0;
            for (int l = 0; l < D; ++l) acc += col[l] * q[h * D + l];
            hout[h * D + dd] = acc;
            for (int l = 0; l < D; ++l)
                hstate[(h * D + l) * D + dd] = col[l];
        }
    auto got_beta = d.get(dbeta, NH);
    auto got_decay = d.get(ddecay, NH * D);
    auto got_out = F(d.get(dout, NH * D));
    auto got_state = d.get(dstate, NH * D * D);
    for (int i = 0; i < NH; ++i)
        CHECK(got_beta[i] == Catch::Approx(hb[i]).margin(1e-4));
    for (int i = 0; i < NH * D; ++i) {
        CHECK(got_decay[i] == Catch::Approx(hdecay[i]).margin(1e-5));
        CHECK(got_out[i] == Catch::Approx(hout[i]).margin(2e-3));
    }
    for (int i = 0; i < NH * D * D; ++i)
        CHECK(got_state[i] == Catch::Approx(hstate[i]).margin(2e-3));
    d.free(db); d.free(df); d.free(da); d.free(dd); d.free(dq);
    d.free(dk); d.free(dv); d.free(dbeta); d.free(ddecay);
    d.free(dstate); d.free(dout);
}

TEST_CASE("LingFlash L2 norm, gated RMSNorm and interleaved RoPE",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    const int NH = 2, D = 4;
    std::vector<float> q(NH * D), k(NH * D), core(NH * D), gate(NH * D),
        w(D);
    for (int i = 0; i < NH * D; ++i) {
        q[i] = 0.1f * (i + 1);
        k[i] = 0.2f * (i % 3 + 1);
        core[i] = 0.3f * (i % 5) - 0.2f;
        gate[i] = 0.4f * (i % 4) - 0.3f;
    }
    for (int i = 0; i < D; ++i) w[i] = 0.7f + 0.1f * i;
    Dev d;
    auto *dq = d.alloc(H(q));
    auto *dk = d.alloc(H(k));
    const float qs = 1.0f / std::sqrt(static_cast<float>(D));
    REQUIRE(RunLingFlashL2NormQK(nullptr, dq, dk, NH, D, qs) == cudaSuccess);
    auto gq = F(d.get(dq, NH * D));
    auto gk = F(d.get(dk, NH * D));
    for (int h = 0; h < NH; ++h) {
        float sq = 0, sk = 0;
        for (int i = 0; i < D; ++i) {
            sq += q[h * D + i] * q[h * D + i];
            sk += k[h * D + i] * k[h * D + i];
        }
        for (int i = 0; i < D; ++i) {
            CHECK(gq[h * D + i] ==
                  Catch::Approx(q[h * D + i] / std::sqrt(sq + 1e-6f) * qs)
                      .margin(4e-3));
            CHECK(gk[h * D + i] ==
                  Catch::Approx(k[h * D + i] / std::sqrt(sk + 1e-6f))
                      .margin(4e-3));
        }
    }
    auto *dc = d.alloc(H(core));
    auto *dg = d.alloc(H(gate));
    auto *dw = d.alloc(H(w));
    auto *do_ = d.alloc<__half>(NH * D);
    REQUIRE(RunLingFlashRmsNormGated(nullptr, dc, dg, dw, do_, NH, D, 1e-6f) ==
            cudaSuccess);
    auto go = F(d.get(do_, NH * D));
    for (int h = 0; h < NH; ++h) {
        float ss = 0;
        for (int i = 0; i < D; ++i) ss += core[h * D + i] * core[h * D + i];
        const float inv = 1.0f / std::sqrt(ss / D + 1e-6f);
        for (int i = 0; i < D; ++i) {
            const float want = core[h * D + i] * inv * w[i] *
                               sigmoidf(gate[h * D + i]);
            CHECK(go[h * D + i] == Catch::Approx(want).margin(2e-3));
        }
    }

    // Interleaved RoPE over the LAST rope_dim dims of each q head + k_rot.
    const int HD = 6, ROPE = 4;
    std::vector<float> qr(NH * HD, 0.25f), kr(ROPE, 0.5f);
    auto *dqr = d.alloc(H(qr));
    auto *dkr = d.alloc(H(kr));
    REQUIRE(RunLingFlashRopeInterleaved(nullptr, dqr, dkr, NH, HD, ROPE, 3,
                                        10000.0) == cudaSuccess);
    auto gqr = F(d.get(dqr, NH * HD));
    auto gkr = F(d.get(dkr, ROPE));
    const float c = std::cos(3.0f), s = std::sin(3.0f);
    CHECK(gqr[HD - ROPE + 0] == Catch::Approx(0.25f * c - 0.25f * s).margin(2e-3));
    CHECK(gqr[HD - ROPE + 1] == Catch::Approx(0.25f * c + 0.25f * s).margin(2e-3));
    CHECK(gqr[0] == Catch::Approx(0.25f).margin(2e-3));
    CHECK(gkr[0] == Catch::Approx(0.5f * c - 0.5f * s).margin(2e-3));

    // Cos/sin table + leading rotate (indexer path): pair i uses freq
    // theta^(-2i/rope_dim), angle = pos * freq.
    std::vector<float> cos_t(ROPE / 2), sin_t(ROPE / 2);
    auto *dcs = d.alloc<float>(ROPE / 2);
    auto *dss = d.alloc<float>(ROPE / 2);
    REQUIRE(RunLingFlashRopeCosSin(nullptr, 5, ROPE, 10000.0, dcs, dss) ==
            cudaSuccess);
    cos_t = d.get(dcs, ROPE / 2);
    sin_t = d.get(dss, ROPE / 2);
    for (int i = 0; i < ROPE / 2; ++i) {
        const double freq = std::pow(10000.0, -2.0 * i / ROPE);
        const double ang = 5.0 * freq;
        CHECK(cos_t[i] == Catch::Approx(std::cos(ang)).margin(1e-5));
        CHECK(sin_t[i] == Catch::Approx(std::sin(ang)).margin(1e-5));
    }
    std::vector<float> xrow{0.1f, 0.2f, 0.3f, 0.4f, 9.0f, 8.0f, 7.0f, 6.0f};
    auto *dxr = d.alloc(H(xrow));
    REQUIRE(RunLingFlashRotateLeading(nullptr, dxr, dcs, dss, 1, 8, ROPE) ==
            cudaSuccess);
    auto gxr = F(d.get(dxr, 8));
    for (int i = 0; i < ROPE / 2; ++i) {
        const float x0 = xrow[2 * i], x1 = xrow[2 * i + 1];
        CHECK(gxr[2 * i] == Catch::Approx(x0 * cos_t[i] - x1 * sin_t[i]).margin(2e-3));
        CHECK(gxr[2 * i + 1] == Catch::Approx(x1 * cos_t[i] + x0 * sin_t[i]).margin(2e-3));
    }
    // Dims past rotary_dim are untouched.
    for (int i = ROPE; i < 8; ++i)
        CHECK(gxr[i] == Catch::Approx(xrow[i]).margin(2e-3));

    d.free(dq); d.free(dk); d.free(dc); d.free(dg); d.free(dw); d.free(do_);
    d.free(dqr); d.free(dkr); d.free(dcs); d.free(dss); d.free(dxr);
}

TEST_CASE("LingFlash group-limited router and clamped SwiGLU",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    const int E = 16, Hd = 8, K = 4, G = 4, TG = 2;
    std::vector<float> gate_f(E * Hd), x(Hd), bias(E);
    for (int e = 0; e < E; ++e)
        for (int i = 0; i < Hd; ++i)
            gate_f[e * Hd + i] = 0.05f * std::sin(0.7f * e + 0.3f * i) + 0.01f * e;
    for (int i = 0; i < Hd; ++i) x[i] = 0.2f * std::cos(0.5f * i);
    for (int e = 0; e < E; ++e) bias[e] = 0.0f;
    for (int e = 4; e < 8; ++e) bias[e] = 0.5f;
    std::vector<uint16_t> gate_bf(E * Hd);
    for (size_t i = 0; i < gate_f.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &gate_f[i], 4);
        gate_bf[i] = static_cast<uint16_t>(u >> 16);
    }
    std::vector<__half> gate_h(gate_bf.size());
    for (size_t i = 0; i < gate_bf.size(); ++i)
        gate_h[i] = __ushort_as_half(gate_bf[i]);
    Dev d;
    auto *dg = d.alloc(gate_h);
    auto *db = d.alloc(bias);
    auto *dx = d.alloc(H(x));
    auto *ds = d.alloc<lsxcommon::moe::MoERoutedSlot>(K);
    REQUIRE(RunLingFlashRouterTopK(
                nullptr, reinterpret_cast<const uint8_t *>(dg), db, dx, E, K, G,
                TG, Hd, 2.5f, ds) == cudaSuccess);
    auto slots = d.get(ds, K);
    std::vector<float> sc(E), ch(E);
    for (int e = 0; e < E; ++e) {
        float dot = 0;
        for (int i = 0; i < Hd; ++i) {
            uint32_t u = static_cast<uint32_t>(gate_bf[e * Hd + i]) << 16;
            float gv;
            std::memcpy(&gv, &u, 4);
            dot += gv * x[i];
        }
        sc[e] = sigmoidf(dot);
        ch[e] = sc[e] + bias[e];
    }
    const int gs = E / G;
    float gsc[G];
    for (int g = 0; g < G; ++g) {
        float b0 = -1e30f, b1 = -1e30f;
        for (int j = 0; j < gs; ++j) {
            const float v = ch[g * gs + j];
            if (v > b0) { b1 = b0; b0 = v; }
            else if (v > b1) b1 = v;
        }
        gsc[g] = b0 + b1;
    }
    bool sel[G] = {};
    for (int kk = 0; kk < TG; ++kk) {
        int best = -1;
        float bv = -1e30f;
        for (int g = 0; g < G; ++g)
            if (!sel[g] && gsc[g] > bv) { bv = gsc[g]; best = g; }
        sel[best] = true;
    }
    std::vector<int> want_e;
    for (int kk = 0; kk < K; ++kk) {
        int best = -1;
        float bv = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (!sel[e / gs]) continue;
            if (std::find(want_e.begin(), want_e.end(), e) != want_e.end())
                continue;
            if (ch[e] > bv) { bv = ch[e]; best = e; }
        }
        want_e.push_back(best);
    }
    float wsum = 0;
    for (int e : want_e) wsum += sc[e];
    for (int kk = 0; kk < K; ++kk) {
        CHECK(slots[kk].eid == want_e[static_cast<size_t>(kk)]);
        CHECK(slots[kk].coeff ==
              Catch::Approx(sc[want_e[static_cast<size_t>(kk)]] / wsum * 2.5f)
                  .margin(1e-4));
    }

    // SwiGLU with the official limit=10 clamp vs no clamp.
    const int N = 8;
    std::vector<float> g(N), u(N);
    for (int i = 0; i < N; ++i) {
        g[i] = 0.5f * (i - 2);
        u[i] = 0.4f * (i - 3) * 6.0f;  // exceeds the clamp on purpose
    }
    auto *dgt = d.alloc(H(g));
    auto *du = d.alloc(H(u));
    auto *dout = d.alloc<__half>(N);
    REQUIRE(RunLingFlashSwiGLU(nullptr, dgt, du, dout, N, 10.0f) ==
            cudaSuccess);
    auto got = F(d.get(dout, N));
    for (int i = 0; i < N; ++i) {
        float s = g[i] * sigmoidf(g[i]);
        s = std::min(s, 10.0f);
        const float uc = std::min(std::max(u[i], -10.0f), 10.0f);
        CHECK(got[i] == Catch::Approx(s * uc).margin(1e-2));
    }
    REQUIRE(RunLingFlashSwiGLU(nullptr, dgt, du, dout, N, 0.0f) == cudaSuccess);
    got = F(d.get(dout, N));
    for (int i = 0; i < N; ++i) {
        const float s = g[i] * sigmoidf(g[i]);
        CHECK(got[i] == Catch::Approx(s * u[i]).margin(1e-2));
    }
    d.free(dg); d.free(db); d.free(dx); d.free(ds); d.free(dgt); d.free(du);
    d.free(dout);
}

TEST_CASE("LingFlash absorbed MLA store, absorb, attention, V-proj and gate",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    const int HEADS = 2, NOPE = 4, KV = 6, ROPE = 2, VH = 3, KEY = KV + ROPE;
    const int CAP = 8;
    // Cache: one latent head, key dim = KV + ROPE.
    const lsxcommon::KvCacheGeometry geom = lsxcommon::KvCacheGeometry::Make(
        lsxcommon::KvCacheLayout::kPosMajor, CAP, 1, KEY, 1);
    std::vector<float> q(HEADS * (NOPE + ROPE)), wkc(HEADS * NOPE * KV),
        wvc(HEADS * KV * VH);
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.1f * std::sin(0.3f * i);
    for (size_t i = 0; i < wkc.size(); ++i)
        wkc[i] = 0.15f * std::cos(0.2f * i) + 0.02f * (i % 3);
    for (size_t i = 0; i < wvc.size(); ++i)
        wvc[i] = 0.1f * std::sin(0.17f * i);
    Dev d;
    auto *dq = d.alloc(H(q));
    auto *dwkc = d.alloc(H(wkc));
    auto *dwvc = d.alloc(H(wvc));
    auto *dqsp = d.alloc<__half>(HEADS * KEY);
    REQUIRE(RunLingFlashMlaAbsorbQ(nullptr, dq, dwkc, dqsp, HEADS, NOPE + ROPE,
                                   NOPE, KV) == cudaSuccess);
    auto gqsp = F(d.get(dqsp, HEADS * KEY));
    for (int h = 0; h < HEADS; ++h) {
        for (int dd = 0; dd < KV; ++dd) {
            float acc = 0;
            for (int l = 0; l < NOPE; ++l)
                acc += q[h * (NOPE + ROPE) + l] *
                       wkc[(h * NOPE + l) * KV + dd];
            CHECK(gqsp[h * KEY + dd] == Catch::Approx(acc).margin(2e-3));
        }
        for (int r = 0; r < ROPE; ++r)
            CHECK(gqsp[h * KEY + KV + r] ==
                  Catch::Approx(q[h * (NOPE + ROPE) + NOPE + r]).margin(2e-3));
    }

    // Store 5 keys (latent+rot), then attend from the last position with
    // dense causal (keep=nullptr) and with an explicit keep mask.
    const int COUNT = 5;
    std::vector<float> latent(COUNT * KV), krot(COUNT * ROPE);
    for (size_t i = 0; i < latent.size(); ++i)
        latent[i] = 0.1f * std::cos(0.13f * i + 0.4f);
    for (size_t i = 0; i < krot.size(); ++i)
        krot[i] = 0.2f * std::sin(0.21f * i);
    auto *dkv = d.alloc<__half>(static_cast<size_t>(geom.Elements()));
    for (int p = 0; p < COUNT; ++p) {
        auto *dl = d.alloc(H(std::vector<float>(
            latent.begin() + p * KV, latent.begin() + (p + 1) * KV)));
        auto *dr = d.alloc(H(std::vector<float>(
            krot.begin() + p * ROPE, krot.begin() + (p + 1) * ROPE)));
        REQUIRE(RunLingFlashMlaStoreKey(nullptr, dl, dr, dkv, geom, 0, p, KV,
                                        ROPE) == cudaSuccess);
        d.free(dl);
        d.free(dr);
    }
    // Query at position COUNT-1: build q_sparse = [absorbed, q_rot].
    std::vector<float> qsp(HEADS * KEY, 0.0f);
    for (int i = 0; i < HEADS * KEY; ++i) qsp[i] = 0.05f * std::sin(0.31f * i);
    auto *dqsl = d.alloc(H(qsp));
    auto *dscores = d.alloc<float>(HEADS * CAP);
    auto *dctx = d.alloc<float>(HEADS * KV);
    const float scale = 1.0f / std::sqrt(static_cast<float>(KEY));
    REQUIRE(RunLingFlashMlaAttention(nullptr, dqsl, dkv, dscores, geom, 0,
                                     COUNT, HEADS, KEY, KV, scale, nullptr,
                                     dctx) == cudaSuccess);
    auto ctx = d.get(dctx, HEADS * KV);
    for (int h = 0; h < HEADS; ++h) {
        std::vector<float> sc(COUNT), w(COUNT);
        float mx = -1e30f;
        for (int p = 0; p < COUNT; ++p) {
            float dot = 0;
            for (int i = 0; i < KV; ++i)
                dot += qsp[h * KEY + i] * latent[p * KV + i];
            for (int i = 0; i < ROPE; ++i)
                dot += qsp[h * KEY + KV + i] * krot[p * ROPE + i];
            sc[p] = dot * scale;
            mx = std::max(mx, sc[p]);
        }
        float z = 0;
        for (int p = 0; p < COUNT; ++p) {
            w[p] = std::exp(sc[p] - mx);
            z += w[p];
        }
        for (int p = 0; p < COUNT; ++p) w[p] /= z;
        for (int dd = 0; dd < KV; ++dd) {
            float acc = 0;
            for (int p = 0; p < COUNT; ++p) acc += w[p] * latent[p * KV + dd];
            CHECK(ctx[h * KV + dd] == Catch::Approx(acc).margin(2e-3));
        }
    }

    // Keep mask: only position 2 is visible.
    std::vector<uint8_t> keep(COUNT, 0);
    keep[2] = 1;
    auto *dkeep = d.alloc(keep);
    REQUIRE(RunLingFlashMlaAttention(nullptr, dqsl, dkv, dscores, geom, 0,
                                     COUNT, HEADS, KEY, KV, scale, dkeep,
                                     dctx) == cudaSuccess);
    ctx = d.get(dctx, HEADS * KV);
    for (int h = 0; h < HEADS; ++h)
        for (int dd = 0; dd < KV; ++dd)
            CHECK(ctx[h * KV + dd] ==
                  Catch::Approx(latent[2 * KV + dd]).margin(2e-3));

    // V-proj + head-wise gate.
    std::vector<float> ctx_f(HEADS * KV);
    for (int i = 0; i < HEADS * KV; ++i) ctx_f[i] = 0.2f * std::cos(0.11f * i);
    auto *dctxf = d.alloc(ctx_f);
    auto *dvout = d.alloc<__half>(HEADS * VH);
    REQUIRE(RunLingFlashMlaVProj(nullptr, dctxf, dwvc, dvout, HEADS, KV, VH) ==
            cudaSuccess);
    auto vout = F(d.get(dvout, HEADS * VH));
    for (int h = 0; h < HEADS; ++h)
        for (int dd = 0; dd < VH; ++dd) {
            float acc = 0;
            for (int l = 0; l < KV; ++l)
                acc += ctx_f[h * KV + l] * wvc[(h * KV + l) * VH + dd];
            CHECK(vout[h * VH + dd] == Catch::Approx(acc).margin(2e-3));
        }
    std::vector<float> gatev(HEADS);
    for (int h = 0; h < HEADS; ++h) gatev[h] = 0.3f * (h + 1);
    auto *dgv = d.alloc(H(gatev));
    REQUIRE(RunLingFlashMlaOutGate(nullptr, dvout, dgv, HEADS, VH) ==
            cudaSuccess);
    auto gated = F(d.get(dvout, HEADS * VH));
    for (int h = 0; h < HEADS; ++h)
        for (int dd = 0; dd < VH; ++dd)
            CHECK(gated[h * VH + dd] ==
                  Catch::Approx(vout[h * VH + dd] * sigmoidf(gatev[h]))
                      .margin(2e-3));

    d.free(dq); d.free(dwkc); d.free(dwvc); d.free(dqsp); d.free(dkv);
    d.free(dqsl); d.free(dscores); d.free(dctx); d.free(dkeep);
    d.free(dctxf); d.free(dvout); d.free(dgv);
}

TEST_CASE("LingFlash indexer features, block pool, scores and top-budget select",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    const int RATIO = 4, ROT = 4, DIM = 8, HEADS = 2, FEAT = ROT + 2 * DIM;
    Dev d;
    // ── pack features ──────────────────────────────────────────────────
    std::vector<float> cos_v(ROT / 2), sin_v(ROT / 2);
    for (int i = 0; i < ROT / 2; ++i) {
        cos_v[i] = 0.5f + 0.1f * i;
        sin_v[i] = -0.3f + 0.2f * i;
    }
    std::vector<float> wk(DIM), wkg(DIM);
    for (int i = 0; i < DIM; ++i) {
        wk[i] = 0.2f * (i % 5) - 0.1f;
        wkg[i] = 0.1f * i - 0.4f;
    }
    auto *dc = d.alloc(cos_v);
    auto *dsn = d.alloc(sin_v);
    auto *dwk = d.alloc(H(wk));
    auto *dwkg = d.alloc(H(wkg));
    auto *dfeat = d.alloc<__half>(FEAT);
    REQUIRE(RunLingFlashIndexerPackFeatures(nullptr, dc, dsn, dwk, dwkg, dfeat,
                                            ROT, DIM) == cudaSuccess);
    auto feat = F(d.get(dfeat, FEAT));
    for (int i = 0; i < ROT / 2; ++i) {
        CHECK(feat[i] == Catch::Approx(cos_v[i]).margin(2e-3));
        CHECK(feat[ROT / 2 + i] == Catch::Approx(sin_v[i]).margin(2e-3));
    }
    for (int i = 0; i < DIM; ++i) {
        CHECK(feat[ROT + i] == Catch::Approx(wk[i]).margin(2e-3));
        CHECK(feat[ROT + DIM + i] == Catch::Approx(wkg[i]).margin(2e-3));
    }

    // ── pool one block (4 tokens) ───────────────────────────────────────
    std::vector<float> feats(RATIO * FEAT);
    for (int t = 0; t < RATIO; ++t)
        for (int i = 0; i < FEAT; ++i)
            feats[t * FEAT + i] =
                0.15f * std::sin(0.4f * t + 0.17f * i) + 0.02f * t;
    std::vector<float> knw(DIM), knb(DIM), ape(RATIO * DIM);
    for (int i = 0; i < DIM; ++i) {
        knw[i] = 1.0f + 0.05f * i;
        knb[i] = 0.01f * i;
    }
    for (int i = 0; i < RATIO * DIM; ++i) ape[i] = 0.03f * ((i % 7) - 3);
    auto *dfeats = d.alloc(H(feats));
    auto *dknw = d.alloc(H(knw));
    auto *dknb = d.alloc(H(knb));
    auto *dape = d.alloc(H(ape));
    auto *dkey = d.alloc<__half>(DIM);
    REQUIRE(RunLingFlashIndexerPoolBlock(nullptr, dfeats, RATIO, dknw, dknb,
                                         dape, ROT, DIM, 1e-6f, dkey) ==
            cudaSuccess);
    auto key = F(d.get(dkey, DIM));
    // Host reference: softmax-pooled wk, LayerNorm, leading interleaved rotate.
    std::vector<float> pooled(DIM);
    for (int dd = 0; dd < DIM; ++dd) {
        float logits[RATIO], mx = -1e30f, z = 0;
        for (int t = 0; t < RATIO; ++t) {
            logits[t] = feats[t * FEAT + ROT + DIM + dd] + ape[t * DIM + dd];
            mx = std::max(mx, logits[t]);
        }
        for (int t = 0; t < RATIO; ++t) {
            logits[t] = std::exp(logits[t] - mx);
            z += logits[t];
        }
        float acc = 0;
        for (int t = 0; t < RATIO; ++t)
            acc += logits[t] / z * feats[t * FEAT + ROT + dd];
        pooled[dd] = acc;
    }
    float mean = 0;
    for (int i = 0; i < DIM; ++i) mean += pooled[i];
    mean /= DIM;
    float var = 0;
    for (int i = 0; i < DIM; ++i) {
        const float dv = pooled[i] - mean;
        var += dv * dv;
    }
    var /= DIM;
    std::vector<float> norm(DIM);
    for (int i = 0; i < DIM; ++i) {
        const float v = (pooled[i] - mean) / std::sqrt(var + 1e-6f);
        norm[i] = v * knw[i] + knb[i];
    }
    const float *bcos = &feats[0];
    const float *bsin = &feats[ROT / 2];
    const int half = ROT / 2;
    for (int i = 0; i < half; ++i) {
        const float x0 = norm[2 * i], x1 = norm[2 * i + 1];
        CHECK(key[2 * i] ==
              Catch::Approx(x0 * bcos[i] - x1 * bsin[i]).margin(3e-3));
        CHECK(key[2 * i + 1] ==
              Catch::Approx(x1 * bcos[i] + x0 * bsin[i]).margin(3e-3));
    }
    for (int i = ROT; i < DIM; ++i)
        CHECK(key[i] == Catch::Approx(norm[i]).margin(3e-3));

    // ── scores over 5 blocks ────────────────────────────────────────────
    const int NB = 5;
    std::vector<float> qidx(HEADS * DIM), wvec(HEADS);
    for (int i = 0; i < HEADS * DIM; ++i) qidx[i] = 0.2f * std::cos(0.23f * i);
    for (int h = 0; h < HEADS; ++h) wvec[h] = 0.5f + 0.3f * h;
    std::vector<float> keys(NB * DIM);
    for (int b = 0; b < NB; ++b)
        for (int i = 0; i < DIM; ++i)
            keys[b * DIM + i] = 0.18f * std::sin(0.19f * b + 0.11f * i);
    auto *dqidx = d.alloc(H(qidx));
    auto *dwv = d.alloc(wvec);
    auto *dkeys = d.alloc(H(keys));
    auto *dscores = d.alloc<float>(NB);
    REQUIRE(RunLingFlashIndexerScores(nullptr, dqidx, dkeys, dwv, HEADS, DIM,
                                      NB, dscores) == cudaSuccess);
    auto scores = d.get(dscores, NB);
    for (int b = 0; b < NB; ++b) {
        float want = 0;
        for (int h = 0; h < HEADS; ++h) {
            float dot = 0;
            for (int i = 0; i < DIM; ++i) dot += qidx[h * DIM + i] * keys[b * DIM + i];
            want += std::max(dot, 0.0f) * wvec[h];
        }
        CHECK(scores[b] == Catch::Approx(want).margin(1e-4));
    }

    // ── deterministic top-budget select with a tie and a trailing block ──
    const int N2 = 8, BUDGET = 3;
    std::vector<float> sc2{1.0f, 3.0f, 3.0f, 2.0f, 3.0f, 0.5f, 4.0f, 1.0f};
    auto *dsc2 = d.alloc(sc2);
    auto *dsel = d.alloc<uint8_t>(N2);
    REQUIRE(RunLingFlashIndexerSelect(nullptr, dsc2, N2, BUDGET, dsel) ==
            cudaSuccess);
    auto sel = d.get(dsel, N2);
    // Top-3 by score, ties to the SMALLER block index: block 6 (4.0), then
    // blocks 1 and 2 (3.0 each; 4 loses the tie to 1 and 2).
    std::vector<uint8_t> want_sel(N2, 0);
    want_sel[6] = 1;
    want_sel[1] = 1;
    want_sel[2] = 1;
    for (int b = 0; b < N2; ++b) {
        INFO("block " << b);
        CHECK(sel[b] == want_sel[static_cast<size_t>(b)]);
    }
    // Budget >= blocks: everything selected.
    auto *dsel2 = d.alloc<uint8_t>(N2);
    REQUIRE(RunLingFlashIndexerSelect(nullptr, dsc2, N2, N2, dsel2) ==
            cudaSuccess);
    sel = d.get(dsel2, N2);
    for (int b = 0; b < N2; ++b) CHECK(sel[b] == 1);

    d.free(dc); d.free(dsn); d.free(dwk); d.free(dwkg); d.free(dfeat);
    d.free(dfeats); d.free(dknw); d.free(dknb); d.free(dape); d.free(dkey);
    d.free(dqidx); d.free(dwv); d.free(dkeys); d.free(dscores);
    d.free(dsc2); d.free(dsel); d.free(dsel2);
}

TEST_CASE("LingFlash resident projection accumulates base then residual",
          "[ling-flash-kernels]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    lsxcommon::lsx_nvfp4::LsxFastMathScope fm(lsxcommon::FastMathMode::kOff);
    const int K = 64, N = 32;
    std::vector<uint16_t> raw(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < raw.size(); ++i) {
        const float v = 0.05f * std::sin(0.3f * static_cast<float>(i)) +
                        0.02f * std::cos(0.11f * static_cast<float>(i));
        raw[i] = synthtest::FloatToBf16(v);
    }
    const std::vector<int64_t> shape = {N, K};
    std::vector<uint8_t> bp, bs, rp, rs;
    float bgs = 1.0f, rgs = 1.0f;
    REQUIRE(lsxcommon::gpu::quantize_tensor_gpu(
        reinterpret_cast<const uint8_t *>(raw.data()),
        static_cast<int64_t>(raw.size()), "BF16", nullptr, shape, {}, bp, bs,
        bgs));
    REQUIRE(lsxcommon::gpu::quantize_residual_tensor_gpu(
        reinterpret_cast<const uint8_t *>(raw.data()),
        static_cast<int64_t>(raw.size()), "BF16", shape, bp, bs, bgs, rp, rs,
        rgs));
    REQUIRE(bgs != 1.0f);
    REQUIRE(rgs != 1.0f);

    std::vector<__half> x(K);
    for (int i = 0; i < K; ++i)
        x[static_cast<size_t>(i)] =
            __float2half(0.1f * std::sin(0.2f * static_cast<float>(i)));
    Dev d;
    auto *dx = d.alloc(x);
    auto *dy = d.alloc<__half>(N);
    auto *dyb = d.alloc<__half>(N);
    auto *dbp = d.alloc(bp);
    auto *dbs = d.alloc(bs);
    auto *drp = d.alloc(rp);
    auto *drs = d.alloc(rs);
    lsxcommon::lsx_nvfp4::LsxNvfp4Weight base{dbp, dbs, bgs, N, K,
                                              static_cast<int64_t>(bp.size()),
                                              static_cast<int64_t>(bs.size())};
    lsxcommon::lsx_nvfp4::LsxNvfp4Weight res{drp, drs, rgs, N, K,
                                             static_cast<int64_t>(rp.size()),
                                             static_cast<int64_t>(rs.size())};
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    REQUIRE(RunLingFlashDenseProjection(stream, dx, base, res, dy, K, N) ==
            cudaSuccess);
    const lsxcommon::lsx_nvfp4::LsxNvfp4Weight no_res;
    REQUIRE(RunLingFlashDenseProjection(stream, dx, base, no_res, dyb, K, N) ==
            cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    auto got = F(d.get(dy, N));
    auto gotb = F(d.get(dyb, N));
    auto decode = [](const std::vector<uint8_t> &packed,
                     const std::vector<uint8_t> &scales, float gs, size_t i) {
        const int nib = (packed[i / 2] >> ((i & 1u) * 4)) & 0xF;
        // E2M1 table {0,.5,1,1.5,2,3,4,6} with sign bit 3.
        static const float mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        const float v = mag[nib & 7] * (nib & 8 ? -1.0f : 1.0f);
        const uint8_t sc = scales[i / 16];
        const float s = lsxcommon::nvfp4::E4m3ToFloat(sc);
        return v * s * gs;
    };
    bool any_residual_effect = false;
    for (int n = 0; n < N; ++n) {
        float base_dot = 0, res_dot = 0;
        for (int k = 0; k < K; ++k) {
            const size_t idx = static_cast<size_t>(n) * K + k;
            const float xv = __half2float(x[static_cast<size_t>(k)]);
            base_dot += xv * decode(bp, bs, bgs, idx);
            res_dot += xv * decode(rp, rs, rgs, idx);
        }
        const float base_rounded = __half2float(__float2half(base_dot));
        const float expected = __half2float(__float2half(base_rounded + res_dot));
        CHECK(got[static_cast<size_t>(n)] == Catch::Approx(expected).margin(2e-3));
        CHECK(gotb[static_cast<size_t>(n)] ==
              Catch::Approx(base_rounded).margin(2e-3));
        if (std::fabs(got[static_cast<size_t>(n)] -
                      gotb[static_cast<size_t>(n)]) > 1e-4f)
            any_residual_effect = true;
    }
    CHECK(any_residual_effect);
    cudaStreamDestroy(stream);
    d.free(dx); d.free(dy); d.free(dyb); d.free(dbp); d.free(dbs);
    d.free(drp); d.free(drs);
}
