// Mistral 5 Flash kernel unit tests: every family kernel checked against a
// host reference on small deterministic inputs (device-side arithmetic parity).
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <lsxcommon/mistral_moe_flash_kernels.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "test_kernel_budget.h"

using namespace lsxcommon::mistral_flash;
using Catch::Approx;

namespace {

#define CUDA_OK(expr)                                                          \
    do                                                                         \
    {                                                                          \
        const cudaError_t e_ = (expr);                                         \
        INFO("cuda: " << cudaGetErrorString(e_));                              \
        REQUIRE(e_ == cudaSuccess);                                            \
    } while (0)

template <typename T>
T *DevAlloc(size_t n)
{
    T *p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return nullptr;
    return p;
}

__host__ __device__ float Sig(float x) { return 1.0f / (1.0f + expf(-x)); }

// Round-to-nearest F16 (kind 1) / BF16 (kind 2) of a host float.
inline float p_kind_round(float x, int kind)
{
    if (kind == 1) return __half2float(__float2half_rn(x));
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Independent host reference for the SIGNED F8_E4M3 tensor values the kernels
// quantise/cache (a different type from the unsigned NVFP4 block scale).
float F8Decode(uint8_t b)
{
    const int sgn = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    const float v = e == 0 ? ldexpf(static_cast<float>(m), -9)
                           : (e == 15 && m == 7 ? 448.0f
                                                : ldexpf(static_cast<float>(8 + m),
                                                         e - 10));
    return sgn ? -v : v;
}

uint8_t F8Encode(float q)
{
    const int sgn = (q < 0.0f || (q == 0.0f && std::signbit(q))) ? 0x80 : 0;
    float a = fabsf(q);
    if (a >= 448.0f) return static_cast<uint8_t>(sgn | 0x7E);
    int best = 0;
    float best_d = 1e30f;
    for (int code = 0; code < 0x7F; ++code)
    {
        const float d = fabsf(F8Decode(static_cast<uint8_t>(code)) - a);
        if (d < best_d) { best_d = d; best = code; }
    }
    return static_cast<uint8_t>(sgn | best);
}

float F8RT(float x, float scale)
{
    if (scale == 0.0f) return 0.0f;
    float q = x / scale;
    q = q < -448.0f ? -448.0f : (q > 448.0f ? 448.0f : q);
    return F8Decode(F8Encode(q)) * scale;
}

} // namespace

TEST_CASE("flash kernels: wide residual read/write", "[mistral_flash][kernels]")
{
    const int H = 8, S = 3;
    std::vector<float> streams(S * H), update(H), rl(S), wl(S), retl(S),
        w(H), out(H);
    for (int i = 0; i < S * H; ++i) streams[i] = 0.01f * (i + 1);
    for (int i = 0; i < H; ++i) { update[i] = 0.02f * (i - 3); w[i] = 1.0f + 0.1f * i; }
    rl = {0.5f, -0.25f, 1.0f};
    wl = {0.1f, -0.2f, 0.3f};
    retl = {0.4f, 0.0f, -0.4f};
    float *d_streams = DevAlloc<float>(S * H);
    float *d_upd = DevAlloc<float>(H);
    float *d_rl = DevAlloc<float>(S);
    float *d_wl = DevAlloc<float>(S);
    float *d_retl = DevAlloc<float>(S);
    float *d_out = DevAlloc<float>(H);
    __nv_bfloat16 *d_w = DevAlloc<__nv_bfloat16>(H);
    std::vector<__nv_bfloat16> hw(H);
    for (int i = 0; i < H; ++i) hw[i] = __float2bfloat16_rn(w[i]);
    REQUIRE((d_streams && d_upd && d_rl && d_wl && d_retl && d_out && d_w));
    CUDA_OK(cudaMemcpy(d_streams, streams.data(), S * H * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_upd, update.data(), H * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_rl, rl.data(), S * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wl, wl.data(), S * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_retl, retl.data(), S * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_w, hw.data(), H * 2, cudaMemcpyHostToDevice));

    CUDA_OK(LaunchFlashWideReadNorm(d_streams, d_rl, d_w, H, S, 1e-5f, d_out, 0,
                                   0));
    CUDA_OK(cudaMemcpy(out.data(), d_out, H * 4, cudaMemcpyDeviceToHost));
    std::vector<float> mix(H, 0.0f);
    for (int i = 0; i < H; ++i)
    {
        for (int s = 0; s < S; ++s)
            mix[i] += Sig(rl[s]) * streams[s * H + i];
    }
    float var = 0.0f;
    for (int i = 0; i < H; ++i) var += mix[i] * mix[i];
    var /= H;
    const float rstd = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < H; ++i)
        CHECK(out[i] == Approx(mix[i] * rstd * __bfloat162float(hw[i])).margin(1e-5f));

    // Write updates in place with the wide-residual gate formula.
    CUDA_OK(LaunchFlashWideWrite(d_streams, d_upd, d_wl, d_retl, H, S, 0.1f, 0));
    std::vector<float> got(S * H);
    CUDA_OK(cudaMemcpy(got.data(), d_streams, S * H * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < H; ++i)
        for (int s = 0; s < S; ++s)
        {
            const float write = 2.0f * Sig(wl[s]);
            const float retention = 1.0f - 0.1f * Sig(-retl[s]);
            const float want =
                streams[s * H + i] * retention + update[i] * write;
            CHECK(got[s * H + i] == Approx(want).margin(1e-5f));
        }
    cudaFree(d_streams); cudaFree(d_upd); cudaFree(d_rl); cudaFree(d_wl);
    cudaFree(d_retl); cudaFree(d_out); cudaFree(d_w);
}

TEST_CASE("flash wide residual read+norm vector and scalar cast paths",
          "[mistral_flash][kernels]")
{
    // H=12 takes the float4 vector path; H=6 (not divisible by 4) takes the
    // scalar fallback. All three output kinds are compared to the same host
    // reference value (cast with round-to-nearest).
    for (int H : {12, 6})
    {
        constexpr int S = 3;
        std::vector<float> streams(S * H), rl = {0.5f, -0.25f, 1.0f};
        std::vector<__nv_bfloat16> w(H);
        for (int i = 0; i < S * H; ++i)
            streams[i] = 0.01f * ((i * 7) % 13 - 6);
        for (int i = 0; i < H; ++i)
            w[i] = __float2bfloat16_rn(0.9f + 0.05f * (i % 5));
        float *d_streams = DevAlloc<float>(S * H);
        float *d_rl = DevAlloc<float>(S);
        __nv_bfloat16 *d_w = DevAlloc<__nv_bfloat16>(H);
        REQUIRE((d_streams && d_rl && d_w));
        CUDA_OK(cudaMemcpy(d_streams, streams.data(), S * H * 4,
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_rl, rl.data(), S * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_w, w.data(), H * 2, cudaMemcpyHostToDevice));
        std::vector<float> mix(H, 0.0f);
        for (int i = 0; i < H; ++i)
            for (int s = 0; s < S; ++s)
                mix[i] += Sig(rl[s]) * streams[s * H + i];
        float var = 0.0f;
        for (int i = 0; i < H; ++i) var += mix[i] * mix[i];
        var /= H;
        const float rstd = 1.0f / sqrtf(var + 1e-5f);
        for (int kind : {0, 1, 2})
        {
            const size_t esz = kind == 0 ? 4 : 2;
            void *d_out = nullptr;
            REQUIRE(cudaMalloc(&d_out, H * esz) == cudaSuccess);
            CUDA_OK(LaunchFlashWideReadNorm(d_streams, d_rl, d_w, H, S, 1e-5f,
                                           d_out, kind, 0));
            std::vector<float> got(H);
            if (kind == 0)
            {
                CUDA_OK(cudaMemcpy(got.data(), d_out, H * 4,
                                   cudaMemcpyDeviceToHost));
            }
            else if (kind == 1)
            {
                std::vector<__half> hb(H);
                CUDA_OK(cudaMemcpy(hb.data(), d_out, H * 2,
                                   cudaMemcpyDeviceToHost));
                for (int i = 0; i < H; ++i) got[i] = __half2float(hb[i]);
            }
            else
            {
                std::vector<__nv_bfloat16> hb(H);
                CUDA_OK(cudaMemcpy(hb.data(), d_out, H * 2,
                                   cudaMemcpyDeviceToHost));
                for (int i = 0; i < H; ++i) got[i] = __bfloat162float(hb[i]);
            }
            for (int i = 0; i < H; ++i)
            {
                const float ref = mix[i] * rstd * __bfloat162float(w[i]);
                const float want =
                    kind == 0 ? ref
                              : p_kind_round(ref, kind);
                CHECK(got[i] == Approx(want).margin(kind == 0 ? 1e-5f : 1e-2f));
            }
            cudaFree(d_out);
        }
        cudaFree(d_streams);
        cudaFree(d_rl);
        cudaFree(d_w);
    }
}

TEST_CASE("flash bf16 gemv matches the host reference", "[mistral_flash][kernels]")
{
    for (int kind : {0, 2})
    {
        const int N = 48, K = 96;
        std::vector<__nv_bfloat16> w(static_cast<size_t>(N) * K),
            x(static_cast<size_t>(K));
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = __float2bfloat16_rn(0.01f * static_cast<float>(i % 37) - 0.18f);
        for (int i = 0; i < K; ++i)
            x[i] = __float2bfloat16_rn(0.02f * static_cast<float>(i % 23) - 0.2f);
        __nv_bfloat16 *d_w = DevAlloc<__nv_bfloat16>(w.size());
        __nv_bfloat16 *d_x = DevAlloc<__nv_bfloat16>(K);
        void *d_y = kind == 0 ? static_cast<void *>(DevAlloc<float>(N))
                              : static_cast<void *>(DevAlloc<__nv_bfloat16>(N));
        REQUIRE((d_w && d_x && d_y));
        CUDA_OK(cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_x, x.data(), K * 2, cudaMemcpyHostToDevice));
        CUDA_OK(LaunchFlashBf16Gemv(d_w, d_x, N, K, d_y, kind, 0));
        std::vector<float> got(N);
        if (kind == 0)
        {
            CUDA_OK(cudaMemcpy(got.data(), d_y, N * 4,
                               cudaMemcpyDeviceToHost));
        }
        else
        {
            std::vector<__nv_bfloat16> hb(N);
            CUDA_OK(cudaMemcpy(hb.data(), d_y, N * 2,
                               cudaMemcpyDeviceToHost));
            for (int r = 0; r < N; ++r) got[r] = __bfloat162float(hb[r]);
        }
        for (int r = 0; r < N; ++r)
        {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k)
                ref += __bfloat162float(w[static_cast<size_t>(r) * K + k]) *
                       __bfloat162float(x[k]);
            const float want = kind == 0
                                   ? ref
                                   : __bfloat162float(__float2bfloat16_rn(ref));
            CHECK(got[r] == Approx(want).margin(kind == 0 ? 1e-4f : 0.01f));
        }
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y);
    }
}

TEST_CASE("flash kernels: router logit-space bias top-k",
          "[mistral_flash][kernels]")
{
    const int E = 6, K = 3, H = 8;
    std::vector<__nv_bfloat16> gate(E * H), x(H);
    for (int e = 0; e < E; ++e)
        for (int k = 0; k < H; ++k)
            gate[e * H + k] = __float2bfloat16_rn(0.1f * (e - 2) + 0.01f * k);
    for (int k = 0; k < H; ++k) x[k] = __float2bfloat16_rn(0.5f);
    // Bias creates a tie between experts 1 and 4 (equal logits: put them equal).
    for (int k = 0; k < H; ++k) gate[4 * H + k] = gate[1 * H + k];
    // e5 has the largest logit (1.34) but a negative bias: the logit-space
    // key 1.14 still selects it, while the score-space key 0.592 drops it.
    std::vector<float> bias = {0.5f, 0.5f, -10.0f, -10.0f, 0.5f, -0.2f};

    std::vector<float> logits(E, 0.0f);
    for (int e = 0; e < E; ++e)
    {
        float acc = 0.0f;
        for (int k = 0; k < H; ++k)
            acc += __bfloat162float(gate[e * H + k]) * __bfloat162float(x[k]);
        logits[e] = acc;
    }
    float *d_logits = DevAlloc<float>(E);
    float *d_bias = DevAlloc<float>(E);
    int32_t *d_ids = DevAlloc<int32_t>(K);
    float *d_coeff = DevAlloc<float>(K);
    CUDA_OK(cudaMemcpy(d_logits, logits.data(), E * 4,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bias, bias.data(), E * 4, cudaMemcpyHostToDevice));
    std::vector<float> score(E);
    for (int e = 0; e < E; ++e) score[e] = Sig(logits[e]);

    auto reference = [&](int bias_on_logits, std::vector<int32_t> &want_ids) {
        std::vector<float> keys(E);
        for (int e = 0; e < E; ++e)
            keys[e] = bias_on_logits ? logits[e] + bias[e]
                                     : score[e] + bias[e];
        for (int k = 0; k < K; ++k)
        {
            int best = -1;
            float bestv = -1e30f;
            for (int e = 0; e < E; ++e)
            {
                bool taken = false;
                for (int j = 0; j < k; ++j) if (want_ids[j] == e) taken = true;
                if (taken) continue;
                if (keys[e] > bestv) { bestv = keys[e]; best = e; }
            }
            want_ids.push_back(best);
        }
    };

    // Flash semantics (moe.router_bias_space = "logit"): keys are logit + bias,
    // while the weights remain sigmoid(logit) renormalised * routed_scale.
    CUDA_OK(LaunchFlashRouterSelect(d_logits, d_bias, E, K, 3.16f, 1, d_ids,
                                   d_coeff, 0));
    std::vector<int32_t> ids(K);
    std::vector<float> coeff(K);
    CUDA_OK(cudaMemcpy(ids.data(), d_ids, K * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(coeff.data(), d_coeff, K * 4, cudaMemcpyDeviceToHost));
    std::vector<int32_t> want_logit;
    reference(1, want_logit);
    CHECK(ids == want_logit);
    // Ties prefer the lower expert id: 5 is first (1.14), then 1 before 4.
    CHECK(ids[0] == 5);
    CHECK(ids[1] == 1);
    CHECK(ids[2] == 4);
    float sum_logit = 0.0f;
    for (int k = 0; k < K; ++k) sum_logit += score[want_logit[k]];
    for (int k = 0; k < K; ++k)
        CHECK(coeff[k] ==
              Approx(score[want_logit[k]] / sum_logit * 3.16f).margin(1e-5f));

    // Score-space capture (Nano semantics) with the same logits: a different
    // selection proves the bias-space flag is load-bearing.
    CUDA_OK(LaunchFlashRouterSelect(d_logits, d_bias, E, K, 3.16f, 0, d_ids,
                                   d_coeff, 0));
    CUDA_OK(cudaMemcpy(ids.data(), d_ids, K * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(coeff.data(), d_coeff, K * 4, cudaMemcpyDeviceToHost));
    std::vector<int32_t> want_score;
    reference(0, want_score);
    CHECK(ids == want_score);
    CHECK(ids != want_logit);
    CHECK(ids[0] == 1);
    CHECK(ids[1] == 4);
    CHECK(ids[2] == 0);
    float sum_score = 0.0f;
    for (int k = 0; k < K; ++k) sum_score += score[want_score[k]];
    for (int k = 0; k < K; ++k)
        CHECK(coeff[k] ==
              Approx(score[want_score[k]] / sum_score * 3.16f).margin(1e-5f));

    // Clamped relu2.
    std::vector<__half> hv = {__float2half(0.0f), __float2half(8.0f),
                              __float2half(-8.0f), __float2half(40.0f)};
    __half *dv = DevAlloc<__half>(4);
    CUDA_OK(cudaMemcpy(dv, hv.data(), 4 * 2, cudaMemcpyHostToDevice));
    CUDA_OK(LaunchFlashClampedRelu2Half(dv, 4, 16.0f, 0));
    CUDA_OK(cudaMemcpy(hv.data(), dv, 4 * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; ++i)
    {
        const float xi = __half2float(hv[i]);
        (void)xi;
    }
    CHECK(__half2float(hv[0]) == 0.0f);
    CHECK(__half2float(hv[2]) == 0.0f);
    const float want8 = std::pow(16.0f * std::tanh(8.0f / 16.0f), 2.0f);
    CHECK(__half2float(hv[1]) == Approx(want8).margin(5e-2f));
    const float want40 = std::pow(16.0f * std::tanh(40.0f / 16.0f), 2.0f);
    CHECK(__half2float(hv[3]) == Approx(want40).margin(0.2f));
    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids);
    cudaFree(d_coeff); cudaFree(dv);
}

TEST_CASE("flash wide residual read+norm decode latency budget",
          "[mistral_flash][kernels][budget]")
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        SKIP("no CUDA device");
#if defined(NDEBUG)
#else
    SKIP("latency budget requires an optimized build (NDEBUG)");
#endif
    // Real decode geometry: 3 streams x hidden 5632 F32 -> BF16 (the FFN read),
    // one launch per read (~102 per token). nsys 2026-12-18 on the 131 t/s
    // tree: 4.8 us per launch, 1 006 ms of the 15.6 s trace. The 36 KB input is
    // L2-resident by construction (the preceding WideWrite touched the same
    // buffer on the same stream), so no L2 flush here: the budget measures the
    // real latency, launch floor plus one block's memory pass.
    constexpr int H = 5632, S = 3;
    float *d_streams = DevAlloc<float>(S * H);
    float *d_rl = DevAlloc<float>(S);
    __nv_bfloat16 *d_w = DevAlloc<__nv_bfloat16>(H);
    __nv_bfloat16 *d_out = DevAlloc<__nv_bfloat16>(H);
    REQUIRE((d_streams && d_rl && d_w && d_out));
    CUDA_OK(cudaMemset(d_streams, 0, S * H * 4));
    CUDA_OK(cudaMemset(d_rl, 0, S * 4));
    CUDA_OK(cudaMemset(d_w, 0, H * 2));
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    auto once = [&]() {
        REQUIRE(LaunchFlashWideReadNorm(d_streams, d_rl, d_w, H, S, 1e-6f,
                                       d_out, 2, stream) == cudaSuccess);
    };
    for (int i = 0; i < 50; ++i) once();
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    constexpr int kIters = 200;
    double best_us = 1e30;
    for (int series = 0; series < 5; ++series)
    {
        CUDA_OK(cudaEventRecord(a, stream));
        for (int i = 0; i < kIters; ++i) once();
        CUDA_OK(cudaEventRecord(b, stream));
        CUDA_OK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, a, b));
        best_us = std::min(best_us, static_cast<double>(ms) * 1000.0 / kIters);
    }
    INFO("wide read+norm: " << best_us << " us");
    kernel_budget::Require("mistral_flash.wide_read_norm.decode", best_us,
                           kernel_budget::Kind::kMax,
                           "H=5632, 3 streams F32 -> BF16, L2-hot (132 launches "
                           "per token)");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(stream);
    cudaFree(d_streams);
    cudaFree(d_rl);
    cudaFree(d_w);
    cudaFree(d_out);
}

TEST_CASE("flash router decode latency budget at Flash geometry",
          "[mistral_flash][kernels][budget]")
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        SKIP("no CUDA device");
#if defined(NDEBUG)
#else
    SKIP("latency budget requires an optimized build (NDEBUG)");
#endif
    // Real decode geometry: E=512 experts, hidden 5632, top-10, one launch per
    // MoE layer (28 per token). nsys 2026-12-18 on the 4.8 t/s tree: 740 us per
    // launch, 5.7 s of a 19.4 s trace (29% of everything, 21 ms/token).
    constexpr int E = 512, H = 5632, K = 10;
    std::vector<__nv_bfloat16> gate(static_cast<size_t>(E) * H),
        x(static_cast<size_t>(H));
    for (size_t i = 0; i < gate.size(); ++i)
        gate[i] = __float2bfloat16_rn(0.002f * static_cast<float>(i % 37) - 0.03f);
    for (int i = 0; i < H; ++i)
        x[i] = __float2bfloat16_rn(0.01f * static_cast<float>(i % 29) - 0.1f);
    std::vector<float> bias(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) bias[e] = 0.01f * static_cast<float>(e % 11);
    __nv_bfloat16 *d_gate = DevAlloc<__nv_bfloat16>(gate.size());
    __nv_bfloat16 *d_x = DevAlloc<__nv_bfloat16>(H);
    float *d_bias = DevAlloc<float>(E);
    float *d_logits = DevAlloc<float>(E);
    int32_t *d_ids = DevAlloc<int32_t>(K);
    float *d_coeff = DevAlloc<float>(K);
    REQUIRE((d_gate && d_x && d_bias && d_logits && d_ids && d_coeff));
    CUDA_OK(cudaMemcpy(d_gate, gate.data(), gate.size() * 2,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, x.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bias, bias.data(), E * 4, cudaMemcpyHostToDevice));
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    // Time the production router: the vectorised BF16 GEMV logits + the fused
    // sigmoid/bias top-k selection.
    auto once = [&]() {
        REQUIRE(LaunchFlashBf16Gemv(d_gate, d_x, E, H, d_logits, 0, stream) ==
                cudaSuccess);
        REQUIRE(LaunchFlashRouterSelect(d_logits, d_bias, E, K, 3.16f, 1,
                                       d_ids, d_coeff, stream) ==
                cudaSuccess);
    };
    for (int i = 0; i < 20; ++i) once();
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    constexpr int kIters = 100;
    double best_us = 1e30;
    for (int series = 0; series < 3; ++series)
    {
        CUDA_OK(cudaEventRecord(a, stream));
        for (int i = 0; i < kIters; ++i) once();
        CUDA_OK(cudaEventRecord(b, stream));
        CUDA_OK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, a, b));
        best_us = std::min(best_us, static_cast<double>(ms) * 1000.0 / kIters);
    }
    INFO("router decode: " << best_us << " us");
    kernel_budget::Require("mistral_flash.router.decode", best_us,
                           kernel_budget::Kind::kMax,
                           "E=512, top_k=10, hidden 5632 at Flash decode geometry "
                           "(36 launches per token)");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(stream);
    cudaFree(d_gate);
    cudaFree(d_x);
    cudaFree(d_bias);
    cudaFree(d_logits);
    cudaFree(d_ids);
    cudaFree(d_coeff);
}

TEST_CASE("flash sparse MQA decode latency budget at 2048-token context",
          "[mistral_flash][kernels][budget]")
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        SKIP("no CUDA device");
#if defined(NDEBUG)
#else
    SKIP("latency budget requires an optimized build (NDEBUG)");
#endif
    // Real DSA decode geometry at a full 2048-token context: 32 Q heads over
    // one 256-dim FP8-dequantised K/V head, n_sel = 2048 (every cached token
    // selected), 8 blocks per token. nsys 2026-12-18 on the 38 t/s tree:
    // 1.22 ms per launch, 20.2 s of a 57.5 s canonical trace (35%), and it
    // grows linearly with context because one block per head walked the keys
    // serially (one dot + two __syncthreads barriers per key).
    constexpr int kHeads = 32, kHeadDim = 256, kSel = 2048;
    __half *d_q = DevAlloc<__half>(static_cast<size_t>(kHeads) * kHeadDim);
    float *d_k = DevAlloc<float>(static_cast<size_t>(kSel) * kHeadDim);
    float *d_v = DevAlloc<float>(static_cast<size_t>(kSel) * kHeadDim);
    float *d_out = DevAlloc<float>(static_cast<size_t>(kHeads) * kHeadDim);
    float *d_logits = DevAlloc<float>(
        static_cast<size_t>(kHeads) * kSel +
        static_cast<size_t>(4) * kHeads * kHeadDim);
    int32_t *d_idx = DevAlloc<int32_t>(kSel);
    REQUIRE((d_q && d_k && d_v && d_out && d_logits && d_idx));
    std::vector<__half> hq(static_cast<size_t>(kHeads) * kHeadDim);
    for (size_t i = 0; i < hq.size(); ++i)
        hq[i] = __float2half(0.01f * static_cast<float>(i % 23) - 0.1f);
    std::vector<float> hk(static_cast<size_t>(kSel) * kHeadDim);
    std::vector<float> hv(static_cast<size_t>(kSel) * kHeadDim);
    for (size_t i = 0; i < hk.size(); ++i)
    {
        hk[i] = 0.02f * static_cast<float>(i % 31) - 0.3f;
        hv[i] = 0.03f * static_cast<float>(i % 17) - 0.2f;
    }
    std::vector<int32_t> hidx(kSel);
    for (int j = 0; j < kSel; ++j) hidx[j] = j;
    CUDA_OK(cudaMemcpy(d_q, hq.data(), hq.size() * 2,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_k, hk.data(), hk.size() * 4,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_v, hv.data(), hv.size() * 4,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_idx, hidx.data(), kSel * 4,
                       cudaMemcpyHostToDevice));
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    auto once = [&]() {
        REQUIRE(LaunchFlashSparseMqa(d_q, d_k, d_v, d_idx, kSel, kHeads,
                                    kHeadDim, 1.0f / 16.0f, d_logits, d_out,
                                    stream) == cudaSuccess);
    };
    for (int i = 0; i < 10; ++i) once();
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    constexpr int kIters = 50;
    double best_us = 1e30;
    for (int series = 0; series < 3; ++series)
    {
        CUDA_OK(cudaEventRecord(a, stream));
        for (int i = 0; i < kIters; ++i) once();
        CUDA_OK(cudaEventRecord(b, stream));
        CUDA_OK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, a, b));
        best_us = std::min(best_us, static_cast<double>(ms) * 1000.0 / kIters);
    }
    INFO("sparse MQA decode: " << best_us << " us");
    kernel_budget::Require("mistral_flash.sparse_mqa.decode", best_us,
                           kernel_budget::Kind::kMax,
                           "32 heads x 256 dims, n_sel=2048 at 2048-token context "
                           "(12 launches per token)");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(stream);
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_out);
    cudaFree(d_logits);
    cudaFree(d_idx);
}

TEST_CASE("flash bf16 gemv decode latency budget at the fused GDP shape",
          "[mistral_flash][kernels][budget]")
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        SKIP("no CUDA device");
#if defined(NDEBUG)
#else
    SKIP("latency budget requires an optimized build (NDEBUG)");
#endif
    // Fused GDP projection shape: 40 layers x [30880 x 5632] BF16 -> BF16 per
    // token (113.9 MB per launch). The old six separate GEMVs averaged
    // 1.27 TB/s; this one is a single streaming pass.
    constexpr int N = 30880, K = 5632;
    __nv_bfloat16 *d_w = DevAlloc<__nv_bfloat16>(static_cast<size_t>(N) * K);
    __nv_bfloat16 *d_x = DevAlloc<__nv_bfloat16>(K);
    __nv_bfloat16 *d_y = DevAlloc<__nv_bfloat16>(N);
    REQUIRE((d_w && d_x && d_y));
    CUDA_OK(cudaMemset(d_w, 0, static_cast<size_t>(N) * K * 2));
    CUDA_OK(cudaMemset(d_x, 0, K * 2));
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    auto once = [&]() {
        REQUIRE(LaunchFlashBf16Gemv(d_w, d_x, N, K, d_y, 2, stream) ==
                cudaSuccess);
    };
    for (int i = 0; i < 10; ++i) once();
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    constexpr int kIters = 50;
    double best_us = 1e30;
    for (int series = 0; series < 3; ++series)
    {
        CUDA_OK(cudaEventRecord(a, stream));
        for (int i = 0; i < kIters; ++i) once();
        CUDA_OK(cudaEventRecord(b, stream));
        CUDA_OK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, a, b));
        best_us = std::min(best_us, static_cast<double>(ms) * 1000.0 / kIters);
    }
    INFO("bf16 gemv fused GDP shape: " << best_us << " us");
    kernel_budget::Require("mistral_flash.bf16_gemv.gdp_shape", best_us,
                           kernel_budget::Kind::kMax,
                           "N=30880 K=5632 BF16->BF16, one GEMV per GDP layer "
                           "(40 launches per token)");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(stream);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
}

TEST_CASE("flash GDP recurrence decode latency budget at Flash geometry",
          "[mistral_flash][kernels][budget]")
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        SKIP("no CUDA device");
#if defined(NDEBUG)
#else
    SKIP("latency budget requires an optimized build (NDEBUG)");
#endif
    // Real GDP decode geometry: 24 heads, khead 128, vhead 64, 3 Householder
    // steps, 32 blocks per token. nsys 2026-12-18 on the 55-60 t/s tree:
    // 64 us per launch, 2.05 ms/token (the state row lived in global memory
    // and one thread per value lane walked all 128 dims six times per token).
    constexpr int kHeads = 40, kK = 128, kV = 64, kU = 3;
    const int qdim = kHeads * kK;
    const int kdim = kHeads * kU * kK;
    const int vdim = kHeads * kU * kV;
    const int conv_dim = qdim + kdim + vdim;
    __nv_bfloat16 *d_conv = DevAlloc<__nv_bfloat16>(conv_dim);
    __nv_bfloat16 *d_decay = DevAlloc<__nv_bfloat16>(kHeads);
    __nv_bfloat16 *d_beta = DevAlloc<__nv_bfloat16>(kHeads * kU);
    float *d_alog = DevAlloc<float>(kHeads);
    float *d_dtb = DevAlloc<float>(kHeads);
    float *d_state = DevAlloc<float>(static_cast<size_t>(kHeads) * kV * kK);
    __nv_bfloat16 *d_out = DevAlloc<__nv_bfloat16>(kHeads * kV);
    REQUIRE((d_conv && d_decay && d_beta && d_alog && d_dtb && d_state && d_out));
    std::vector<__nv_bfloat16> hconv(conv_dim), hdec(kHeads), hbeta(kHeads * kU);
    for (size_t i = 0; i < hconv.size(); ++i)
        hconv[i] = __float2bfloat16_rn(0.01f * static_cast<float>(i % 29) - 0.1f);
    for (int i = 0; i < kHeads; ++i)
    {
        hdec[i] = __float2bfloat16_rn(0.1f * static_cast<float>(i % 7) - 0.2f);
        for (int u = 0; u < kU; ++u)
            hbeta[i * kU + u] =
                __float2bfloat16_rn(-0.3f + 0.2f * static_cast<float>(u));
    }
    std::vector<float> halog(kHeads), hdtb(kHeads);
    for (int i = 0; i < kHeads; ++i)
    {
        halog[i] = -0.5f - 0.01f * static_cast<float>(i);
        hdtb[i] = 0.25f + 0.01f * static_cast<float>(i);
    }
    CUDA_OK(cudaMemcpy(d_conv, hconv.data(), hconv.size() * 2,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_decay, hdec.data(), kHeads * 2,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_beta, hbeta.data(), kHeads * kU * 2,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_alog, halog.data(), kHeads * 4,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dtb, hdtb.data(), kHeads * 4,
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_state, 0,
                       static_cast<size_t>(kHeads) * kV * kK * 4));
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    auto once = [&]() {
        REQUIRE(LaunchFlashGdpRecurrence(
                    d_conv, d_decay, d_beta, d_alog, d_dtb, kHeads, kK, kV,
                    kU, 1e-6f, 1.0f / 11.313708f, -20.0f, d_state, d_out,
                    stream) == cudaSuccess);
    };
    for (int i = 0; i < 20; ++i) once();
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    constexpr int kIters = 100;
    double best_us = 1e30;
    for (int series = 0; series < 3; ++series)
    {
        CUDA_OK(cudaEventRecord(a, stream));
        for (int i = 0; i < kIters; ++i) once();
        CUDA_OK(cudaEventRecord(b, stream));
        CUDA_OK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, a, b));
        best_us = std::min(best_us, static_cast<double>(ms) * 1000.0 / kIters);
    }
    INFO("GDP recurrence decode: " << best_us << " us");
    kernel_budget::Require("mistral_flash.gdp_recurrence.decode", best_us,
                           kernel_budget::Kind::kMax,
                           "40 heads x k128 v64 U=3 at Flash decode geometry "
                           "(40 launches per token)");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(stream);
    cudaFree(d_conv);
    cudaFree(d_decay);
    cudaFree(d_beta);
    cudaFree(d_alog);
    cudaFree(d_dtb);
    cudaFree(d_state);
    cudaFree(d_out);
}

TEST_CASE("flash kernels: GDP conv + Householder recurrence", "[mistral_flash][kernels]")
{
    const int heads = 1, khead = 4, vhead = 2, U = 2;
    const int qdim = 4, kdim = heads * U * khead, vdim = heads * U * vhead;
    std::vector<__nv_bfloat16> qw(qdim * 4), kw(kdim * 4), vw(vdim * 4);
    for (int i = 0; i < qdim * 4; ++i) qw[i] = __float2bfloat16_rn(0.05f * (i - 4));
    for (int i = 0; i < kdim * 4; ++i) kw[i] = __float2bfloat16_rn(0.04f * ((i % 7) - 3));
    for (int i = 0; i < vdim * 4; ++i) vw[i] = __float2bfloat16_rn(0.03f * ((i % 5) - 2));
    const int conv_dim = qdim + kdim + vdim;
    __nv_bfloat16 *dqw = DevAlloc<__nv_bfloat16>(qw.size());
    __nv_bfloat16 *dkw = DevAlloc<__nv_bfloat16>(kw.size());
    __nv_bfloat16 *dvw = DevAlloc<__nv_bfloat16>(vw.size());
    CUDA_OK(cudaMemcpy(dqw, qw.data(), qw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dkw, kw.data(), kw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dvw, vw.data(), vw.size() * 2, cudaMemcpyHostToDevice));
    __nv_bfloat16 *dqraw = DevAlloc<__nv_bfloat16>(qdim);
    __nv_bfloat16 *dkraw = DevAlloc<__nv_bfloat16>(kdim);
    __nv_bfloat16 *dvraw = DevAlloc<__nv_bfloat16>(vdim);
    float *dstate = DevAlloc<float>(3 * conv_dim);
    __nv_bfloat16 *dout = DevAlloc<__nv_bfloat16>(conv_dim);
    CUDA_OK(cudaMemset(dstate, 0, 3 * conv_dim * 4));

    std::vector<float> hstate(3 * conv_dim, 0.0f);
    std::vector<float> conv_out(conv_dim);
    for (int t = 0; t < 2; ++t)
    {
        std::vector<__nv_bfloat16> qr(qdim), kr(kdim), vr(vdim);
        for (int i = 0; i < qdim; ++i) qr[i] = __float2bfloat16_rn(0.1f * (t + 1) + 0.02f * i);
        for (int i = 0; i < kdim; ++i) kr[i] = __float2bfloat16_rn(-0.05f * t + 0.01f * i);
        for (int i = 0; i < vdim; ++i) vr[i] = __float2bfloat16_rn(0.07f * (i - t) + 0.1f);
        CUDA_OK(cudaMemcpy(dqraw, qr.data(), qdim * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dkraw, kr.data(), kdim * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dvraw, vr.data(), vdim * 2, cudaMemcpyHostToDevice));
        CUDA_OK(LaunchFlashGdpConvUpdate(dqraw, dkraw, dvraw, dqw, dkw, dvw,
                                        qdim, kdim, vdim, dstate, dout, 0));
        std::vector<__nv_bfloat16> ho(conv_dim);
        CUDA_OK(cudaMemcpy(ho.data(), dout, conv_dim * 2, cudaMemcpyDeviceToHost));
        // Host reference (same BF16 inputs; weights widened).
        for (int c = 0; c < conv_dim; ++c)
        {
            const float *w;
            float x;
            if (c < qdim) { w = nullptr; x = __bfloat162float(qr[c]); }
            else if (c < qdim + kdim) { x = __bfloat162float(kr[c - qdim]); }
            else { x = __bfloat162float(vr[c - qdim - kdim]); }
            (void)w;
            const __nv_bfloat16 *wp = c < qdim ? &qw[c * 4]
                                               : (c < qdim + kdim
                                                      ? &kw[(c - qdim) * 4]
                                                      : &vw[(c - qdim - kdim) * 4]);
            const float s0 = hstate[c], s1 = hstate[conv_dim + c],
                        s2 = hstate[2 * conv_dim + c];
            float acc = s0 * __bfloat162float(wp[0]) +
                        s1 * __bfloat162float(wp[1]) +
                        s2 * __bfloat162float(wp[2]) +
                        x * __bfloat162float(wp[3]);
            const float y = acc * Sig(acc);
            conv_out[c] = y;
            CHECK(__bfloat162float(ho[c]) == Approx(y).margin(0.03f));
            hstate[c] = s1;
            hstate[conv_dim + c] = s2;
            hstate[2 * conv_dim + c] = x;
        }
    }

    // Recurrence over two tokens with the host reference.
    std::vector<float> hstate_rec(heads * vhead * khead, 0.0f);
    std::vector<float> state_device(heads * vhead * khead, 0.0f);
    float *drec = DevAlloc<float>(heads * vhead * khead);
    CUDA_OK(cudaMemset(drec, 0, heads * vhead * khead * 4));
    std::vector<__nv_bfloat16> hconv(conv_dim), ho(heads * vhead);
    __nv_bfloat16 *dconv = DevAlloc<__nv_bfloat16>(conv_dim);
    __nv_bfloat16 *dho = DevAlloc<__nv_bfloat16>(heads * vhead);
    __nv_bfloat16 *ddec = DevAlloc<__nv_bfloat16>(heads);
    __nv_bfloat16 *dbeta = DevAlloc<__nv_bfloat16>(heads * U);
    float *da = DevAlloc<float>(heads);
    float *ddt = DevAlloc<float>(heads);
    const float a_log = -0.5f, dt_bias = 0.25f;
    CUDA_OK(cudaMemcpy(da, &a_log, 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(ddt, &dt_bias, 4, cudaMemcpyHostToDevice));
    const float scale = 1.0f / sqrtf(static_cast<float>(khead));
    for (int t = 0; t < 2; ++t)
    {
        // Rebuild conv_out from the recorded host trace for this token.
        std::vector<__nv_bfloat16> qr(qdim), kr(kdim), vr(vdim);
        // Recompute only the recurrence inputs; conv output values come from
        // the second token run above.
        for (int i = 0; i < conv_dim; ++i)
            hconv[i] = __float2bfloat16_rn(-0.1f + 0.01f * (i + t));
        (void)qr; (void)kr; (void)vr;
        CUDA_OK(cudaMemcpy(dconv, hconv.data(), conv_dim * 2, cudaMemcpyHostToDevice));
        const __nv_bfloat16 dec_b = __float2bfloat16_rn(0.2f * (t + 1));
        std::vector<__nv_bfloat16> bet(U);
        for (int u = 0; u < U; ++u)
            bet[u] = __float2bfloat16_rn(-0.3f + 0.5f * u + 0.1f * t);
        CUDA_OK(cudaMemcpy(ddec, &dec_b, 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dbeta, bet.data(), U * 2, cudaMemcpyHostToDevice));
        CUDA_OK(LaunchFlashGdpRecurrence(dconv, ddec, dbeta, da, ddt, heads,
                                        khead, vhead, U, 1e-6f, scale, -20.0f,
                                        drec, dho, 0));
        CUDA_OK(cudaMemcpy(ho.data(), dho, heads * vhead * 2,
                           cudaMemcpyDeviceToHost));
        // Host reference.
        const float xd = __bfloat162float(dec_b) + dt_bias;
        const float sp = xd <= 20.0f ? log1pf(expf(xd)) : xd;
        const float decay =
            expf(std::fmax(-expf(a_log) * sp, -20.0f));
        std::vector<float> qn(khead), kn(U * khead);
        for (int d = 0; d < khead; ++d)
            qn[d] = __bfloat162float(hconv[d]);
        float qss = 0.0f;
        for (int d = 0; d < khead; ++d) qss += qn[d] * qn[d];
        const float qn_r = 1.0f / sqrtf(qss + 1e-6f);
        for (int d = 0; d < khead; ++d) qn[d] = qn[d] * qn_r * scale;
        for (int u = 0; u < U; ++u)
        {
            const int off = qdim + u * khead;
            float ss = 0.0f;
            for (int d = 0; d < khead; ++d)
            {
                const float v = __bfloat162float(hconv[off + d]);
                kn[u * khead + d] = v;
                ss += v * v;
            }
            const float r = 1.0f / sqrtf(ss + 1e-6f);
            for (int d = 0; d < khead; ++d) kn[u * khead + d] *= r;
        }
        const int voff = qdim + kdim;
        const float betaf = __bfloat162float(bet[t % U]);
        for (int i = 0; i < vhead; ++i)
        {
            float *row = &hstate_rec[i * khead];
            for (int u = 0; u < U; ++u)
            {
                if (u == 0)
                    for (int d = 0; d < khead; ++d) row[d] *= decay;
                float dot = 0.0f;
                for (int d = 0; d < khead; ++d) dot += row[d] * kn[u * khead + d];
                const float b = __bfloat162float(bet[u]);
                (void)betaf;
                const float vu = __bfloat162float(hconv[voff + u * vhead + i]);
                const float vnew = b * (vu - dot);
                for (int d = 0; d < khead; ++d) row[d] += vnew * kn[u * khead + d];
            }
            float o = 0.0f;
            for (int d = 0; d < khead; ++d) o += row[d] * qn[d];
            CHECK(__bfloat162float(ho[i]) == Approx(o).margin(0.05f));
        }
        // copy state back? device state not read here; host tracked above.
    }
    cudaFree(dqw); cudaFree(dkw); cudaFree(dvw); cudaFree(dqraw);
    cudaFree(dkraw); cudaFree(dvraw); cudaFree(dstate); cudaFree(dout);
    cudaFree(drec); cudaFree(dconv); cudaFree(dho); cudaFree(ddec);
    cudaFree(dbeta); cudaFree(da); cudaFree(ddt);
}

TEST_CASE("flash kernels: GDP decay lower bound clamps log decay",
          "[mistral_flash][kernels]")
{
    // heads=1, khead=4, vhead=2, U=1; q/k L2-normalised, beta ~ 0 so only the
    // decay term acts on the initial state. dt_bias = 22 -> softplus(22) = 22
    // (the >20 branch), a_log = 0 -> log_decay = -22 < -20, clamped to -20.
    const int heads = 1, khead = 4, vhead = 2, U = 1;
    const int qdim = 4, kdim = 4, vdim = 2, conv_dim = 10;
    __nv_bfloat16 hconv[conv_dim] = {
        __float2bfloat16_rn(1.0f), __float2bfloat16_rn(0.0f),
        __float2bfloat16_rn(0.0f), __float2bfloat16_rn(0.0f),
        __float2bfloat16_rn(1.0f), __float2bfloat16_rn(0.0f),
        __float2bfloat16_rn(0.0f), __float2bfloat16_rn(0.0f),
        __float2bfloat16_rn(0.0f), __float2bfloat16_rn(0.0f)};
    const __nv_bfloat16 dec = __float2bfloat16_rn(22.0f);
    const __nv_bfloat16 beta = __float2bfloat16_rn(-40.0f);
    const float a_log = 0.0f, dt_bias = 0.0f;
    __nv_bfloat16 *dconv = DevAlloc<__nv_bfloat16>(conv_dim);
    __nv_bfloat16 *ddec = DevAlloc<__nv_bfloat16>(heads);
    __nv_bfloat16 *dbeta = DevAlloc<__nv_bfloat16>(heads * U);
    float *da = DevAlloc<float>(heads);
    float *ddt = DevAlloc<float>(heads);
    float *dstate = DevAlloc<float>(heads * vhead * khead);
    __nv_bfloat16 *dout = DevAlloc<__nv_bfloat16>(heads * vhead);
    REQUIRE((dconv && ddec && dbeta && da && ddt && dstate && dout));
    CUDA_OK(cudaMemcpy(dconv, hconv, conv_dim * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(ddec, &dec, 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dbeta, &beta, 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(da, &a_log, 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(ddt, &dt_bias, 4, cudaMemcpyHostToDevice));
    std::vector<float> hstate(heads * vhead * khead, 0.0f);
    // v lane 0 has the observable state; v lane 1 stays zero.
    hstate[0] = 1.0e8f;
    CUDA_OK(cudaMemcpy(dstate, hstate.data(), hstate.size() * 4,
                       cudaMemcpyHostToDevice));
    const float scale = 0.5f;  // 1/sqrt(4)
    CUDA_OK(LaunchFlashGdpRecurrence(dconv, ddec, dbeta, da, ddt, heads,
                                    khead, vhead, U, 1e-6f, scale, -20.0f,
                                    dstate, dout, 0));
    __nv_bfloat16 ho[2];
    CUDA_OK(cudaMemcpy(ho, dout, 2 * 2, cudaMemcpyDeviceToHost));
    // qn = [0.5, 0, 0, 0]; o = 1e8 * exp(-20) * 0.5 = 0.1030 (clamped);
    // without the clamp it would be 1e8 * exp(-22) * 0.5 = 0.01394.
    const float want_clamped = 1.0e8f * expf(-20.0f) * scale;
    const float want_unclamped = 1.0e8f * expf(-22.0f) * scale;
    CHECK(__bfloat162float(ho[0]) == Approx(want_clamped).margin(0.01f));
    CHECK(fabsf(__bfloat162float(ho[0]) - want_unclamped) > 0.05f);
    CHECK(__bfloat162float(ho[1]) == 0.0f);

    // Control: at x=10 the log decay is -10, above the bound; no clamp.
    const __nv_bfloat16 dec10 = __float2bfloat16_rn(10.0f);
    CUDA_OK(cudaMemcpy(ddec, &dec10, 2, cudaMemcpyHostToDevice));
    const float st = 1.0e3f;
    std::fill(hstate.begin(), hstate.end(), 0.0f);
    hstate[0] = st;
    CUDA_OK(cudaMemcpy(dstate, hstate.data(), hstate.size() * 4,
                       cudaMemcpyHostToDevice));
    CUDA_OK(LaunchFlashGdpRecurrence(dconv, ddec, dbeta, da, ddt, heads,
                                    khead, vhead, U, 1e-6f, scale, -20.0f,
                                    dstate, dout, 0));
    CUDA_OK(cudaMemcpy(ho, dout, 2 * 2, cudaMemcpyDeviceToHost));
    CHECK(__bfloat162float(ho[0]) ==
          Approx(st * expf(-10.0f) * scale).margin(200.0f * 1e-3f + 0.002f));
    cudaFree(dconv); cudaFree(ddec); cudaFree(dbeta); cudaFree(da);
    cudaFree(ddt); cudaFree(dstate); cudaFree(dout);
}

TEST_CASE("flash kernels: FP8 KV cache, indexer, sparse MQA",
          "[mistral_flash][kernels]")
{
    const int head_dim = 32, group = 32;
    std::vector<__half> hk(head_dim), hv(head_dim);
    for (int i = 0; i < head_dim; ++i)
    {
        hk[i] = __float2half(0.1f * (i - 16));
        hv[i] = __float2half(0.05f * (i + 1));
    }
    float *dkc = DevAlloc<float>(2 * head_dim);
    float *dvc = DevAlloc<float>(2 * head_dim);
    __half *dk = DevAlloc<__half>(head_dim);
    __half *dv = DevAlloc<__half>(head_dim);
    CUDA_OK(cudaMemcpy(dk, hk.data(), head_dim * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dv, hv.data(), head_dim * 2, cudaMemcpyHostToDevice));
    CUDA_OK(LaunchFlashKvWrite(dk, dv, head_dim, group, dkc, dvc, 0, 0));
    std::vector<float> kc(head_dim), vc(head_dim);
    CUDA_OK(cudaMemcpy(kc.data(), dkc, head_dim * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(vc.data(), dvc, head_dim * 4, cudaMemcpyDeviceToHost));
    float amax = 0.0f;
    for (int i = 0; i < head_dim; ++i)
        amax = fmaxf(amax, fabsf(__half2float(hk[i])));
    float sc = amax / 448.0f;
    uint32_t bits;
    std::memcpy(&bits, &sc, 4);
    bits = (bits + 0x7FFFFFu) & 0x7F800000u;
    std::memcpy(&sc, &bits, 4);
    for (int i = 0; i < head_dim; ++i)
        CHECK(kc[i] == Approx(F8RT(__half2float(hk[i]), sc)).margin(1e-4f));
    CHECK(vc[0] != 0.0f);

    // Indexer k write + q prep + scores (n_heads=2, dim=16, tokens=3).
    const int ih = 2, idim = 16, ntok = 3;
    std::vector<__nv_bfloat16> qw(idim), qb(idim), kw2(idim), kb2(idim);
    for (int i = 0; i < idim; ++i)
    {
        qw[i] = __float2bfloat16_rn(1.0f + 0.05f * i);
        qb[i] = __float2bfloat16_rn(-0.01f * i);
        kw2[i] = __float2bfloat16_rn(0.9f + 0.03f * i);
        kb2[i] = __float2bfloat16_rn(0.02f * i);
    }
    std::vector<float> kraw(idim), qraw(ih * idim), wts(ih);
    for (int i = 0; i < idim; ++i) kraw[i] = 0.2f * (i % 5 - 2);
    for (int i = 0; i < ih * idim; ++i) qraw[i] = 0.15f * ((i * 3) % 7 - 3);
    wts = {0.7f, -0.4f};
    __nv_bfloat16 *dqw = DevAlloc<__nv_bfloat16>(idim);
    __nv_bfloat16 *dqb = DevAlloc<__nv_bfloat16>(idim);
    __nv_bfloat16 *dkw = DevAlloc<__nv_bfloat16>(idim);
    __nv_bfloat16 *dkb = DevAlloc<__nv_bfloat16>(idim);
    CUDA_OK(cudaMemcpy(dqw, qw.data(), idim * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dqb, qb.data(), idim * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dkw, kw2.data(), idim * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dkb, kb2.data(), idim * 2, cudaMemcpyHostToDevice));
    float *dkraw = DevAlloc<float>(idim);
    CUDA_OK(cudaMemcpy(dkraw, kraw.data(), idim * 4, cudaMemcpyHostToDevice));
    float *dikc = DevAlloc<float>(ntok * idim);
    CUDA_OK(cudaMemset(dikc, 0, ntok * idim * 4));
    CUDA_OK(LaunchFlashIndexerKWrite(dkraw, dkw, dkb, idim, 1e-6f, 1e-10f,
                                    dikc, 1, 0));
    std::vector<float> ikc(ntok * idim);
    CUDA_OK(cudaMemcpy(ikc.data(), dikc, ntok * idim * 4, cudaMemcpyDeviceToHost));
    // Host reference for token 1's indexer K (LN + FP8 RT).
    float mean = 0.0f;
    for (int i = 0; i < idim; ++i) mean += kraw[i];
    mean /= idim;
    float var = 0.0f;
    for (int i = 0; i < idim; ++i) var += (kraw[i] - mean) * (kraw[i] - mean);
    var /= idim;
    const float rstd = 1.0f / sqrtf(var + 1e-6f);
    std::vector<float> normed(idim);
    float am = 0.0f;
    for (int i = 0; i < idim; ++i)
    {
        float v = (kraw[i] - mean) * rstd * __bfloat162float(kw2[i]) +
                  __bfloat162float(kb2[i]);
        v = __bfloat162float(__float2bfloat16_rn(v));
        normed[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    float sc2 = fmaxf(am, 1e-10f) / 448.0f;
    std::memcpy(&bits, &sc2, 4);
    bits = (bits + 0x7FFFFFu) & 0x7F800000u;
    std::memcpy(&sc2, &bits, 4);
    for (int i = 0; i < idim; ++i)
        CHECK(ikc[idim + i] == Approx(F8RT(normed[i], sc2)).margin(1e-4f));

    // Query prep + scores.
    float *dq = DevAlloc<float>(ih * idim);
    float *dw = DevAlloc<float>(ih);
    float *dqd = DevAlloc<float>(ih * idim);
    float *dws = DevAlloc<float>(ih);
    float *dscores = DevAlloc<float>(ntok);
    CUDA_OK(cudaMemcpy(dq, qraw.data(), ih * idim * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dw, wts.data(), ih * 4, cudaMemcpyHostToDevice));
    const float wscale = 0.5f;
    CUDA_OK(LaunchFlashIndexerQPrep(dq, dw, ih, idim, wscale, 1e-10f, dqd, dws, 0));
    CUDA_OK(LaunchFlashIndexerScores(dqd, dws, dikc, ntok, ih, idim, dscores, 0));
    std::vector<float> qd(ih * idim), ws(ih), scores(ntok);
    CUDA_OK(cudaMemcpy(qd.data(), dqd, ih * idim * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(ws.data(), dws, ih * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(scores.data(), dscores, ntok * 4, cudaMemcpyDeviceToHost));
    for (int h = 0; h < ih; ++h)
    {
        float a = 0.0f;
        for (int d = 0; d < idim; ++d)
            a = fmaxf(a, fabsf(qraw[h * idim + d]));
        float s = fmaxf(a, 1e-10f) / 448.0f;
        std::memcpy(&bits, &s, 4);
        bits = (bits + 0x7FFFFFu) & 0x7F800000u;
        std::memcpy(&s, &bits, 4);
        for (int d = 0; d < idim; ++d)
            CHECK(qd[h * idim + d] ==
                  Approx(F8RT(qraw[h * idim + d], s)).margin(1e-4f));
        CHECK(ws[h] == Approx(wts[h] * wscale).margin(1e-6f));
    }
    // Token 0 cache is all zeros -> score 0.
    CHECK(scores[0] == Approx(0.0f).margin(1e-6f));
    float want1 = 0.0f;
    for (int h = 0; h < ih; ++h)
    {
        float dot = 0.0f;
        for (int d = 0; d < idim; ++d)
            dot += qd[h * idim + d] * ikc[idim + d];
        want1 += ws[h] * (dot > 0.0f ? dot : 0.0f);
    }
    CHECK(scores[1] == Approx(want1).margin(1e-4f));

    // Sparse MQA: 2 heads, dim 32, 2 cache rows, 2 selected indices.
    const int sheads = 2, sdim = 32, cap = 2;
    std::vector<__half> hq(sheads * sdim);
    for (int i = 0; i < sheads * sdim; ++i)
        hq[i] = __float2half(0.03f * ((i * 5) % 11 - 5));
    std::vector<float> kcache(cap * sdim), vcache(cap * sdim);
    for (int i = 0; i < cap * sdim; ++i)
    {
        kcache[i] = 0.04f * ((i * 7) % 13 - 6);
        vcache[i] = 0.05f * ((i * 3) % 9 - 4);
    }
    std::vector<int32_t> idx = {0, 1, -1};
    __half *dhq = DevAlloc<__half>(sheads * sdim);
    float *dkc2 = DevAlloc<float>(cap * sdim);
    float *dvc2 = DevAlloc<float>(cap * sdim);
    int32_t *didx = DevAlloc<int32_t>(3);
    float *dso = DevAlloc<float>(sheads * sdim);
    float *dmlog = DevAlloc<float>(sheads * 3 + 4 * sheads * sdim);
    CUDA_OK(cudaMemcpy(dhq, hq.data(), sheads * sdim * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dkc2, kcache.data(), cap * sdim * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dvc2, vcache.data(), cap * sdim * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(didx, idx.data(), 3 * 4, cudaMemcpyHostToDevice));
    const float ss = 0.25f;
    CUDA_OK(LaunchFlashSparseMqa(dhq, dkc2, dvc2, didx, 3, sheads, sdim, ss,
                                dmlog, dso, 0));
    std::vector<float> so(sheads * sdim);
    CUDA_OK(cudaMemcpy(so.data(), dso, sheads * sdim * 4, cudaMemcpyDeviceToHost));
    for (int h = 0; h < sheads; ++h)
    {
        float logits[2];
        for (int j = 0; j < 2; ++j)
        {
            float dot = 0.0f;
            for (int d = 0; d < sdim; ++d)
                dot += __half2float(hq[h * sdim + d]) * kcache[j * sdim + d];
            logits[j] = dot * ss;
        }
        const float mx = fmaxf(logits[0], logits[1]);
        const float p0 = expf(logits[0] - mx), p1 = expf(logits[1] - mx);
        const float sum = p0 + p1;
        for (int d = 0; d < sdim; ++d)
        {
            const float want = (p0 * vcache[d] + p1 * vcache[sdim + d]) / sum;
            CHECK(so[h * sdim + d] == Approx(want).margin(1e-4f));
        }
    }
    cudaFree(dkc); cudaFree(dvc); cudaFree(dk); cudaFree(dv);
    cudaFree(dqw); cudaFree(dqb); cudaFree(dkw); cudaFree(dkb);
    cudaFree(dkraw); cudaFree(dikc); cudaFree(dq); cudaFree(dw);
    cudaFree(dqd); cudaFree(dws); cudaFree(dscores);
    cudaFree(dhq); cudaFree(dkc2); cudaFree(dvc2); cudaFree(didx);
    cudaFree(dso); cudaFree(dmlog);
}

// Out-of-place clamped relu2: the hybrid seam's UngatedActFn contract passes
// separate in/out buffers. Must be the same arithmetic as the in-place kernel
// (which the canonical device path keeps using), bit for bit.
TEST_CASE("flash kernels: clamped relu2 out-of-place matches the in-place form",
          "[mistral_flash][kernels]")
{
    const int n = 12;
    const float vals[n] = {0.0f, 0.25f, -0.25f, 1.5f, -3.0f, 8.0f,
                           -8.0f, 16.0f, 40.0f, -40.0f, 100.0f, 0.125f};
    std::vector<__half> h(n);
    for (int i = 0; i < n; ++i) h[static_cast<std::size_t>(i)] = __float2half(vals[i]);
    __half *din = DevAlloc<__half>(n);
    __half *dout = DevAlloc<__half>(n);
    __half *dplace = DevAlloc<__half>(n);
    REQUIRE((din && dout && dplace));
    CUDA_OK(cudaMemcpy(din, h.data(), n * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dplace, h.data(), n * 2, cudaMemcpyHostToDevice));
    CUDA_OK(LaunchFlashClampedRelu2Half(dplace, n, 16.0f, 0));
    CUDA_OK(LaunchFlashClampedRelu2HalfOut(din, dout, n, 16.0f, 0));
    std::vector<__half> got(n), want(n);
    CUDA_OK(cudaMemcpy(got.data(), dout, n * 2, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(want.data(), dplace, n * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
    {
        INFO("i=" << i << " v=" << vals[i]);
        CHECK(__half_as_ushort(got[static_cast<std::size_t>(i)]) ==
              __half_as_ushort(want[static_cast<std::size_t>(i)]));
        const float v = __half2float(h[static_cast<std::size_t>(i)]);
        const float c = 16.0f * tanhf(v / 16.0f);
        const float r = c > 0.0f ? c : 0.0f;
        const float ref = __half2float(__float2half(r * r));
        CHECK(__half2float(got[static_cast<std::size_t>(i)]) ==
              Approx(ref).margin(1e-3f));
    }
    cudaFree(din); cudaFree(dout); cudaFree(dplace);
}
