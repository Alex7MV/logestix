// ZONOS3-specific kernel parity against host references.
#include <catch2/catch_test_macros.hpp>

#include "zonos_moe_kernels.h"
#include "lsxcommon/lsx_attn_inference.h"
#include "lsxcommon/lsx_inference_load.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

template <typename T>
struct Dev {
    T *p = nullptr;
    explicit Dev(size_t n) { cudaMalloc(&p, n * sizeof(T)); }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev &) = delete;
    Dev &operator=(const Dev &) = delete;
};

template <typename T>
std::vector<T> Download(const T *p, size_t n)
{
    std::vector<T> out(n);
    cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return out;
}

float Bf16ToFloat(uint16_t u)
{
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t FloatToBf16(float v)
{
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>(u >> 16);
}

} // namespace

TEST_CASE("AttnGeometry ZONOS overrides default to the historical behavior",
          "[zonos][kernels]")
{
    lsxcommon::attn::AttnGeometry g;
    CHECK(g.qk_rms_norm_eps == 0.0);
    CHECK(g.linear_rms_norm_eps == 0.0);
    CHECK(g.linear_output_scale == 0.0);
    g.qk_rms_norm_eps = 1e-6;
    g.linear_rms_norm_eps = 1e-5;
    g.linear_output_scale = 1.0 / std::sqrt(128.0);
    CHECK(g.qk_rms_norm_eps == 1e-6);
    CHECK(g.linear_rms_norm_eps == 1e-5);
    CHECK(g.linear_output_scale > 0.088);
    CHECK(g.linear_output_scale < 0.089);
}

TEST_CASE("zonos AttnRes mix matches the block-reference formula",
          "[zonos][kernels]")
{
    constexpr int D = 64;
    constexpr int kBlocks = 3;
    constexpr int kCompleted = 2;
    constexpr int kQueries = 5;
    constexpr int kQ = 1;
    constexpr float kEps = 1e-5f;
    std::vector<__half> partial(D);
    std::vector<float> bank(kBlocks * D), queries(kQueries * D), gain(D);
    for (int i = 0; i < D; ++i) {
        partial[i] = __float2half(0.01f * (i - 30));
        gain[i] = 0.5f + 0.001f * i;
        for (int b = 0; b < kBlocks; ++b)
            bank[b * D + i] = 0.02f * ((b + 1) * (i % 11) - 5);
        for (int q = 0; q < kQueries; ++q)
            queries[q * D + i] = 0.005f * ((q + 2) * (i % 7) - 3);
    }
    Dev<__half> d_partial(D);
    Dev<float> d_bank(bank.size()), d_queries(queries.size()), d_gain(D);
    Dev<__half> d_out(D);
    Dev<float> d_rstd(1);
    cudaMemcpy(d_partial.p, partial.data(), D * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_bank.p, bank.data(), bank.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_queries.p, queries.data(), queries.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_gain.p, gain.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    lsxcommon::zonos::ZonosAttnResMix(nullptr, d_partial.p, d_bank.p,
                                      d_queries.p, kQ, kCompleted, kBlocks,
                                      d_gain.p, d_out.p, d_rstd.p, 1, D, kEps);
    cudaDeviceSynchronize();
    const auto out = Download(d_out.p, D);
    const auto rstd = Download(d_rstd.p, 1);

    auto rms = [&](const std::vector<float> &v) {
        double ss = 0.0;
        for (float x : v) ss += static_cast<double>(x) * x;
        return static_cast<float>(1.0 / std::sqrt(ss / D + kEps));
    };
    std::vector<float> src(kCompleted + 1);
    std::vector<std::vector<float>> rows(kCompleted + 1,
                                         std::vector<float>(D));
    for (int b = 0; b < kCompleted; ++b)
        for (int i = 0; i < D; ++i) rows[b][i] = bank[b * D + i];
    for (int i = 0; i < D; ++i) rows[kCompleted][i] = __half2float(partial[i]);
    for (int b = 0; b <= kCompleted; ++b) {
        const float r = rms(rows[b]);
        double dot = 0.0;
        for (int i = 0; i < D; ++i)
            dot += static_cast<double>(rows[b][i]) * r * queries[kQ * D + i];
        src[b] = static_cast<float>(dot);
    }
    float mx = src[0];
    for (float v : src) mx = std::max(mx, v);
    double denom = 0.0;
    for (float &v : src) {
        v = std::exp(v - mx);
        denom += v;
    }
    for (float &v : src) v = static_cast<float>(v / denom);
    std::vector<float> mixed(D, 0.0f);
    for (int b = 0; b <= kCompleted; ++b)
        for (int i = 0; i < D; ++i) mixed[i] += src[b] * rows[b][i];
    const float mr = rms(mixed);
    double oss = 0.0;
    for (int i = 0; i < D; ++i) {
        const float v = __half2float(__float2half(mixed[i] * mr * gain[i]));
        oss += static_cast<double>(v) * v;
    }
    const float want_rstd =
        1.0f / std::sqrt(static_cast<float>(oss / D) + kEps);
    for (int i = 0; i < D; ++i) {
        const float want = __half2float(__float2half(mixed[i] * mr * gain[i]));
        CHECK(std::fabs(__half2float(out[i]) - want) < 2e-3f);
    }
    CHECK(std::fabs(rstd[0] - want_rstd) < 2e-3f);
}

TEST_CASE("zonos router selects on biased logits and weights unbiased ones",
          "[zonos][kernels]")
{
    constexpr int E = 8;
    constexpr int K = 3;
    std::vector<__half> logits(E);
    std::vector<float> bias(E);
    const float raw[E] = {1.0f, 2.0f, 2.0f, 0.5f, -1.0f, 3.0f, 0.0f, 2.5f};
    for (int e = 0; e < E; ++e) {
        logits[e] = __float2half(raw[e]);
        bias[e] = (e == 5) ? 10.0f : 0.0f;  // suppress the raw maximum
    }
    Dev<__half> d_logits(E);
    Dev<float> d_rstd(1), d_bias(E);
    Dev<lsxcommon::moe::MoERoutedSlot> d_slots(K);
    const float rstd = 0.5f;
    cudaMemcpy(d_logits.p, logits.data(), E * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_rstd.p, &rstd, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias.p, bias.data(), E * sizeof(float), cudaMemcpyHostToDevice);
    lsxcommon::zonos::ZonosRouterSelect(nullptr, d_logits.p, d_rstd.p,
                                        d_bias.p, d_slots.p, 1, E, K);
    cudaDeviceSynchronize();
    const auto slots = Download(d_slots.p, K);
    // Biased scores: {0.5,1,1,0.25,-0.5,-4.5,0,1.25}; selected {1,2,7}
    // (tie between experts 1 and 2 -> lower id first). Weights come from the
    // UNBIASED but rstd-scaled logits {1,1,1.25}.
    CHECK(slots[0].eid == 7);
    CHECK(slots[1].eid == 1);
    CHECK(slots[2].eid == 2);
    const float e0 = std::exp(1.0f - 1.25f);
    const float e1 = std::exp(1.0f - 1.25f);
    const float e2 = std::exp(1.25f - 1.25f);
    const float z = e0 + e1 + e2;
    CHECK(std::fabs(slots[0].coeff - e2 / z) < 1e-5f);
    CHECK(std::fabs(slots[1].coeff - e0 / z) < 1e-5f);
    CHECK(std::fabs(slots[2].coeff - e1 / z) < 1e-5f);
}
TEST_CASE("zonos full attention applies a distinct temperature per head",
          "[zonos][kernels]")
{
    using lsxcommon::gemv::DenseWeight;
    using lsxcommon::gemv::LxDtype;
    constexpr int H = 4;
    constexpr int NH = 2;
    constexpr int NKV = 1;
    constexpr int HD = 2;
    constexpr int SEQ = 2;

    // q rows are [head0 q, head0 gate, head1 q, head1 gate]; each head reads
    // two input features. k/v are shared by both query heads.
    std::vector<__half> q_w(2 * NH * HD * H, __float2half(0.0f));
    std::vector<__half> k_w(NKV * HD * H, __float2half(0.0f));
    std::vector<__half> v_w(NKV * HD * H, __float2half(0.0f));
    std::vector<__half> o_w(H * NH * HD, __float2half(0.0f));
    auto set = [](std::vector<__half> &w, int cols, int r, int c, float v) {
        w[static_cast<size_t>(r) * cols + c] = __float2half(v);
    };
    // Head 0 reads x[0:2], head 1 reads x[2:4]. Gates stay zero (sigmoid 0.5).
    set(q_w, H, 0, 0, 1.0f);
    set(q_w, H, 1, 1, 1.0f);
    set(q_w, H, 4, 2, 1.0f);
    set(q_w, H, 5, 3, 1.0f);
    set(k_w, H, 0, 0, 1.0f);
    set(k_w, H, 1, 1, 1.0f);
    set(v_w, H, 0, 2, 1.0f);
    set(v_w, H, 1, 3, 1.0f);
    for (int i = 0; i < H; ++i) set(o_w, NH * HD, i, i, 1.0f);

    // Offset-form norms: head 0 temperature 1, head 1 temperature 4.
    std::vector<__half> q_norm(NH * HD);
    std::vector<__half> k_norm(NKV * HD, __float2half(0.0f));
    for (int d = 0; d < HD; ++d) {
        q_norm[d] = __float2half(0.0f);
        q_norm[HD + d] = __float2half(3.0f);
    }

    Dev<__half> d_qw(q_w.size()), d_kw(k_w.size()), d_vw(v_w.size()),
        d_ow(o_w.size()), d_qn(q_norm.size()), d_kn(k_norm.size());
    cudaMemcpy(d_qw.p, q_w.data(), q_w.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_kw.p, k_w.data(), k_w.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_vw.p, v_w.data(), v_w.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_ow.p, o_w.data(), o_w.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_qn.p, q_norm.data(), q_norm.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_kn.p, k_norm.data(), k_norm.size() * sizeof(__half),
               cudaMemcpyHostToDevice);

    lsxcommon::attn::LayerWeights lw;
    lw.loaded = true;
    lw.q_bf16 = DenseWeight{d_qw.p, 2 * NH * HD, H, LxDtype::kF16};
    lw.k_bf16 = DenseWeight{d_kw.p, NKV * HD, H, LxDtype::kF16};
    lw.v_bf16 = DenseWeight{d_vw.p, NKV * HD, H, LxDtype::kF16};
    lw.o_bf16 = DenseWeight{d_ow.p, H, NH * HD, LxDtype::kF16};
    lw.d_q_norm = d_qn.p;
    lw.d_k_norm = d_kn.p;
    lw.q_norm_size = NH * HD;
    lw.k_norm_size = NKV * HD;

    lsxcommon::attn::AttnGeometry geo;
    geo.hidden_size = H;
    geo.num_attention_heads = NH;
    geo.num_key_value_heads = NKV;
    geo.head_dim = HD;
    geo.partial_rotary_factor = 1.0;
    geo.rope_theta = 10000.0;
    geo.rms_norm_eps = 1e-6;
    geo.qk_rms_norm_eps = 1e-6;

    const std::vector<__half> x = {
        __float2half(1.0f), __float2half(0.0f),
        __float2half(1.0f), __float2half(0.0f),
        __float2half(0.0f), __float2half(1.0f),
        __float2half(0.0f), __float2half(1.0f),
    };
    Dev<__half> d_x(x.size()), d_out(SEQ * H);
    Dev<__half> d_qc(SEQ * NH * HD * 2), d_q(SEQ * NH * HD);
    Dev<__half> d_gate(SEQ * NH * HD), d_k(SEQ * NKV * HD);
    Dev<__half> d_v(SEQ * NKV * HD), d_attn(SEQ * NH * HD);
    Dev<__half> d_cos(SEQ * HD / 2), d_sin(SEQ * HD / 2);
    Dev<int32_t> d_pos(SEQ);
    cudaMemcpy(d_x.p, x.data(), x.size() * sizeof(__half),
               cudaMemcpyHostToDevice);
    const int32_t pos[SEQ] = {0, 0};  // identity RoPE; isolates q/k norm
    cudaMemcpy(d_pos.p, pos, sizeof(pos), cudaMemcpyHostToDevice);

    REQUIRE(lsxcommon::qwen::RunAttnFullAttention(
                nullptr, lw, geo, SEQ, d_x.p, d_out.p, d_qc.p, d_q.p,
                d_gate.p, d_k.p, d_v.p, d_attn.p, d_cos.p, d_sin.p,
                d_pos.p, 0) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const auto out = Download(d_out.p, SEQ * H);

    // Token 1 attends to [token0, token1]. After per-head RMS normalization
    // each q/k row has unit RMS, so its non-zero dot product is sqrt(2).
    // Head 0's temperature 1 gives logits [0, sqrt(2)]; head 1's temperature
    // 4 gives [0, 4*sqrt(2)]. v is [1,0] then [0,1], and the zero gate halves
    // the result. A shared-head-0 norm would make both heads equal.
    const float s0 = std::sqrt(2.0f);
    const float s1 = 4.0f * std::sqrt(2.0f);
    auto weight1 = [](float a, float b) {
        const float ea = std::exp(a - std::max(a, b));
        const float eb = std::exp(b - std::max(a, b));
        return eb / (ea + eb);
    };
    const float w0 = weight1(0.0f, s0);
    const float w1 = weight1(0.0f, s1);
    CHECK(std::fabs(__half2float(out[4]) - 0.5f * (1.0f - w0)) < 2e-2f);
    CHECK(std::fabs(__half2float(out[5]) - 0.5f * w0) < 2e-2f);
    CHECK(std::fabs(__half2float(out[6]) - 0.5f * (1.0f - w1)) < 2e-2f);
    CHECK(std::fabs(__half2float(out[7]) - 0.5f * w1) < 2e-2f);
    CHECK(std::fabs(__half2float(out[6]) - __half2float(out[4])) > 0.05f);
}
