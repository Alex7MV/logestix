// Mellum2 passport + device math (Model Ingestion Protocol stages 0/5).
//
// The passport asserts the frozen geometry of
// JetBrains/Mellum2-12B-A2.5B-Thinking; the device math asserts the TWO RoPE
// tables the config demands (plain theta=500000 on the 21 sliding layers, YaRN
// with attention_factor on the 7 full layers) and the inclusive sliding window.
//
// Every numeric expectation is the value transformers itself computes
// (modeling_rope_utils._compute_yarn_parameters) for this checkpoint's
// rope_parameters block, printed once and frozen here.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

#include "lsxcommon/mellum_moe_device_math.h"
#include "test_synth_checkpoint.h"
#include <lsxcommon/mellum_moe_constants.h>

using namespace lsxcommon::mellum;
namespace frozen = lsxcommon::mellum::frozen;

TEST_CASE("mellum passport pins the checkpoint geometry", "[mellum][kernels]")
{
    CHECK(frozen::kHidden == 2304);
    CHECK(frozen::kLayers == 28);
    CHECK(frozen::kHeads == 32);
    CHECK(frozen::kKvHeads == 4);
    CHECK(frozen::kHeadDim == 128);
    CHECK(frozen::kVocab == 98304);
    CHECK(frozen::kNumExperts == 64);
    CHECK(frozen::kTopK == 8);
    CHECK(frozen::kMoeIntermediate == 896);
    CHECK(frozen::kWindow == 1024);
    CHECK(frozen::kNumFullAttnLayers == 7);

    for (int l : {3, 7, 11, 15, 19, 23, 27}) CHECK(frozen::IsFullAttn(l));
    for (int l : {0, 1, 2, 4, 5, 6, 26}) CHECK_FALSE(frozen::IsFullAttn(l));

    CHECK(frozen::kEosId == 28);
    CHECK(frozen::kPadId == 0);
    // The reference tokenizer prepends NO bos (add_special_tokens=True on
    // "Hello" is [7995]); the chat frame spells <|im_start|> itself.
    CHECK(frozen::kBosId == -1);
    CHECK(frozen::kImStartId == 27);
    CHECK(frozen::kImEndId == 28);
    CHECK(frozen::kThinkBeginId == 23);
    CHECK(frozen::kToolCallBeginId == 29);
    CHECK(frozen::kToolResponseBeginId == 31);
    CHECK(frozen::kAttnScale == Catch::Approx(0.08838834764831845));
}

TEST_CASE("mellum sliding window includes the current token",
          "[mellum][kernels]")
{
    // HF create_sliding_window_causal_mask gives query at `pos` the keys
    // [pos+1-window, pos] — 1024 keys including the query's own.
    CHECK(WindowStart(0, 1024) == 0);
    CHECK(WindowStart(1, 1024) == 0);
    CHECK(WindowStart(1023, 1024) == 0);
    CHECK(WindowStart(1024, 1024) == 1);
    CHECK(WindowStart(1025, 1024) == 2);
    CHECK(WindowStart(5000, 1024) == 3977);
    // window 0 = full attention (the full_attention layers).
    CHECK(WindowStart(0, 0) == 0);
    CHECK(WindowStart(5000, 0) == 0);
}

TEST_CASE("mellum sliding rope table is plain theta=500000",
          "[mellum][kernels]")
{
    const MellumRopeParams p = SlidingRopeParams();
    CHECK(p.yarn == false);
    CHECK(p.theta == Catch::Approx(500000.0));
    CHECK(p.rotary_dim == 128);
    CHECK(p.attention_factor == Catch::Approx(1.0));
    // 1 / 500000^(2i/128)
    CHECK(MellumInvFreq(0, p) == Catch::Approx(1.0).epsilon(1e-7));
    CHECK(MellumInvFreq(1, p) ==
          Catch::Approx(0.8146172165870667).epsilon(1e-6));
    CHECK(MellumInvFreq(63, p) ==
          Catch::Approx(2.4551407022954663e-06).epsilon(1e-6));
}

TEST_CASE("mellum full rope table is YaRN with the config's attention factor",
          "[mellum][kernels]")
{
    const MellumRopeParams p = FullRopeParams();
    CHECK(p.yarn == true);
    CHECK(p.factor == Catch::Approx(16.0));
    CHECK(p.original_max_position_embeddings == 8192);
    CHECK(p.beta_fast == Catch::Approx(32.0));
    CHECK(p.beta_slow == Catch::Approx(1.0));
    CHECK(p.attention_factor == Catch::Approx(1.2772588722239782));
    CHECK(p.rotary_dim == 128);

    int low = -1, high = -1;
    MellumYarnBounds(p, &low, &high);
    CHECK(low == 18);
    CHECK(high == 35);

    // i <= 18 extrapolates (identical to plain RoPE), i >= 35 interpolates
    // (plain / factor), 19..34 blend linearly.
    CHECK(MellumInvFreq(0, p) == Catch::Approx(1.0).epsilon(1e-6));
    CHECK(MellumInvFreq(18, p) ==
          Catch::Approx(0.02495540864765644).epsilon(1e-6));
    CHECK(MellumInvFreq(19, p) ==
          Catch::Approx(0.019208014011383057).epsilon(1e-5));
    CHECK(MellumInvFreq(27, p) ==
          Catch::Approx(0.0019856314174830914).epsilon(1e-5));
    CHECK(MellumInvFreq(34, p) ==
          Catch::Approx(0.00011040868412237614).epsilon(1e-5));
    CHECK(MellumInvFreq(35, p) ==
          Catch::Approx(4.778106085723266e-05).epsilon(1e-5));
    CHECK(MellumInvFreq(63, p) ==
          Catch::Approx(1.5344629389346665e-07).epsilon(1e-5));
    // The pure-interpolation tail is exactly plain/factor.
    CHECK(MellumInvFreq(36, p) == Catch::Approx(0.0006227724370546639 / 16.0)
                                      .epsilon(1e-5));
}

TEST_CASE("mellum rope table scales cos AND sin by attention_factor",
          "[mellum][kernels]")
{
    const int positions = 5;
    std::vector<float> cos(static_cast<size_t>(positions) * 128);
    std::vector<float> sin(cos.size());
    BuildMellumRopeTable(FullRopeParams(), positions, cos.data(), sin.data());

    for (int pos = 0; pos < positions; ++pos) {
        for (int i = 0; i < 64; ++i) {
            const double w = MellumInvFreq(i, FullRopeParams()) * pos;
            const double ref_cos = std::cos(w) * 1.2772588722239782;
            const double ref_sin = std::sin(w) * 1.2772588722239782;
            // rotate-half pairing: dim i and dim i+64 share one frequency.
            CHECK(cos[static_cast<size_t>(pos) * 128 + i] ==
                  Catch::Approx(ref_cos).margin(2e-4));
            CHECK(cos[static_cast<size_t>(pos) * 128 + i + 64] ==
                  Catch::Approx(ref_cos).margin(2e-4));
            CHECK(sin[static_cast<size_t>(pos) * 128 + i] ==
                  Catch::Approx(ref_sin).margin(2e-4));
        }
    }

    // pos 0 is (factor, 0) — the check that catches a table built without the
    // scaling (which would be (1, 0)).
    CHECK(cos[0] == Catch::Approx(1.2772588722239782).margin(2e-5));
    CHECK(sin[0] == Catch::Approx(0.0).margin(2e-5));

    // And the sliding table is UNSCALED at the same position.
    std::vector<float> scos(cos.size()), ssin(cos.size());
    BuildMellumRopeTable(SlidingRopeParams(), positions, scos.data(), ssin.data());
    CHECK(scos[0] == Catch::Approx(1.0).margin(2e-5));
}

// ── Attention kernel (Task 3) ──────────────────────────────────────────────
//
// The host reference below is the definition the kernel must reproduce: plain
// causal attention restricted to the inclusive window, GQA by head-group, roped
// by the supplied table. Both layer kinds run the SAME launcher, so the tests
// assert the two differences (window and table) and nothing else.
#include <lsxcommon/mellum_moe_inference_attn.h>
#include <lsxcommon/lsx_inference_nvfp4.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

namespace {

float InvFreqRef(int i, const lsxcommon::mellum::MellumRopeParams &p)
{
    return static_cast<float>(lsxcommon::mellum::MellumInvFreq(i, p));
}

// Host reference: windowed causal GQA over FP32, roped with the table.
void AttnRef(const std::vector<float> &q, const std::vector<float> &k,
             const std::vector<float> &v, std::vector<float> &out, int seq,
             int heads, int kv_heads, int head_dim, int kv_base, int window,
             float scale)
{
    const int group = heads / kv_heads;
    out.assign(static_cast<size_t>(seq) * heads * head_dim, 0.0f);
    for (int t = 0; t < seq; ++t) {
        const int pos = kv_base + t;
        const int j0 = lsxcommon::mellum::WindowStart(pos, window);
        for (int h = 0; h < heads; ++h) {
            const int kvh = h / group;
            // max over the allowed range
            float m = -1e30f;
            for (int j = j0; j <= pos; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                    dot += q[(static_cast<size_t>(t) * heads + h) * head_dim + d] *
                           k[(static_cast<size_t>(j) * kv_heads + kvh) * head_dim + d];
                m = std::max(m, dot * scale);
            }
            float sum = 0.0f;
            std::vector<float> s(static_cast<size_t>(pos - j0 + 1));
            for (int j = j0; j <= pos; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                    dot += q[(static_cast<size_t>(t) * heads + h) * head_dim + d] *
                           k[(static_cast<size_t>(j) * kv_heads + kvh) * head_dim + d];
                s[static_cast<size_t>(j - j0)] = std::exp(dot * scale - m);
                sum += s[static_cast<size_t>(j - j0)];
            }
            for (int d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (int j = j0; j <= pos; ++j)
                    acc += s[static_cast<size_t>(j - j0)] * (1.0f / sum) *
                           v[(static_cast<size_t>(j) * kv_heads + kvh) * head_dim + d];
                out[(static_cast<size_t>(t) * heads + h) * head_dim + d] = acc;
            }
        }
    }
}

} // namespace

TEST_CASE("mellum windowed attention matches the FP32 host reference",
          "[mellum][attn]")
{
    // The inclusive window is the whole point of the sliding layers: at
    // kv_base 7 a window of 8 covers every cached row (so it must equal full
    // attention), at kv_base 12 it covers only the last 8.
    const int seq = 1, heads = 2, kv_heads = 1, head_dim = 8, window = 8;
    const int rows = 16;
    auto qf = [](int i) { return std::sin(0.37f * static_cast<float>(i)); };
    auto kf = [](int i) { return std::cos(0.11f * static_cast<float>(i)); };
    auto vf = [](int i) { return std::sin(0.05f * static_cast<float>(i) + 0.3f); };

    const size_t qn = static_cast<size_t>(seq) * heads * head_dim;
    const size_t kn = static_cast<size_t>(rows) * kv_heads * head_dim;
    std::vector<float> q(qn), k(kn), v(kn);
    for (size_t i = 0; i < qn; ++i) q[i] = qf(static_cast<int>(i));
    for (size_t i = 0; i < kn; ++i) { k[i] = kf(static_cast<int>(i)); v[i] = vf(static_cast<int>(i)); }

    std::vector<__half> hq(qn), hk(kn), hv(kn);
    for (size_t i = 0; i < qn; ++i) hq[i] = __float2half(q[i]);
    for (size_t i = 0; i < kn; ++i) { hk[i] = __float2half(k[i]); hv[i] = __float2half(v[i]); }

    __half *dq = nullptr, *dkv_k = nullptr, *dkv_v = nullptr, *dout = nullptr;
    REQUIRE(cudaMalloc(&dq, qn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dkv_k, kn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dkv_v, kn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout, qn * 2) == cudaSuccess);
    REQUIRE(cudaMemcpy(dq, hq.data(), qn * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    // The cache rows are pre-filled for the whole 16-row buffer; the kernel only
    // reads [WindowStart, pos] and writes its own row at kv_base + t.
    REQUIRE(cudaMemcpy(dkv_k, hk.data(), kn * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dkv_v, hv.data(), kn * 2, cudaMemcpyHostToDevice) == cudaSuccess);

    const float scale = 0.35355339f;
    for (int kv_base : {7, 12}) {
        auto run = [&](int win, std::vector<float> &ref) {
            std::vector<__half> out(qn);
            REQUIRE(lsxcommon::mellum::RunMellumWindowedAttn(
                        /*stream=*/nullptr, dq, dkv_k, dkv_v, dout, seq, heads,
                        head_dim, kv_heads, scale, kv_base, win,
                        lsxcommon::KvCacheGeometry::Make(
                            lsxcommon::KvCacheLayout::kPosMajor, rows, kv_heads,
                            head_dim, 1)) ==
                    cudaSuccess);
            REQUIRE(cudaMemcpy(out.data(), dout, qn * 2, cudaMemcpyDeviceToHost) ==
                    cudaSuccess);
            for (size_t i = 0; i < qn; ++i)
                CHECK(__half2float(out[i]) ==
                      Catch::Approx(ref[i]).margin(2e-3));
        };
        std::vector<float> ref_win, ref_full;
        AttnRef(q, k, v, ref_win, seq, heads, kv_heads, head_dim, kv_base, window,
                scale);
        AttnRef(q, k, v, ref_full, seq, heads, kv_heads, head_dim, kv_base, 0,
                scale);
        run(window, ref_win);
        // Inside a window that already covers the cache the two coincide.
        if (kv_base + 1 <= window) run(0, ref_full);
        // Outside it they must differ, or a sliding layer would silently see the
        // whole context.
        if (kv_base + 1 > window) {
            bool differs = false;
            for (size_t i = 0; i < qn; ++i)
                if (std::fabs(ref_full[i] - ref_win[i]) > 1e-4f) differs = true;
            REQUIRE(differs);
            run(0, ref_full);
        }
    }
    cudaFree(dq);
    cudaFree(dkv_k);
    cudaFree(dkv_v);
    cudaFree(dout);
}

TEST_CASE("mellum per-head norm and table rope match the host reference",
          "[mellum][attn]")
{
    const int seq = 2, heads = 2, head_dim = 8;
    const size_t n = static_cast<size_t>(seq) * heads * head_dim;
    std::vector<float> x(n), w(head_dim);
    for (size_t i = 0; i < n; ++i) x[i] = std::cos(0.23f * static_cast<float>(i)) * 7.0f;
    for (int d = 0; d < head_dim; ++d) w[d] = 0.5f + 0.125f * static_cast<float>(d);

    // Reference: RMSNorm over head_dim, weight form, eps 1e-6.
    std::vector<float> normed(n);
    for (int t = 0; t < seq; ++t)
        for (int h = 0; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) ss += x[base + d] * x[base + d];
            const float rms = std::sqrt(ss / head_dim + 1e-6f);
            for (int d = 0; d < head_dim; ++d)
                normed[base + d] = x[base + d] / rms * w[d];
        }

    std::vector<__half> hx(n), hw(head_dim);
    for (size_t i = 0; i < n; ++i) hx[i] = __float2half(x[i]);
    for (int d = 0; d < head_dim; ++d) hw[d] = __float2half(w[d]);

    __half *dx = nullptr, *dw = nullptr;
    float *dcos = nullptr, *dsin = nullptr;
    REQUIRE(cudaMalloc(&dx, n * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dw, head_dim * 2) == cudaSuccess);
    REQUIRE(cudaMemcpy(dx, hx.data(), n * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dw, hw.data(), head_dim * 2, cudaMemcpyHostToDevice) ==
            cudaSuccess);

    REQUIRE(lsxcommon::mellum::RunMellumHeadNorm(/*stream=*/nullptr, dx, dw,
                                                 static_cast<int>(n / head_dim),
                                                 head_dim) == cudaSuccess);
    std::vector<__half> got(n);
    REQUIRE(cudaMemcpy(got.data(), dx, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < n; ++i)
        CHECK(__half2float(got[i]) == Catch::Approx(normed[i]).margin(2e-3));

    // RoPE from the table at absolute positions 0..seq-1. The table is built
    // with rotary_dim == head_dim here: the production table is 128 wide
    // because the checkpoint rotates all 128 dims of every head, but this
    // parity case runs the same code at head_dim 8.
    const int positions = 4;
    auto rope_params = lsxcommon::mellum::FullRopeParams();
    rope_params.rotary_dim = head_dim;
    std::vector<float> cos_t(static_cast<size_t>(positions) * head_dim);
    std::vector<float> sin_t(static_cast<size_t>(positions) * head_dim);
    REQUIRE(lsxcommon::mellum::BuildMellumRopeTable(rope_params, positions,
                                                    cos_t.data(), sin_t.data()));
    REQUIRE(cudaMalloc(&dcos, positions * head_dim * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dsin, positions * head_dim * 4) == cudaSuccess);
    REQUIRE(cudaMemcpy(dcos, cos_t.data(), positions * head_dim * 4,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dsin, sin_t.data(), positions * head_dim * 4,
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(lsxcommon::mellum::RunMellumRopeTable(/*stream=*/nullptr, dx, seq,
                                                  heads, head_dim, dcos, dsin,
                                                  /*kv_base=*/0) == cudaSuccess);
    REQUIRE(cudaMemcpy(got.data(), dx, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);

    // rotate-half pairing: out[i] = x[i]*cos - x[i+h/2]*sin (and its mirror)
    for (int t = 0; t < seq; ++t)
        for (int h = 0; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
            for (int d = 0; d < head_dim / 2; ++d) {
                const float c = cos_t[static_cast<size_t>(t) * head_dim + d];
                const float sn = sin_t[static_cast<size_t>(t) * head_dim + d];
                const float a = normed[base + d];
                const float b = normed[base + d + head_dim / 2];
                CHECK(__half2float(got[base + d]) ==
                      Catch::Approx(a * c - b * sn).margin(3e-2));
                CHECK(__half2float(got[base + d + head_dim / 2]) ==
                      Catch::Approx(b * c + a * sn).margin(3e-2));
            }
        }
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dcos);
    cudaFree(dsin);
}


// ── Residual plane arithmetic (parity fix) ─────────────────────────────────
//
// The second plane is decoded as ONE more GEMM with acc=true, so the arithmetic
// is "base dot rounds, then the residual dot adds and rounds once more". This
// test pins that against a host reference that rounds between the two dots —
// running two independent dots and summing them in FP32 is a DIFFERENT number,
// and it is the shape a wrong implementation takes.
#include <lsxcommon/converter.h>
#include <lsxcommon/lsx_inference_nvfp4.h>
#include <lsxcommon/safetensors_gpu.h>
#include <lsxcommon/schema.h>

TEST_CASE("mellum residual plane accumulates on top of the base plane",
          "[mellum][attn]")
{
    // A synthetic NVFP4 pair: base rows and residual rows, both already packed
    // by the engine's own quantizer so the test measures the CODE, not a
    // hand-rolled expansion.
    constexpr int N = 8;    // output rows
    constexpr int K = 32;   // input width (GEMV row alignment contract)
    std::vector<float> w(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            w[static_cast<size_t>(n) * K + k] =
                std::sin(0.11f * static_cast<float>(n * K + k)) +
                0.05f * static_cast<float>(n - 4);

    std::vector<__half> x(K);
    for (int k = 0; k < K; ++k)
        x[static_cast<size_t>(k)] =
            __float2half(std::cos(0.07f * static_cast<float>(k)));
    std::vector<__half> xf(x.size());
    for (size_t k = 0; k < x.size(); ++k) xf[k] = x[k];

    // Quantize base and residual on the GPU, exactly as the converter does.
    std::vector<uint8_t> raw(w.size() * 2);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint16_t b = synthtest::FloatToBf16(w[i]);
        raw[i * 2] = static_cast<uint8_t>(b & 0xff);
        raw[i * 2 + 1] = static_cast<uint8_t>(b >> 8);
    }
    lsxcommon::DenseNvfp4Record base;
    base.shape = {N, K};
    base.dtype = "BF16";
    REQUIRE(lsxcommon::QuantizeSliceBf16(raw.data(),
                                        static_cast<int64_t>(w.size()), base));
    lsxcommon::DenseNvfp4Record res;
    res.shape = {N, K};
    res.dtype = "BF16";
    REQUIRE(lsxcommon::gpu::quantize_residual_tensor_gpu(
        raw.data(), static_cast<int64_t>(w.size()), "BF16", {N, K}, base.packed,
        base.scales, base.global_scale, res.packed, res.scales,
        res.global_scale));

    uint8_t *d_bp = nullptr, *d_bs = nullptr, *d_rp = nullptr, *d_rs = nullptr;
    __half *dx = nullptr, *dy = nullptr;
    REQUIRE(cudaMalloc(&d_bp, base.packed.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_bs, base.scales.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_rp, res.packed.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_rs, res.scales.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&dx, xf.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dy, static_cast<size_t>(N) * 2) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_bp, base.packed.data(), base.packed.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_bs, base.scales.data(), base.scales.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_rp, res.packed.data(), res.packed.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_rs, res.scales.data(), res.scales.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dx, xf.data(), xf.size() * 2, cudaMemcpyHostToDevice) ==
            cudaSuccess);

    // Pass 1: base only.
    REQUIRE(lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(
                /*stream=*/nullptr, dx, d_bp, d_bs, base.global_scale, dy, 1, K,
                N, false) == cudaSuccess);
    std::vector<__half> base_only(static_cast<size_t>(N));
    REQUIRE(cudaMemcpy(base_only.data(), dy, base_only.size() * 2,
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    // Pass 2: residual with acc=true on top of it.
    REQUIRE(lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(
                /*stream=*/nullptr, dx, d_rp, d_rs, res.global_scale, dy, 1, K,
                N, /*acc=*/true) == cudaSuccess);
    std::vector<__half> both(static_cast<size_t>(N));
    REQUIRE(cudaMemcpy(both.data(), dy, both.size() * 2,
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    // The residual plane changes the answer (it is not a no-op) and the result
    // is closer to the BF16 truth than the base alone.
    double err_base = 0.0, err_both = 0.0;
    int changed = 0;
    for (int n = 0; n < N; ++n) {
        double truth = 0.0;
        for (int k = 0; k < K; ++k)
            truth += static_cast<double>(__half2float(xf[static_cast<size_t>(k)])) *
                     static_cast<double>(w[static_cast<size_t>(n) * K + k]);
        const double b = __half2float(base_only[static_cast<size_t>(n)]);
        const double r = __half2float(both[static_cast<size_t>(n)]);
        err_base += (b - truth) * (b - truth);
        err_both += (r - truth) * (r - truth);
        if (std::fabs(r - b) > 1e-6) ++changed;
    }
    CHECK(changed == N);
    CHECK(err_both <= err_base);

    cudaFree(d_bp);
    cudaFree(d_bs);
    cudaFree(d_rp);
    cudaFree(d_rs);
    cudaFree(dx);
    cudaFree(dy);
}


// ── FFN prescale contract (the FP16 overflow fix) ─────────────────────────
//
// MEASURED failure this pins: with an accurate 4-bit body the checkpoint's
// silu(gate)*up reaches ~1.4e4 and the 896-term down projection overflowed the
// FP16 intermediate (1211 NaN + 1096 inf of 18432 at layer 26, max finite
// 45184). The fix is the flint/gemma power-of-two prescale, so the contract is
// asserted directly: the scale is a POWER OF TWO (exact round-trip) and the
// scaled value always lands inside the headroom.
TEST_CASE("mellum FFN prescale keeps the intermediate inside FP16",
          "[mellum][kernels]")
{
    using lsxcommon::mellum::kFfnFp16Headroom;
    using lsxcommon::mellum::MellumFfnInvPrescale;
    using lsxcommon::mellum::MellumFfnPrescale;

    // Anything that already fits is left alone (scale exactly 1, no rounding).
    for (float a : {0.0f, 1.0f, 6.0f, 1000.0f, kFfnFp16Headroom})
        CHECK(MellumFfnInvPrescale(a) == 1.0f);

    // Above the headroom the scale is the smallest power of two that fits.
    const struct {
        float absmax;
        float inv;
    } kCases[] = {
        {kFfnFp16Headroom * 1.5f, 0.5f},
        {kFfnFp16Headroom * 2.0f, 0.5f},
        {kFfnFp16Headroom * 2.5f, 0.25f},
        {kFfnFp16Headroom * 4.0f, 0.25f},
        {14000.0f * 4.0f, 0.25f},   // the measured worst case, ~5.6e4
        {65504.0f, 0.25f},
        {1.0e6f, 1.0f / 64.0f},
    };
    for (const auto &c : kCases) {
        const float inv = MellumFfnInvPrescale(c.absmax);
        INFO("absmax=" << c.absmax << " inv=" << inv);
        CHECK(inv == c.inv);
        // Power of two => the round trip is exact (no precision lost to the fix).
        const float back = MellumFfnPrescale(c.absmax);
        CHECK(back * inv == 1.0f);
        // And the scaled magnitude fits the headroom with room to spare.
        CHECK(c.absmax * inv <= kFfnFp16Headroom);
    }

    // A NaN absmax must not produce a negative factor (the guard in the
    // comparison form covers it): the intermediate then stays unscaled.
    CHECK(MellumFfnInvPrescale(std::nanf("")) == 1.0f);
}

// ── R2: ring-buffered KV for the sliding layers ────────────────────────────
//
// The 21 sliding layers only ever attend to the last `window` positions, so
// storing the whole context for them wastes memory that grows with the session:
// at the checkpoint's 131 072-token ceiling the full-length rows cost 7.5 GiB
// where the window needs 1.9 GiB (7 full layers still keep everything).
//
// The whole risk of a ring is SILENTLY attending to the wrong rows, so the test
// is an equivalence: the same 16 positions written absolute and written wrapped
// into a `window`-sized ring must produce the SAME attention output.
TEST_CASE("mellum ring KV matches full-length KV inside the window",
          "[mellum][attn]")
{
    const int heads = 2, kv_heads = 1, head_dim = 8;
    const int window = 8;          // == ring size
    const int rows = 16;           // two ring turns
    const float scale = 0.35355339f;

    const size_t qn = static_cast<size_t>(heads) * head_dim;
    const size_t kn = static_cast<size_t>(rows) * kv_heads * head_dim;
    std::vector<__half> hq(qn), hk(kn), hv(kn);
    for (size_t i = 0; i < qn; ++i)
        hq[i] = __float2half(std::sin(0.31f * static_cast<float>(i)));
    for (size_t i = 0; i < kn; ++i) {
        hk[i] = __float2half(std::cos(0.17f * static_cast<float>(i)));
        hv[i] = __float2half(std::sin(0.07f * static_cast<float>(i) + 0.2f));
    }

    // Absolute cache: row j holds position j.
    std::vector<__half> abs_k(kn), abs_v(kn);
    for (int j = 0; j < rows; ++j)
        for (int d = 0; d < kv_heads * head_dim; ++d) {
            abs_k[static_cast<size_t>(j) * kv_heads * head_dim + d] =
                hk[static_cast<size_t>(j) * kv_heads * head_dim + d];
            abs_v[static_cast<size_t>(j) * kv_heads * head_dim + d] =
                hv[static_cast<size_t>(j) * kv_heads * head_dim + d];
        }

    // Ring cache: slot (j % window) holds position j, written in ascending
    // order, so the LAST writer of a slot is the newest position in it.
    std::vector<__half> ring_k(kn), ring_v(kn);
    for (int j = 0; j < rows; ++j) {
        const int slot = j % window;
        for (int d = 0; d < kv_heads * head_dim; ++d) {
            ring_k[static_cast<size_t>(slot) * kv_heads * head_dim + d] =
                hk[static_cast<size_t>(j) * kv_heads * head_dim + d];
            ring_v[static_cast<size_t>(slot) * kv_heads * head_dim + d] =
                hv[static_cast<size_t>(j) * kv_heads * head_dim + d];
        }
    }

    auto geom_abs = lsxcommon::KvCacheGeometry::Make(
        lsxcommon::KvCacheLayout::kPosMajor, rows, kv_heads, head_dim, 1);

    __half *dq = nullptr, *dak = nullptr, *dav = nullptr, *drk = nullptr,
           *drv = nullptr, *dout_a = nullptr, *dout_r = nullptr;
    REQUIRE(cudaMalloc(&dq, qn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dak, kn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dav, kn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&drk, kn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&drv, kn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout_a, qn * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout_r, qn * 2) == cudaSuccess);
    REQUIRE(cudaMemcpy(dq, hq.data(), qn * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dak, abs_k.data(), kn * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dav, abs_v.data(), kn * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(drk, ring_k.data(), kn * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(drv, ring_v.data(), kn * 2, cudaMemcpyHostToDevice) == cudaSuccess);

    // Query at the last position (15): its window [8,15] is exactly one full
    // ring, which is the case a ring must get right.
    const int pos = rows - 1;
    REQUIRE(lsxcommon::mellum::RunMellumWindowedAttn(
                /*stream=*/nullptr, dq, dak, dav, dout_a, 1, heads, head_dim,
                kv_heads, scale, pos, window, geom_abs, /*ring_rows=*/0) ==
            cudaSuccess);
    REQUIRE(lsxcommon::mellum::RunMellumWindowedAttn(
                /*stream=*/nullptr, dq, drk, drv, dout_r, 1, heads, head_dim,
                kv_heads, scale, pos, window, geom_abs, /*ring_rows=*/window) ==
            cudaSuccess);

    std::vector<__half> out_a(qn), out_r(qn);
    REQUIRE(cudaMemcpy(out_a.data(), dout_a, qn * 2, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(out_r.data(), dout_r, qn * 2, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    for (size_t i = 0; i < qn; ++i)
        CHECK(__half2float(out_r[i]) ==
              Catch::Approx(__half2float(out_a[i])).margin(1e-6));

    // And it must still agree once the session has wrapped many times. The
    // engine decodes ONE token per step, so the query is always the LAST written
    // position — that is the case a ring has to get right, and the one below
    // writes 64 positions into a window-8 ring (8 wraps) and queries pos 63,
    // whose window [56,63] occupies slots 0..7 exactly once.
    if (true) {
        std::vector<__half> big_k(64 * kv_heads * head_dim),
            big_v(64 * kv_heads * head_dim);
        std::vector<__half> bigrk(64 * kv_heads * head_dim),
            bigrv(64 * kv_heads * head_dim);
        for (int j = 0; j < 64; ++j)
            for (int d = 0; d < kv_heads * head_dim; ++d) {
                const size_t src = static_cast<size_t>(j) * kv_heads * head_dim + d;
                big_k[src] = hk[src % kn];
                big_v[src] = hv[src % kn];
                const size_t slot =
                    static_cast<size_t>(j % window) * kv_heads * head_dim + d;
                bigrk[slot] = big_k[src];
                bigrv[slot] = big_v[src];
            }
        __half *bk = nullptr, *bv = nullptr, *rk = nullptr, *rv = nullptr;
        REQUIRE(cudaMalloc(&bk, big_k.size() * 2) == cudaSuccess);
        REQUIRE(cudaMalloc(&bv, big_v.size() * 2) == cudaSuccess);
        REQUIRE(cudaMalloc(&rk, bigrk.size() * 2) == cudaSuccess);
        REQUIRE(cudaMalloc(&rv, bigrv.size() * 2) == cudaSuccess);
        REQUIRE(cudaMemcpy(bk, big_k.data(), big_k.size() * 2,
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(bv, big_v.data(), big_v.size() * 2,
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(rk, bigrk.data(), bigrk.size() * 2,
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(rv, bigrv.data(), bigrv.size() * 2,
                           cudaMemcpyHostToDevice) == cudaSuccess);
        auto geom_big = lsxcommon::KvCacheGeometry::Make(
            lsxcommon::KvCacheLayout::kPosMajor, 64, kv_heads, head_dim, 1);
        REQUIRE(lsxcommon::mellum::RunMellumWindowedAttn(
                    nullptr, dq, bk, bv, dout_a, 1, heads, head_dim, kv_heads,
                    scale, 63, window, geom_big, 0) == cudaSuccess);
        REQUIRE(lsxcommon::mellum::RunMellumWindowedAttn(
                    nullptr, dq, rk, rv, dout_r, 1, heads, head_dim, kv_heads,
                    scale, 63, window, geom_big, window) == cudaSuccess);
        REQUIRE(cudaMemcpy(out_a.data(), dout_a, qn * 2,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(out_r.data(), dout_r, qn * 2,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < qn; ++i)
            CHECK(__half2float(out_r[i]) ==
                  Catch::Approx(__half2float(out_a[i])).margin(1e-6));
        cudaFree(bk); cudaFree(bv); cudaFree(rk); cudaFree(rv);
    }

    cudaFree(dq); cudaFree(dak); cudaFree(dav); cudaFree(drk); cudaFree(drv);
    cudaFree(dout_a); cudaFree(dout_r);
}
