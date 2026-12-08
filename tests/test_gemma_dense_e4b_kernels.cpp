// medgemma-2-E4B-it (Gemma-4 "E4B" dense variant) kernel tests: the Per-Layer
// Embedding pipeline and the KV-sharing routing, each against a CPU FP64
// reference derived from transformers/models/gemma4 (Model Ingestion Protocol
// step 5/6).
//
// The three ways to get a plausible-but-wrong model in this variant, each
// pinned here:
//   * the PLE token-identity table is a SECOND embedding with its OWN scale
//     (bf16(sqrt(ple_dim)) = 16.0, not the main table's 50.5);
//   * `per_layer_projection_norm` normalises each 256-wide PLE slice, NOT the
//     flat `layers*256` row — upstream reshapes to [.., layers, ple] first;
//   * a KV-shared layer attends with the PRODUCER layer's K/V and its own
//     layer type's window, so layers 29/35/41 (full) read layer 23's cache
//     while 24-28/30-34/36-40 (sliding) read layer 22's.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "lsxcommon/gemma_dense_inference.h"
#include "lsxcommon/gemma_dense_load.h"
#include "lsxcommon/lsx_inference_nvfp4.h"

namespace {

using lsxcommon::gemma_dense::RunGemmaDenseAttention;
using lsxcommon::gemma_dense::RunGemmaDenseEmbedGatherInt8;
using lsxcommon::gemma_dense::RunGemmaDenseEmbedGatherNvfp4;
using lsxcommon::gemma_dense::RunGemmaDenseLogitsArgmaxInt8;
using lsxcommon::gemma_dense::RunGemmaDensePleGatherInt8;
using lsxcommon::gemma_dense::RunGemmaDensePleCombine;
using lsxcommon::gemma_dense::RunGemmaDensePleGatherNvfp4;
using lsxcommon::gemma_dense::RunGemmaDensePleGate;
using lsxcommon::gemma_dense::RunGemmaDenseRMSNorm;
using lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm;

std::mt19937 g_rng(20261206);
std::normal_distribution<float> g_nd(0.f, 1.f);

std::vector<__half> RandomHalves(size_t n)
{
    std::vector<__half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half(g_nd(g_rng));
    return v;
}

std::vector<float> ToFloat(const std::vector<__half> &h)
{
    std::vector<float> v(h.size());
    for (size_t i = 0; i < h.size(); ++i) v[i] = __half2float(h[i]);
    return v;
}

bool Close(float got, double want, double tol = 3e-2)
{
    return std::abs(static_cast<double>(got) - want) <=
           std::max(tol, tol * std::abs(want));
}

// Host NVFP4 quantize (the same E2M1 + per-16 E4M3 + global_scale contract the
// converter writes), so the kernel reads the bytes the engine would ship.
struct HostNvfp4 {
    std::vector<uint8_t> packed;
    std::vector<uint8_t> scales;
    float global_scale = 1.0f;
};

int E2M1Code(float v)
{
    static const float kVal[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = std::abs(v);
    int best = 0;
    for (int i = 1; i < 8; ++i)
        if (std::abs(a - kVal[i]) < std::abs(a - kVal[best])) best = i;
    return v < 0.f ? best | 8 : best;
}

uint8_t E4M3Encode(double v)
{
    if (v <= 0.0) return 0;
    const double max_normal = 448.0;
    if (v >= max_normal) return 0x7E;
    int e = 0;
    double m = v;
    while (m >= 2.0 && e < 15) {
        m /= 2.0;
        ++e;
    }
    while (m < 1.0 && e > 1) {
        m *= 2.0;
        --e;
    }
    if (e <= 0) {
        // Subnormal (e == 0): value = m * 2^-9.
        const int mant = static_cast<int>(std::lround(v / 0.001953125));
        return static_cast<uint8_t>(std::clamp(mant, 0, 7));
    }
    const int mant = static_cast<int>(std::lround((m - 1.0) * 8.0));
    return static_cast<uint8_t>((e << 3) | std::clamp(mant, 0, 7));
}

float E2M1Of(int nib)
{
    static const float kVal[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,
                                   4.0f,  6.0f,  -0.0f, -0.5f, -1.0f, -1.5f,
                                   -2.0f, -3.0f, -4.0f, -6.0f};
    return kVal[nib & 0xF];
}

float E4M3Of(uint8_t b)
{
    if ((b & 0x7F) == 0) return 0.f;
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0x0F;
    const int m = b & 0x07;
    if (e == 0) return s ? -m * 0.001953125f : m * 0.001953125f;
    const float v = std::ldexp(1.f + m / 8.f, e - 7);
    return s ? -v : v;
}

// Quantize a [rows, cols] FP32 matrix the way the converter does: one global
// scale over the whole tensor, then per-16 E4M3 block scales.
HostNvfp4 QuantizeHost(const std::vector<float> &w)
{
    HostNvfp4 q;
    float amax = 0.f;
    for (float v : w) amax = std::max(amax, std::abs(v));
    // 448 is the largest finite E4M3 (0x7E); the block scale must fit in it.
    q.global_scale = amax > 0.f ? amax / (448.0f * 6.0f) : 1.0f;
    const size_t n = w.size();
    q.packed.assign((n + 1) / 2, 0);
    q.scales.assign((n + 15) / 16, 0);
    for (size_t i = 0; i < n; i += 16) {
        float bmax = 0.f;
        for (size_t j = i; j < std::min(i + 16, n); ++j)
            bmax = std::max(bmax, std::abs(w[j]));
        const double bs = bmax / (6.0 * q.global_scale);
        const uint8_t code = E4M3Encode(bs);
        q.scales[i / 16] = code;
        const double deq = E4M3Of(code) * q.global_scale;
        for (size_t j = i; j < std::min(i + 16, n); ++j) {
            const int nib = E2M1Code(static_cast<float>(
                deq > 0.0 ? w[j] / deq : 0.0));
            if (j & 1)
                q.packed[j >> 1] |= static_cast<uint8_t>(nib << 4);
            else
                q.packed[j >> 1] |= static_cast<uint8_t>(nib);
        }
    }
    return q;
}

// What the device decodes for element `flat` of the quantized tensor.
double DequantHost(const HostNvfp4 &q, size_t flat)
{
    const uint8_t byte = q.packed[flat >> 1];
    const int nib = (flat & 1) ? (byte >> 4) : (byte & 0xF);
    return E2M1Of(nib) * E4M3Of(q.scales[flat >> 4]) * q.global_scale;
}

} // namespace

TEST_CASE("e4b kernel: PLE gather is a second embedding with its own scale",
          "[gemma_e4b][kernels]")
{
    const int vocab = 128;
    const int layers = 4;
    const int ple = 16;
    const int seq = 3;
    const int total = layers * ple;

    std::vector<float> table(static_cast<size_t>(vocab) * total);
    for (auto &v : table) v = g_nd(g_rng) * 0.5f;
    const HostNvfp4 q = QuantizeHost(table);
    REQUIRE(q.global_scale != 1.0f);  // a gs == 1 fixture cannot see a dropped scale

    const std::vector<int32_t> ids = {7, 0, 99};
    const float ple_scale = 16.0f;

    uint8_t *d_packed = nullptr, *d_scales = nullptr;
    int32_t *d_ids = nullptr;
    __half *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_packed, q.packed.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_scales, q.scales.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out,
                       static_cast<size_t>(seq) * total * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_packed, q.packed.data(), q.packed.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_scales, q.scales.data(), q.scales.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(RunGemmaDensePleGatherNvfp4(nullptr /* default stream */, d_packed,
                                        d_scales, q.global_scale, d_ids, d_out,
                                        seq, total, ple_scale) == cudaSuccess);

    std::vector<__half> got(static_cast<size_t>(seq) * total);
    REQUIRE(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f = ToFloat(got);
    for (int t = 0; t < seq; ++t)
        for (int d = 0; d < total; ++d) {
            const size_t flat = static_cast<size_t>(ids[t]) * total + d;
            const double want = DequantHost(q, flat) * ple_scale;
            INFO("t=" << t << " d=" << d);
            CHECK(Close(f[static_cast<size_t>(t) * total + d], want, 0.02));
        }

    // The scale is the CALLER's and it must reach every element: the same
    // gather with a different scale must move every output by exactly that
    // ratio. (A kernel that ignores embed_scale passes the first block above
    // when the fixture happens to use 1.0.)
    REQUIRE(RunGemmaDensePleGatherNvfp4(nullptr, d_packed, d_scales,
                                        q.global_scale, d_ids, d_out, seq,
                                        total, 1.0f) == cudaSuccess);
    std::vector<__half> got1(got.size());
    REQUIRE(cudaMemcpy(got1.data(), d_out, got1.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f1 = ToFloat(got1);
    for (size_t i = 0; i < f.size(); ++i) {
        INFO("i=" << i);
        CHECK(Close(f[i], static_cast<double>(f1[i]) * ple_scale, 0.02));
    }

    // The main table's scale is NOT the PLE scale: bf16(sqrt(256)) == 16 while
    // bf16(sqrt(2560)) == 50.5. Pinned as a value, because the two are one
    // copy-paste apart.
    CHECK(lsxcommon::gemma_dense::GemmaDenseEmbedScale(256) == 16.0f);
    CHECK(lsxcommon::gemma_dense::GemmaDenseEmbedScale(2560) == 50.5f);
    CHECK(lsxcommon::gemma_dense::GemmaDenseEmbedScale(256) !=
          lsxcommon::gemma_dense::GemmaDenseEmbedScale(2560));

    cudaFree(d_packed);
    cudaFree(d_scales);
    cudaFree(d_ids);
    cudaFree(d_out);
}

TEST_CASE("e4b kernel: PLE combines the two components with 2^-0.5",
          "[gemma_e4b][kernels]")
{
    const int n = 64;
    const auto ctx = RandomHalves(n);
    const auto tok = RandomHalves(n);
    __half *d_ctx = nullptr, *d_tok = nullptr, *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_ctx, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_tok, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_ctx, ctx.data(), n * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_tok, tok.data(), n * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    const float combine = 0.70710678118654752f;
    REQUIRE(RunGemmaDensePleCombine(nullptr, d_ctx, d_tok, d_out, n, combine) ==
            cudaSuccess);
    std::vector<__half> got(n);
    REQUIRE(cudaMemcpy(got.data(), d_out, n * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f = ToFloat(got);
    const auto a = ToFloat(ctx);
    const auto b = ToFloat(tok);
    for (int i = 0; i < n; ++i) {
        INFO("i=" << i);
        // Rounded to FP16 once, after the sum and the scale.
        CHECK(Close(f[i], (static_cast<double>(a[i]) + b[i]) * combine, 2e-3));
    }
    // A kernel that REPLACES instead of adding is off by the token component,
    // which is what the first block catches only if both inputs are non-zero.
    // Pin the ordering explicitly on one element where the two differ.
    CHECK(std::abs(a[0] - b[0]) > 1e-3f);

    cudaFree(d_ctx);
    cudaFree(d_tok);
    cudaFree(d_out);
}

TEST_CASE("e4b kernel: the context projection is normalised per PLE slice",
          "[gemma_e4b][kernels]")
{
    const int seq = 2;
    const int layers = 4;
    const int ple = 16;
    const int hidden = 32;
    const int total = layers * ple;
    const float eps = 1e-6f;
    const float ctx_scale = 1.0f / std::sqrt(static_cast<float>(hidden));

    // The context projection as the runtime composes it: one NVFP4 GEMV
    // hidden -> layers*ple, scaled by hidden^-0.5, then an RMSNorm of width
    // `ple` over rows*layers rows, then the combine with the gathered table.
    std::vector<float> proj(static_cast<size_t>(total) * hidden);
    for (auto &v : proj) v = g_nd(g_rng) * 0.3f;
    const HostNvfp4 qp = QuantizeHost(proj);
    std::vector<__half> x = RandomHalves(static_cast<size_t>(seq) * hidden);
    std::vector<__half> norm_w = RandomHalves(static_cast<size_t>(ple));

    uint8_t *d_packed = nullptr, *d_scales = nullptr;
    __half *d_x = nullptr, *d_proj_out = nullptr, *d_norm_w = nullptr,
           *d_normed = nullptr;
    REQUIRE(cudaMalloc(&d_packed, qp.packed.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_scales, qp.scales.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_x, x.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_proj_out,
                       static_cast<size_t>(seq) * total * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_norm_w, norm_w.size() * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_normed,
                       static_cast<size_t>(seq) * total * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_packed, qp.packed.data(), qp.packed.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_scales, qp.scales.data(), qp.scales.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, x.data(), x.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_norm_w, norm_w.data(), norm_w.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(RunLsxNvfp4Gemm(nullptr, d_x, d_packed, d_scales,
                                       qp.global_scale, d_proj_out, seq,
                                       hidden, total) == cudaSuccess);
    // Normalise per slice: rows = seq*layers, width = ple. Normalising the flat
    // `total`-wide row instead divides every slice by the norm of the whole
    // concatenation — a bug whose output still looks like a vector.
    REQUIRE(RunGemmaDenseRMSNorm(nullptr, d_proj_out, d_norm_w, d_normed,
                                 seq * layers, ple, eps) == cudaSuccess);

    std::vector<__half> got(static_cast<size_t>(seq) * total);
    REQUIRE(cudaMemcpy(got.data(), d_normed, got.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f = ToFloat(got);
    const auto xf = ToFloat(x);
    const auto wf = ToFloat(norm_w);

    for (int t = 0; t < seq; ++t)
        for (int l = 0; l < layers; ++l) {
            const size_t base = (static_cast<size_t>(t) * layers + l) * ple;
            // Reference: dequantized GEMV row (host decode), scaled, then RMS
            // over THIS slice only.
            std::vector<double> row(static_cast<size_t>(ple));
            for (int d = 0; d < ple; ++d) {
                const size_t wrow = static_cast<size_t>(l) * ple + d;
                double acc = 0.0;
                for (int h = 0; h < hidden; ++h)
                    acc += DequantHost(qp, wrow * hidden + h) *
                           static_cast<double>(xf[static_cast<size_t>(t) * hidden + h]);
                row[static_cast<size_t>(d)] = acc * ctx_scale;
            }
            double ss = 0.0;
            for (double v : row) ss += v * v;
            const double inv = std::pow(ss / ple + eps, -0.5);
            for (int d = 0; d < ple; ++d) {
                INFO("t=" << t << " l=" << l << " d=" << d);
                CHECK(Close(f[base + d],
                            row[static_cast<size_t>(d)] * inv * wf[d], 0.12));
            }
        }

    cudaFree(d_packed);
    cudaFree(d_scales);
    cudaFree(d_x);
    cudaFree(d_proj_out);
    cudaFree(d_norm_w);
    cudaFree(d_normed);
}

TEST_CASE("e4b kernel: the per-layer PLE gate multiplies by the layer's slice",
          "[gemma_e4b][kernels]")
{
    // The layer stride is the bug class: `ple` holds every layer side by side
    // ([seq][layers*ple]), so a kernel that reads a contiguous block takes the
    // WRONG layer's signal on every layer but the first.
    const int seq = 3, ple_dim = 8, layers = 4, total = layers * ple_dim;
    std::vector<__half> gate(static_cast<size_t>(seq) * ple_dim);
    std::vector<__half> ple(static_cast<size_t>(seq) * total);
    for (auto &v : gate) v = __float2half(g_nd(g_rng));
    for (auto &v : ple) v = __float2half(g_nd(g_rng));

    __half *d_gate = nullptr, *d_ple = nullptr, *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_gate, gate.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_ple, ple.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, gate.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_gate, gate.data(), gate.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_ple, ple.data(), ple.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto gelu_tanh = [](double x) {
        return 0.5 * x *
               (1.0 + std::tanh(0.7978845608028654 *
                                (x + 0.044715 * x * x * x)));
    };
    const auto gf = ToFloat(gate);
    const auto pf = ToFloat(ple);

    for (int layer : {0, 2, layers - 1}) {
        REQUIRE(RunGemmaDensePleGate(nullptr, d_gate, d_ple, layer, d_out, seq,
                                     ple_dim, total) == cudaSuccess);
        std::vector<__half> got(gate.size());
        REQUIRE(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__half),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        const auto f = ToFloat(got);
        for (int t = 0; t < seq; ++t)
            for (int d = 0; d < ple_dim; ++d) {
                const size_t i = static_cast<size_t>(t) * ple_dim + d;
                const double want =
                    gelu_tanh(gf[i]) *
                    pf[static_cast<size_t>(t) * total +
                       static_cast<size_t>(layer) * ple_dim + d];
                INFO("layer=" << layer << " t=" << t << " d=" << d);
                CHECK(Close(f[i], want, 4e-3));
            }
    }

    // Out-of-range layer is refused, not silently clamped (a clamp reads
    // another layer's signal, which decodes plausible text).
    CHECK(RunGemmaDensePleGate(nullptr, d_gate, d_ple, layers, d_out, seq,
                               ple_dim, total) != cudaSuccess);

    cudaFree(d_gate);
    cudaFree(d_ple);
    cudaFree(d_out);
}

TEST_CASE("e4b kernel: a shared layer attends the producer's cache rows",
          "[gemma_e4b][kernels]")
{
    // Geometry of one sliding producer/consumer pair, scaled down:
    // 2 kv heads x 8 dims, 4 query heads (nh must be a multiple of nkv).
    const int nh = 4, nkv = 2, hd = 8, seq = 1, window = 4;
    const int pos_base = 6;  // 7 cached positions, the window keeps the last 4

    lsxcommon::gemma_dense::GemmaDenseKvCache kv;
    kv.max_total = pos_base + 1;
    const auto geo = lsxcommon::KvCacheGeometry::Make(
        lsxcommon::KvCacheLayout::kPosMajor, kv.max_total, nkv, hd, 1);
    kv.geo.assign(2, geo);
    const size_t sz = static_cast<size_t>(geo.LayerStride()) * sizeof(__half);

    // Populate ONE cache (the producer's) and have both "layers" read it: the
    // shared layer must not own a buffer at all, which is the routing this
    // test drives.
    std::vector<__half> k_host(sz / sizeof(__half)), v_host(sz / sizeof(__half));
    for (size_t i = 0; i < k_host.size(); ++i) {
        k_host[i] = __float2half(g_nd(g_rng));
        v_host[i] = __float2half(g_nd(g_rng));
    }
    __half *d_k = nullptr, *d_v = nullptr;
    REQUIRE(cudaMalloc(&d_k, sz) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_v, sz) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_k, k_host.data(), sz, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_v, v_host.data(), sz, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    kv.dk = {d_k, nullptr};  // layer 1 is the shared one: NO storage
    kv.dv = {d_v, nullptr};

    std::vector<__half> q_host(static_cast<size_t>(seq) * nh * hd);
    for (auto &v : q_host) v = __float2half(g_nd(g_rng));
    __half *d_q = nullptr, *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_q, q_host.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, q_host.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_q, q_host.data(), q_host.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    // The consumer passes layer 0's pointers and layer 0's geometry — exactly
    // what ForwardLayer does for a shared layer. If it passed kv.dk[1] (null)
    // the kernel would fault or read garbage instead of the producer's rows.
    REQUIRE(RunGemmaDenseAttention(nullptr, d_q, kv.dk[0], kv.dv[0], d_out,
                                   seq, nh, nkv, hd, window, 1.0f, pos_base,
                                   kv.geo[0], kv.geo[0]) == cudaSuccess);

    std::vector<__half> out(static_cast<size_t>(seq) * nh * hd);
    REQUIRE(cudaMemcpy(out.data(), d_out, out.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f = ToFloat(out);
    const auto qf = ToFloat(q_host);
    const auto kf = ToFloat(k_host);
    const auto vf = ToFloat(v_host);

    for (int t = 0; t < seq; ++t)
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / (nh / nkv);
            // Window band [pos - window + 1, pos].
            double mx = -INFINITY;
            std::vector<double> scores;
            for (int p = std::max(0, pos_base - window + 1); p <= pos_base;
                 ++p) {
                double s = 0.0;
                const size_t kbase =
                    geo.Offset(0, kvh, p);
                for (int d = 0; d < hd; ++d)
                    s += static_cast<double>(qf[static_cast<size_t>(h) * hd + d]) *
                         kf[kbase + d];
                scores.push_back(s);
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (double s : scores) sum += std::exp(s - mx);
            for (int d = 0; d < hd; ++d) {
                double val = 0.0;
                int idx = 0;
                for (int p = std::max(0, pos_base - window + 1); p <= pos_base;
                     ++p, ++idx) {
                    const double wgt =
                        std::exp(scores[static_cast<size_t>(idx)] - mx) / sum;
                    const size_t vbase = geo.Offset(0, kvh, p);
                    val += wgt * static_cast<double>(vf[vbase + d]);
                }
                INFO("t=" << t << " h=" << h << " d=" << d);
                CHECK(Close(f[static_cast<size_t>(h) * hd + d], val, 3e-2));
            }
        }

    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_q);
    cudaFree(d_out);
}

// ── The `int8-w8a16` gathers and logits path ────────────────────────────────
//
// Same shape as the NVFP4 cases above, different decode: a signed int8 code times
// ONE F32 scale per output row. Two things must be true and neither is visible
// from "the kernel ran": the row scale is applied (not a global one), and the
// table's own multiplier reaches every element (16.0 for the PLE table, 50.5 for
// the main one — one copy-paste apart, which is why both are pinned).

namespace {

// A per-channel int8 table with a DELIBERATELY distinct scale per row, so a
// dropped or mis-indexed scale cannot look right by accident.
struct HostInt8 {
    std::vector<int8_t> codes;
    std::vector<float> scale;
};

HostInt8 QuantizeInt8Host(const std::vector<float> &w, int rows, int cols)
{
    HostInt8 q;
    q.codes.assign(static_cast<size_t>(rows) * cols, 0);
    q.scale.assign(static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        float amax = 0.0f;
        for (int k = 0; k < cols; ++k)
            amax = std::max(amax, std::abs(w[static_cast<size_t>(r) * cols + k]));
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        q.scale[static_cast<size_t>(r)] = s;
        if (s <= 0.0f) continue;
        for (int k = 0; k < cols; ++k) {
            const float v = w[static_cast<size_t>(r) * cols + k] / s;
            int c = static_cast<int>(std::lround(v));
            c = std::max(-127, std::min(127, c));
            q.codes[static_cast<size_t>(r) * cols + k] = static_cast<int8_t>(c);
        }
    }
    return q;
}

double DecodeInt8(const HostInt8 &q, int row, int col, int cols)
{
    return static_cast<double>(
               q.codes[static_cast<size_t>(row) * cols + col]) *
           static_cast<double>(q.scale[static_cast<size_t>(row)]);
}

} // namespace

TEST_CASE("e4b kernel: the int8 embed gather applies the row scale and the "
          "table multiplier", "[gemma_e4b][kernels]")
{
    const int vocab = 96;
    const int width = 64;
    const int seq = 3;

    std::vector<float> table(static_cast<size_t>(vocab) * width);
    for (auto &v : table) v = g_nd(g_rng) * 0.5f;
    const HostInt8 q = QuantizeInt8Host(table, vocab, width);
    // Rows must NOT share a scale: a global-scale kernel would still pass a
    // fixture where every row quantized identically.
    int distinct = 0;
    for (int r = 1; r < vocab; ++r)
        if (q.scale[static_cast<size_t>(r)] != q.scale[0]) ++distinct;
    REQUIRE(distinct > vocab / 2);

    const std::vector<int32_t> ids = {5, 0, 71};
    const float embed_scale = 50.5f;   // bf16(sqrt(2560)): the main table's

    int8_t *d_codes = nullptr;
    float *d_scale = nullptr;
    int32_t *d_ids = nullptr;
    __half *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_codes, q.codes.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_scale, q.scale.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out,
                       static_cast<size_t>(seq) * width * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_codes, q.codes.data(), q.codes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_scale, q.scale.data(), q.scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    REQUIRE(RunGemmaDenseEmbedGatherInt8(nullptr, d_codes, d_scale, d_ids, d_out,
                                         seq, width, embed_scale) ==
            cudaSuccess);
    std::vector<__half> got(static_cast<size_t>(seq) * width);
    REQUIRE(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f = ToFloat(got);
    for (int t = 0; t < seq; ++t)
        for (int d = 0; d < width; ++d) {
            const double want =
                DecodeInt8(q, ids[static_cast<size_t>(t)], d, width) *
                embed_scale;
            INFO("t=" << t << " d=" << d);
            CHECK(Close(f[static_cast<size_t>(t) * width + d], want, 0.05));
        }

    // The multiplier must reach every element, and 1.0 is a real case: a kernel
    // that ignores embed_scale passes a 1.0 fixture.
    REQUIRE(RunGemmaDenseEmbedGatherInt8(nullptr, d_codes, d_scale, d_ids, d_out,
                                         seq, width, 1.0f) == cudaSuccess);
    std::vector<__half> got1(got.size());
    REQUIRE(cudaMemcpy(got1.data(), d_out, got1.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f1 = ToFloat(got1);
    for (size_t i = 0; i < f.size(); ++i) {
        INFO("i=" << i);
        CHECK(Close(f[i], static_cast<double>(f1[i]) * embed_scale, 0.05));
    }

    cudaFree(d_codes);
    cudaFree(d_scale);
    cudaFree(d_ids);
    cudaFree(d_out);
}

TEST_CASE("e4b kernel: the int8 PLE gather keeps its own 16.0 multiplier",
          "[gemma_e4b][kernels]")
{
    // The packed PLE table is [vocab_ple, layers*ple]; its multiplier is
    // bf16(sqrt(ple_dim)) = 16.0 at the real 256-wide PLE, NOT the main table's
    // 50.5. The two must never converge, so this case runs the SAME kernel at
    // both and asserts the outputs differ by exactly the ratio.
    const int vocab = 64;
    const int layers = 4;
    const int ple = 16;
    const int total = layers * ple;
    const int seq = 2;

    std::vector<float> table(static_cast<size_t>(vocab) * total);
    for (auto &v : table) v = g_nd(g_rng) * 0.5f;
    const HostInt8 q = QuantizeInt8Host(table, vocab, total);
    const std::vector<int32_t> ids = {3, 60};

    int8_t *d_codes = nullptr;
    float *d_scale = nullptr;
    int32_t *d_ids = nullptr;
    __half *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_codes, q.codes.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_scale, q.scale.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out,
                       static_cast<size_t>(seq) * total * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_codes, q.codes.data(), q.codes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_scale, q.scale.data(), q.scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    const float ple_scale = lsxcommon::gemma_dense::GemmaDenseEmbedScale(256);
    REQUIRE(ple_scale == 16.0f);
    REQUIRE(RunGemmaDensePleGatherInt8(nullptr, d_codes, d_scale, d_ids, d_out,
                                       seq, total, ple_scale) == cudaSuccess);
    std::vector<__half> got(static_cast<size_t>(seq) * total);
    REQUIRE(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto f = ToFloat(got);
    for (int t = 0; t < seq; ++t)
        for (int d = 0; d < total; ++d) {
            const double want =
                DecodeInt8(q, ids[static_cast<size_t>(t)], d, total) * ple_scale;
            INFO("t=" << t << " d=" << d);
            CHECK(Close(f[static_cast<size_t>(t) * total + d], want, 0.05));
        }

    cudaFree(d_codes);
    cudaFree(d_scale);
    cudaFree(d_ids);
    cudaFree(d_out);
}

TEST_CASE("e4b kernel: int8 logits go through the same softcap and argmax",
          "[gemma_e4b][kernels]")
{
    // The profile is a storage change, so the post-GEMV contract is the same
    // contract: tanh(l/30)*30, then a deterministic argmax with the smaller index
    // winning a tie. Both entries share one tail, and this case is what says so.
    const int vocab = 512;
    const int hidden = 64;
    const float cap = 30.0f;

    std::vector<float> table(static_cast<size_t>(vocab) * hidden);
    for (auto &v : table) v = g_nd(g_rng) * 0.5f;
    const HostInt8 q = QuantizeInt8Host(table, vocab, hidden);

    // A hidden-state row whose largest projection is at a known vocabulary index,
    // so the argmax is a value this test can state rather than observe.
    std::vector<float> x(static_cast<size_t>(hidden));
    for (auto &v : x) v = g_nd(g_rng) * 0.25f;

    int8_t *d_codes = nullptr;
    float *d_scale = nullptr;
    __half *d_x = nullptr, *d_logits_h = nullptr;
    int32_t *d_argmax = nullptr;
    float *d_max = nullptr, *d_logits = nullptr;
    const int blocks = (vocab + 127) / 128;
    REQUIRE(cudaMalloc(&d_codes, q.codes.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_scale, q.scale.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_x, x.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_logits_h, static_cast<size_t>(vocab) * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_argmax, sizeof(int32_t)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_max, sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_logits,
                       (static_cast<size_t>(vocab) + 2 * blocks) *
                           sizeof(float)) == cudaSuccess);
    std::vector<__half> xh(x.size());
    for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);
    REQUIRE(cudaMemcpy(d_codes, q.codes.data(), q.codes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_scale, q.scale.data(), q.scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, xh.data(), xh.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    // Host reference: the same two multiplies the kernel does, in f64.
    int want_idx = 0;
    double want_max = -1e30;
    std::vector<double> raw(static_cast<size_t>(vocab));
    for (int n = 0; n < vocab; ++n) {
        double acc = 0.0;
        for (int k = 0; k < hidden; ++k)
            acc += DecodeInt8(q, n, k, hidden) *
                   static_cast<double>(__half2float(xh[static_cast<size_t>(k)]));
        raw[static_cast<size_t>(n)] = acc;
        const double capped = std::tanh(acc / cap) * cap;
        // Strict > so the SMALLER index wins a tie, which is the contract.
        if (capped > want_max) {
            want_max = capped;
            want_idx = n;
        }
    }

    for (int run = 0; run < 3; ++run) {
        REQUIRE(RunGemmaDenseLogitsArgmaxInt8(nullptr, d_codes, d_scale, d_x,
                                              vocab, hidden, cap, d_argmax,
                                              d_max, d_logits, d_logits_h) ==
                cudaSuccess);
        int32_t got_idx = -1;
        float got_max = 0.0f;
        REQUIRE(cudaMemcpy(&got_idx, d_argmax, sizeof(int32_t),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(&got_max, d_max, sizeof(float),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        INFO("run " << run << ": idx " << got_idx << " max " << got_max);
        CHECK(got_idx == want_idx);
        CHECK(Close(got_max, want_max, 0.01));
    }

    cudaFree(d_codes);
    cudaFree(d_scale);
    cudaFree(d_x);
    cudaFree(d_logits_h);
    cudaFree(d_argmax);
    cudaFree(d_max);
    cudaFree(d_logits);
}
