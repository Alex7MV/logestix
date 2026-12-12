// ZAYA kernel parity tests (CUDA). CPU oracles cover the source semantics:
// CCA convolution/recurrent state, delayed value path, L2-normalized partial
// RoPE, causal GQA, residual affines, skip-expert routing and NVFP4 experts.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/schema.h"
#include "lsxcommon/zaya_moe_convert.h"
#include "lsxcommon/zaya_moe_inference.h"
#include "test_zaya_moe_fixture.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace lsxcommon::zaya;

struct DevBuf {
    void *p = nullptr;
    explicit DevBuf(size_t bytes) { REQUIRE(cudaMalloc(&p, bytes) == cudaSuccess); }
    ~DevBuf() { if (p) cudaFree(p); }
    template <typename T> T *as() { return static_cast<T *>(p); }
};

float ToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
__nv_bfloat16 ToBf16(float v) { return __float2bfloat16_rn(v); }

std::vector<__nv_bfloat16> Bf(const std::vector<float> &v)
{
    std::vector<__nv_bfloat16> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = ToBf16(v[i]);
    return out;
}

template <typename T>
std::vector<T> Download(const T *d, size_t n)
{
    std::vector<T> out(n);
    REQUIRE(cudaMemcpy(out.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    return out;
}

template <typename T>
void Upload(const std::vector<T> &host, T *d)
{
    REQUIRE(cudaMemcpy(d, host.data(), host.size() * sizeof(T),
                       cudaMemcpyHostToDevice) == cudaSuccess);
}

float Bf16Round(float v) { return ToFloat(ToBf16(v)); }

std::vector<float> CpuGemm(const std::vector<float> &x,
                           const std::vector<float> &w, int rows, int in,
                           int out, bool bf16_out)
{
    std::vector<float> y(static_cast<size_t>(rows) * out, 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < out; ++o) {
            float acc = 0.0f;
            for (int k = 0; k < in; ++k)
                acc += Bf16Round(x[static_cast<size_t>(r) * in + k]) *
                       Bf16Round(w[static_cast<size_t>(o) * in + k]);
            if (bf16_out) acc = Bf16Round(acc);
            y[static_cast<size_t>(r) * out + o] = acc;
        }
    return y;
}

void CheckNear(const std::vector<float> &got, const std::vector<float> &want,
               float tol, const char *what)
{
    REQUIRE(got.size() == want.size());
    float worst = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - want[i]);
        if (d > worst) { worst = d; worst_i = i; }
    }
    INFO(what << " worst=" << worst << " at " << worst_i << " got "
              << (worst_i < got.size() ? got[worst_i] : 0.0f) << " want "
              << (worst_i < want.size() ? want[worst_i] : 0.0f));
    CHECK(worst <= tol);
}

// BF16-valued comparison: `ulps` units in the last place of the widest
// expected value. Used where the kernel and the oracle legally differ in
// reduction order (a warp-strided fp32 sum vs a sequential one) but must agree
// to the stored dtype's resolution.
void CheckNearUlps(const std::vector<float> &got,
                   const std::vector<float> &want, float ulps, const char *what)
{
    REQUIRE(got.size() == want.size());
    float peak = 1e-8f;
    for (float v : want) peak = std::max(peak, std::fabs(v));
    const float tol = ulps * peak / 128.0f; // BF16 carries 8 mantissa bits
    CheckNear(got, want, tol, what);
}

std::vector<float> DownloadBf16F(const __nv_bfloat16 *d, size_t n)
{
    auto raw = Download(d, n);
    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out[i] = ToFloat(raw[i]);
    return out;
}

ZayaDims ToyDims()
{
    ZayaDims d;
    d.hidden = 64;
    d.q_size = 64;
    d.kv_size = 32;
    d.heads = 4;
    d.kv_heads = 2;
    d.head_dim = 16;
    d.intermediate = 32;
    d.experts = 4;
    d.top_k = 1;
    d.router_classes = 5;
    d.router_hidden = 16;
    d.cca_time0 = 2;
    d.cca_time1 = 2;
    d.conv_kernel = 2;
    d.conv_channels = 96;
    d.rotary_dim = 8;
    d.vocab = 128;
    d.rms_eps = 1e-5f;
    d.rope_theta = 5000000.0f;
    return d;
}

struct ToyLayer {
    ZayaDims d = ToyDims();
    ZayaLayerWeights w;
    std::vector<DevBuf *> owned;
    // Host copies of every plane the CPU oracles re-derive, so a test can
    // reproduce the exact BF16 values the kernels read.
    std::map<std::string, std::vector<float>> host;

    static std::vector<float> Fill(std::vector<int64_t> shape, float scale,
                                  int seed)
    {
        int64_t n = 1;
        for (auto x : shape) n *= x;
        std::vector<float> v(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
            v[static_cast<size_t>(i)] =
                scale * static_cast<float>((i * 7 + seed * 13) % 23 - 11);
        return v;
    }
    const __nv_bfloat16 *Named(const char *name, std::vector<int64_t> shape,
                               float scale, int seed)
    {
        auto v = Fill(shape, scale, seed);
        host[name] = v;
        auto *b = new DevBuf(v.size() * sizeof(__nv_bfloat16));
        owned.push_back(b);
        const auto h = Bf(v);
        Upload(h, b->as<__nv_bfloat16>());
        return b->as<__nv_bfloat16>();
    }
    const float *NamedF32(const char *name, std::vector<int64_t> shape,
                          float scale, int seed)
    {
        auto v = Fill(shape, scale, seed);
        host[name] = v;
        auto *b = new DevBuf(v.size() * sizeof(float));
        owned.push_back(b);
        Upload(v, b->as<float>());
        return b->as<float>();
    }

    ToyLayer()
    {
        const int H = d.hidden, Q = d.q_size, KV = d.kv_size,
                  C = d.conv_channels;
        const int R = d.router_hidden, E = d.router_classes;
        const int cpg = C / (d.heads + d.kv_heads);
        w.input_norm = Named("input_norm", {H}, 0.02f, 1);
        w.post_attention_norm = Named("post_attention_norm", {H}, 0.02f, 2);
        w.q_proj = Named("q_proj", {Q, H}, 0.02f, 3);
        w.k_proj = Named("k_proj", {KV, H}, 0.02f, 4);
        w.v_current = Named("v_current", {KV / 2, H}, 0.02f, 5);
        w.v_delayed = Named("v_delayed", {KV / 2, H}, 0.02f, 6);
        w.o_proj = Named("o_proj", {H, Q}, 0.02f, 7);
        w.conv_depthwise_w =
            Named("conv_depthwise_w", {C, 1, d.cca_time0}, 0.08f, 8);
        w.conv_depthwise_b = Named("conv_depthwise_b", {C}, 0.01f, 9);
        w.conv_grouped_w =
            Named("conv_grouped_w", {C, cpg, d.cca_time1}, 0.03f, 10);
        w.conv_grouped_b = Named("conv_grouped_b", {C}, 0.01f, 11);
        w.qk_temp = Named("qk_temp", {d.kv_heads}, 0.1f, 12);
        w.post_attn_residual_scale =
            Named("post_attn_residual_scale", {H}, 0.2f, 13);
        w.post_attn_residual_bias =
            Named("post_attn_residual_bias", {H}, 0.01f, 14);
        w.post_attn_hidden_scale =
            Named("post_attn_hidden_scale", {H}, 0.2f, 15);
        w.post_attn_hidden_bias =
            Named("post_attn_hidden_bias", {H}, 0.01f, 16);
        w.post_mlp_residual_scale =
            Named("post_mlp_residual_scale", {H}, 0.2f, 17);
        w.post_mlp_residual_bias =
            Named("post_mlp_residual_bias", {H}, 0.01f, 18);
        w.post_mlp_hidden_scale =
            Named("post_mlp_hidden_scale", {H}, 0.2f, 19);
        w.post_mlp_hidden_bias =
            Named("post_mlp_hidden_bias", {H}, 0.01f, 20);
        w.router_down_w = Named("router_down_w", {R, H}, 0.02f, 21);
        w.router_down_b = Named("router_down_b", {R}, 0.01f, 22);
        w.router_state_scale = Named("router_state_scale", {R}, 0.2f, 23);
        w.router_norm_w = Named("router_norm_w", {R}, 0.02f, 24);
        w.router_fc1_w = Named("router_fc1_w", {R, R}, 0.04f, 25);
        w.router_fc1_b = Named("router_fc1_b", {R}, 0.01f, 26);
        w.router_fc2_w = Named("router_fc2_w", {R, R}, 0.04f, 27);
        w.router_fc2_b = Named("router_fc2_b", {R}, 0.01f, 28);
        w.router_out_w = Named("router_out_w", {E, R}, 0.04f, 29);
        w.router_balancing = NamedF32("router_balancing", {E}, 0.0f, 30);
    }
    ~ToyLayer()
    {
        for (auto *p : owned) delete p;
    }
};

struct ConvertedFixture {
    fs::path in = fs::temp_directory_path() / "lsx_zaya_kernels_in";
    fs::path out = fs::temp_directory_path() / "lsx_zaya_kernels_out";
    ZayaPinnedWeights pw;
    ZayaDims dims;
    bool ready = false;

    explicit ConvertedFixture(
        lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kNvFp4)
    {
        fs::remove_all(in);
        fs::remove_all(out);
        REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
        auto st = lsxcommon::zaya::ConvertZayaModel(in.string(), out.string(),
                                                     profile);
        INFO(st.ToString());
        REQUIRE(st.ok());
        std::string err;
        REQUIRE(LoadZayaWeights(out.string(), pw, nullptr, err));
        INFO(err);
        dims = DimsFromTopology(pw.top);
        ready = true;
    }
    ~ConvertedFixture()
    {
        if (ready) pw.Free();
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
    }
};

// CPU reference for ZayaCCAProjection.forward (single-element batch): the two
// causal convolutions over the concatenated q|k channel stream (x[-1] and x[-2]
// are zero on the first call), the q/k residual paths and the delayed value
// path, with the source's BF16 rounding after every stage.
struct CcaOracle {
    std::vector<float> q, k, v;
};

CcaOracle CpuCca(const ToyLayer &toy, const std::vector<float> &x, int seq)
{
    const ZayaDims &d = toy.d;
    const int H = d.hidden, Q = d.q_size, KV = d.kv_size, C = d.conv_channels;
    const int hd = d.head_dim, heads = d.heads, kv_heads = d.kv_heads;
    const int group = heads / kv_heads, K = d.conv_kernel;
    const int cpg = C / (heads + kv_heads), vw = KV / 2;
    auto W = [&](const char *n) { return toy.host.at(n); };

    const auto qraw = CpuGemm(x, W("q_proj"), seq, H, Q, true);
    const auto kraw = CpuGemm(x, W("k_proj"), seq, H, KV, true);

    // conv input: K zero history rows, then the raw q|k rows
    std::vector<float> cin(static_cast<size_t>(seq + K) * C, 0.0f);
    for (int t = 0; t < seq; ++t) {
        for (int c = 0; c < Q; ++c)
            cin[static_cast<size_t>(t + K) * C + c] =
                qraw[static_cast<size_t>(t) * Q + c];
        for (int c = 0; c < KV; ++c)
            cin[static_cast<size_t>(t + K) * C + Q + c] =
                kraw[static_cast<size_t>(t) * KV + c];
    }

    const auto &dw = W("conv_depthwise_w");
    const auto &db = W("conv_depthwise_b");
    std::vector<float> dout(static_cast<size_t>(seq + K - 1) * C, 0.0f);
    for (int t = 0; t < seq + K - 1; ++t)
        for (int c = 0; c < C; ++c) {
            float acc = Bf16Round(db[c]);
            for (int j = 0; j < K; ++j)
                acc += Bf16Round(dw[static_cast<size_t>(c) * K + j]) *
                       cin[static_cast<size_t>(t + j) * C + c];
            dout[static_cast<size_t>(t) * C + c] = Bf16Round(acc);
        }

    const auto &gw = W("conv_grouped_w");
    const auto &gb = W("conv_grouped_b");
    std::vector<float> gout(static_cast<size_t>(seq) * C, 0.0f);
    for (int t = 0; t < seq; ++t)
        for (int oc = 0; oc < C; ++oc) {
            const int gbase = (oc / cpg) * cpg;
            float acc = Bf16Round(gb[oc]);
            for (int j = 0; j < K; ++j)
                for (int g = 0; g < cpg; ++g)
                    acc += Bf16Round(
                               gw[(static_cast<size_t>(oc) * cpg + g) * K + j]) *
                           dout[static_cast<size_t>(t + j) * C + gbase + g];
            gout[static_cast<size_t>(t) * C + oc] = Bf16Round(acc);
        }

    CcaOracle out;
    out.q.assign(static_cast<size_t>(seq) * Q, 0.0f);
    std::vector<float> qres(static_cast<size_t>(seq) * Q, 0.0f);
    for (int t = 0; t < seq; ++t)
        for (int h = 0; h < heads; ++h)
            for (int dd = 0; dd < hd; ++dd) {
                const size_t i = static_cast<size_t>(t) * Q + h * hd + dd;
                const size_t kb = static_cast<size_t>(t) * KV +
                                  (h / group) * hd + dd;
                const float mixed = 0.5f * Bf16Round(qraw[i] + kraw[kb]);
                qres[i] = mixed;
                out.q[i] = Bf16Round(gout[static_cast<size_t>(t) * C +
                                          h * hd + dd] +
                                     mixed);
            }

    out.k.assign(static_cast<size_t>(seq) * KV, 0.0f);
    for (int t = 0; t < seq; ++t)
        for (int kh = 0; kh < kv_heads; ++kh)
            for (int dd = 0; dd < hd; ++dd) {
                float acc = 0.0f;
                for (int g = 0; g < group; ++g)
                    acc += qres[static_cast<size_t>(t) * Q +
                                (kh * group + g) * hd + dd];
                const float mean = Bf16Round(acc / static_cast<float>(group));
                out.k[static_cast<size_t>(t) * KV + kh * hd + dd] = Bf16Round(
                    gout[static_cast<size_t>(t) * C + Q + kh * hd + dd] + mean);
            }

    const auto vcur = CpuGemm(x, W("v_current"), seq, H, vw, true);
    const auto vdel = CpuGemm(x, W("v_delayed"), seq, H, vw, true);
    out.v.assign(static_cast<size_t>(seq) * KV, 0.0f);
    for (int t = 0; t < seq; ++t)
        for (int c = 0; c < vw; ++c) {
            out.v[static_cast<size_t>(t) * KV + c] =
                vcur[static_cast<size_t>(t) * vw + c];
            out.v[static_cast<size_t>(t) * KV + vw + c] =
                (t == 0) ? 0.0f
                         : vdel[static_cast<size_t>(t - 1) * vw + c];
        }
    return out;
}

} // namespace

TEST_CASE("zaya input affine and RMSNorm match the source formula",
          "[zaya-moe-kernels]")
{
    const auto d = ToyDims();
    const int seq = 3, H = d.hidden;
    std::vector<float> embed_f(static_cast<size_t>(d.vocab) * H);
    std::vector<float> scale_f(H), bias_f(H), weight_f(H), ids_f(seq);
    for (int i = 0; i < d.vocab * H; ++i) embed_f[i] = 0.001f * (i % 31 - 15);
    for (int i = 0; i < H; ++i) {
        scale_f[i] = 0.5f + 0.01f * i;
        bias_f[i] = 0.001f * (i - 32);
        weight_f[i] = 0.5f + 0.005f * i;
    }
    std::vector<int32_t> ids = {2, 7, 106};
    auto embed = Bf(embed_f), scale = Bf(scale_f), bias = Bf(bias_f),
         weight = Bf(weight_f);
    DevBuf de(embed.size() * 2), ds(scale.size() * 2), db(bias.size() * 2),
        dw(weight.size() * 2), di(ids.size() * 4), dout(seq * H * 4),
        dnorm(seq * H * 2);
    Upload(embed, de.as<__nv_bfloat16>());
    Upload(scale, ds.as<__nv_bfloat16>());
    Upload(bias, db.as<__nv_bfloat16>());
    Upload(weight, dw.as<__nv_bfloat16>());
    Upload(ids, di.as<int32_t>());

    REQUIRE(RunZayaInputAffine(nullptr, de.as<__nv_bfloat16>(),
                               ds.as<__nv_bfloat16>(),
                               db.as<__nv_bfloat16>(), di.as<int32_t>(),
                               dout.as<float>(), seq, d) == cudaSuccess);
    REQUIRE(RunZayaRmsNorm(nullptr, dout.as<float>(), dw.as<__nv_bfloat16>(),
                           dnorm.as<__nv_bfloat16>(), seq, H, d.rms_eps) ==
            cudaSuccess);

    std::vector<float> affine_want(static_cast<size_t>(seq) * H);
    std::vector<float> norm_want(static_cast<size_t>(seq) * H);
    for (int t = 0; t < seq; ++t) {
        const int id = ids[t];
        float sum = 0.0f;
        for (int i = 0; i < H; ++i) {
            const float e = Bf16Round(embed_f[static_cast<size_t>(id) * H + i]);
            const float v = Bf16Round((Bf16Round(e + Bf16Round(bias_f[i]))) *
                                      Bf16Round(scale_f[i]));
            affine_want[static_cast<size_t>(t) * H + i] = v;
            sum += v * v;
        }
        const float inv = 1.0f / std::sqrt(sum / H + d.rms_eps);
        for (int i = 0; i < H; ++i) {
            const float x = affine_want[static_cast<size_t>(t) * H + i] * inv;
            norm_want[static_cast<size_t>(t) * H + i] =
                Bf16Round(Bf16Round(x) * Bf16Round(weight_f[i]));
        }
    }
    CheckNear(Download(dout.as<float>(), affine_want.size()), affine_want,
              1e-5f, "input affine");
    // The affine is elementwise, so it must be exact; the normalization sums a
    // row whose fp32 reduction order is free, so one BF16 ulp per element.
    CheckNearUlps(DownloadBf16F(dnorm.as<__nv_bfloat16>(), norm_want.size()),
                  norm_want, 2.0f, "rms norm");

    // A zero row normalizes to exactly zero (variance 0, weight times zero).
    DevBuf dzero(static_cast<size_t>(seq) * H * 4);
    REQUIRE(cudaMemset(dzero.p, 0, static_cast<size_t>(seq) * H * 4) ==
            cudaSuccess);
    REQUIRE(RunZayaRmsNorm(nullptr, dzero.as<float>(), dw.as<__nv_bfloat16>(),
                           dnorm.as<__nv_bfloat16>(), seq, H, d.rms_eps) ==
            cudaSuccess);
    auto zero_norm = Download(dnorm.as<__nv_bfloat16>(),
                              static_cast<size_t>(seq) * H);
    for (auto v : zero_norm) CHECK(ToFloat(v) == 0.0f);
}

TEST_CASE("zaya CCA matches the direct convolution formula",
          "[zaya-moe-kernels]")
{
    ToyLayer toy;
    const auto d = toy.d;
    const int H = d.hidden, Q = d.q_size, KV = d.kv_size;
    for (int seq : {1, 2, 5}) {
        std::vector<float> x_f(static_cast<size_t>(seq) * H);
        for (int i = 0; i < seq * H; ++i) x_f[i] = 0.01f * (i % 29 - 14);
        auto x = Bf(x_f);
        DevBuf dx(x.size() * 2);
        Upload(x, dx.as<__nv_bfloat16>());
        ZayaCcaState state;
        REQUIRE(state.Allocate(d, 1, nullptr) == cudaSuccess);
        ZayaWorkspace ws;
        REQUIRE(EnsureZayaWorkspace(ws, d, seq) == cudaSuccess);
        REQUIRE(RunZayaCca(nullptr, toy.w, dx.as<__nv_bfloat16>(), 0, seq, d,
                           state, ws) == cudaSuccess);

        const auto want = CpuCca(toy, x_f, seq);
        INFO("seq = " << seq);
        CheckNearUlps(DownloadBf16F(ws.d_q, static_cast<size_t>(seq) * Q),
                      want.q, 2.0f, "cca q");
        CheckNearUlps(DownloadBf16F(ws.d_k, static_cast<size_t>(seq) * KV),
                      want.k, 2.0f, "cca k");
        CheckNearUlps(DownloadBf16F(ws.d_v, static_cast<size_t>(seq) * KV),
                      want.v, 2.0f, "cca v");
        state.Free();
        ws.Free();
    }
}

TEST_CASE("zaya CCA incremental decode reproduces the prefill rows exactly",
          "[zaya-moe-kernels]")
{
    ToyLayer toy;
    const auto d = toy.d;
    const int seq = 5, H = d.hidden, Q = d.q_size, KV = d.kv_size;
    std::vector<float> x_f(static_cast<size_t>(seq) * H);
    for (int i = 0; i < seq * H; ++i) x_f[i] = 0.01f * (i % 29 - 14);
    auto x = Bf(x_f);
    DevBuf dx(x.size() * 2);
    Upload(x, dx.as<__nv_bfloat16>());

    ZayaCcaState prefill_state, decode_state;
    REQUIRE(prefill_state.Allocate(d, 1, nullptr) == cudaSuccess);
    REQUIRE(decode_state.Allocate(d, 1, nullptr) == cudaSuccess);
    ZayaWorkspace ws_prefill, ws_decode;
    REQUIRE(EnsureZayaWorkspace(ws_prefill, d, seq) == cudaSuccess);
    REQUIRE(EnsureZayaWorkspace(ws_decode, d, 1) == cudaSuccess);

    REQUIRE(RunZayaCca(nullptr, toy.w, dx.as<__nv_bfloat16>(), 0, seq, d,
                       prefill_state, ws_prefill) == cudaSuccess);
    const auto q_pre = Download(ws_prefill.d_q, static_cast<size_t>(seq) * Q);
    const auto k_pre = Download(ws_prefill.d_k, static_cast<size_t>(seq) * KV);
    const auto v_pre = Download(ws_prefill.d_v, static_cast<size_t>(seq) * KV);

    // Replay one token at a time: the CCA state must yield the same rows.
    std::vector<__nv_bfloat16> q_dec(static_cast<size_t>(seq) * Q);
    std::vector<__nv_bfloat16> k_dec(static_cast<size_t>(seq) * KV);
    std::vector<__nv_bfloat16> v_dec(static_cast<size_t>(seq) * KV);
    for (int t = 0; t < seq; ++t) {
        REQUIRE(RunZayaCca(nullptr, toy.w,
                           dx.as<__nv_bfloat16>() +
                               static_cast<size_t>(t) * H,
                           0, 1, d, decode_state, ws_decode) == cudaSuccess);
        const auto q1 = Download(ws_decode.d_q, static_cast<size_t>(Q));
        const auto k1 = Download(ws_decode.d_k, static_cast<size_t>(KV));
        const auto v1 = Download(ws_decode.d_v, static_cast<size_t>(KV));
        std::copy(q1.begin(), q1.end(),
                  q_dec.begin() + static_cast<size_t>(t) * Q);
        std::copy(k1.begin(), k1.end(),
                  k_dec.begin() + static_cast<size_t>(t) * KV);
        std::copy(v1.begin(), v1.end(),
                  v_dec.begin() + static_cast<size_t>(t) * KV);
    }
    for (size_t i = 0; i < q_pre.size(); ++i) REQUIRE(q_dec[i] == q_pre[i]);
    for (size_t i = 0; i < k_pre.size(); ++i) REQUIRE(k_dec[i] == k_pre[i]);
    for (size_t i = 0; i < v_pre.size(); ++i) REQUIRE(v_dec[i] == v_pre[i]);

    // ... and the persisted convolution / delayed-value state is identical.
    const int C = d.conv_channels, K = d.conv_kernel, vw = KV / 2;
    const size_t hist = static_cast<size_t>(K) * C;
    auto hist_pre = Download(prefill_state.d_qk_history, hist);
    auto hist_dec = Download(decode_state.d_qk_history, hist);
    for (size_t i = 0; i < hist; ++i) REQUIRE(hist_dec[i] == hist_pre[i]);
    auto vd_pre = Download(prefill_state.d_v_delayed, vw);
    auto vd_dec = Download(decode_state.d_v_delayed, vw);
    for (size_t i = 0; i < static_cast<size_t>(vw); ++i)
        REQUIRE(vd_dec[i] == vd_pre[i]);

    prefill_state.Free();
    decode_state.Free();
    ws_prefill.Free();
    ws_decode.Free();
}

TEST_CASE("zaya qk L2 norm and partial RoPE use the right head geometry",
          "[zaya-moe-kernels]")
{
    const auto d = ToyDims();
    const int seq = 2, Q = d.q_size, KV = d.kv_size;
    std::vector<float> q_f(static_cast<size_t>(seq) * Q);
    std::vector<float> k_f(static_cast<size_t>(seq) * KV);
    std::vector<float> temp_f(d.kv_heads);
    for (int i = 0; i < seq * Q; ++i) q_f[i] = 0.02f * (i % 17 - 8);
    for (int i = 0; i < seq * KV; ++i) k_f[i] = 0.03f * (i % 13 - 6);
    for (int i = 0; i < d.kv_heads; ++i) temp_f[i] = 0.75f + 0.25f * i;
    auto q = Bf(q_f), k = Bf(k_f), temp = Bf(temp_f);
    DevBuf dq(q.size() * 2), dk(k.size() * 2), dt(temp.size() * 2),
        dpos(seq * 4);
    Upload(q, dq.as<__nv_bfloat16>());
    Upload(k, dk.as<__nv_bfloat16>());
    Upload(temp, dt.as<__nv_bfloat16>());
    std::vector<int32_t> pos = {5, 9};
    Upload(pos, dpos.as<int32_t>());
    REQUIRE(RunZayaQkL2NormRope(nullptr, dq.as<__nv_bfloat16>(),
                                dk.as<__nv_bfloat16>(),
                                dt.as<__nv_bfloat16>(), dpos.as<int32_t>(), seq,
                                d) == cudaSuccess);
    auto q_got = Download(dq.as<__nv_bfloat16>(), q.size());
    auto k_got = Download(dk.as<__nv_bfloat16>(), k.size());

    std::vector<float> q_want(q.size()), k_want(k.size());
    for (int t = 0; t < seq; ++t) {
        for (int h = 0; h < d.heads; ++h) {
            float norm = 0.0f;
            const int base = (t * d.heads + h) * d.head_dim;
            for (int j = 0; j < d.head_dim; ++j) {
                const float v = Bf16Round(q_f[base + j]);
                norm += v * v;
            }
            const float scale = std::sqrt(static_cast<float>(d.head_dim)) /
                                std::max(std::sqrt(norm),
                                         std::numeric_limits<float>::epsilon());
            for (int j = 0; j < d.head_dim; ++j) {
                float v = Bf16Round(q_f[base + j]) * scale;
                if (j < d.rotary_dim) {
                    const int pair = j % (d.rotary_dim / 2);
                    const int other = (j < d.rotary_dim / 2)
                                          ? j + d.rotary_dim / 2
                                          : j - d.rotary_dim / 2;
                    const float ov = Bf16Round(q_f[base + other]) * scale;
                    const float freq =
                        std::pow(d.rope_theta,
                                 -2.0f * pair / static_cast<float>(d.rotary_dim));
                    const float angle = pos[t] * freq;
                    const float rot = (j < d.rotary_dim / 2)
                                          ? v * std::cos(angle) -
                                                ov * std::sin(angle)
                                          : v * std::cos(angle) +
                                                ov * std::sin(angle);
                    v = Bf16Round(rot);
                } else {
                    v = Bf16Round(v);
                }
                q_want[base + j] = v;
            }
        }
        for (int h = 0; h < d.kv_heads; ++h) {
            float norm = 0.0f;
            const int base = (t * d.kv_heads + h) * d.head_dim;
            for (int j = 0; j < d.head_dim; ++j) {
                const float v = Bf16Round(k_f[base + j]);
                norm += v * v;
            }
            const float scale = std::sqrt(static_cast<float>(d.head_dim)) /
                                std::max(std::sqrt(norm),
                                         std::numeric_limits<float>::epsilon());
            for (int j = 0; j < d.head_dim; ++j) {
                float v = Bf16Round(k_f[base + j]) * scale *
                          Bf16Round(temp_f[h]);
                if (j < d.rotary_dim) {
                    const int pair = j % (d.rotary_dim / 2);
                    const int other = (j < d.rotary_dim / 2)
                                          ? j + d.rotary_dim / 2
                                          : j - d.rotary_dim / 2;
                    const float ov = Bf16Round(k_f[base + other]) * scale *
                                     Bf16Round(temp_f[h]);
                    const float freq =
                        std::pow(d.rope_theta,
                                 -2.0f * pair / static_cast<float>(d.rotary_dim));
                    const float angle = pos[t] * freq;
                    const float rot = (j < d.rotary_dim / 2)
                                          ? v * std::cos(angle) -
                                                ov * std::sin(angle)
                                          : v * std::cos(angle) +
                                                ov * std::sin(angle);
                    v = Bf16Round(rot);
                } else {
                    v = Bf16Round(v);
                }
                k_want[base + j] = v;
            }
        }
    }
    std::vector<float> q_got_f(q_got.size()), k_got_f(k_got.size());
    for (size_t i = 0; i < q_got.size(); ++i) q_got_f[i] = ToFloat(q_got[i]);
    for (size_t i = 0; i < k_got.size(); ++i) k_got_f[i] = ToFloat(k_got[i]);
    CheckNear(q_got_f, q_want, 0.03f, "q norm+rope");
    CheckNear(k_got_f, k_want, 0.03f, "k norm+rope");
}

TEST_CASE("zaya causal GQA attention matches an explicit softmax",
          "[zaya-moe-kernels]")
{
    const auto d = ToyDims();
    const int seq = 3, Q = d.q_size, KV = d.kv_size;
    std::vector<float> q_f(static_cast<size_t>(seq) * Q);
    std::vector<float> k_f(static_cast<size_t>(seq) * KV);
    std::vector<float> v_f(static_cast<size_t>(seq) * KV);
    for (int i = 0; i < seq * Q; ++i) q_f[i] = 0.02f * (i % 19 - 9);
    for (int i = 0; i < seq * KV; ++i) {
        k_f[i] = 0.02f * (i % 11 - 5);
        v_f[i] = 0.03f * (i % 7 - 3);
    }
    auto q = Bf(q_f), k = Bf(k_f), v = Bf(v_f);
    DevBuf dq(q.size() * 2), dk(k.size() * 2), dv(v.size() * 2),
        dout(static_cast<size_t>(seq) * Q * 2);
    Upload(q, dq.as<__nv_bfloat16>());
    Upload(k, dk.as<__nv_bfloat16>());
    Upload(v, dv.as<__nv_bfloat16>());
    ZayaKvCache cache;
    REQUIRE(cache.Allocate(d, 1, 8, nullptr) == cudaSuccess);
    REQUIRE(RunZayaAttention(nullptr, dq.as<__nv_bfloat16>(),
                             dk.as<__nv_bfloat16>(),
                             dv.as<__nv_bfloat16>(),
                             dout.as<__nv_bfloat16>(), cache, 0, seq, 0, d) ==
            cudaSuccess);
    cache.rows = seq;
    auto got = Download(dout.as<__nv_bfloat16>(), static_cast<size_t>(seq) * Q);
    std::vector<float> got_f(got.size());
    for (size_t i = 0; i < got.size(); ++i) got_f[i] = ToFloat(got[i]);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d.head_dim));
    std::vector<float> want(static_cast<size_t>(seq) * Q, 0.0f);
    for (int t = 0; t < seq; ++t) {
        for (int h = 0; h < d.heads; ++h) {
            const int kvh = h / (d.heads / d.kv_heads);
            std::vector<float> score(t + 1);
            float maxv = -1e30f;
            for (int s = 0; s <= t; ++s) {
                float dot = 0.0f;
                for (int j = 0; j < d.head_dim; ++j) {
                    const float qv =
                        Bf16Round(q_f[(t * d.heads + h) * d.head_dim + j]);
                    const float kv =
                        Bf16Round(k_f[(s * d.kv_heads + kvh) * d.head_dim + j]);
                    dot += qv * kv;
                }
                score[s] = dot * attn_scale;
                maxv = std::max(maxv, score[s]);
            }
            float den = 0.0f;
            for (float &s : score) { s = std::exp(s - maxv); den += s; }
            for (int j = 0; j < d.head_dim; ++j) {
                float acc = 0.0f;
                for (int s = 0; s <= t; ++s)
                    acc += (score[s] / den) *
                           Bf16Round(v_f[(s * d.kv_heads + kvh) *
                                             d.head_dim +
                                         j]);
                want[(t * d.heads + h) * d.head_dim + j] = Bf16Round(acc);
            }
        }
    }
    CheckNear(got_f, want, 0.03f, "attention");

    // One decode step after that prefill: the new token attends to every cached
    // position, so the persistent cache must be read, not just written.
    std::vector<float> qn_f(Q), kn_f(KV), vn_f(KV);
    for (int i = 0; i < Q; ++i) qn_f[i] = 0.02f * (i % 23 - 11);
    for (int i = 0; i < KV; ++i) {
        kn_f[i] = 0.02f * (i % 13 - 6);
        vn_f[i] = 0.03f * (i % 5 - 2);
    }
    auto qn = Bf(qn_f), kn = Bf(kn_f), vn = Bf(vn_f);
    DevBuf dqn(qn.size() * 2), dkn(kn.size() * 2), dvn(vn.size() * 2),
        doutn(static_cast<size_t>(Q) * 2);
    Upload(qn, dqn.as<__nv_bfloat16>());
    Upload(kn, dkn.as<__nv_bfloat16>());
    Upload(vn, dvn.as<__nv_bfloat16>());
    REQUIRE(RunZayaAttention(nullptr, dqn.as<__nv_bfloat16>(),
                             dkn.as<__nv_bfloat16>(),
                             dvn.as<__nv_bfloat16>(),
                             doutn.as<__nv_bfloat16>(), cache, 0, 1, seq, d) ==
            cudaSuccess);
    auto got_n = Download(doutn.as<__nv_bfloat16>(), static_cast<size_t>(Q));
    std::vector<float> want_n(static_cast<size_t>(Q), 0.0f);
    for (int h = 0; h < d.heads; ++h) {
        const int kvh = h / (d.heads / d.kv_heads);
        std::vector<float> score(seq + 1);
        float maxv = -1e30f;
        for (int s = 0; s <= seq; ++s) {
            float dot = 0.0f;
            for (int j = 0; j < d.head_dim; ++j) {
                const float qv = Bf16Round(qn_f[h * d.head_dim + j]);
                const float kv =
                    (s < seq)
                        ? Bf16Round(k_f[(s * d.kv_heads + kvh) * d.head_dim + j])
                        : Bf16Round(kn_f[kvh * d.head_dim + j]);
                dot += qv * kv;
            }
            score[s] = dot * attn_scale;
            maxv = std::max(maxv, score[s]);
        }
        float den = 0.0f;
        for (float &s : score) { s = std::exp(s - maxv); den += s; }
        for (int j = 0; j < d.head_dim; ++j) {
            float acc = 0.0f;
            for (int s = 0; s <= seq; ++s) {
                const float vv =
                    (s < seq)
                        ? Bf16Round(v_f[(s * d.kv_heads + kvh) * d.head_dim + j])
                        : Bf16Round(vn_f[kvh * d.head_dim + j]);
                acc += (score[s] / den) * vv;
            }
            want_n[h * d.head_dim + j] = Bf16Round(acc);
        }
    }
    std::vector<float> got_n_f(got_n.size());
    for (size_t i = 0; i < got_n.size(); ++i) got_n_f[i] = ToFloat(got_n[i]);
    CheckNear(got_n_f, want_n, 0.03f, "decode attention");
    REQUIRE(cache.rows == seq + 1);
    cache.Free();
}

TEST_CASE("zaya residual affine preserves the source operation order",
          "[zaya-moe-kernels]")
{
    const auto d = ToyDims();
    const int rows = 3, H = d.hidden;
    std::vector<float> branch_f(static_cast<size_t>(rows) * H),
        residual_f(static_cast<size_t>(rows) * H), bs_f(H), bb_f(H), rs_f(H),
        rb_f(H);
    for (int i = 0; i < rows * H; ++i) {
        branch_f[i] = 0.02f * (i % 17 - 8);
        residual_f[i] = 0.03f * (i % 13 - 6);
    }
    for (int i = 0; i < H; ++i) {
        bs_f[i] = 0.5f + 0.001f * i;
        bb_f[i] = 0.001f * (i - 32);
        rs_f[i] = 0.75f + 0.002f * i;
        rb_f[i] = -0.001f * (i - 20);
    }
    auto branch = Bf(branch_f), bs = Bf(bs_f), bb = Bf(bb_f),
         rs = Bf(rs_f), rb = Bf(rb_f);
    DevBuf dbranch(branch.size() * 2), dres(residual_f.size() * 4),
        dbs(bs.size() * 2), dbb(bb.size() * 2), drs(rs.size() * 2),
        drb(rb.size() * 2), dout(residual_f.size() * 4);
    Upload(branch, dbranch.as<__nv_bfloat16>());
    Upload(residual_f, dres.as<float>());
    Upload(bs, dbs.as<__nv_bfloat16>());
    Upload(bb, dbb.as<__nv_bfloat16>());
    Upload(rs, drs.as<__nv_bfloat16>());
    Upload(rb, drb.as<__nv_bfloat16>());
    REQUIRE(RunZayaResidualAffine(nullptr, dbranch.as<__nv_bfloat16>(),
                                  dres.as<float>(), dbs.as<__nv_bfloat16>(),
                                  dbb.as<__nv_bfloat16>(),
                                  drs.as<__nv_bfloat16>(),
                                  drb.as<__nv_bfloat16>(), dout.as<float>(),
                                  rows, H) == cudaSuccess);
    std::vector<float> want(static_cast<size_t>(rows) * H);
    for (int i = 0; i < rows * H; ++i) {
        const float b = Bf16Round(Bf16Round(Bf16Round(branch_f[i]) +
                                            Bf16Round(bb_f[i % H])) *
                                  Bf16Round(bs_f[i % H]));
        const float r = (residual_f[i] + Bf16Round(rb_f[i % H])) *
                        Bf16Round(rs_f[i % H]);
        want[i] = b + r;
    }
    CheckNear(Download(dout.as<float>(), want.size()), want, 1e-6f,
              "residual affine");
}

TEST_CASE("zaya router skip class consumes no expert and still carries state",
          "[zaya-moe-kernels][skip]")
{
    ToyLayer toy;
    const auto d = toy.d;
    const int seq = 2, H = d.hidden;
    std::vector<float> x_f(static_cast<size_t>(seq) * H, 0.0f);
    auto x = Bf(x_f);
    // Force the skip class: all output rows zero except class 4 = +8.
    std::vector<float> out_w(static_cast<size_t>(d.router_classes) *
                                 d.router_hidden,
                             0.0f);
    for (int r = 0; r < d.router_hidden; ++r)
        out_w[static_cast<size_t>(4) * d.router_hidden + r] = 0.01f * (r + 1);
    auto out_h = Bf(out_w);
    DevBuf dx(x.size() * 2), dprev(static_cast<size_t>(seq) * d.router_hidden * 2),
        dout(static_cast<size_t>(seq) * d.router_hidden * 2),
        dnext(static_cast<size_t>(seq) * d.router_hidden * 2),
        dids(seq * 4), dw(seq * 4), dlogits(
            static_cast<size_t>(seq) * d.router_classes * 2);
    Upload(x, dx.as<__nv_bfloat16>());
    Upload(std::vector<__nv_bfloat16>(
               static_cast<size_t>(seq) * d.router_hidden, ToBf16(0.0f)),
           dprev.as<__nv_bfloat16>());
    ZayaLayerWeights lw = toy.w;
    REQUIRE(cudaMemcpy(const_cast<__nv_bfloat16 *>(lw.router_out_w),
                       out_h.data(), out_h.size() * 2,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    ZayaWorkspace ws;
    REQUIRE(EnsureZayaWorkspace(ws, d, seq) == cudaSuccess);
    REQUIRE(RunZayaRoute(nullptr, lw, dx.as<__nv_bfloat16>(),
                         dprev.as<__nv_bfloat16>(),
                         dnext.as<__nv_bfloat16>(), dids.as<int32_t>(),
                         dw.as<float>(), seq, d, ws) == cudaSuccess);
    auto ids = Download(dids.as<int32_t>(), seq);
    auto weights = Download(dw.as<float>(), seq);
    auto next = Download(dnext.as<__nv_bfloat16>(),
                         static_cast<size_t>(seq) * d.router_hidden);
    const int R = d.router_hidden;
    for (int t = 0; t < seq; ++t) {
        CHECK(ids[t] == 0);       // source rewrites the skip index to 0
        CHECK(weights[t] == 0.0f); // and masks its probability
        for (int i = 0; i < R; ++i) {
            // The carried state is the down projection before the router MLP;
            // with a zero input and a zero previous state that is the down
            // bias, BF16-rounded (ToyLayer seed 22).
            const float v = Bf16Round(
                0.01f * static_cast<float>((i * 7 + 22 * 13) % 23 - 11));
            CHECK(ToFloat(next[static_cast<size_t>(t) * R + i]) ==
                  Catch::Approx(v).margin(0.0f));
        }
    }
    ws.Free();
}

TEST_CASE("zaya routed expert accumulates the residual plane",
          "[zaya-moe-kernels]")
{
    ConvertedFixture fx;
    const auto &d = fx.dims;
    const int H = d.hidden;
    std::vector<float> x_f(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i) x_f[i] = 0.01f * (i % 13 - 6);
    const auto x = Bf(x_f);
    DevBuf dx(x.size() * 2), dids(sizeof(int32_t)), dw(sizeof(float)),
        dfull(static_cast<size_t>(H) * 2),
        dbase(static_cast<size_t>(H) * 2);
    Upload(x, dx.as<__nv_bfloat16>());
    const int32_t id = 1;
    const float weight = 0.75f;
    Upload(std::vector<int32_t>{id}, dids.as<int32_t>());
    Upload(std::vector<float>{weight}, dw.as<float>());
    ZayaWorkspace ws;
    REQUIRE(EnsureZayaWorkspace(ws, d, 1) == cudaSuccess);
    REQUIRE(RunZayaExpert(nullptr, fx.pw.layers[0], dx.as<__nv_bfloat16>(),
                          dids.as<int32_t>(), dw.as<float>(),
                          dfull.as<__nv_bfloat16>(), 1, d,
                          ws) == cudaSuccess);

    ZayaLayerWeights base_only = fx.pw.layers[0];
    base_only.d_gate_res_rows = nullptr;
    base_only.d_up_res_rows = nullptr;
    base_only.d_down_res_rows = nullptr;
    REQUIRE(RunZayaExpert(nullptr, base_only, dx.as<__nv_bfloat16>(),
                          dids.as<int32_t>(), dw.as<float>(),
                          dbase.as<__nv_bfloat16>(), 1, d,
                          ws) == cudaSuccess);
    const auto full = Download(dfull.as<__nv_bfloat16>(), H);
    const auto base = Download(dbase.as<__nv_bfloat16>(), H);
    bool any = false;
    for (int i = 0; i < H; ++i)
        any = any || (ToFloat(full[i]) != 0.0f);
    CHECK(any);
    bool differs = false;
    for (int i = 0; i < H; ++i)
        differs = differs || (ToFloat(full[i]) != ToFloat(base[i]));
    CHECK(differs);

    const float zero_w = 0.0f;
    Upload(std::vector<float>{zero_w}, dw.as<float>());
    REQUIRE(RunZayaExpert(nullptr, fx.pw.layers[0], dx.as<__nv_bfloat16>(),
                          dids.as<int32_t>(), dw.as<float>(),
                          dfull.as<__nv_bfloat16>(), 1, d,
                          ws) == cudaSuccess);
    const auto zero = Download(dfull.as<__nv_bfloat16>(), H);
    for (int i = 0; i < H; ++i) CHECK(ToFloat(zero[i]) == 0.0f);
    ws.Free();
}

TEST_CASE("zaya routed expert uses gate/up/down and honors a zero route",
          "[zaya-moe-kernels]")
{
    ConvertedFixture fx;
    const auto &d = fx.dims;
    const int seq = 1, H = d.hidden;
    std::vector<float> x_f(static_cast<size_t>(seq) * H);
    for (int i = 0; i < H; ++i) x_f[i] = 0.01f * (i % 11 - 5);
    auto x = Bf(x_f);
    DevBuf dx(x.size() * 2), dids(seq * 4), dw(seq * 4),
        dout(static_cast<size_t>(seq) * H * 2);
    Upload(x, dx.as<__nv_bfloat16>());
    int32_t id = 0;
    float w = 0.0f;
    Upload(std::vector<int32_t>{id}, dids.as<int32_t>());
    Upload(std::vector<float>{w}, dw.as<float>());
    ZayaWorkspace ws;
    REQUIRE(EnsureZayaWorkspace(ws, d, seq) == cudaSuccess);
    REQUIRE(RunZayaExpert(nullptr, fx.pw.layers[0], dx.as<__nv_bfloat16>(),
                          dids.as<int32_t>(), dw.as<float>(),
                          dout.as<__nv_bfloat16>(), seq, d, ws) == cudaSuccess);
    auto zero = Download(dout.as<__nv_bfloat16>(), H);
    for (auto v : zero) CHECK(ToFloat(v) == 0.0f);

    id = 1;
    w = 0.75f;
    Upload(std::vector<int32_t>{id}, dids.as<int32_t>());
    Upload(std::vector<float>{w}, dw.as<float>());
    REQUIRE(RunZayaExpert(nullptr, fx.pw.layers[0], dx.as<__nv_bfloat16>(),
                          dids.as<int32_t>(), dw.as<float>(),
                          dout.as<__nv_bfloat16>(), seq, d, ws) == cudaSuccess);
    auto got = Download(dout.as<__nv_bfloat16>(), H);
    bool any = false;
    for (auto v : got) any = any || (ToFloat(v) != 0.0f);
    CHECK(any);
    ws.Free();
}
TEST_CASE("zaya int8 CCA and expert paths match the NVFP4 reference path",
          "[zaya-moe-kernels]")
{
    ConvertedFixture nv(lsxcommon::CodecProfile::kNvFp4);
    ConvertedFixture i8(lsxcommon::CodecProfile::kInt8W8A16);
    const auto &d = i8.dims;
    const int H = d.hidden;
    const int Q = d.q_size;
    const int KV = d.kv_size;
    REQUIRE(i8.pw.layers[0].d_gate_i8_rows != nullptr);
    REQUIRE(i8.pw.layers[0].q_proj_i8.valid());

    std::vector<float> x_f(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i) x_f[i] = 0.01f * (i % 17 - 8);
    const auto x = Bf(x_f);
    DevBuf dx(x.size() * 2);
    Upload(x, dx.as<__nv_bfloat16>());

    ZayaSession s_nv, s_i8;
    REQUIRE(s_nv.Allocate(nv.dims, nv.pw.layers.size(), 64, nullptr) ==
            cudaSuccess);
    REQUIRE(s_i8.Allocate(i8.dims, i8.pw.layers.size(), 64, nullptr) ==
            cudaSuccess);
    s_nv.Reset(nullptr);
    s_i8.Reset(nullptr);
    ZayaWorkspace w_nv, w_i8;
    REQUIRE(EnsureZayaWorkspace(w_nv, nv.dims, 1) == cudaSuccess);
    REQUIRE(EnsureZayaWorkspace(w_i8, i8.dims, 1) == cudaSuccess);

    REQUIRE(RunZayaCca(nullptr, nv.pw.layers[0], dx.as<__nv_bfloat16>(), 0, 1,
                       nv.dims, s_nv.cca, w_nv) == cudaSuccess);
    REQUIRE(RunZayaCca(nullptr, i8.pw.layers[0], dx.as<__nv_bfloat16>(), 0, 1,
                       i8.dims, s_i8.cca, w_i8) == cudaSuccess);
    const auto q_nv = DownloadBf16F(w_nv.d_q, Q);
    const auto q_i8 = DownloadBf16F(w_i8.d_q, Q);
    const auto k_nv = DownloadBf16F(w_nv.d_k, KV);
    const auto k_i8 = DownloadBf16F(w_i8.d_k, KV);
    const auto v_nv = DownloadBf16F(w_nv.d_v, KV);
    const auto v_i8 = DownloadBf16F(w_i8.d_v, KV);
    CheckNear(q_i8, q_nv, 0.05f, "int8 q projection");
    CheckNear(k_i8, k_nv, 0.05f, "int8 k projection");
    CheckNear(v_i8, v_nv, 0.05f, "int8 v projection");

    const int32_t id = 1;
    const float route = 0.75f;
    DevBuf did(sizeof(int32_t)), dw(sizeof(float));
    DevBuf d_nv(static_cast<size_t>(H) * 2), d_i8(static_cast<size_t>(H) * 2);
    Upload(std::vector<int32_t>{id}, did.as<int32_t>());
    Upload(std::vector<float>{route}, dw.as<float>());
    REQUIRE(RunZayaExpert(nullptr, nv.pw.layers[0], dx.as<__nv_bfloat16>(),
                          did.as<int32_t>(), dw.as<float>(),
                          d_nv.as<__nv_bfloat16>(), 1, nv.dims,
                          w_nv) == cudaSuccess);
    REQUIRE(RunZayaExpert(nullptr, i8.pw.layers[0], dx.as<__nv_bfloat16>(),
                          did.as<int32_t>(), dw.as<float>(),
                          d_i8.as<__nv_bfloat16>(), 1, i8.dims,
                          w_i8) == cudaSuccess);
    const auto e_nv = DownloadBf16F(d_nv.as<__nv_bfloat16>(), H);
    const auto e_i8 = DownloadBf16F(d_i8.as<__nv_bfloat16>(), H);
    CheckNear(e_i8, e_nv, 0.05f, "int8 expert path");

    const float zero_route = 0.0f;
    Upload(std::vector<float>{zero_route}, dw.as<float>());
    REQUIRE(RunZayaExpert(nullptr, i8.pw.layers[0], dx.as<__nv_bfloat16>(),
                          did.as<int32_t>(), dw.as<float>(),
                          d_i8.as<__nv_bfloat16>(), 1, i8.dims,
                          w_i8) == cudaSuccess);
    const auto zero = DownloadBf16F(d_i8.as<__nv_bfloat16>(), H);
    for (float v : zero) CHECK(v == 0.0f);

    w_nv.Free();
    w_i8.Free();
    s_nv.Free();
    s_i8.Free();
}
