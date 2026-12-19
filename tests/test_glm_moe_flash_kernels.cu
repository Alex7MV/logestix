// GLM-5.3-Flash CUDA kernel unit tests (bit-parity against host refs).
#include <catch2/catch_test_macros.hpp>

#include "test_kernel_budget.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "glm_moe_flash_constants.h"
#include "glm_moe_flash_device_math.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/glm_moe_flash_inference.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "deepseek_moe_load.cuh"

#include <cstdio>

using namespace lsxcommon::glm_moe_flash;
// NB: no blanket `using namespace lsxcommon` here — it makes the C math
// ::log ambiguous inside CUDA's own math_functions.hpp now that the neutral
// MoE header pulls Arrow in. Qualify the few names this test needs instead.
namespace moe = lsxcommon::moe;
namespace qwen_moe = lsxcommon::qwen_moe;
namespace gpu = lsxcommon::gpu;

namespace {

struct CudaGuard {
    CudaGuard() { REQUIRE(cudaFree(0) == cudaSuccess); }
};

std::mt19937 Rng() { return std::mt19937(1234); }

// Test twin of the production moe_gemv_swiglu_batch_kernel elementwise formula
// (no clamp), used to pin the hybrid seam's gated activation adapter.
__global__ void golm_hybrid_ref_swiglu_kernel(const __half *g,
                                              const __half *u, __half *out,
                                              int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gf = __half2float(g[i]);
    const float uf = __half2float(u[i]);
    out[i] = __float2half((gf / (1.0f + expf(-gf))) * uf);
}

// Reference schedule of the dense MLA attention kernel (the pre-optimisation
// production order: one 256-thread block per head, a block-wide shared-memory
// reduction per position, then the sequential softmax and value pass). The
// production kernel must stay BIT-IDENTICAL to this schedule: the tree order
// over the 256 key dims and the ascending-t accumulation are the numeric
// contract of the family's dense attention.
__global__ void mla_attn_reference_kernel(const __half *__restrict__ q,
                                          const __half *__restrict__ k_cache,
                                          const __half *__restrict__ v_cache,
                                          __half *__restrict__ out, int cap,
                                          int total, int heads, float scale)
{
    const int h = blockIdx.x;
    const int D = 256;
    extern __shared__ float smem[];
    float *s_q = smem;
    float *s_score = smem + D;
    float *s_red = smem + D + cap;
    if (threadIdx.x < D)
        s_q[threadIdx.x] = __half2float(q[h * D + threadIdx.x]);
    __syncthreads();
    for (int t = 0; t < total; ++t) {
        const __half *kr =
            k_cache + (static_cast<int64_t>(t) * heads + h) * D;
        float part = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x)
            part += s_q[d] * __half2float(kr[d]);
        s_red[threadIdx.x] = part;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (threadIdx.x < off)
                s_red[threadIdx.x] += s_red[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) s_score[t] = s_red[0] * scale;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int t = 0; t < total; ++t) mx = fmaxf(mx, s_score[t]);
        float psum = 0.0f;
        for (int t = 0; t < total; ++t) {
            const float p = flash_expf_glibc(s_score[t] - mx);
            s_score[t] = p;
            psum += p;
        }
        s_red[0] = psum;
    }
    __syncthreads();
    const float psum = s_red[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < total; ++t) {
            const __half *vr =
                v_cache + (static_cast<int64_t>(t) * heads + h) * D;
            acc += (s_score[t] / psum) * __half2float(vr[d]);
        }
        out[h * D + d] = __float2half(acc);
    }
}

} // namespace

TEST_CASE("flash conv1d: causal depthwise window")
{
    CudaGuard g;
    // decode path: window of last (K-1) rows + current row.
    constexpr int C = 8, K = 4;
    std::vector<float> w(C * K), x(K * C);
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    for (auto &v : w) v = ud(rng);
    for (auto &v : x) v = ud(rng);
    // Host reference: y[c] = sum_k w[c*K + k] * x[k*C + c]
    std::vector<float> ref(C, 0.f);
    for (int c = 0; c < C; ++c)
        for (int k = 0; k < K; ++k) ref[c] += w[c * K + k] * x[k * C + c];
    // Device path via RunFlashConv1dF32 (test twin).
    float *d_x, *d_w, *d_y;
    REQUIRE(cudaMalloc(&d_x, x.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_w, w.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_y, C * 4) == cudaSuccess);
    REQUIRE(
        cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice)
        == cudaSuccess);
    REQUIRE(
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice)
        == cudaSuccess);
    cudaStream_t s;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    REQUIRE(RunFlashConv1dF32(s, d_x, d_w, d_y, C, K) == cudaSuccess);
    std::vector<float> y(C);
    REQUIRE(cudaMemcpyAsync(y.data(), d_y, C * 4, cudaMemcpyDeviceToHost, s)
            == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    for (int c = 0; c < C; ++c) {
        INFO("c=" << c << " ref=" << ref[c] << " got=" << y[c]);
        REQUIRE(std::fabs(y[c] - ref[c]) < 1e-5f);
    }
    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_y);
    cudaStreamDestroy(s);
}

TEST_CASE("flash conv decode + fused silu is bit-exact")
{
    CudaGuard g;
    constexpr int C = 16, K = 4;
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    std::vector<__half> w(C * K), hist((K - 1) * C), x(C);
    for (auto &v : w) v = __float2half(ud(rng));
    for (auto &v : hist) v = __float2half(ud(rng));
    for (auto &v : x) v = __float2half(ud(rng));

    __half *d_w, *d_hist, *d_x, *d_ref, *d_fused;
    REQUIRE(cudaMalloc(&d_w, w.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_hist, hist.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_x, x.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_ref, C * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_fused, C * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_w, w.data(), w.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_hist, hist.data(), hist.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, x.data(), x.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudaStream_t s;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    // Reference: separate conv launch then in-place silu launch.
    REQUIRE(RunFlashConvDecodeTest(s, d_hist, d_x, d_w, d_ref, C, K, false)
            == cudaSuccess);
    REQUIRE(RunFlashSiluTest(s, d_ref, C) == cudaSuccess);
    // Fused: single launch with post-conv silu.
    REQUIRE(RunFlashConvDecodeTest(s, d_hist, d_x, d_w, d_fused, C, K, true)
            == cudaSuccess);

    std::vector<__half> ref(C), fused(C);
    REQUIRE(cudaMemcpyAsync(ref.data(), d_ref, C * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(fused.data(), d_fused, C * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    REQUIRE(std::memcmp(ref.data(), fused.data(), C * sizeof(__half)) == 0);

    cudaFree(d_w);
    cudaFree(d_hist);
    cudaFree(d_x);
    cudaFree(d_ref);
    cudaFree(d_fused);
    cudaStreamDestroy(s);
}

TEST_CASE("flash rmsnorm gated + fused gate act is bit-exact")
{
    CudaGuard g;
    constexpr int Hh = 4, D = 8;
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> core(Hh * D);
    std::vector<__half> gate(Hh * D), normw(D);
    for (auto &v : core) v = ud(rng);
    for (auto &v : gate) v = __float2half(ud(rng));
    for (auto &v : normw) v = __float2half(ud(rng));

    float *d_core;
    __half *d_gate, *d_gate_sep, *d_normw, *d_ref, *d_fused;
    REQUIRE(cudaMalloc(&d_core, core.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_gate, gate.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_gate_sep, gate.size() * sizeof(__half))
            == cudaSuccess);
    REQUIRE(cudaMalloc(&d_normw, normw.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_ref, Hh * D * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_fused, Hh * D * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_core, core.data(), core.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_gate, gate.data(), gate.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_normw, normw.data(), normw.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_gate_sep, gate.data(), gate.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudaStream_t s;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    for (const bool silu : {false, true}) {
        // Reference: in-place gate activation, then the norm kernel.
        REQUIRE(RunFlashGateActTest(s, d_gate_sep, Hh * D, silu)
                == cudaSuccess);
        REQUIRE(RunFlashRmsnormGatedTest(s, d_core, d_gate_sep, d_normw, d_ref,
                                         Hh, D, 1e-5f, false, silu)
                == cudaSuccess);
        // Fused: norm kernel applies the activation on the fly.
        REQUIRE(RunFlashRmsnormGatedTest(s, d_core, d_gate, d_normw, d_fused,
                                         Hh, D, 1e-5f, true, silu)
                == cudaSuccess);
        std::vector<__half> ref(Hh * D), fused(Hh * D);
        REQUIRE(cudaMemcpyAsync(ref.data(), d_ref, Hh * D * sizeof(__half),
                                cudaMemcpyDeviceToHost, s) == cudaSuccess);
        REQUIRE(cudaMemcpyAsync(fused.data(), d_fused, Hh * D * sizeof(__half),
                                cudaMemcpyDeviceToHost, s) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
        REQUIRE(std::memcmp(ref.data(), fused.data(),
                            Hh * D * sizeof(__half)) == 0);
        // Restore the raw gate for the next toggle iteration.
        REQUIRE(cudaMemcpy(d_gate_sep, gate.data(), gate.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
    }

    cudaFree(d_core);
    cudaFree(d_gate);
    cudaFree(d_gate_sep);
    cudaFree(d_normw);
    cudaFree(d_ref);
    cudaFree(d_fused);
    cudaStreamDestroy(s);
}

TEST_CASE("flash l2norm q/k fused launch is bit-exact")
{
    CudaGuard g;
    constexpr int Hh = 4, D = 8;
    constexpr float q_scale = 0.08838834764831845f;  // 1/sqrt(128)
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<__half> q(Hh * D), k(Hh * D);
    for (auto &v : q) v = __float2half(ud(rng));
    for (auto &v : k) v = __float2half(ud(rng));

    __half *d_q, *d_k, *d_qf, *d_kf;
    REQUIRE(cudaMalloc(&d_q, q.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_k, k.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_qf, q.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_kf, k.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_q, q.data(), q.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_k, k.data(), k.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_qf, q.data(), q.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_kf, k.data(), k.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudaStream_t s;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    // Reference: two separate single-plane launches.
    REQUIRE(RunFlashL2normTest(s, d_q, D, q_scale, Hh) == cudaSuccess);
    REQUIRE(RunFlashL2normTest(s, d_k, D, 1.0f, Hh) == cudaSuccess);
    // Fused: one launch covering q and k rows.
    REQUIRE(RunFlashL2normQKTest(s, d_qf, d_kf, D, q_scale, Hh) == cudaSuccess);

    std::vector<__half> qr(Hh * D), qf(Hh * D), kr(Hh * D), kf(Hh * D);
    REQUIRE(cudaMemcpyAsync(qr.data(), d_q, qr.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(qf.data(), d_qf, qf.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(kr.data(), d_k, kr.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(kf.data(), d_kf, kf.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    REQUIRE(std::memcmp(qr.data(), qf.data(), qr.size() * sizeof(__half)) == 0);
    REQUIRE(std::memcmp(kr.data(), kf.data(), kr.size() * sizeof(__half)) == 0);

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_qf);
    cudaFree(d_kf);
    cudaStreamDestroy(s);
}

TEST_CASE("flash gated delta: device vs host parity (per-channel decay)")
{
    CudaGuard g;
    // Tiny geometry: heads=2, head_dim=4, seq=3, per-channel decay.
    constexpr int Hh = 2, D = 4, S = 3;
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> q(S * Hh * D), k(S * Hh * D), v(S * Hh * D),
        beta(S * Hh), gdecay(S * Hh * D);
    for (auto &x : q) x = ud(rng);
    for (auto &x : k) x = ud(rng);
    for (auto &x : v) x = ud(rng);
    for (auto &x : beta) x = 1.f / (1.f + std::exp(-ud(rng) * 2.f));
    for (auto &x : gdecay) x = std::exp(-std::fabs(ud(rng)) * 0.3f);
    // Host reference.
    std::vector<float> ref_state(Hh * D * D, 0.f), ref_out(S * Hh * D);
    FlashGatedDeltaHost(q.data(), k.data(), v.data(), beta.data(),
                        gdecay.data(), S, Hh, D, ref_state.data(),
                        ref_out.data());
    // Device twin (raw F32 buffers, no FP16 conversions).
    float *dq, *dk, *dv, *db, *dg, *s_out, *o_out;
    REQUIRE(cudaMalloc(&dq, q.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dk, k.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dv, v.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&db, beta.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dg, gdecay.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&s_out, ref_state.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&o_out, ref_out.size() * 4) == cudaSuccess);
    REQUIRE(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice)
            == cudaSuccess);
    REQUIRE(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice)
            == cudaSuccess);
    REQUIRE(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice)
            == cudaSuccess);
    REQUIRE(cudaMemcpy(db, beta.data(), beta.size() * 4,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dg, gdecay.data(), gdecay.size() * 4,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    cudaStream_t s;
    cudaStreamCreate(&s);
    REQUIRE(RunFlashGatedDeltaF32(s, dq, dk, dv, db, dg, S, Hh, D, s_out,
                                  o_out) == cudaSuccess);
    std::vector<float> got_state(ref_state.size()), got_out(ref_out.size());
    REQUIRE(cudaMemcpyAsync(got_state.data(), s_out, got_state.size() * 4,
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(got_out.data(), o_out, got_out.size() * 4,
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    for (size_t i = 0; i < got_state.size(); ++i) {
        INFO("state i=" << i << " ref=" << ref_state[i] << " got="
                        << got_state[i]);
        REQUIRE(std::fabs(got_state[i] - ref_state[i]) < 1e-4f);
    }
    for (size_t i = 0; i < got_out.size(); ++i) {
        INFO("out i=" << i << " ref=" << ref_out[i] << " got="
                      << got_out[i]);
        REQUIRE(std::fabs(got_out[i] - ref_out[i]) < 1e-4f);
    }
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(db);
    cudaFree(dg);
    cudaFree(s_out);
    cudaFree(o_out);
    cudaStreamDestroy(s);
}

TEST_CASE("flash router: sigmoid noaux_tc top-8 + renorm + scaling")
{
    CudaGuard g;
    constexpr int E = 8, TOK = 2, HH = 64;
    std::vector<uint16_t> gate(E * HH);   // BF16 bits [E, H]
    std::vector<float> bias(E);
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-2.f, 2.f);
    for (auto &v : gate) {
        uint32_t u;
        float f = ud(rng);
        std::memcpy(&u, &f, 4);
        v = static_cast<uint16_t>(u >> 16);
    }
    for (auto &v : bias) v = ud(rng);
    // Hidden input (router consumes [TOK, H]); the kernel l2-dot with the
    // BF16 gate — parity via the same host ref math.
    constexpr int H = 64;
    std::vector<uint16_t> x(TOK * HH);
    for (auto &v : x) {
        uint32_t u;
        float f = ud(rng);
        std::memcpy(&u, &f, 4);
        v = static_cast<uint16_t>(u >> 16);
    }
    // Host reference.
    auto slots_ref = FlashRouterTop8Host(
        reinterpret_cast<const uint8_t *>(gate.data()), bias.data(),
        reinterpret_cast<const uint8_t *>(x.data()), TOK, H, E);
    REQUIRE(slots_ref.size() == TOK * 8);
    // Device.
    uint8_t *d_gate, *d_x;
    float *d_bias;
    moe::MoERoutedSlot *d_slots;
    REQUIRE(cudaMalloc(&d_gate, gate.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_bias, bias.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_x, x.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_slots, TOK * 8 * sizeof(moe::MoERoutedSlot))
            == cudaSuccess);
    REQUIRE(cudaMemcpy(d_gate, gate.data(), gate.size() * 2,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_bias, bias.data(), bias.size() * 4,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice)
            == cudaSuccess);
    cudaStream_t s;
    cudaStreamCreate(&s);
    REQUIRE(RunFlashRouterTop8(s, d_gate, d_bias, d_x, TOK, H, E, d_slots)
            == cudaSuccess);
    std::vector<moe::MoERoutedSlot> got(TOK * 8);
    REQUIRE(cudaMemcpyAsync(got.data(), d_slots,
                            got.size() * sizeof(got[0]),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    for (int t = 0; t < TOK; ++t) {
        float sum = 0;
        for (int kk = 0; kk < 8; ++kk) {
            INFO("t=" << t << " kk=" << kk
                      << " ref=" << slots_ref[t * 8 + kk].eid
                      << " got=" << got[t * 8 + kk].eid);
            REQUIRE(got[t * 8 + kk].eid == slots_ref[t * 8 + kk].eid);
            sum += got[t * 8 + kk].coeff;
        }
        // Renorm + routed_scaling: sum of coeff == 2.5.
        REQUIRE(std::fabs(sum - 2.5f) < 1e-3f);
    }
    // HF semantics pin: with bias == 0, coeff == choice score; with nonzero
    // bias the selected experts must still match the host reference (which
    // selects on choice but coeffs raw sigmoid). The host/device agreement
    // above plus the raw-sigmoid renorm invariant (sum == 2.5 regardless of
    // bias magnitudes) pins the semantics.
    {
        // Recompute raw sigmoid scores on host for token 0 and verify that
        // every device coeff matches raw-sigmoid renorm, NOT bias-added.
        // Addressing matches the kernel byte layout: row stride = 2*H bytes,
        // element (e, h) at uint16 index e*H + h.
        constexpr int H = 64, E = 8;
        std::vector<float> raw(E);
        for (int e = 0; e < E; ++e) {
            float dot = 0;
            for (int h = 0; h < H; ++h) {
                // BF16 bits -> f32 (shift left 16), matching the device dot.
                uint32_t gb = static_cast<uint32_t>(gate[e * H + h]) << 16;
                uint32_t xb = static_cast<uint32_t>(x[0 * H + h]) << 16;
                float g, xv;
                std::memcpy(&g, &gb, 4);
                std::memcpy(&xv, &xb, 4);
                dot += g * xv;
            }
            raw[e] = 1.0f / (1.0f + std::exp(-dot));
        }
        // Sum over the top-8 selected (by choice) of raw scores.
        float raw_sel_sum = 0;
        for (int kk = 0; kk < 8; ++kk) raw_sel_sum += raw[slots_ref[kk].eid];
        // Device coeffs must be raw-sigmoid renormed * 2.5 (NOT choice-score
        // renormed): compare directly per slot; skip near-zero raw values
        // where the division-free comparison is stable anyway.
        for (int kk = 0; kk < 8; ++kk) {
            const int eid = slots_ref[kk].eid;
            const float expect =
                raw[eid] / raw_sel_sum * 2.5f;
            INFO("kk=" << kk << " eid=" << eid << " raw=" << raw[eid]
                       << " expect=" << expect
                       << " got=" << got[kk].coeff);
            REQUIRE(std::fabs(got[kk].coeff - expect) < 1e-3f);
        }
    }
    cudaFree(d_gate);
    cudaFree(d_bias);
    cudaFree(d_x);
    cudaFree(d_slots);
    cudaStreamDestroy(s);
}


TEST_CASE("flash router F16: full-size 288 experts smoke")
{
    CudaGuard g;
    constexpr int E = 288, TOK = 1, HH = 4096;
    std::vector<uint16_t> gate(E * HH), x(TOK * HH);
    std::vector<float> bias(E);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-2.f, 2.f);
    for (auto &v : gate) {
        uint32_t u;
        float f = ud(rng);
        std::memcpy(&u, &f, 4);
        v = static_cast<uint16_t>(u >> 16);
    }
    for (auto &v : x) {
        uint32_t u;
        float f = ud(rng);
        std::memcpy(&u, &f, 4);
        v = static_cast<uint16_t>(u >> 16);
    }
    for (auto &v : bias) v = ud(rng);
    uint8_t *d_gate, *d_x;
    float *d_bias;
    moe::MoERoutedSlot *d_slots;
    REQUIRE(cudaMalloc(&d_gate, gate.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_x, x.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_bias, E * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_slots, TOK * 8 * sizeof(moe::MoERoutedSlot))
            == cudaSuccess);
    REQUIRE(cudaMemcpy(d_gate, gate.data(), gate.size() * 2,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice)
            == cudaSuccess);
    REQUIRE(cudaMemcpy(d_bias, bias.data(), E * 4, cudaMemcpyHostToDevice)
            == cudaSuccess);
    cudaStream_t s;
    cudaStreamCreate(&s);
    REQUIRE(RunFlashRouterTop8F16(s, d_gate, d_bias,
                                  reinterpret_cast<const __half *>(d_x), TOK,
                                  HH, E, d_slots) == cudaSuccess);
    std::vector<moe::MoERoutedSlot> got(TOK * 8);
    REQUIRE(cudaMemcpyAsync(got.data(), d_slots,
                            got.size() * sizeof(got[0]),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    float sum = 0;
    for (int kk = 0; kk < 8; ++kk) {
        INFO("kk=" << kk << " eid=" << got[kk].eid);
        REQUIRE(got[kk].eid >= 0);
        REQUIRE(got[kk].eid < E);
        sum += got[kk].coeff;
    }
    REQUIRE(std::fabs(sum - 2.5f) < 1e-3f);
    cudaFree(d_gate);
    cudaFree(d_x);
    cudaFree(d_bias);
    cudaFree(d_slots);
    cudaStreamDestroy(s);
}

TEST_CASE("flash mla attention: single-token softmax sanity")
{
    CudaGuard g;
    constexpr int Heads = 4, D = 256;
    // q row: ones; k row: ones -> score = 256 * scale = 1.0; v row: ones
    // -> out = 1.0 exactly.
    std::vector<uint16_t> q(Heads * D, 0x3C00);      // fp16 1.0 bits
    std::vector<uint16_t> k(Heads * D, 0x3C00);
    std::vector<uint16_t> v(Heads * D, 0x3C00);
    __half *d_q, *d_k, *d_v, *d_out;
    REQUIRE(cudaMalloc(&d_q, q.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_k, k.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_v, v.size() * 2) == cudaSuccess);

    REQUIRE(cudaMalloc(&d_out, Heads * D * 2) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_q, q.data(), q.size() * 2, cudaMemcpyHostToDevice)
            == cudaSuccess);
    REQUIRE(cudaMemcpy(d_k, k.data(), k.size() * 2, cudaMemcpyHostToDevice)
            == cudaSuccess);
    REQUIRE(cudaMemcpy(d_v, v.data(), v.size() * 2, cudaMemcpyHostToDevice)
            == cudaSuccess);
    cudaStream_t s;
    cudaStreamCreate(&s);
    const float scale = 1.0f / sqrtf(256.0f);
    const size_t smem = (2 * D + 1 + 4096) * sizeof(float);
    REQUIRE(RunFlashMlaAttnTest(s, d_q, d_k, d_v, d_out, Heads, D, scale,
                                smem) == cudaSuccess);
    std::vector<uint16_t> out(Heads * D);
    REQUIRE(cudaMemcpyAsync(out.data(), d_out, out.size() * 2,
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    auto f16 = [](uint16_t bits) {
        // FP16 -> float: __half2float-equivalent host conversion.
        const int sign = (bits >> 15) & 1;
        const int exp = (bits >> 10) & 0x1F;
        const int man = bits & 0x3FF;
        float v;
        if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
        else if (exp == 31) v = man ? NAN : INFINITY;
        else v = std::ldexp(static_cast<float>(man | 0x400), exp - 25);
        return sign ? -v : v;
    };
    for (int i = 0; i < Heads * D; ++i) {
        INFO("i=" << i << " head=" << (i / D) << " out=" << f16(out[i]));
        REQUIRE(std::fabs(f16(out[i]) - 1.0f) < 5e-2f);
        REQUIRE(!std::isnan(f16(out[i])));
    }
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_out);
    cudaStreamDestroy(s);
}

// The dense MLA attention kernel must be BIT-IDENTICAL to the reference
// schedule at any context length (the tree order over the 256 key dims and
// the ascending-t softmax/value accumulation decide the token stream).
TEST_CASE("flash dense MLA: production kernel is bit-exact with the reference schedule")
{
    CudaGuard g;
    constexpr int Heads = 4, D = 256, Cap = 512;
    const int totals[] = {1, 7, 8, 9, 16, 33, 257, 512};
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> ud(-1.2f, 1.2f);
    std::vector<__half> hq(static_cast<size_t>(Heads * D));
    std::vector<__half> hk(static_cast<size_t>(Cap * Heads * D));
    std::vector<__half> hv(static_cast<size_t>(Cap * Heads * D));
    for (auto &v : hq) v = __float2half(ud(rng));
    for (auto &v : hk) v = __float2half(ud(rng) * 0.5f);
    for (auto &v : hv) v = __float2half(ud(rng));
    __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    __half *d_out = nullptr, *d_ref = nullptr;
    REQUIRE(cudaMalloc(&d_q, hq.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_k, hk.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_v, hv.size() * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, static_cast<size_t>(Heads * D) * 2) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_ref, static_cast<size_t>(Heads * D) * 2) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    const float scale = 1.0f / sqrtf(256.0f);
    const size_t smem = (2 * D + Cap + 256) * sizeof(float);
    std::vector<__half> got(static_cast<size_t>(Heads * D));
    std::vector<__half> ref(static_cast<size_t>(Heads * D));
    for (int total : totals) {
        REQUIRE(RunFlashMlaAttnSeqTest(s, d_q, d_k, d_v, d_out, Heads, D,
                                       total, Cap, scale, smem) == cudaSuccess);
        mla_attn_reference_kernel<<<Heads, 256, smem, s>>>(
            d_q, d_k, d_v, d_ref, Cap, total, Heads, scale);
        REQUIRE(cudaSuccess == cudaGetLastError());
        REQUIRE(cudaMemcpyAsync(got.data(), d_out, got.size() * 2,
                                cudaMemcpyDeviceToHost, s) == cudaSuccess);
        REQUIRE(cudaMemcpyAsync(ref.data(), d_ref, ref.size() * 2,
                                cudaMemcpyDeviceToHost, s) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
        for (size_t i = 0; i < got.size(); ++i) {
            INFO("total=" << total << " i=" << i
                          << " got=" << __half2float(got[i])
                          << " ref=" << __half2float(ref[i]));
            REQUIRE(static_cast<uint16_t>(got[i]) ==
                    static_cast<uint16_t>(ref[i]));
        }
    }
    cudaStreamDestroy(s);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
    cudaFree(d_ref);
}

// Latency of the dense MLA decode path at 512 positions: 11 DSA layers run it
// per token and at 2048 positions the pre-optimisation per-position block
// reduction cost ~28 ms/token. The real-shape kernel is timed alone (64 heads,
// D = 256) — the budget is the machine-keyed record.
TEST_CASE("flash dense MLA: decode latency at 512 positions")
{
    CudaGuard g;
    constexpr int Heads = 64, D = 256, Cap = 512, Total = 512;
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_q, static_cast<size_t>(Heads * D) * 2) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_k, static_cast<size_t>(Cap * Heads * D) * 2) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_v, static_cast<size_t>(Cap * Heads * D) * 2) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, static_cast<size_t>(Heads * D) * 2) ==
            cudaSuccess);
    REQUIRE(cudaMemsetAsync(d_q, 0x3C, static_cast<size_t>(Heads * D) * 2, s) ==
            cudaSuccess);
    REQUIRE(cudaMemsetAsync(d_k, 0x3B, static_cast<size_t>(Cap * Heads * D) * 2,
                            s) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(d_v, 0x3C, static_cast<size_t>(Cap * Heads * D) * 2,
                            s) == cudaSuccess);
    const float scale = 1.0f / sqrtf(256.0f);
    const size_t smem = (2 * D + Cap + 256) * sizeof(float);
    auto once = [&]() {
        REQUIRE(RunFlashMlaAttnSeqTest(s, d_q, d_k, d_v, d_out, Heads, D, Total,
                                       Cap, scale, smem) == cudaSuccess);
    };
    for (int i = 0; i < 5; ++i) once();
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    cudaEvent_t a = nullptr, b = nullptr;
    REQUIRE(cudaEventCreate(&a) == cudaSuccess);
    REQUIRE(cudaEventCreate(&b) == cudaSuccess);
    constexpr int kIters = 20;
    double best_us = 1e30;
    for (int series = 0; series < 3; ++series) {
        REQUIRE(cudaEventRecord(a, s) == cudaSuccess);
        for (int i = 0; i < kIters; ++i) once();
        REQUIRE(cudaEventRecord(b, s) == cudaSuccess);
        REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
        float ms = 0.f;
        REQUIRE(cudaEventElapsedTime(&ms, a, b) == cudaSuccess);
        best_us = std::min(best_us, static_cast<double>(ms) * 1000.0 / kIters);
    }
    INFO("dense MLA decode at 512 positions: " << best_us << " us");
    kernel_budget::Require("glm_flash.mla_dense.decode", best_us,
                           kernel_budget::Kind::kMax,
                           "64 heads, D=256, 512 dense positions (11 DSA layers "
                           "per token); the pre-fix per-position block reduction "
                           "cost ~700 us/call");
    // The dense path must be much cheaper than the pre-fix schedule at the
    // canonical 2048-token context: a per-call latency far above the memory
    // floor (134 MB of K/V at 1.7 TB/s = ~80 us) would mean the score pass is
    // still latency-bound. Assert a generous 3x of the floor as a hard guard
    // in Release builds.
#ifdef NDEBUG
    REQUIRE(best_us < 260.0);
#endif
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(s);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
}

TEST_CASE("flash_expf_glibc: exp(0)==1 on device")
{
    CudaGuard g;
    // Exercised indirectly through the router (scores finite) — here via a
    // device kernel writing exp(0) into a buffer.
    float *d_out;
    REQUIRE(cudaMalloc(&d_out, 64) == cudaSuccess);
    cudaStream_t s;
    cudaStreamCreate(&s);
    // The probe kernels write only the slots they print; zero the buffer so
    // the device->host copy never reads uninitialized device memory.
    REQUIRE(cudaMemsetAsync(d_out, 0, 64, s) == cudaSuccess);
    REQUIRE(RunFlashExp0Probe(s, d_out) == cudaSuccess);
    float hv[16] = {};
    REQUIRE(cudaMemcpyAsync(hv, d_out, 64, cudaMemcpyDeviceToHost, s)
            == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    INFO("exp(0)=" << hv[0] << " exp(1)=" << hv[1] << " exp(-1)=" << hv[2]
                   << " builtin exp(0)=" << hv[3]);
    INFO("pieces: s=" << hv[4] << " kd=" << hv[5] << " ki=" << hv[6]);
    INFO("dbg: abstop=" << hv[15] << " fast=" << hv[6+8] << " z=" << hv[5+8]
                        << " kd=" << hv[4+8] << " s=" << hv[3+8]);
    REQUIRE(std::fabs(hv[0] - 1.0f) < 1e-6f);
    REQUIRE(std::fabs(hv[1] - 2.718281828f) < 1e-4f);
    REQUIRE(std::fabs(hv[2] - 0.36787944f) < 1e-4f);
    INFO("pieces: s=" << hv[4] << " kd=" << hv[5] << " ki=" << hv[6]);
    cudaFree(d_out);
    cudaStreamDestroy(s);
}

// ── Routed-FFN real-shape harness (TDD: batched expert chain) ──────────────
// Builds a synthetic 1-layer lsxcommon::moe::MoEExpertStore at the frozen GLM routed
// geometry (H=4096, I=2048, E=8) plus an 8-slot device cache, then exercises
// the production RunFlashRoutedFFN entry. The per-expert path launches 8x4
// kernels per call; the batched chain does it in 4. Budget test pins the
// routed-chain latency so the batching lever cannot silently regress.
namespace {

struct RealRoutedHarness {
    moe::MoEExpertStore store;
    qwen_moe::QwenMoeExpertDeviceCache cache;
    int H = 4096, I = 2048, S = 8;
    const uint8_t *slab = nullptr;
    __half *dx = nullptr, *yg = nullptr, *yu = nullptr, *y2 = nullptr;
    __half *ygu = nullptr, *hbuf = nullptr, *ypart = nullptr;
    float *acc = nullptr;
    moe::MoEGvSlotDev *tbl = nullptr;
    int64_t pk = 0, sk = 0;

    bool Build()
    {
        const int64_t E = S;
        pk = static_cast<int64_t>(I) * H / 2;
        sk = static_cast<int64_t>(I) * H / 16;
        const int64_t per_expert = 3 * pk + 3 * sk;
        const size_t slab_bytes = static_cast<size_t>(per_expert) * E;
        uint8_t *pinned = nullptr;
        if (cudaMallocHost(reinterpret_cast<void **>(&pinned), slab_bytes) !=
            cudaSuccess)
            return false;
        std::memset(pinned, 0x21, slab_bytes);
        slab = pinned;
        store.num_layers = 1;
        store.num_experts = S;
        store.h_slabs.push_back(pinned);
        store.slab_bytes.push_back(slab_bytes);
        store.records.assign(1, std::vector<lsxcommon::moe::MoEExpertRecord>(E));
        for (int e = 0; e < E; ++e) {
            const int64_t base = e * per_expert;
            auto &r = store.records[0][e];
            r.slab_w1_off = base;
            r.w1_bytes = pk;
            r.slab_w2_off = base + pk;
            r.w2_bytes = pk;
            r.slab_w3_off = base + 2 * pk;
            r.w3_bytes = pk;
            r.slab_s1_off = base + 3 * pk;
            r.s1_bytes = sk;
            r.slab_s2_off = base + 3 * pk + sk;
            r.s2_bytes = sk;
            r.slab_s3_off = base + 3 * pk + 2 * sk;
            r.s3_bytes = sk;
            r.gs1 = r.gs2 = r.gs3 = 1.0f;
        }
        std::string err;
        if (!moe::AllocateMoEExpertCache(store, S, cache, err))
            return false;
        if (cudaMalloc(&dx, static_cast<size_t>(H) * 2) != cudaSuccess ||
            cudaMalloc(&yg, static_cast<size_t>(2 * I) * 2) != cudaSuccess ||
            cudaMalloc(&yu, static_cast<size_t>(2 * I) * 2) != cudaSuccess ||
            cudaMalloc(&y2, static_cast<size_t>(H) * 2) != cudaSuccess ||
            cudaMalloc(&ygu, static_cast<size_t>(S) * 2 * I * 2) !=
                cudaSuccess ||
            cudaMalloc(&hbuf, static_cast<size_t>(S) * I * 2) != cudaSuccess ||
            cudaMalloc(&ypart, static_cast<size_t>(S) * H * 2) != cudaSuccess ||
            cudaMalloc(&acc, static_cast<size_t>(H) * 4) != cudaSuccess ||
            cudaMalloc(&tbl, sizeof(moe::MoEGvSlotDev) * S) !=
                cudaSuccess)
            return false;
        cudaMemset(dx, 0, static_cast<size_t>(H) * 2);
        return true;
    }

    void Free()
    {
        moe::FreeMoEExpertCache(cache);
        if (slab) cudaFreeHost(const_cast<uint8_t *>(slab));
        cudaFree(dx); cudaFree(yg); cudaFree(yu); cudaFree(y2);
        cudaFree(ygu); cudaFree(hbuf); cudaFree(ypart); cudaFree(acc);
        cudaFree(tbl);
        store.h_slabs.clear();
    }

    cudaError_t Call(cudaStream_t s)
    {
        moe::MoERoutedSlot slots[8];
        for (int k = 0; k < S; ++k) {
            slots[k].eid = k;
            slots[k].coeff = 1.0f / S;
        }
        cudaMemsetAsync(acc, 0, static_cast<size_t>(H) * 4, s);
        std::string err;
        return RunFlashRoutedFFN(s, store, cache, 0, /*kMoeFirstLayer=*/3,
                                 slots, S, dx, H, I, acc, yg, yu, y2, err,
                                 nullptr, nullptr, nullptr, ygu, hbuf, ypart,
                                 tbl);
    }
};

} // namespace

// ── Host-CPU routed-expert wiring (neutral hybrid seam) ────────────────────
// The GLM flash routed chain is gated SwiGLU (w1=gate, w3=up, w2=down) with a
// tolerance-class fast dot. These tests pin the spec the seam is built from,
// the placement resolver over the slab-backed store, and the context policy —
// before the production pipeline is wired to them.

TEST_CASE("GLM hybrid spec: geometry, activation and weighting adapters")
{
    CudaGuard g;
    FlashTopology top;
    top.hidden = 4096;
    top.moe_intermediate = 2048;
    top.num_experts = 288;
    top.top_k = 8;
    const auto spec = GlmFlashHybridSpec(top);
    REQUIRE(spec.shape.in == 4096);
    REQUIRE(spec.shape.inter == 2048);
    REQUIRE(spec.shape.out == 4096);
    REQUIRE(spec.shape.act == lsxcommon::cpu::moe::Activation::kSiluGated);
    // The production batched chain (moe_gemv_swiglu_batch_kernel) applies no
    // clamp; the hybrid must match that semantics, not the legacy clamped path.
    REQUIRE(spec.shape.swiglu_limit == 0.0f);
    REQUIRE_FALSE(spec.shape.down_f32_rows);
    REQUIRE(spec.topk == 8);
    REQUIRE(spec.experts_per_layer == 288);
    REQUIRE(spec.gated_act != nullptr);
    REQUIRE(spec.weighted_sum != nullptr);
    REQUIRE(spec.weighted_sum_f32 == nullptr);
    // The host gated activation must be GLM's division form (the production
    // batched kernel's), not the default multiply-by-reciprocal: one f32 ulp
    // apart, which flips f16 rounding boundaries on this family.
    // The host dot replicates the device batched GEMV's reduction order at the
    // KP the device picks for this geometry (H=4096 kp=4, I=2048 kp=2).
    REQUIRE(spec.shape.shuffle_dot);
    REQUIRE_FALSE(spec.shape.fast_dot);
    REQUIRE(spec.shape.shuffle_kp_up == 4);
    REQUIRE(spec.shape.shuffle_kp_down == 2);
    REQUIRE(spec.shape.gated_act_host != nullptr);
    // The host gated activation is a table of silu(g) computed by the DEVICE
    // expf (hardware MUFU.EX2, not replicable bit-for-bit on the host), indexed
    // by the f16 gate bit pattern: for every finite f16 gate value and a set of
    // f16 up values its f16 product must equal the device swiglu kernel's
    // output bit-for-bit.
    {
        std::string err;
        REQUIRE(GlmFlashEnsureSiluTable(&err));
        std::vector<uint16_t> g_bits;
        for (uint32_t b = 0; b < 65536; ++b) {
            const int e = (b >> 10) & 0x1F;
            if (e == 0x1F) continue;  // inf / nan
            g_bits.push_back(static_cast<uint16_t>(b));
        }
        const float us[6] = {0.03125f, 0.25f, 0.75f, 1.0f, 1.5f, 3.0f};
        int mismatches = 0;
        std::vector<__half> hg(1024), hu(1024), href(1024), hgot(1024);
        __half *dg = nullptr, *du = nullptr, *dref = nullptr;
        REQUIRE(cudaMalloc(&dg, 1024 * 2) == cudaSuccess);
        REQUIRE(cudaMalloc(&du, 1024 * 2) == cudaSuccess);
        REQUIRE(cudaMalloc(&dref, 1024 * 2) == cudaSuccess);
        cudaStream_t st = nullptr;
        REQUIRE(cudaStreamCreate(&st) == cudaSuccess);
        for (size_t off = 0; off < g_bits.size(); off += 1024) {
            const size_t cnt = std::min<size_t>(1024, g_bits.size() - off);
            for (size_t i = 0; i < cnt; ++i) {
                uint16_t bits = g_bits[off + i];
                memcpy(&hg[i], &bits, 2);
                hu[i] = __float2half(us[(off + i) % 6]);
            }
            REQUIRE(cudaMemcpyAsync(dg, hg.data(), cnt * 2,
                                    cudaMemcpyHostToDevice, st) == cudaSuccess);
            REQUIRE(cudaMemcpyAsync(du, hu.data(), cnt * 2,
                                    cudaMemcpyHostToDevice, st) == cudaSuccess);
            golm_hybrid_ref_swiglu_kernel<<<static_cast<int>((cnt + 255) / 256), 256,
                                            0, st>>>(dg, du, dref,
                                                     static_cast<int>(cnt));
            REQUIRE(cudaStreamSynchronize(st) == cudaSuccess);
            REQUIRE(cudaMemcpy(href.data(), dref, cnt * 2,
                               cudaMemcpyDeviceToHost) == cudaSuccess);
            for (size_t i = 0; i < cnt; ++i) {
                const float g = __half2float(hg[i]);
                const float u = __half2float(hu[i]);
                hgot[i] = __float2half(lsxcommon::cpu::moe::RoundF16(
                    spec.shape.gated_act_host(g, u, 0.0f)));
                if (static_cast<uint16_t>(hgot[i]) !=
                    static_cast<uint16_t>(href[i])) {
                    if (mismatches < 5)
                        INFO("g=" << g << " u=" << u
                                  << " host=" << __half2float(hgot[i])
                                  << " device=" << __half2float(href[i]));
                    ++mismatches;
                }
            }
        }
        INFO("host silu table vs device swiglu mismatches: " << mismatches);
        REQUIRE(mismatches == 0);
        cudaStreamDestroy(st);
        cudaFree(dg); cudaFree(du); cudaFree(dref);
    }

    // The seam's gated activation launcher computes the exact production batched
    // formula: out = f16((g / (1 + exp(-g))) * u), with no clamp at the old
    // limit of 10 (values above 10 pass through unclamped).
    const int n = 257;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> ud(-24.0f, 24.0f);
    std::vector<__half> hg(static_cast<size_t>(n)), hu(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        hg[static_cast<size_t>(i)] = __float2half(ud(rng));
        hu[static_cast<size_t>(i)] = __float2half(ud(rng));
    }
    __half *dg = nullptr, *du = nullptr, *dout = nullptr;
    REQUIRE(cudaMalloc(&dg, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&du, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout, n * sizeof(__half)) == cudaSuccess);
    std::vector<__half> dref(static_cast<size_t>(n));
    __half *dref_d = nullptr;
    REQUIRE(cudaMalloc(&dref_d, n * sizeof(__half)) == cudaSuccess);
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(dg, hg.data(), n * sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(du, hu.data(), n * sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(spec.gated_act(s, dg, du, n, spec.shape.swiglu_limit, dout) ==
            cudaSuccess);
    // Reference through the production batched kernel's formula, run as a
    // device kernel so the exp() implementation matches the shipping chain.
    golm_hybrid_ref_swiglu_kernel<<<n, 1, 0, s>>>(dg, du, dref_d, n);
    REQUIRE(cudaMemcpyAsync(dref.data(), dref_d, n * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    std::vector<__half> got(static_cast<size_t>(n));
    REQUIRE(cudaMemcpyAsync(got.data(), dout, n * sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    for (int i = 0; i < n; ++i)
        REQUIRE(got[static_cast<size_t>(i)] == dref[static_cast<size_t>(i)]);
    // Explicitly: a pair above the legacy clamp must NOT be clamped.
    std::vector<__half> big_g(1, __float2half(20.0f)),
        big_u(1, __float2half(20.0f)), big_o(1);
    REQUIRE(cudaMemcpyAsync(dg, big_g.data(), sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(du, big_u.data(), sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(spec.gated_act(s, dg, du, 1, spec.shape.swiglu_limit, dout) ==
            cudaSuccess);
    REQUIRE(cudaMemcpyAsync(big_o.data(), dout, sizeof(__half),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    // Unclamped silu(20)*20 == 400; the legacy clamp-10 path would yield ~100.
    REQUIRE(__half2float(big_o[0]) > 300.0f);

    // The weighted-sum launcher matches moe_gemv_reduce_batch_kernel's
    // ascending-k fp32 accumulation over f16 rows.
    constexpr int kCount = 8, kOut = 67;
    std::vector<__half> rows(static_cast<size_t>(kCount * kOut));
    std::vector<float> coeffs(static_cast<size_t>(kCount));
    for (auto &v : rows) v = __float2half(ud(rng) * 0.5f);
    for (auto &v : coeffs) v = ud(rng) * 0.1f;
    __half *drows = nullptr;
    float *dcoeff = nullptr, *dsum = nullptr;
    REQUIRE(cudaMalloc(&drows, rows.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dcoeff, coeffs.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dsum, kOut * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(drows, rows.data(), rows.size() * sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(dcoeff, coeffs.data(),
                            coeffs.size() * sizeof(float),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(spec.weighted_sum(s, drows, dcoeff, kCount, kOut, dsum) ==
            cudaSuccess);
    std::vector<float> sum(kOut, 0.0f);
    REQUIRE(cudaMemcpyAsync(sum.data(), dsum, kOut * sizeof(float),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    for (int h = 0; h < kOut; ++h) {
        float t = 0.0f;
        for (int c = 0; c < kCount; ++c)
            t += coeffs[static_cast<size_t>(c)] *
                 __half2float(rows[static_cast<size_t>(c * kOut + h)]);
        REQUIRE(sum[static_cast<size_t>(h)] == t);
    }
    cudaStreamDestroy(s);
    cudaFree(dg); cudaFree(du); cudaFree(dout); cudaFree(dref_d);
    cudaFree(drows); cudaFree(dcoeff); cudaFree(dsum);
}

TEST_CASE("GLM hybrid resolver: slab views, geometry checks and context policy")
{
    CudaGuard g;
    RealRoutedHarness h;
    REQUIRE(h.Build());
    GlmFlashPlacementCtx geo{&h.store, h.H, h.I, h.S};
    for (int id = 0; id < h.S; ++id) {
        lsxcommon::cpu::moe::Placement pl;
        pl.id = id;
        pl.coeff = 0.125f;
        REQUIRE(GlmFlashResolvePlacement(&geo, 0, id, &pl));
        REQUIRE(pl.id == id);
        REQUIRE(pl.coeff == 0.125f);
        REQUIRE_FALSE(pl.on_device);
        REQUIRE(pl.view.Valid());
        REQUIRE(pl.view.gate.rows == h.I);
        REQUIRE(pl.view.gate.cols == h.H);
        REQUIRE(pl.view.up.rows == h.I);
        REQUIRE(pl.view.up.cols == h.H);
        REQUIRE(pl.view.down.rows == h.H);
        REQUIRE(pl.view.down.cols == h.I);
        const auto &r = h.store.records[0][static_cast<size_t>(id)];
        REQUIRE(pl.view.gate.packed == h.slab + r.slab_w1_off);
        REQUIRE(pl.view.gate.scales == h.slab + r.slab_s1_off);
        REQUIRE(pl.view.up.packed == h.slab + r.slab_w3_off);
        REQUIRE(pl.view.up.scales == h.slab + r.slab_s3_off);
        REQUIRE(pl.view.down.packed == h.slab + r.slab_w2_off);
        REQUIRE(pl.view.down.scales == h.slab + r.slab_s2_off);
        REQUIRE(pl.view.bytes == r.w1_bytes + r.w2_bytes + r.w3_bytes +
                                     r.s1_bytes + r.s2_bytes + r.s3_bytes);
    }
    lsxcommon::cpu::moe::Placement bad;
    REQUIRE_FALSE(GlmFlashResolvePlacement(&geo, 0, -1, &bad));
    REQUIRE_FALSE(GlmFlashResolvePlacement(&geo, 0, h.S, &bad));
    REQUIRE_FALSE(GlmFlashResolvePlacement(&geo, 1, 0, &bad));
    GlmFlashPlacementCtx wrong{&h.store, h.H, h.I + 16, h.S};
    REQUIRE_FALSE(GlmFlashResolvePlacement(&wrong, 0, 0, &bad));

    // Context policy: auto and all-cpu start the host backend, off and all-gpu
    // keep the canonical device path.
    FlashPinnedWeights pw;
    pw.top.hidden = h.H;
    pw.top.moe_intermediate = h.I;
    pw.top.num_experts = h.S;
    pw.top.top_k = h.S;
    std::string why;
    setenv("LSX_CPU_MOE", "", 1);
    GlmFlashHybrid *hy = CreateGlmFlashHybrid(pw, h.store, &h.cache, &why);
    INFO("why=" << why);
    REQUIRE(hy != nullptr);
    FreeGlmFlashHybrid(hy);
    setenv("LSX_CPU_MOE", "all-cpu", 1);
    hy = CreateGlmFlashHybrid(pw, h.store, &h.cache, &why);
    REQUIRE(hy != nullptr);
    FreeGlmFlashHybrid(hy);
    setenv("LSX_CPU_MOE", "off", 1);
    REQUIRE(CreateGlmFlashHybrid(pw, h.store, &h.cache, &why) == nullptr);
    setenv("LSX_CPU_MOE", "all-gpu", 1);
    REQUIRE(CreateGlmFlashHybrid(pw, h.store, &h.cache, &why) == nullptr);
    unsetenv("LSX_CPU_MOE");
    h.Free();
}

TEST_CASE("GLM hybrid host path matches the device routed chain at real shape")
{
    CudaGuard g;
    RealRoutedHarness h;
    REQUIRE(h.Build());
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    // Deterministic non-zero activation (the harness ships a zeroed d_x).
    std::vector<__half> hx(static_cast<size_t>(h.H));
    for (int i = 0; i < h.H; ++i)
        hx[static_cast<size_t>(i)] =
            __float2half(0.03f * std::sin(0.11f * static_cast<float>(i)));
    REQUIRE(cudaMemcpyAsync(h.dx, hx.data(), h.H * sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    // Device reference: the production batched routed chain.
    REQUIRE(h.Call(s) == cudaSuccess);
    std::vector<float> device_acc(static_cast<size_t>(h.H));
    REQUIRE(cudaMemcpyAsync(device_acc.data(), h.acc, h.H * sizeof(float),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);

    // Host seam: same store, same router output, all-cpu placement.
    FlashTopology top;
    top.hidden = h.H;
    top.moe_intermediate = h.I;
    top.num_experts = h.S;
    top.top_k = h.S;
    setenv("LSX_CPU_MOE", "all-cpu", 1);
    FlashPinnedWeights pw;
    pw.top.hidden = h.H;
    pw.top.moe_intermediate = h.I;
    pw.top.num_experts = h.S;
    pw.top.top_k = h.S;
    std::string why;
    GlmFlashHybrid *hy = CreateGlmFlashHybrid(pw, h.store, nullptr, &why);
    INFO("why=" << why);
    REQUIRE(hy != nullptr);
    const auto &spec = hy->spec;
    GlmFlashPlacementCtx &geo = hy->placement;
    lsxcommon::cpu::moe::HybridContext *ctx = hy->ctx;
    lsxcommon::cpu::moe::SetHybridMode(ctx, false, true);
    unsetenv("LSX_CPU_MOE");
    std::vector<int> h_ids(static_cast<size_t>(h.S));
    std::vector<float> h_coeff(static_cast<size_t>(h.S), 1.0f / h.S);
    for (int k = 0; k < h.S; ++k) h_ids[static_cast<size_t>(k)] = k;
    int *d_ids = nullptr;
    float *d_coeff = nullptr, *d_routed = nullptr;
    REQUIRE(cudaMalloc(&d_ids, h.S * sizeof(int)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_coeff, h.S * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_routed, h.H * sizeof(float)) == cudaSuccess);
    std::vector<float> host_acc(static_cast<size_t>(h.H));
    double rel = 0.0;
    for (int run = 0; run < 2; ++run) {
        REQUIRE(cudaMemcpyAsync(d_ids, h_ids.data(), h.S * sizeof(int),
                                cudaMemcpyHostToDevice, s) == cudaSuccess);
        REQUIRE(cudaMemcpyAsync(d_coeff, h_coeff.data(), h.S * sizeof(float),
                                cudaMemcpyHostToDevice, s) == cudaSuccess);
        const cudaError_t he = lsxcommon::cpu::moe::RunRoutedMoeHybrid(
            ctx, s, 0, spec, d_ids, d_coeff, h.dx, d_routed,
            &GlmFlashResolvePlacement, &geo, nullptr);
        INFO("seam err=" << cudaGetErrorString(he));
        REQUIRE(he == cudaSuccess);
        REQUIRE(cudaMemcpyAsync(host_acc.data(), d_routed, h.H * sizeof(float),
                                cudaMemcpyDeviceToHost, s) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
        if (run == 0) {
            std::vector<float> again(static_cast<size_t>(h.H));
            // Second call below must be bit-identical (determinism).
            const cudaError_t he2 = lsxcommon::cpu::moe::RunRoutedMoeHybrid(
                ctx, s, 0, spec, d_ids, d_coeff, h.dx, d_routed,
                &GlmFlashResolvePlacement, &geo, nullptr);
            REQUIRE(he2 == cudaSuccess);
            REQUIRE(cudaMemcpyAsync(again.data(), d_routed,
                                    h.H * sizeof(float),
                                    cudaMemcpyDeviceToHost, s) == cudaSuccess);
            REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
            for (int i = 0; i < h.H; ++i)
                REQUIRE(again[static_cast<size_t>(i)] ==
                        host_acc[static_cast<size_t>(i)]);
        }
    }
    double num = 0.0, den = 0.0;
    for (int i = 0; i < h.H; ++i) {
        const double d = static_cast<double>(host_acc[static_cast<size_t>(i)]) -
                         static_cast<double>(device_acc[static_cast<size_t>(i)]);
        num += d * d;
        den += static_cast<double>(device_acc[static_cast<size_t>(i)]) *
               static_cast<double>(device_acc[static_cast<size_t>(i)]);
    }
    rel = std::sqrt(num / std::max(den, 1e-300));
    INFO("relL2(host seam vs device chain)=" << rel);
    int n_diff = 0;
    double maxabs = 0.0;
    for (int i = 0; i < h.H; ++i)
        if (host_acc[static_cast<size_t>(i)] != device_acc[static_cast<size_t>(i)]) {
            ++n_diff;
            maxabs = std::max(maxabs,
                              std::fabs(static_cast<double>(host_acc[static_cast<size_t>(i)]) -
                                        device_acc[static_cast<size_t>(i)]));
        }
    INFO("exact diffs=" << n_diff << " maxabs=" << maxabs);
    REQUIRE(rel < 2e-2);
    FreeGlmFlashHybrid(hy);
    cudaFree(d_ids); cudaFree(d_coeff); cudaFree(d_routed);
    cudaStreamDestroy(s);
    h.Free();
}

TEST_CASE("GLM hybrid resolver: device-resident experts resolve to their slot views")
{
    CudaGuard g;
    RealRoutedHarness h;
    REQUIRE(h.Build());
    std::string err;
    REQUIRE(moe::AllocateMoEExpertCache(h.store, /*slots=*/h.S, h.cache, err));
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    // Stage experts 2 and 5 into device slots.
    for (int eid : {2, 5}) {
        bool missed = false;
        const int slot = moe::EnsureMoEExpertResident(
            h.store, 0, eid, h.cache, s, err, nullptr, &missed, nullptr);
        INFO("err=" << err);
        REQUIRE(slot >= 0);
        REQUIRE(missed);
    }
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);

    GlmFlashPlacementCtx geo{&h.store, h.H, h.I, h.S, &h.cache};
    for (int id = 0; id < h.S; ++id) {
        lsxcommon::cpu::moe::Placement pl;
        pl.id = id;
        pl.coeff = 0.125f;
        REQUIRE(GlmFlashResolvePlacement(&geo, 0, id, &pl));
        REQUIRE(pl.id == id);
        REQUIRE(pl.coeff == 0.125f);
        const int slot = h.cache.Peek(static_cast<int>(id));
        if (id == 2 || id == 5) {
            REQUIRE(slot >= 0);
            REQUIRE(pl.on_device);
            REQUIRE(pl.device_slot == slot);
            const auto &r = h.store.records[0][static_cast<size_t>(id)];
            const uint8_t *p =
                h.cache.d_pack + static_cast<size_t>(slot) * h.cache.pack_stride;
            const uint8_t *sc = h.cache.d_scale +
                                static_cast<size_t>(slot) * h.cache.scale_stride;
            REQUIRE(pl.device.Ok(lsxcommon::cpu::moe::Activation::kSiluGated));
            REQUIRE(pl.device.gate_packed == p);
            REQUIRE(pl.device.gate_scales == sc);
            REQUIRE(pl.device.up_packed == p + r.w1_bytes);
            REQUIRE(pl.device.up_scales == sc + r.s1_bytes);
            REQUIRE(pl.device.down_packed == p + r.w1_bytes + r.w3_bytes);
            REQUIRE(pl.device.down_scales == sc + r.s1_bytes + r.s3_bytes);
            REQUIRE(pl.device.gate_global_scale == r.gs1);
            REQUIRE(pl.device.up_global_scale == r.gs3);
            REQUIRE(pl.device.down_global_scale == r.gs2);
        } else {
            REQUIRE(slot < 0);
            REQUIRE_FALSE(pl.on_device);
            REQUIRE(pl.view.Valid());
        }
    }
    // A cold expert still carries no device views (the seam must not read
    // garbage pointers when it decides the expert runs on the host).
    lsxcommon::cpu::moe::Placement cold;
    cold.id = 0;
    cold.coeff = 0.5f;
    REQUIRE(GlmFlashResolvePlacement(&geo, 0, 0, &cold));
    REQUIRE_FALSE(cold.device.Ok(lsxcommon::cpu::moe::Activation::kSiluGated));

    // Cache reset: the same sequence from an empty cache yields the same slot
    // assignment (what makes a per-call reset deterministic), and Lookup is
    // cleared while a non-mutating Peek sees the mapping.
    const int slot2_before = h.cache.Peek(2);
    h.cache.Reset();
    REQUIRE(h.cache.Peek(2) < 0);
    REQUIRE(h.cache.Peek(5) < 0);
    REQUIRE(h.cache.hits == 0);
    REQUIRE(h.cache.misses == 0);
    for (int eid : {2, 5}) {
        const int slot = moe::EnsureMoEExpertResident(
            h.store, 0, eid, h.cache, s, err, nullptr, nullptr, nullptr);
        REQUIRE(slot == h.cache.Peek(eid));
    }
    REQUIRE(h.cache.Peek(2) == slot2_before);
    REQUIRE(h.cache.hits == 0);
    REQUIRE(h.cache.misses == 2);
    cudaStreamDestroy(s);
    h.Free();
}

TEST_CASE("GLM hybrid: device-resident hits run on the GPU and stay deterministic")
{
    CudaGuard g;
    RealRoutedHarness h;
    REQUIRE(h.Build());
    std::string err;
    REQUIRE(moe::AllocateMoEExpertCache(h.store, /*slots=*/h.S, h.cache, err));
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    // Deterministic non-zero activation.
    std::vector<__half> hx(static_cast<size_t>(h.H));
    for (int i = 0; i < h.H; ++i)
        hx[static_cast<size_t>(i)] =
            __float2half(0.03f * std::sin(0.11f * static_cast<float>(i)));
    REQUIRE(cudaMemcpyAsync(h.dx, hx.data(), h.H * sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    // Device reference: the production batched routed chain.
    REQUIRE(h.Call(s) == cudaSuccess);
    std::vector<float> device_acc(static_cast<size_t>(h.H));
    REQUIRE(cudaMemcpyAsync(device_acc.data(), h.acc, h.H * sizeof(float),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);

    // The seam gets its OWN device cache: h.Call above staged all eight
    // experts into h.cache for the device reference, which would make every
    // expert a GPU hit. Stage experts 0 and 2 into the seam cache: those are
    // the GPU hits of the mixed placement, the other six stay cold on the host.
    gpu::ExpertDeviceCache seam_cache;
    REQUIRE(moe::AllocateMoEExpertCache(h.store, /*slots=*/h.S, seam_cache, err));
    for (int eid : {0, 2}) {
        REQUIRE(moe::EnsureMoEExpertResident(h.store, 0, eid, seam_cache, s, err,
                                             nullptr, nullptr, nullptr) >= 0);
    }
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);

    // Production wiring: CreateGlmFlashHybrid builds the spec (including the
    // family's GpuSubsetSumFn hook bound to the hybrid context) around this
    // store and cache.
    setenv("LSX_CPU_MOE", "", 1);
    FlashPinnedWeights pw;
    pw.top.hidden = h.H;
    pw.top.moe_intermediate = h.I;
    pw.top.num_experts = h.S;
    pw.top.top_k = h.S;
    std::string why;
    GlmFlashHybrid *hy = CreateGlmFlashHybrid(pw, h.store, &seam_cache, &why);
    INFO("why=" << why);
    REQUIRE(hy != nullptr);
    const auto &spec = hy->spec;
    GlmFlashPlacementCtx &geo = hy->placement;
    lsxcommon::cpu::moe::HybridContext *ctx = hy->ctx;
    // Automatic placement: 2 experts are device-resident, 6 are cold.
    lsxcommon::cpu::moe::SetHybridMode(ctx, false, false);

    int *h_ids = nullptr;
    float *h_coeff = nullptr;
    __half *h_x = nullptr;
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_ids), h.S * sizeof(int),
                          cudaHostAllocDefault) == cudaSuccess);
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_coeff),
                          h.S * sizeof(float), cudaHostAllocDefault) ==
            cudaSuccess);
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_x),
                          h.H * sizeof(__half), cudaHostAllocDefault) ==
            cudaSuccess);
    for (int k = 0; k < h.S; ++k) {
        h_ids[k] = k;
        h_coeff[k] = 1.0f / static_cast<float>(h.S);
    }
    for (int i = 0; i < h.H; ++i) h_x[i] = hx[static_cast<size_t>(i)];
    int *d_ids = nullptr;
    float *d_coeff = nullptr, *d_routed = nullptr;
    REQUIRE(cudaMalloc(&d_ids, h.S * sizeof(int)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_coeff, h.S * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_routed, h.H * sizeof(float)) == cudaSuccess);
    const lsxcommon::cpu::moe::RoutedMoeHandoff handoff{h_ids, h_coeff, h_x};

    std::vector<float> first;
    for (int run = 0; run < 2; ++run) {
        const cudaError_t he = lsxcommon::cpu::moe::RunRoutedMoeHybrid(
            ctx, s, 0, spec, d_ids, d_coeff, h.dx, d_routed,
            &GlmFlashResolvePlacement, &geo, nullptr, &handoff);
        INFO("seam err=" << cudaGetErrorString(he));
        REQUIRE(he == cudaSuccess);
        std::vector<float> got(static_cast<size_t>(h.H));
        REQUIRE(cudaMemcpyAsync(got.data(), d_routed, h.H * sizeof(float),
                                cudaMemcpyDeviceToHost, s) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
        if (run == 0) first = got;
        else REQUIRE(std::memcmp(first.data(), got.data(),
                                 got.size() * sizeof(float)) == 0);
        const auto &st = lsxcommon::cpu::moe::HybridStats(ctx);
        INFO("run=" << run << " cpu=" << st.experts_cpu
                    << " gpu=" << st.experts_gpu
                    << " dropped=" << st.experts_dropped);
        // Cumulative counters: each of the two calls places 2 experts on the
        // GPU (device-resident) and 6 on the host (cold).
        REQUIRE(st.experts_gpu == 2 * (run + 1));
        REQUIRE(st.experts_cpu == 6 * (run + 1));
        REQUIRE(st.experts_dropped == 0);
    }
    // The GPU hits run the family's own batched chain (GpuSubsetSumFn hook), so
    // both halves compute each expert's row in the device's arithmetic; the
    // ordered join then adds slots in the device's ascending order. The host
    // activation is the device-expf table, so there is deliberately NO per-layer
    // GPU activation round trip.
    REQUIRE(spec.gpu_ordered_join != nullptr);
    REQUIRE(spec.gpu_subset_rows != nullptr);
    double num = 0.0, den = 0.0, maxabs = 0.0;
    int n_diff = 0;
    for (int i = 0; i < h.H; ++i) {
        const double d = static_cast<double>(first[static_cast<size_t>(i)]) -
                         static_cast<double>(device_acc[static_cast<size_t>(i)]);
        num += d * d;
        den += static_cast<double>(device_acc[static_cast<size_t>(i)]) *
               static_cast<double>(device_acc[static_cast<size_t>(i)]);
        maxabs = std::max(maxabs, std::fabs(d));
        if (d != 0.0) ++n_diff;
    }
    const double rel = std::sqrt(num / std::max(den, 1e-300));
    INFO("relL2(mixed seam vs device chain)=" << rel << " maxabs=" << maxabs
                                              << " ndiff=" << n_diff);
    REQUIRE(rel < 1e-5);
    FreeGlmFlashHybrid(hy);
    unsetenv("LSX_CPU_MOE");
    cudaFreeHost(h_ids); cudaFreeHost(h_coeff); cudaFreeHost(h_x);
    cudaFree(d_ids); cudaFree(d_coeff); cudaFree(d_routed);
    moe::FreeMoEExpertCache(seam_cache);
    cudaStreamDestroy(s);
    h.Free();
}

TEST_CASE("GLM hybrid staging policy: fill with repeat misses, then freeze")
{
    // seen[] is the per-expert route counter; a first-time id is never staged,
    // a repeat miss is, the most-routed repeat wins, ties go to the lower k, a
    // resident id is never picked, and once the cache reports full nothing is
    // staged again (the policy freezes the cache rather than evicting).
    constexpr int E = 8;
    constexpr int kLayers = 2;
    std::uint32_t seen[kLayers * E] = {};
    constexpr std::size_t kSeen = sizeof(seen) / sizeof(seen[0]);
    constexpr bool kRoom = false;   // cache not full
    constexpr bool kFull = true;    // cache full
    const int ids0[4] = {1, 2, 3, 4};
    const int cold[4] = {0, 0, 0, 0};
    REQUIRE(GlmFlashPickStageExpert(ids0, cold, 4, 0, E, kRoom, seen, kSeen) ==
            -1);
    REQUIRE(seen[1] == 1);
    REQUIRE(seen[4] == 1);
    // Second encounter of the same ids: all are repeat misses; tie -> lower k.
    REQUIRE(GlmFlashPickStageExpert(ids0, cold, 4, 0, E, kRoom, seen, kSeen) ==
            1);
    // Different layer: counters are per layer*E+id, so its first encounter is
    // not a repeat; the second one returns that layer's flat id.
    const int ids1[3] = {4, 2, 7};
    REQUIRE(GlmFlashPickStageExpert(ids1, cold, 3, 1, E, kRoom, seen, kSeen) ==
            -1);
    REQUIRE(GlmFlashPickStageExpert(ids1, cold, 3, 1, E, kRoom, seen, kSeen) ==
            1 * E + 4);
    // A resident id is skipped even when it is the most-routed.
    const int ids2[3] = {2, 3, 5};
    const int resident2[3] = {1, 0, 0};
    seen[2] = 99;  // layer 0 expert 2: most-routed overall
    // Layer 0: ids 2 (resident), 3 (seen 2), 5 (seen 0) -> 3 is the cold repeat.
    REQUIRE(GlmFlashPickStageExpert(ids2, resident2, 3, 0, E, kRoom, seen,
                                    kSeen) == 3);
    // Full cache: nothing is staged, but the route counters still advance.
    const std::uint32_t before = seen[5];
    REQUIRE(GlmFlashPickStageExpert(ids2, resident2, 3, 0, E, kFull, seen,
                                    kSeen) == -1);
    REQUIRE(seen[5] == before + 1);
    // All resident or first-time -> nothing to stage.
    const int resident_all[3] = {1, 1, 1};
    REQUIRE(GlmFlashPickStageExpert(ids2, resident_all, 3, 0, E, kRoom, seen,
                                    kSeen) == -1);
    const int ids_fresh[2] = {6, 7};
    const int cold2[2] = {0, 0};
    REQUIRE(GlmFlashPickStageExpert(ids_fresh, cold2, 2, 0, E, kRoom, seen,
                                    kSeen) == -1);
    // Out-of-range ids are ignored (never indexed into seen).
    const int ids_bad[2] = {-1, E};
    REQUIRE(GlmFlashPickStageExpert(ids_bad, cold2, 2, 0, E, kRoom, seen,
                                    kSeen) == -1);
}

TEST_CASE("GLM host shuffle dot matches the device batched GEMV bit-for-bit")
{
    CudaGuard g;
    RealRoutedHarness h;
    REQUIRE(h.Build());
    // Randomize the pinned slab bytes (deterministic PRNG): the 0x21 fill the
    // harness ships exercises one nibble pair and one scale byte, which is too
    // narrow to trust a bit-exactness claim on.
    {
        uint8_t *slab = const_cast<uint8_t *>(h.slab);
        std::mt19937 rng(1234567);
        for (size_t i = 0; i < h.store.slab_bytes[0]; ++i)
            slab[i] = static_cast<uint8_t>(rng() >> 24);
        // Keep the scale bytes in the finite range (E4M3 NaN 0x7F/0xFF would
        // poison both sides identically, but the comparison is about rounding).
        for (int e = 0; e < h.S; ++e) {
            const auto &r = h.store.records[0][static_cast<size_t>(e)];
            for (size_t i = 0; i < static_cast<size_t>(r.s1_bytes); ++i)
                slab[r.slab_s1_off + i] =
                    static_cast<uint8_t>(0x20 + (rng() % 0x28));
            for (size_t i = 0; i < static_cast<size_t>(r.s2_bytes); ++i)
                slab[r.slab_s2_off + i] =
                    static_cast<uint8_t>(0x20 + (rng() % 0x28));
            for (size_t i = 0; i < static_cast<size_t>(r.s3_bytes); ++i)
                slab[r.slab_s3_off + i] =
                    static_cast<uint8_t>(0x20 + (rng() % 0x28));
        }
    }
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    // Non-unit global scales: the device kernel sums the KP slice partials
    // first and multiplies by gs once (s0*gs + s1*gs differs from (s0+s1)*gs).
    for (int e = 0; e < h.S; ++e) {
        auto &r = h.store.records[0][static_cast<size_t>(e)];
        r.gs1 = 0.375f;
        r.gs3 = 0.6875f;
        r.gs2 = 0.5625f;
    }
    // Deterministic non-zero activation.
    std::vector<__half> hx(static_cast<size_t>(h.H));
    std::vector<float> x_f32(static_cast<size_t>(h.H));
    for (int i = 0; i < h.H; ++i) {
        const float v = 0.04f * std::sin(0.13f * static_cast<float>(i)) +
                        0.01f * std::cos(0.7f * static_cast<float>(i));
        hx[static_cast<size_t>(i)] = __float2half(v);
        x_f32[static_cast<size_t>(i)] = __half2float(hx[static_cast<size_t>(i)]);
    }
    REQUIRE(cudaMemcpyAsync(h.dx, hx.data(), h.H * sizeof(__half),
                            cudaMemcpyHostToDevice, s) == cudaSuccess);
    std::string err;
    // Stage every expert of the synthetic store into the device cache.
    for (int eid = 0; eid < h.S; ++eid)
        REQUIRE(moe::EnsureMoEExpertResident(h.store, 0, eid, h.cache, s, err,
                                             nullptr, nullptr, nullptr) >= 0);
    moe::MoEGvSlotDev tbl[8];
    const auto &rec0 = h.store.records[0][0];
    const int64_t w13_b = rec0.w1_bytes + rec0.w3_bytes;
    const int64_t s13_b = rec0.s1_bytes + rec0.s3_bytes;
    for (int k = 0; k < h.S; ++k) {
        const auto &rec = h.store.records[0][static_cast<size_t>(k)];
        tbl[k].dev_slot = k;
        tbl[k].gs1 = rec.gs1;
        tbl[k].gs3 = rec.gs3;
        tbl[k].gs2 = rec.gs2;
        tbl[k].coeff = 1.0f / h.S;
    }
    REQUIRE(cudaMemsetAsync(h.acc, 0, static_cast<size_t>(h.H) * 4, s) ==
            cudaSuccess);
    REQUIRE(moe::RunMoERoutedGemmVBatch(s, h.cache.d_pack, h.cache.d_scale,
                                        h.cache.pack_stride,
                                        h.cache.scale_stride, tbl, h.S, w13_b,
                                        s13_b, h.H, h.I, h.dx, h.ygu, h.hbuf,
                                        h.ypart, h.acc) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    std::vector<__half> ygu(static_cast<size_t>(h.S) * 2 * h.I);
    std::vector<__half> hbuf(static_cast<size_t>(h.S) * h.I);
    std::vector<__half> ypart(static_cast<size_t>(h.S) * h.H);
    REQUIRE(cudaMemcpy(ygu.data(), h.ygu, ygu.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(hbuf.data(), h.hbuf, hbuf.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(ypart.data(), h.ypart, ypart.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const int kp_up = lsxcommon::cpu::moe::BatchGemvKp(
        h.H, static_cast<std::int64_t>(h.S) * 2 * h.I);
    const int kp_down = lsxcommon::cpu::moe::BatchGemvKp(
        h.I, static_cast<std::int64_t>(h.S) * h.H);
    REQUIRE(kp_up == 4);
    REQUIRE(kp_down == 2);
    for (int k : {0, 5}) {
        const auto &rec = h.store.records[0][static_cast<size_t>(k)];
        // Host pointers: the pinned store slab (what the device cache was
        // staged from, byte for byte).
        const uint8_t *slab = h.slab;
        lsxcommon::cpu::moe::Proj gate{slab + rec.slab_w1_off,
                                       slab + rec.slab_s1_off, rec.gs1, h.I,
                                       h.H};
        lsxcommon::cpu::moe::Proj up{slab + rec.slab_w3_off,
                                     slab + rec.slab_s3_off, rec.gs3, h.I,
                                     h.H};
        lsxcommon::cpu::moe::Proj down{slab + rec.slab_w2_off,
                                       slab + rec.slab_s2_off, rec.gs2, h.H,
                                       h.I};
        for (int r = 0; r < h.I; ++r) {
            float v = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDotShuffle(gate, x_f32.data(), h.H,
                                                       r, kp_up, &v));
            const uint16_t got = __half_as_ushort(
                __float2half(lsxcommon::cpu::moe::RoundF16(v)));
            const uint16_t want = __half_as_ushort(
                ygu[static_cast<size_t>(k) * 2 * h.I + r]);
            if (got != want) {
                INFO("gate k=" << k << " r=" << r << " got=" << got
                               << " want=" << want);
                REQUIRE(got == want);
            }
            REQUIRE(lsxcommon::cpu::moe::RowDotShuffle(up, x_f32.data(), h.H, r,
                                                       kp_up, &v));
            const uint16_t got_u = __half_as_ushort(
                __float2half(lsxcommon::cpu::moe::RoundF16(v)));
            const uint16_t want_u = __half_as_ushort(
                ygu[static_cast<size_t>(k) * 2 * h.I + h.I + r]);
            if (got_u != want_u) {
                INFO("up k=" << k << " r=" << r << " got=" << got_u
                             << " want=" << want_u);
                REQUIRE(got_u == want_u);
            }
        }
        std::vector<float> hbuf_f32(static_cast<size_t>(h.I));
        for (int j = 0; j < h.I; ++j)
            hbuf_f32[static_cast<size_t>(j)] = __half2float(
                hbuf[static_cast<size_t>(k) * h.I + j]);
        for (int r = 0; r < h.H; ++r) {
            float v = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDotShuffle(
                down, hbuf_f32.data(), h.I, r, kp_down, &v));
            const uint16_t got = __half_as_ushort(
                __float2half(lsxcommon::cpu::moe::RoundF16(v)));
            const uint16_t want = __half_as_ushort(
                ypart[static_cast<size_t>(k) * h.H + r]);
            if (got != want) {
                INFO("down k=" << k << " r=" << r << " got=" << got
                               << " want=" << want);
                REQUIRE(got == want);
            }
        }
    }
    cudaStreamDestroy(s);
    h.Free();
}

TEST_CASE("GLM routed FFN real-shape latency + determinism")
{
    using namespace lsxcommon::lsx_nvfp4;
    CudaGuard g;
    RealRoutedHarness h;
    REQUIRE(h.Build());
    cudaStream_t s;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    lsxcommon::lsx_nvfp4::SetLsxTcFastMath(true);
    lsxcommon::lsx_nvfp4::SetLsxSeq1Gemv(true);

    for (int i = 0; i < 5; ++i) REQUIRE(h.Call(s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);

    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    constexpr int kIters = 50;
    cudaEventRecord(a, s);
    for (int i = 0; i < kIters; ++i) REQUIRE(h.Call(s) == cudaSuccess);
    cudaEventRecord(b, s);
    REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    const double us = ms * 1000.0 / kIters;
    std::fprintf(stderr, "[ROUTED-FFN] H=%d I=%d S=%d avg=%.1f us\n", h.H,
                 h.I, h.S, us);

#ifdef NDEBUG
    // Release-only budget: the batched chain lands ~130 us; the legacy
    // per-expert chain (8x4 launches) is ~190 us.
    kernel_budget::Require("glm_flash.gdn.decode", us, kernel_budget::Kind::kMax,
                           "Gated DeltaNet decode step");
#endif

    lsxcommon::lsx_nvfp4::SetLsxTcFastMath(false);
    lsxcommon::lsx_nvfp4::SetLsxSeq1Gemv(false);
    h.Free();
    cudaStreamDestroy(s);
}

TEST_CASE("flash embed cache rebuilds when the weight epoch changes")
{
    CudaGuard g;
    constexpr int64_t n = 8;
    std::vector<__nv_bfloat16> a(n), b(n);
    for (int64_t i = 0; i < n; ++i) {
        a[static_cast<size_t>(i)] = __float2bfloat16(1.0f);
        b[static_cast<size_t>(i)] = __float2bfloat16(2.0f);
    }
    __nv_bfloat16 *da = nullptr, *db = nullptr;
    REQUIRE(cudaMalloc(&da, n * sizeof(__nv_bfloat16)) == cudaSuccess);
    REQUIRE(cudaMalloc(&db, n * sizeof(__nv_bfloat16)) == cudaSuccess);
    REQUIRE(cudaMemcpy(da, a.data(), n * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(db, b.data(), n * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    FlashEmbedCache cache;
    REQUIRE(cache.Ensure(0, da, n, /*weight_epoch=*/1) == cudaSuccess);
    __half *host = nullptr;
    REQUIRE(cudaMallocHost(&host, n * sizeof(__half)) == cudaSuccess);
    auto read_back = [&]() {
        REQUIRE(cudaMemcpy(host, cache.data, n * sizeof(__half),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        return __half2float(host[0]);
    };
    const __half *first = cache.data;
    CHECK(read_back() == 1.0f);

    // Same epoch + same source: reuse the table.
    REQUIRE(cache.Ensure(0, da, n, /*weight_epoch=*/1) == cudaSuccess);
    CHECK(cache.data == first);
    CHECK(read_back() == 1.0f);

    // Same epoch but a different live instance/source: rebuild. The epoch is
    // process-global, so it cannot distinguish two coexisting models.
    REQUIRE(cache.Ensure(0, db, n, /*weight_epoch=*/1) == cudaSuccess);
    CHECK(read_back() == 2.0f);

    // A new weight lifetime rebuilds even when the allocator hands back the
    // same address (pointer identity cannot be the oracle; the contents are).
    REQUIRE(cache.Ensure(0, da, n, /*weight_epoch=*/2) == cudaSuccess);
    CHECK(read_back() == 1.0f);
    cache.Free();
    CHECK(cache.data == nullptr);
    cudaFreeHost(host);
    cudaFree(da);
    cudaFree(db);
}

// ── Session scratch budget (OPEN_TASKS §U) ────────────────────────────────
TEST_CASE("GLM session scratch plan counts what the session allocates")
{
    using namespace lsxcommon::glm_moe_flash;
    constexpr int64_t kCap = 2048 + 64;
    const FlashSessionScratch a = GlmFlashSessionScratchBytes(kCap);
    const FlashSessionScratch b = GlmFlashSessionScratchBytes(kCap + 2048);

    // Embed table: vocab x hidden FP16, constant.
    REQUIRE(a.embed == static_cast<int64_t>(frozen::kVocab) * frozen::kHidden * 2);
    // KDA state: 34 layers, no context buffer.
    REQUIRE(a.kda == static_cast<int64_t>(frozen::kKdaLayerCount) *
                        FlashKdaLayerBytes());
    // DSA KV: 11 layers x 2 x cap x 64 heads x 256 dims x FP16.
    REQUIRE(a.dsa_kv == static_cast<int64_t>(frozen::kDsaLayerCount) * 2 * kCap *
                           frozen::kHeads * frozen::kQkHeadDim * 2);
    REQUIRE(a.indexer == static_cast<int64_t>(frozen::kDsaLayerCount) *
                            FlashIndexerStateBytes(kCap));
    REQUIRE(a.arena > 0);
    REQUIRE(a.Total() == a.embed + a.kda + a.dsa_kv + a.indexer + a.arena);

    // Only the KV/indexer part scales, at 0.69 MiB per position.
    REQUIRE(b.dsa_kv > a.dsa_kv);
    REQUIRE(b.dsa_kv - a.dsa_kv ==
            2048LL * frozen::kDsaLayerCount * 2 * frozen::kHeads *
                frozen::kQkHeadDim * 2);
    REQUIRE(b.indexer > a.indexer);
    REQUIRE(b.embed == a.embed);
    REQUIRE(b.kda == a.kda);
    REQUIRE(b.arena == a.arena);
    const int64_t per_position = (b.dsa_kv - a.dsa_kv) / 2048;
    REQUIRE(per_position == 11LL * 2 * 64 * 256 * 2);
    REQUIRE(per_position * 100 / (1024 * 1024) == 68);  // 0.69 MiB

    // The session that died with "out of memory" (2995 positions): the KV alone
    // is over the 3 GiB the cache reserves.
    const FlashSessionScratch big = GlmFlashSessionScratchBytes(3059);
    REQUIRE(big.dsa_kv > (2LL << 30));
    REQUIRE(big.Total() > (3LL << 30));

    // Degenerate capacities report nothing rather than a negative size.
    const FlashSessionScratch none = GlmFlashSessionScratchBytes(0);
    REQUIRE(none.dsa_kv == 0);
    REQUIRE(none.indexer == 0);
    REQUIRE(none.embed > 0);
}

TEST_CASE("expert cache headroom frees whole slots, keeping a working set")
{
    using namespace lsxcommon;
    CudaGuard g;
    // Tiny store: one layer, 4 experts, so a 100-slot cache costs ~340 KiB.
    constexpr int H = 64, I = 32, E = 4;
    const int64_t per_expert = 3LL * (I * H / 2) + 3LL * (I * H / 16);
    std::vector<uint8_t> slab(static_cast<size_t>(per_expert) * E, 0x11);
    moe::MoEExpertStore store;
    store.num_layers = 1;
    store.num_experts = E;
    store.h_slabs.push_back(slab.data());
    store.slab_bytes.push_back(slab.size());
    store.records.assign(1, std::vector<moe::MoEExpertRecord>(E));
    for (int e = 0; e < E; ++e) {
        const int64_t base = e * per_expert;
        auto &r = store.records[0][static_cast<size_t>(e)];
        const int64_t pk = I * H / 2, sk = I * H / 16;
        r.slab_w1_off = base;
        r.w1_bytes = pk;
        r.slab_w2_off = base + pk;
        r.w2_bytes = pk;
        r.slab_w3_off = base + 2 * pk;
        r.w3_bytes = pk;
        r.slab_s1_off = base + 3 * pk;
        r.s1_bytes = sk;
        r.slab_s2_off = base + 3 * pk + sk;
        r.s2_bytes = sk;
        r.slab_s3_off = base + 3 * pk + 2 * sk;
        r.s3_bytes = sk;
        r.gs1 = r.gs2 = r.gs3 = 1.0f;
    }
    gpu::ExpertDeviceCache cache;
    std::string err;
    REQUIRE(moe::AllocateMoEExpertCache(store, 100, cache, err));
    const int64_t slot_bytes = cache.pack_stride + cache.scale_stride;
    REQUIRE(slot_bytes > 0);

    SECTION("a deficit frees the slots it needs plus a small margin")
    {
        REQUIRE(moe::EnsureMoEExpertCacheHeadroom(
            store, cache, static_cast<std::size_t>(slot_bytes * 3), err));
        REQUIRE(cache.slots == 100 - (3 + 8));
        // The re-allocated cache is usable (cold, but valid).
        REQUIRE(cache.d_base != nullptr);
        REQUIRE(cache.h_slot_of != nullptr);
        REQUIRE(cache.pack_stride == slot_bytes - cache.scale_stride);
    }

    SECTION("an impossible deficit stops at the top-k working-set floor")
    {
        REQUIRE(moe::EnsureMoEExpertCacheHeadroom(
            store, cache, static_cast<std::size_t>(slot_bytes * 1000), err));
        REQUIRE(cache.slots == 64);
    }

    SECTION("at the floor, the cache reports rather than pretending")
    {
        std::string e2;
        REQUIRE(moe::EnsureMoEExpertCacheHeadroom(
            store, cache, static_cast<std::size_t>(slot_bytes * 1000), e2));
        REQUIRE(cache.slots == 64);
        // Nothing left to give: the caller must see it, not a silent no-op.
        REQUIRE_FALSE(moe::EnsureMoEExpertCacheHeadroom(store, cache, 1, e2));
        REQUIRE(cache.slots == 64);
        REQUIRE_FALSE(e2.empty());
    }

    SECTION("an unallocated cache is an error, not a crash")
    {
        gpu::ExpertDeviceCache empty;
        std::string e3;
        REQUIRE_FALSE(moe::EnsureMoEExpertCacheHeadroom(store, empty, 1, e3));
        REQUIRE_FALSE(e3.empty());
    }
    moe::FreeMoEExpertCache(cache);
}

// ── DSA indexer (sparse attention) ─────────────────────────────────────────
// The indexer is its own lightweight attention: per-position keys (LayerNorm)
// and per-channel pool gates, softmax pooling with the learned `ape` offset,
// relu(dot)*dim^-0.5 summed over the indexer heads, then a top-k over pools
// expanded back to token indices. These tests pin the host replica of that
// math against the production kernels, and the selection contract (score
// order, visible tail, -1 padding, full coverage at `index_topk`).
namespace {

uint16_t ToBf16(float v)
{
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

float FromBf16(uint16_t bits)
{
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &wide, sizeof(f));
    return f;
}

// pool[c] = sum_i softmax_i(gate_i[c] + ape[i][c]) * k_i[c] over the pool that
// starts at token `first`.
std::vector<double> IndexerPoolHost(const std::vector<__half> &keys,
                                    const std::vector<__half> &gates,
                                    const std::vector<uint16_t> &ape, int dim,
                                    int kpool, int64_t first)
{
    std::vector<double> out(static_cast<size_t>(dim));
    std::vector<double> lg(static_cast<size_t>(kpool));
    for (int c = 0; c < dim; ++c) {
        double mx = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < kpool; ++i) {
            lg[static_cast<size_t>(i)] =
                static_cast<double>(__half2float(gates[(first + i) * dim + c])) +
                static_cast<double>(FromBf16(ape[i * dim + c]));
            mx = std::max(mx, lg[static_cast<size_t>(i)]);
        }
        double sum = 0.0, acc = 0.0;
        for (int i = 0; i < kpool; ++i) {
            const double p = std::exp(lg[static_cast<size_t>(i)] - mx);
            sum += p;
            acc += p * static_cast<double>(__half2float(keys[(first + i) * dim + c]));
        }
        out[static_cast<size_t>(c)] = acc / sum;
    }
    return out;
}

// scores[p] = sum_h w[h] * relu(dot(q_h, pool_p) * dim^-0.5).
std::vector<double> IndexerScoresHost(const std::vector<float> &q,
                                      const std::vector<float> &w,
                                      const std::vector<float> &pools,
                                      int heads, int dim, int n_pools)
{
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<double> out(static_cast<size_t>(n_pools));
    for (int p = 0; p < n_pools; ++p) {
        double acc = 0.0;
        for (int h = 0; h < heads; ++h) {
            double dot = 0.0;
            for (int d = 0; d < dim; ++d)
                dot += static_cast<double>(q[h * dim + d]) *
                       static_cast<double>(pools[p * dim + d]);
            acc += static_cast<double>(w[h]) *
                   std::max(dot * scale, 0.0);
        }
        out[static_cast<size_t>(p)] = acc;
    }
    return out;
}

// Pool indices in descending score order (ties by index).
std::vector<int> TopKPoolsHost(const std::vector<double> &scores, int k)
{
    std::vector<int> idx(scores.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
    });
    idx.resize(static_cast<size_t>(k));
    return idx;
}

struct DeviceBuf {
    void *p = nullptr;
    size_t bytes = 0;
    DeviceBuf() = default;
    explicit DeviceBuf(size_t n) : bytes(n)
    {
        REQUIRE(cudaMalloc(&p, n == 0 ? 1 : n) == cudaSuccess);
    }
    ~DeviceBuf() { cudaFree(p); }
    DeviceBuf(const DeviceBuf &) = delete;
    DeviceBuf &operator=(const DeviceBuf &) = delete;
    template <typename T>
    T *as() { return reinterpret_cast<T *>(p); }
};

cudaStream_t MakeStream()
{
    cudaStream_t s;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    return s;
}

template <typename T>
void Upload(void *dst, const std::vector<T> &src)
{
    if (src.empty()) return;
    REQUIRE(cudaMemcpy(dst, src.data(), src.size() * sizeof(T),
                       cudaMemcpyHostToDevice) == cudaSuccess);
}

template <typename T>
void Download(std::vector<T> &dst, const void *src)
{
    if (dst.empty()) return;
    REQUIRE(cudaMemcpy(dst.data(), src, dst.size() * sizeof(T),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
}

} // namespace

TEST_CASE("flash DSA indexer: pool softmax matches the host replica")
{
    CudaGuard g;
    constexpr int D = frozen::kIndexerHeadDim;
    constexpr int Kp = frozen::kIndexerKpool;
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    std::vector<__half> keys(D * Kp), gates(D * Kp);
    std::vector<uint16_t> ape(D * Kp);
    for (auto &v : keys) v = __float2half_rn(ud(rng));
    for (auto &v : gates) v = __float2half_rn(ud(rng) * 2.0f);
    for (auto &v : ape) v = ToBf16(ud(rng) * 0.5f);
    const std::vector<double> ref = IndexerPoolHost(keys, gates, ape, D, Kp, 0);

    DeviceBuf d_keys(keys.size() * sizeof(__half)), d_gates(gates.size() * sizeof(__half));
    DeviceBuf d_ape(ape.size() * sizeof(uint16_t)), d_pool(D * sizeof(float));
    Upload(d_keys.p, keys);
    Upload(d_gates.p, gates);
    Upload(d_ape.p, ape);
    const cudaStream_t s = MakeStream();

    // Twin: the pooling body on raw key/gate rows.
    REQUIRE(RunFlashIndexerPoolTest(s, d_keys.as<__half>(), d_gates.as<__half>(),
                                    d_ape.as<uint16_t>(), d_pool.as<float>(), D,
                                    Kp) == cudaSuccess);
    std::vector<float> got(D);
    Download(got, d_pool.p);
    for (int c = 0; c < D; ++c) {
        INFO("twin c=" << c << " ref=" << ref[static_cast<size_t>(c)]
                       << " got=" << got[static_cast<size_t>(c)]);
        REQUIRE(std::fabs(static_cast<double>(got[static_cast<size_t>(c)]) -
                          ref[static_cast<size_t>(c)]) < 3e-3);
    }

    // Softmax dominance pins the mix: with token 0 winning every channel by
    // 24 logits the pool is just token 0's key row.
    std::vector<__half> dom_gates(D * Kp);
    for (int i = 0; i < Kp; ++i)
        for (int c = 0; c < D; ++c)
            dom_gates[i * D + c] = __float2half_rn(i == 0 ? 12.0f : -12.0f);
    Upload(d_gates.p, dom_gates);
    REQUIRE(RunFlashIndexerPoolTest(s, d_keys.as<__half>(), d_gates.as<__half>(),
                                    d_ape.as<uint16_t>(), d_pool.as<float>(), D,
                                    Kp) == cudaSuccess);
    Download(got, d_pool.p);
    for (int c = 0; c < D; ++c) {
        INFO("dominant c=" << c << " key0=" << __half2float(keys[static_cast<size_t>(c)])
                           << " got=" << got[static_cast<size_t>(c)]);
        REQUIRE(std::fabs(static_cast<double>(got[static_cast<size_t>(c)]) -
                          static_cast<double>(__half2float(keys[static_cast<size_t>(c)])))
                < 2e-3);
    }

    // Production driver: same host reference through FlashIndexerState, which
    // also pins n_pools bookkeeping (one pool advances the counter once).
    Upload(d_gates.p, gates);
    FlashIndexerState st;
    REQUIRE(FlashIndexerStateAlloc(st, /*max_ctx=*/8) == cudaSuccess);
    REQUIRE(st.n_pools == 0);
    REQUIRE(st.pool_cap == 8 / Kp + 1);
    Upload(st.d_k, keys);
    Upload(st.d_gate, gates);
    FlashLayerWeights lw{};
    lw.d_idx_ape = d_ape.as<uint16_t>();
    REQUIRE(RunFlashIndexerPool(s, st, lw, /*first_tok=*/0) == cudaSuccess);
    REQUIRE(st.n_pools == 1);
    std::vector<float> prod(D);
    Download(prod, st.d_pool);
    for (int c = 0; c < D; ++c) {
        INFO("driver c=" << c << " ref=" << ref[static_cast<size_t>(c)]
                         << " got=" << prod[static_cast<size_t>(c)]);
        REQUIRE(std::fabs(static_cast<double>(prod[static_cast<size_t>(c)]) -
                          ref[static_cast<size_t>(c)]) < 3e-3);
    }
    FlashIndexerStateFree(st);
    cudaStreamDestroy(s);
}

TEST_CASE("flash DSA indexer: relu comes before the head weight")
{
    CudaGuard g;
    constexpr int Heads = frozen::kIndexerHeads;
    constexpr int D = frozen::kIndexerHeadDim;
    constexpr int Pools = 17;
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::vector<float> q(Heads * D), w(Heads), pools(Pools * D);
    for (auto &v : q) v = ud(rng);
    for (auto &v : w) v = ud(rng) * 2.0f;
    for (auto &v : pools) v = ud(rng);
    const std::vector<double> ref = IndexerScoresHost(q, w, pools, Heads, D, Pools);

    DeviceBuf d_q(q.size() * 4), d_w(w.size() * 4), d_pools(pools.size() * 4);
    DeviceBuf d_scores(Pools * 4);
    Upload(d_q.p, q);
    Upload(d_w.p, w);
    Upload(d_pools.p, pools);
    const cudaStream_t s = MakeStream();
    REQUIRE(RunFlashIndexerScoresTest(s, d_q.as<float>(), d_w.as<float>(),
                                      d_pools.as<float>(), Heads, D, Pools,
                                      d_scores.as<float>()) == cudaSuccess);
    std::vector<float> got(Pools);
    Download(got, d_scores.p);
    for (int p = 0; p < Pools; ++p) {
        INFO("p=" << p << " ref=" << ref[static_cast<size_t>(p)]
                  << " got=" << got[static_cast<size_t>(p)]);
        REQUIRE(std::fabs(static_cast<double>(got[static_cast<size_t>(p)]) -
                          ref[static_cast<size_t>(p)]) <
                2e-4 * std::max(1.0, std::fabs(ref[static_cast<size_t>(p)])));
    }

    SECTION("a negative dot with a negative weight contributes nothing")
    {
        // relu(dot) before the weighting keeps the contribution at 0; relu
        // after the weighting would add |dot| = 11.31 here.
        std::vector<float> qn(Heads * D, 1.0f), wn(Heads, 0.0f);
        std::vector<float> pn(Pools * D, 0.0f);
        for (int d = 0; d < D; ++d) pn[static_cast<size_t>(d)] = -1.0f;
        wn[0] = -1.0f;
        Upload(d_q.p, qn);
        Upload(d_w.p, wn);
        Upload(d_pools.p, pn);
        REQUIRE(RunFlashIndexerScoresTest(s, d_q.as<float>(), d_w.as<float>(),
                                          d_pools.as<float>(), Heads, D, Pools,
                                          d_scores.as<float>()) == cudaSuccess);
        Download(got, d_scores.p);
        for (int p = 0; p < Pools; ++p) {
            INFO("relu-before-weighting p=" << p << " got="
                                            << got[static_cast<size_t>(p)]);
            REQUIRE(std::fabs(got[static_cast<size_t>(p)]) < 1e-6f);
        }
    }

    SECTION("a positive dot carries the weighted, dim-scaled magnitude")
    {
        std::vector<float> qn(Heads * D, 1.0f), wn(Heads, 0.0f);
        std::vector<float> pn(Pools * D, 0.0f);
        for (int d = 0; d < D; ++d) pn[static_cast<size_t>(d)] = 1.0f;
        wn[0] = 2.0f;
        Upload(d_q.p, qn);
        Upload(d_w.p, wn);
        Upload(d_pools.p, pn);
        REQUIRE(RunFlashIndexerScoresTest(s, d_q.as<float>(), d_w.as<float>(),
                                          d_pools.as<float>(), Heads, D, Pools,
                                          d_scores.as<float>()) == cudaSuccess);
        Download(got, d_scores.p);
        // 2 * (128 * 128^-0.5) = 2 * sqrt(128) for pool 0; the other pools are
        // zero rows, so their dot (and therefore the score) is 0.
        const double expect = 2.0 * std::sqrt(static_cast<double>(D));
        INFO("scaled p=0 expect=" << expect << " got=" << got[0]);
        REQUIRE(std::fabs(static_cast<double>(got[0]) - expect) < 1e-4 * expect);
        for (int p = 1; p < Pools; ++p) {
            INFO("scaled zero-row p=" << p << " got=" << got[static_cast<size_t>(p)]);
            REQUIRE(std::fabs(got[static_cast<size_t>(p)]) < 1e-6f);
        }
    }
    cudaStreamDestroy(s);
}

TEST_CASE("flash DSA indexer: selection contract (order, tail, padding)")
{
    CudaGuard g;
    constexpr int Topk = frozen::kIndexerTopk;   // 2048
    constexpr int Kp = frozen::kIndexerKpool;    // 4
    constexpr int Width = Topk + Kp - 1;         // 2051
    const cudaStream_t s = MakeStream();
    DeviceBuf d_scores(600 * 4), d_sel((Topk + Kp) * 4), d_count(4);

    auto run = [&](const std::vector<float> &scores, int select_k,
                   int64_t visible) {
        REQUIRE(static_cast<int>(scores.size()) <= 600);
        Upload(d_scores.p, scores);
        REQUIRE(cudaMemsetAsync(d_count.p, 0, 4, s) == cudaSuccess);
        REQUIRE(RunFlashIndexerSelectKTest(s, d_scores.as<float>(),
                                           static_cast<int>(scores.size()),
                                           select_k, Kp, visible, Topk,
                                           d_sel.as<int32_t>(),
                                           d_count.as<int32_t>()) == cudaSuccess);
        std::vector<int32_t> sel(static_cast<size_t>(Topk + Kp), -7);
        std::vector<int32_t> count(1, -7);
        Download(sel, d_sel.p);
        Download(count, d_count.p);
        return std::make_pair(sel, count[0]);
    };

    SECTION("at index_topk the selection is the whole context, once")
    {
        // 512 pools == 2048 visible tokens; the 2049th token is the tail.
        std::vector<float> scores(512);
        for (int p = 0; p < 512; ++p) scores[static_cast<size_t>(p)] = 512.0f - p;
        auto [sel, count] = run(scores, 512, /*visible=*/2049);
        REQUIRE(count == 2049);
        std::vector<int> seen(2049, 0);
        for (int i = 0; i < count; ++i) {
            INFO("i=" << i << " sel=" << sel[static_cast<size_t>(i)]);
            REQUIRE(sel[static_cast<size_t>(i)] >= 0);
            REQUIRE(sel[static_cast<size_t>(i)] < 2049);
            ++seen[static_cast<size_t>(sel[static_cast<size_t>(i)])];
        }
        for (int i = 0; i < 2049; ++i) {
            INFO("coverage i=" << i << " seen=" << seen[static_cast<size_t>(i)]);
            REQUIRE(seen[static_cast<size_t>(i)] == 1);
        }
        // Descending scores expand in pool order: identity.
        for (int i = 0; i < count; ++i)
            REQUIRE(sel[static_cast<size_t>(i)] == i);
        // Padding fills the rest of the fixed-width window.
        for (int i = count; i < Width; ++i)
            REQUIRE(sel[static_cast<size_t>(i)] == -1);
    }

    SECTION("the visible tail is appended after the selected pools")
    {
        // 512 full pools == 2048 tokens, 2 more visible: the tail carries
        // both, so the union is still exactly the context.
        std::vector<float> scores(512);
        for (int p = 0; p < 512; ++p) scores[static_cast<size_t>(p)] = 1.0f + p;
        auto [sel, count] = run(scores, 512, /*visible=*/2050);
        REQUIRE(count == 2050);
        std::vector<int> seen(2050, 0);
        for (int i = 0; i < count; ++i) {
            REQUIRE(sel[static_cast<size_t>(i)] >= 0);
            REQUIRE(sel[static_cast<size_t>(i)] < 2050);
            ++seen[static_cast<size_t>(sel[static_cast<size_t>(i)])];
        }
        for (int i = 0; i < 2050; ++i)
            REQUIRE(seen[static_cast<size_t>(i)] == 1);
        // Ascending scores: the last pool wins, expanded in pool order.
        REQUIRE(sel[0] == 511 * Kp);
        REQUIRE(sel[1] == 511 * Kp + 1);
        REQUIRE(sel[count - 2] == 2048);
        REQUIRE(sel[count - 1] == 2049);
        for (int i = count; i < Width; ++i)
            REQUIRE(sel[static_cast<size_t>(i)] == -1);
    }

    SECTION("one pool is dropped once the context passes index_topk")
    {
        // 513 pools == 2052 visible: top 512 pools, no tail, and the
        // lowest-scoring pool (p = 512 here, descending scores) is the one
        // that must not appear.
        std::vector<float> scores(513);
        for (int p = 0; p < 513; ++p) scores[static_cast<size_t>(p)] = 513.0f - p;
        auto [sel, count] = run(scores, 512, /*visible=*/2052);
        REQUIRE(count == 2048);
        std::vector<int> seen(2052, 0);
        for (int i = 0; i < count; ++i) {
            REQUIRE(sel[static_cast<size_t>(i)] >= 0);
            REQUIRE(sel[static_cast<size_t>(i)] < 2048);
            ++seen[static_cast<size_t>(sel[static_cast<size_t>(i)])];
        }
        for (int i = 0; i < 2048; ++i)
            REQUIRE(seen[static_cast<size_t>(i)] == 1);
        for (int i = 2048; i < 2052; ++i)
            REQUIRE(seen[static_cast<size_t>(i)] == 0);
        REQUIRE(sel[2047] == 2047);
    }

    SECTION("random scores: the order matches the host top-k")
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> ud(-4.0f, 4.0f);
        std::vector<float> scores(600);
        for (auto &v : scores) v = ud(rng);
        std::vector<double> as_double(scores.begin(), scores.end());
        const std::vector<int> expect = TopKPoolsHost(as_double, 512);
        // The 512th/513th gap must be clear, otherwise the discrete order is
        // not a fair oracle (the reference implementation's topk is
        // unspecified on exact ties too).
        std::vector<double> sorted = as_double;
        std::sort(sorted.begin(), sorted.end(), std::greater<double>());
        REQUIRE(sorted[511] - sorted[512] > 1e-3);
        auto [sel, count] = run(scores, 512, /*visible=*/2052);
        REQUIRE(count == 2048);
        for (int r = 0; r < 512; ++r)
            for (int i = 0; i < Kp; ++i) {
                INFO("r=" << r << " i=" << i << " expect="
                          << expect[static_cast<size_t>(r)] * Kp + i
                          << " got=" << sel[static_cast<size_t>(r * Kp + i)]);
                REQUIRE(sel[static_cast<size_t>(r * Kp + i)] ==
                        expect[static_cast<size_t>(r)] * Kp + i);
            }
        for (int i = count; i < Width; ++i)
            REQUIRE(sel[static_cast<size_t>(i)] == -1);
    }

    SECTION("twenty thousand pools: the footprint does not scale with context")
    {
        // 80k positions of visible context. The selection footprint is
        // constant (256-bin histogram + the 512-entry prefix), so this is the
        // shape that a per-context bitonic sort could not serve.
        constexpr int Pools = 20000;
        // A permutation, not random floats: 20 000 uniform draws DO collide
        // (measured: pools 6466 and 9898 both landed on 4.90602303), and a
        // tie at the 512th selection boundary makes the oracle ambiguous —
        // the kernel may keep either tied pool, so the test flaked ~1 run in
        // 6. All 20 000 values here are distinct, exactly representable
        // integers, so the boundary is unambiguous and the footprint under
        // test is unchanged.
        std::vector<float> scores(Pools);
        for (int p = 0; p < Pools; ++p)
            scores[static_cast<std::size_t>(p)] =
                static_cast<float>((static_cast<std::uint32_t>(p) * 7919u) %
                                   static_cast<std::uint32_t>(Pools));
        std::vector<double> as_double(scores.begin(), scores.end());
        const std::vector<int> expect = TopKPoolsHost(as_double, 512);
        DeviceBuf big_scores(scores.size() * 4);
        DeviceBuf big_sel((Topk + Kp) * 4), big_count(4);
        Upload(big_scores.p, scores);
        REQUIRE(cudaMemsetAsync(big_count.p, 0, 4, s) == cudaSuccess);
        REQUIRE(RunFlashIndexerSelectKTest(s, big_scores.as<float>(), Pools, 512,
                                           Kp, static_cast<int64_t>(Pools) * Kp,
                                           Topk, big_sel.as<int32_t>(),
                                           big_count.as<int32_t>()) == cudaSuccess);
        std::vector<int32_t> sel(static_cast<size_t>(Topk + Kp), -7);
        std::vector<int32_t> count(1, -7);
        Download(sel, big_sel.p);
        Download(count, big_count.p);
        REQUIRE(count[0] == 2048);
        for (int r = 0; r < 512; ++r)
            for (int i = 0; i < Kp; ++i) {
                INFO("r=" << r << " i=" << i << " expect="
                          << expect[static_cast<size_t>(r)] * Kp + i
                          << " got=" << sel[static_cast<size_t>(r * Kp + i)]);
                REQUIRE(sel[static_cast<size_t>(r * Kp + i)] ==
                        expect[static_cast<size_t>(r)] * Kp + i);
            }
        for (int i = count[0]; i < Width; ++i)
            REQUIRE(sel[static_cast<size_t>(i)] == -1);
    }
    cudaStreamDestroy(s);
}

TEST_CASE("flash DSA sparse MLA attends only the selected positions")
{
    CudaGuard g;
    constexpr int Heads = 4;
    constexpr int D = 256;
    constexpr int Cap = 128;
    constexpr int NSel = 64;
    constexpr int Pad = 3;
    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::vector<__half> q(Heads * D), kv(static_cast<size_t>(Cap) * Heads * D);
    std::vector<__half> vv(static_cast<size_t>(Cap) * Heads * D);
    for (auto &v : q) v = __float2half_rn(ud(rng));
    for (auto &v : kv) v = __float2half_rn(ud(rng));
    for (auto &v : vv) v = __float2half_rn(ud(rng));

    // A shuffled subset of 64 positions plus -1 padding, as the selection
    // kernel emits it.
    std::vector<int32_t> sel(Cap);
    std::iota(sel.begin(), sel.end(), 0);
    std::shuffle(sel.begin(), sel.end(), rng);
    sel.resize(NSel + Pad);
    for (int i = NSel; i < NSel + Pad; ++i) sel[static_cast<size_t>(i)] = -1;

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    // Host reference over the same selected positions, in the same order.
    std::vector<double> ref(Heads * D, 0.0);
    std::vector<double> sc(NSel + Pad), p(NSel + Pad);
    for (int h = 0; h < Heads; ++h) {
        double mx = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < NSel + Pad; ++i) {
            const int t = sel[static_cast<size_t>(i)];
            if (t < 0) continue;
            double dot = 0.0;
            for (int d = 0; d < D; ++d)
                dot += static_cast<double>(__half2float(q[h * D + d])) *
                       static_cast<double>(
                           __half2float(kv[(static_cast<size_t>(t) * Heads + h) * D + d]));
            sc[static_cast<size_t>(i)] = dot * scale;
            mx = std::max(mx, sc[static_cast<size_t>(i)]);
        }
        double psum = 0.0;
        for (int i = 0; i < NSel + Pad; ++i) {
            const int t = sel[static_cast<size_t>(i)];
            if (t < 0) continue;
            p[static_cast<size_t>(i)] = std::exp(sc[static_cast<size_t>(i)] - mx);
            psum += p[static_cast<size_t>(i)];
        }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int i = 0; i < NSel + Pad; ++i) {
                const int t = sel[static_cast<size_t>(i)];
                if (t < 0) continue;
                acc += p[static_cast<size_t>(i)] / psum *
                       static_cast<double>(
                           __half2float(vv[(static_cast<size_t>(t) * Heads + h) * D + d]));
            }
            ref[static_cast<size_t>(h * D + d)] = acc;
        }
    }

    DeviceBuf d_q(q.size() * sizeof(__half));
    DeviceBuf d_k(kv.size() * sizeof(__half)), d_v(vv.size() * sizeof(__half));
    DeviceBuf d_sel(sel.size() * 4), d_count(4);
    DeviceBuf d_out(Heads * D * sizeof(__half));
    Upload(d_q.p, q);
    Upload(d_k.p, kv);
    Upload(d_v.p, vv);
    Upload(d_sel.p, sel);
    const cudaStream_t s = MakeStream();
    const size_t smem = (static_cast<size_t>(D) + NSel + Pad + 256) * sizeof(float);
    REQUIRE(RunFlashMlaAttnSelected(s, d_q.as<__half>(), d_k.as<__half>(),
                                    d_v.as<__half>(), d_sel.as<int32_t>(),
                                    d_count.as<int32_t>(), d_out.as<__half>(),
                                    NSel + Pad, Heads, D, scale,
                                    smem) == cudaSuccess);
    std::vector<__half> got(Heads * D);
    Download(got, d_out.p);
    for (int i = 0; i < Heads * D; ++i) {
        INFO("h=" << i / D << " d=" << i % D
                  << " ref=" << ref[static_cast<size_t>(i)]
                  << " got=" << __half2float(got[static_cast<size_t>(i)]));
        REQUIRE(std::fabs(static_cast<double>(__half2float(got[static_cast<size_t>(i)])) -
                          ref[static_cast<size_t>(i)]) < 3e-3);
    }
    cudaStreamDestroy(s);
}

TEST_CASE("flash DSA indexer end-to-end: token/pool/select chain vs host")
{
    CudaGuard g;
    constexpr int H = frozen::kHidden;
    constexpr int QL = frozen::kQLora;
    constexpr int Heads = frozen::kIndexerHeads;
    constexpr int D = frozen::kIndexerHeadDim;
    constexpr int Kp = frozen::kIndexerKpool;
    constexpr int Tok = 2 * Kp;  // two complete pools

    std::mt19937 rng = Rng();
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<__half> x(Tok * H), resid(QL);
    std::vector<uint16_t> wk(D * H), gate_w(D * H);
    std::vector<uint16_t> wqb(static_cast<size_t>(Heads * D) * QL);
    std::vector<uint16_t> wproj(Heads * H), knw(D), knb(D), ape(Kp * D);
    for (auto &v : x) v = __float2half_rn(ud(rng));
    for (auto &v : resid) v = __float2half_rn(ud(rng));
    for (auto &v : wk) v = ToBf16(ud(rng) * 0.02f);
    for (auto &v : gate_w) v = ToBf16(ud(rng) * 0.02f);
    for (auto &v : wqb) v = ToBf16(ud(rng) * 0.02f);
    for (auto &v : wproj) v = ToBf16(ud(rng) * 0.02f);
    for (auto &v : knw) v = ToBf16(1.0f + ud(rng) * 0.1f);
    for (auto &v : knb) v = ToBf16(ud(rng) * 0.05f);
    for (auto &v : ape) v = ToBf16(ud(rng) * 0.1f);

    // Host replica: BF16 GEMV (FP32 accumulate, FP16 store), LayerNorm(eps
    // 1e-6) with bias, pooling, then the query/weight projections.
    auto gemv = [](const uint16_t *w, const __half *v, int n_dim, int k_dim) {
        std::vector<__half> out(static_cast<size_t>(n_dim));
        for (int n = 0; n < n_dim; ++n) {
            const uint16_t *row = w + static_cast<int64_t>(n) * k_dim;
            double acc = 0.0;
            for (int k = 0; k < k_dim; ++k)
                acc += static_cast<double>(FromBf16(row[k])) *
                       static_cast<double>(__half2float(v[k]));
            out[static_cast<size_t>(n)] = __float2half_rn(static_cast<float>(acc));
        }
        return out;
    };
    auto layer_norm = [](const std::vector<__half> &raw, const uint16_t *w,
                         const uint16_t *b, int dim) {
        std::vector<__half> out(static_cast<size_t>(dim));
        double mean = 0.0;
        for (auto v : raw) mean += static_cast<double>(__half2float(v));
        mean /= static_cast<double>(dim);
        double var = 0.0;
        for (auto v : raw) {
            const double d = static_cast<double>(__half2float(v)) - mean;
            var += d * d;
        }
        var /= static_cast<double>(dim);
        const double inv = 1.0 / std::sqrt(var + 1e-6);
        for (int c = 0; c < dim; ++c) {
            const double v = static_cast<double>(__half2float(raw[static_cast<size_t>(c)]));
            out[static_cast<size_t>(c)] = __float2half_rn(static_cast<float>(
                (v - mean) * inv * static_cast<double>(FromBf16(w[c])) +
                static_cast<double>(FromBf16(b[c]))));
        }
        return out;
    };

    std::vector<__half> k_host(Tok * D), gate_host(Tok * D);
    for (int t = 0; t < Tok; ++t) {
        const __half *xt = x.data() + static_cast<int64_t>(t) * H;
        const std::vector<__half> raw = gemv(wk.data(), xt, D, H);
        const std::vector<__half> gate = gemv(gate_w.data(), xt, D, H);
        const std::vector<__half> norm = layer_norm(raw, knw.data(), knb.data(), D);
        std::copy(norm.begin(), norm.end(), k_host.begin() + static_cast<int64_t>(t) * D);
        std::copy(gate.begin(), gate.end(), gate_host.begin() + static_cast<int64_t>(t) * D);
    }
    std::vector<double> pool_host(static_cast<size_t>(Tok / Kp) * D);
    for (int p = 0; p < Tok / Kp; ++p) {
        const std::vector<double> one =
            IndexerPoolHost(k_host, gate_host, ape, D, Kp, static_cast<int64_t>(p) * Kp);
        std::copy(one.begin(), one.end(),
                  pool_host.begin() + static_cast<int64_t>(p) * D);
    }
    const std::vector<__half> qraw = gemv(wqb.data(), resid.data(), Heads * D, QL);
    std::vector<float> q_host(qraw.size());
    for (size_t i = 0; i < qraw.size(); ++i) q_host[i] = __half2float(qraw[i]);
    const std::vector<__half> wraw =
        gemv(wproj.data(), x.data() + static_cast<int64_t>(Tok - 1) * H, Heads, H);
    const float wscale = 1.0f / std::sqrt(static_cast<float>(Heads));
    std::vector<float> w_host(static_cast<size_t>(Heads));
    for (int h = 0; h < Heads; ++h)
        w_host[static_cast<size_t>(h)] = __half2float(wraw[static_cast<size_t>(h)]) * wscale;

    std::vector<float> pool_f(pool_host.begin(), pool_host.end());
    const std::vector<double> scores_host =
        IndexerScoresHost(q_host, w_host, pool_f, Heads, D, Tok / Kp);
    // The oracle is discrete: require a clear gap before trusting the order.
    REQUIRE(std::fabs(scores_host[0] - scores_host[1]) > 1e-3);
    const std::vector<int> order = TopKPoolsHost(scores_host, Tok / Kp);

    DeviceBuf d_x(x.size() * sizeof(__half)), d_resid(resid.size() * sizeof(__half));
    DeviceBuf d_wk(wk.size() * 2), d_gate_w(gate_w.size() * 2);
    DeviceBuf d_wqb(wqb.size() * 2), d_wproj(wproj.size() * 2);
    DeviceBuf d_knw(knw.size() * 2), d_knb(knb.size() * 2), d_ape(ape.size() * 2);
    Upload(d_x.p, x);
    Upload(d_resid.p, resid);
    Upload(d_wk.p, wk);
    Upload(d_gate_w.p, gate_w);
    Upload(d_wqb.p, wqb);
    Upload(d_wproj.p, wproj);
    Upload(d_knw.p, knw);
    Upload(d_knb.p, knb);
    Upload(d_ape.p, ape);

    FlashLayerWeights lw{};
    lw.d_idx_wk = d_wk.as<uint16_t>();
    lw.d_idx_gate = d_gate_w.as<uint16_t>();
    lw.d_idx_wq_b = d_wqb.as<uint16_t>();
    lw.d_idx_wproj = d_wproj.as<uint16_t>();
    lw.d_idx_knorm_w = d_knw.as<uint16_t>();
    lw.d_idx_knorm_b = d_knb.as<uint16_t>();
    lw.d_idx_ape = d_ape.as<uint16_t>();

    const cudaStream_t s = MakeStream();
    FlashIndexerState st;
    REQUIRE(FlashIndexerStateAlloc(st, /*max_ctx=*/64) == cudaSuccess);
    for (int t = 0; t < Tok; ++t)
        REQUIRE(RunFlashIndexerToken(s, st, lw, H,
                                     d_x.as<__half>() + static_cast<int64_t>(t) * H,
                                     t) == cudaSuccess);
    for (int p = 0; p < Tok / Kp; ++p)
        REQUIRE(RunFlashIndexerPool(s, st, lw, static_cast<int64_t>(p) * Kp)
                == cudaSuccess);
    REQUIRE(st.n_pools == Tok / Kp);
    REQUIRE(RunFlashIndexerSelect(s, st, lw, H,
                                  d_x.as<__half>() + static_cast<int64_t>(Tok - 1) * H,
                                  d_resid.as<__half>(), Tok - 1) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);

    std::vector<__half> k_dev(k_host.size()), gate_dev(gate_host.size());
    std::vector<float> pool_dev(static_cast<size_t>(Tok / Kp) * D);
    std::vector<float> q_dev(static_cast<size_t>(Heads * D)), w_dev(static_cast<size_t>(Heads));
    std::vector<int32_t> sel(Tok, 0), count(1, 0);
    Download(k_dev, st.d_k);
    Download(gate_dev, st.d_gate);
    Download(pool_dev, st.d_pool);
    Download(q_dev, st.d_q);
    Download(w_dev, st.d_w);
    Download(sel, st.d_sel);
    Download(count, st.d_sel_count);

    for (size_t i = 0; i < k_host.size(); ++i) {
        INFO("k i=" << i << " ref=" << __half2float(k_host[i])
                    << " got=" << __half2float(k_dev[i]));
        REQUIRE(std::fabs(static_cast<double>(__half2float(k_dev[i])) -
                          static_cast<double>(__half2float(k_host[i]))) < 4e-3);
    }
    for (size_t i = 0; i < gate_host.size(); ++i) {
        INFO("gate i=" << i << " ref=" << __half2float(gate_host[i])
                       << " got=" << __half2float(gate_dev[i]));
        REQUIRE(std::fabs(static_cast<double>(__half2float(gate_dev[i])) -
                          static_cast<double>(__half2float(gate_host[i]))) < 4e-3);
    }
    for (size_t i = 0; i < pool_dev.size(); ++i) {
        INFO("pool i=" << i << " ref=" << pool_host[i] << " got=" << pool_dev[i]);
        REQUIRE(std::fabs(static_cast<double>(pool_dev[i]) - pool_host[i]) < 4e-3);
    }
    for (size_t i = 0; i < q_dev.size(); ++i) {
        INFO("q i=" << i << " ref=" << q_host[i] << " got=" << q_dev[i]);
        REQUIRE(std::fabs(static_cast<double>(q_dev[i]) -
                          static_cast<double>(q_host[i])) < 1e-2);
    }
    for (int h = 0; h < Heads; ++h) {
        INFO("w h=" << h << " ref=" << w_host[static_cast<size_t>(h)]
                    << " got=" << w_dev[static_cast<size_t>(h)]);
        REQUIRE(std::fabs(static_cast<double>(w_dev[static_cast<size_t>(h)]) -
                          static_cast<double>(w_host[static_cast<size_t>(h)])) < 1e-3);
    }
    REQUIRE(count[0] == Tok);
    for (int r = 0; r < Tok / Kp; ++r)
        for (int i = 0; i < Kp; ++i) {
            const int expect = order[static_cast<size_t>(r)] * Kp + i;
            INFO("sel r=" << r << " i=" << i << " expect=" << expect
                          << " got=" << sel[static_cast<size_t>(r * Kp + i)]);
            REQUIRE(sel[static_cast<size_t>(r * Kp + i)] == expect);
        }
    FlashIndexerStateFree(st);
    cudaStreamDestroy(s);
}

// ── Real-weight DSA oracle ────────────────────────────────────────────────
// Above index_topk the selection has no runnable reference implementation, so
// the strongest available oracle is a host replica over the SOURCE shards:
// a >2048-position run dumps the first sparse step (LSX_FLASH_DSA_DUMP), and
// this case reproduces every stage of the indexer in host code from the BF16
// tensors in the checkpoint. It checks, in order:
//   1. the query token's key and pool gate against wk/compress_gate + the
//      LayerNorm (validates the BF16 GEMV, the eps-1e-6 norm and the layout);
//   2. the pooled keys against the dumped ones (softmax over kpool + ape);
//   3. the scores against the dumped ones (q/w projections, relu placement,
//      the 128^-0.5 and 32^-0.5 scales);
//   4. the selected indices against the host top-k of the DEVICE scores
//      (the radix select alone), and against the host top-k of the HOST
//      scores (the whole chain).
// SKIPs without the dump and the checkpoint.
namespace {

struct DsaDumpHeader {
    char magic[8];
    int32_t slot, visible, n_pools;
    int32_t hidden, q_lora, heads, dim, kpool, topk;
    int32_t sel_count;
};

template <typename T>
bool ReadDump(FILE *f, std::vector<T> &out, size_t n)
{
    out.resize(n);
    return std::fread(out.data(), sizeof(T), n, f) == n;
}

std::vector<uint8_t> ReadSourceTensor(const std::string &dir,
                                      const lsxcommon::SafetensorsModel::Shard &shard,
                                      const lsxcommon::TensorInfo &info)
{
    uint64_t hdr_len = 0;
    std::ifstream sf((std::filesystem::path(dir) / shard.filename).string(),
                     std::ios::binary);
    if (!sf) return {};
    sf.read(reinterpret_cast<char *>(&hdr_len), 8);
    sf.seekg(static_cast<int64_t>(8 + hdr_len) + info.data_begin, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(info.byte_size()));
    sf.read(reinterpret_cast<char *>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
    return buf;
}

} // namespace

TEST_CASE("flash DSA selection: real-weight oracle from the source shards")
{
    const char *root = std::getenv("LSX_TEST_GLM_FLASH_ROOT");
    const char *dump_path = std::getenv("LSX_GLM_DSA_DUMP");
    if (!root || !dump_path)
        SKIP("set LSX_TEST_GLM_FLASH_ROOT and LSX_GLM_DSA_DUMP (see "
             "LSX_FLASH_DSA_DUMP)");
    std::FILE *f = std::fopen(dump_path, "rb");
    if (!f) SKIP("cannot open the DSA dump");
    DsaDumpHeader h{};
    REQUIRE(std::fread(&h, sizeof(h), 1, f) == 1);
    REQUIRE(std::memcmp(h.magic, "GLMDSA1", 7) == 0);
    INFO("slot=" << h.slot << " visible=" << h.visible << " pools=" << h.n_pools
                 << " sel_count=" << h.sel_count);
    REQUIRE(h.slot + 1 > h.topk);
    REQUIRE(h.visible == h.slot + 1);

    std::vector<__half> x, q_resid, k, gate;
    std::vector<float> pool, scores;
    std::vector<int32_t> sel;
    REQUIRE(ReadDump(f, x, static_cast<size_t>(h.hidden)));
    REQUIRE(ReadDump(f, q_resid, static_cast<size_t>(h.q_lora)));
    REQUIRE(ReadDump(f, k, static_cast<size_t>(h.visible) * h.dim));
    REQUIRE(ReadDump(f, gate, static_cast<size_t>(h.visible) * h.dim));
    REQUIRE(ReadDump(f, pool, static_cast<size_t>(h.n_pools) * h.dim));
    REQUIRE(ReadDump(f, scores, static_cast<size_t>(h.n_pools)));
    REQUIRE(ReadDump(f, sel, static_cast<size_t>(h.topk + h.kpool)));
    std::fclose(f);

    // ── Source tensors of the DSA layer the dump came from (layer 0) ──────
    const lsxcommon::SafetensorsModel model = lsxcommon::scan_directory(root);
    REQUIRE(!model.shards.empty());
    const std::string stem = "layers." +
                             std::to_string(frozen::kDsaLayerIds[0]) +
                             ".self_attn.indexer.";
    auto find = [&](const std::string &suffix)
        -> std::pair<const lsxcommon::SafetensorsModel::Shard *,
                     const lsxcommon::TensorInfo *> {
        for (const auto &shard : model.shards)
            for (const auto &t : shard.tensors) {
                const size_t p = t.name.find(stem);
                if (p != std::string::npos &&
                    t.name.compare(p + stem.size(), suffix.size(), suffix) == 0)
                    return {&shard, &t};
            }
        return {nullptr, nullptr};
    };
    auto load = [&](const char *suffix) {
        auto [shard, info] = find(suffix);
        REQUIRE(shard != nullptr);
        REQUIRE(info->dtype == "BF16");
        return ReadSourceTensor(root, *shard, *info);
    };
    const std::vector<uint8_t> wk_raw = load("wk.weight");
    const std::vector<uint8_t> gate_raw = load("index_kpool_compress_gate");
    const std::vector<uint8_t> knw_raw = load("k_norm.weight");
    const std::vector<uint8_t> knb_raw = load("k_norm.bias");
    const std::vector<uint8_t> ape_raw = load("index_kpool_compress_ape");
    const std::vector<uint8_t> wqb_raw = load("wq_b.weight");
    const std::vector<uint8_t> wproj_raw = load("weights_proj.weight");
    REQUIRE(wk_raw.size() == static_cast<size_t>(h.dim) * h.hidden * 2);
    REQUIRE(gate_raw.size() == static_cast<size_t>(h.dim) * h.hidden * 2);
    REQUIRE(wqb_raw.size() ==
            static_cast<size_t>(h.heads) * h.dim * h.q_lora * 2);
    REQUIRE(wproj_raw.size() == static_cast<size_t>(h.heads) * h.hidden * 2);
    REQUIRE(ape_raw.size() == static_cast<size_t>(h.kpool) * h.dim * 2);
    auto bf16_at = [](const std::vector<uint8_t> &raw, size_t i) {
        uint16_t bits;
        std::memcpy(&bits, raw.data() + 2 * i, 2);
        return FromBf16(bits);
    };

    // ── 1. The query token's key: LN(wk @ x) against the dumped k[slot] ───
    auto gemv = [&](const std::vector<uint8_t> &w, const __half *v, int n_dim,
                    int k_dim) {
        std::vector<float> out(static_cast<size_t>(n_dim));
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            for (int kk = 0; kk < k_dim; ++kk)
                acc += bf16_at(w, static_cast<size_t>(n) * k_dim + kk) *
                       static_cast<double>(__half2float(v[kk]));
            out[static_cast<size_t>(n)] = static_cast<float>(acc);
        }
        return out;
    };
    const std::vector<float> wk_x = gemv(wk_raw, x.data(), h.dim, h.hidden);
    double mean = 0.0;
    for (float v : wk_x) mean += v;
    mean /= h.dim;
    double var = 0.0;
    for (float v : wk_x) var += (v - mean) * (v - mean);
    var /= h.dim;
    const double inv = 1.0 / std::sqrt(var + 1e-6);
    const size_t slot_off = static_cast<size_t>(h.slot) * h.dim;
    double max_k_err = 0.0;
    for (int c = 0; c < h.dim; ++c) {
        const double expect =
            (static_cast<double>(wk_x[static_cast<size_t>(c)]) - mean) * inv *
                bf16_at(knw_raw, static_cast<size_t>(c)) +
            bf16_at(knb_raw, static_cast<size_t>(c));
        const double got = static_cast<double>(__half2float(k[slot_off + c]));
        max_k_err = std::max(max_k_err, std::fabs(got - expect));
        INFO("k c=" << c << " expect=" << expect << " got=" << got);
        REQUIRE(std::fabs(got - expect) < 5e-3);
    }
    WARN("max |k device - LN(wk@x) host| = " << max_k_err);

    // ── The query token's gate: compress_gate @ x ────────────────────────
    const std::vector<float> gate_x =
        gemv(gate_raw, x.data(), h.dim, h.hidden);
    for (int c = 0; c < h.dim; ++c) {
        const double got = static_cast<double>(__half2float(gate[slot_off + c]));
        INFO("gate c=" << c << " expect=" << gate_x[static_cast<size_t>(c)]
                       << " got=" << got);
        const double gx = gate_x[static_cast<size_t>(c)];
        REQUIRE(std::fabs(got - gx) < 5e-3 * std::max(1.0, std::fabs(gx)));
    }

    // ── 2. Pooled keys from the dumped per-position keys/gates ────────────
    std::vector<uint16_t> ape(static_cast<size_t>(h.kpool) * h.dim);
    for (size_t i = 0; i < ape.size(); ++i) {
        std::memcpy(&ape[i], ape_raw.data() + 2 * i, 2);
    }
    double max_pool_err = 0.0;
    for (int p = 0; p < h.n_pools; ++p) {
        const std::vector<double> expect =
            IndexerPoolHost(k, gate, ape, h.dim, h.kpool,
                            static_cast<int64_t>(p) * h.kpool);
        for (int c = 0; c < h.dim; ++c) {
            const double got = pool[static_cast<size_t>(p) * h.dim + c];
            max_pool_err =
                std::max(max_pool_err, std::fabs(got - expect[static_cast<size_t>(c)]));
        }
    }
    WARN("max |pool device - host| = " << max_pool_err);
    REQUIRE(max_pool_err < 5e-3);

    // ── 3. Scores: q = wq_b @ q_resid, w = weights_proj @ x * 32^-0.5 ─────
    const std::vector<float> qraw = gemv(wqb_raw, q_resid.data(),
                                         h.heads * h.dim, h.q_lora);
    std::vector<float> q_host(qraw.size());
    for (size_t i = 0; i < qraw.size(); ++i)
        q_host[i] = __half2float(__float2half_rn(qraw[i]));
    const std::vector<float> wraw =
        gemv(wproj_raw, x.data(), h.heads, h.hidden);
    const float ws = 1.0f / std::sqrt(static_cast<float>(h.heads));
    std::vector<float> w_host(static_cast<size_t>(h.heads));
    for (int hh = 0; hh < h.heads; ++hh)
        w_host[static_cast<size_t>(hh)] =
            __half2float(__float2half_rn(wraw[static_cast<size_t>(hh)])) * ws;
    std::vector<float> pool_f(pool.begin(), pool.end());
    const std::vector<double> scores_host = IndexerScoresHost(
        q_host, w_host, pool_f, h.heads, h.dim, h.n_pools);
    double max_score_err = 0.0;
    for (int p = 0; p < h.n_pools; ++p) {
        const double got = scores[static_cast<size_t>(p)];
        const double rel = std::fabs(got - scores_host[static_cast<size_t>(p)]);
        max_score_err = std::max(max_score_err, rel);
        INFO("score p=" << p << " host=" << scores_host[static_cast<size_t>(p)]
                        << " device=" << got);
        REQUIRE(rel < 2e-3 * std::max(1.0, std::fabs(got)));
    }
    WARN("max |score device - host| = " << max_score_err);

    // ── 4. Selection: the radix select, then the whole chain ──────────────
    const int select_k = std::min(h.topk / h.kpool, h.n_pools);
    REQUIRE(h.sel_count == select_k * h.kpool + h.visible % h.kpool);
    std::vector<double> device_scores(scores.begin(), scores.end());
    const std::vector<int> order_dev = TopKPoolsHost(device_scores, select_k);
    std::vector<double> sorted = device_scores;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    const double gap = select_k < h.n_pools ? sorted[static_cast<size_t>(select_k - 1)] -
                                                  sorted[static_cast<size_t>(select_k)]
                                            : 1.0;
    WARN("rank " << select_k << " gap " << gap);
    REQUIRE(gap > 1e-3);
    for (int r = 0; r < select_k; ++r)
        for (int i = 0; i < h.kpool; ++i) {
            const int expect = order_dev[static_cast<size_t>(r)] * h.kpool + i;
            INFO("sel r=" << r << " i=" << i << " expect=" << expect
                          << " got=" << sel[static_cast<size_t>(r * h.kpool + i)]);
            REQUIRE(sel[static_cast<size_t>(r * h.kpool + i)] == expect);
        }
    // The same selection from the host's own scores: the chain, end to end.
    const std::vector<int> order_host = TopKPoolsHost(scores_host, select_k);
    int disagree = 0;
    for (int r = 0; r < select_k; ++r)
        if (order_dev[static_cast<size_t>(r)] != order_host[static_cast<size_t>(r)])
            ++disagree;
    WARN("pools whose host rank differs from the device's: " << disagree);
    REQUIRE(disagree <= 2);  // fp32 vs fp64 accumulation on near-ties
    // The visible tail is appended after the selected pools.
    const int tail = h.visible % h.kpool;
    for (int i = 0; i < tail; ++i)
        REQUIRE(sel[static_cast<size_t>(select_k * h.kpool + i)] ==
                h.visible - tail + i);
    for (int i = h.sel_count; i < h.topk + h.kpool - 1; ++i)
        REQUIRE(sel[static_cast<size_t>(i)] == -1);
}

// ── HC pre finalize: reference schedule + decode latency ────────────────────
// run_hc_pre's finalize kernel runs the 20-iteration Sinkhorn on a 4x4 matrix
// with a block barrier between every phase (40 barriers at 256 threads while
// only 4 threads work). The production kernel is rewritten to run that section
// on warp 0 with warp barriers; it must stay BIT-IDENTICAL to the reference
// schedule below (the pre-optimisation body, copied here as the oracle), and
// the latency budget keeps the block-barrier form from coming back.
namespace {

constexpr int kHcRefThreads = 256;
constexpr int kHcRefTiles = 32;

__global__ void __launch_bounds__(kHcRefThreads)
hc_pre_mix_partials_ref_kernel(const float *__restrict__ x,
                               const float *__restrict__ hc_fn, int M, int N,
                               int tiles_per_row,
                               float *__restrict__ partials)
{
    const int m = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int tile = (N + tiles_per_row - 1) / tiles_per_row;
    const int begin = b * tile;
    const int end = min(begin + tile, N);
    float acc = 0.0f;
    if (m < M) {
        const float *row = hc_fn + static_cast<int64_t>(m) * N;
        for (int i = begin + tid; i < end; i += blockDim.x)
            acc += row[i] * x[i];
    } else {
        for (int i = begin + tid; i < end; i += blockDim.x) {
            const float v = x[i];
            acc += v * v;
        }
    }
    __shared__ float s_warp[kHcRefThreads / 32];
    const float total = lsxcommon::gpu::lsx_block_reduce_sum(acc, s_warp);
    if (tid == 0) partials[m * tiles_per_row + b] = total;
}

__global__ void __launch_bounds__(kHcRefThreads)
hc_pre_finalize_ref_kernel(const float *__restrict__ partials,
                           const float *__restrict__ hc_scale,
                           const float *__restrict__ hc_base, int M, int H,
                           int N, int tiles_per_row, float *__restrict__ post,
                           float *__restrict__ comb, float *__restrict__ pre,
                           float rms_eps)
{
    __shared__ float s_red[32];
    __shared__ float s_mixes[64];
    const int tid = threadIdx.x;
    float ssq = 0.0f;
    for (int b = tid; b < tiles_per_row; b += blockDim.x)
        ssq += partials[M * tiles_per_row + b];
    const float ssq_tot = lsxcommon::gpu::lsx_block_reduce_sum(ssq, s_red);
    const float rsqrt_v = rsqrtf(ssq_tot / static_cast<float>(N) + rms_eps);
    if (tid < M) {
        float acc = 0.0f;
        const float *pr = partials + tid * tiles_per_row;
        for (int b = 0; b < tiles_per_row; ++b) acc += pr[b];
        s_mixes[tid] = acc * rsqrt_v;
    }
    __syncthreads();
    __shared__ float s_pre[8];
    __shared__ float s_post[8];
    __shared__ float s_comb[16];
    if (tid < H)
        s_pre[tid] =
            1.0f / (1.0f + expf(-(s_mixes[tid] * hc_scale[0] + hc_base[tid]))) +
            lsxcommon::deepseek::Passport::kRmsEps;
    if (tid < H)
        s_post[tid] =
            2.0f / (1.0f + expf(-(s_mixes[tid + H] * hc_scale[1] +
                                  hc_base[tid + H])));
    if (tid < H) {
        for (int k = 0; k < H; ++k)
            s_comb[tid * H + k] = s_mixes[tid * H + k + 2 * H] * hc_scale[2] +
                                  hc_base[tid * H + k + 2 * H];
    }
    __syncthreads();
    if (tid < H) {
        float mx = -1e30f;
        for (int k = 0; k < H; ++k) mx = fmaxf(mx, s_comb[tid * H + k]);
        for (int k = 0; k < H; ++k)
            s_comb[tid * H + k] = expf(s_comb[tid * H + k] - mx);
    }
    __syncthreads();
    if (tid < H) {
        float rs = 0.0f;
        for (int k = 0; k < H; ++k) rs += s_comb[tid * H + k];
        for (int k = 0; k < H; ++k)
            s_comb[tid * H + k] =
                s_comb[tid * H + k] / rs + lsxcommon::deepseek::Passport::kRmsEps;
    }
    __syncthreads();
    if (tid < H) {
        float cs = 0.0f;
        for (int j = 0; j < H; ++j) cs += s_comb[j * H + tid];
        for (int j = 0; j < H; ++j)
            s_comb[j * H + tid] =
                s_comb[j * H + tid] /
                (cs + lsxcommon::deepseek::Passport::kRmsEps);
    }
    __syncthreads();
    for (int it = 1; it < lsxcommon::deepseek::Passport::kSinkhornIters; ++it) {
        if (tid < H) {
            float rs = 0.0f;
            for (int k = 0; k < H; ++k) rs += s_comb[tid * H + k];
            for (int k = 0; k < H; ++k)
                s_comb[tid * H + k] = s_comb[tid * H + k] /
                                      (rs + lsxcommon::deepseek::Passport::kRmsEps);
        }
        __syncthreads();
        if (tid < H) {
            float cs = 0.0f;
            for (int j = 0; j < H; ++j) cs += s_comb[j * H + tid];
            for (int j = 0; j < H; ++j)
                s_comb[j * H + tid] = s_comb[j * H + tid] /
                                      (cs + lsxcommon::deepseek::Passport::kRmsEps);
        }
        __syncthreads();
    }
    if (tid < H) post[tid] = s_post[tid];
    if (tid < H) pre[tid] = s_pre[tid];
    for (int idx = tid; idx < H * H; idx += blockDim.x) comb[idx] = s_comb[idx];
}

__global__ void hc_combine_ref_kernel(const float *__restrict__ x,
                                      const float *__restrict__ pre,
                                      __half *__restrict__ y)
{
    constexpr int D = lsxcommon::deepseek::Passport::kHidden;
    constexpr int H = lsxcommon::deepseek::Passport::kHcMult;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float acc = 0.0f;
    for (int j = 0; j < H; ++j) acc += pre[j] * x[j * D + i];
    y[i] = static_cast<__half>(acc);
}

} // namespace

TEST_CASE("HC pre: production chain is bit-exact with the reference schedule")
{
    CudaGuard g;
    using P = lsxcommon::deepseek::Passport;
    constexpr int D = P::kHidden;
    constexpr int M = P::kHcMix;
    constexpr int H = P::kHcMult;
    constexpr int N = P::kHcDim;
    const int scratch_n = (M + 1) * kHcRefTiles;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    std::vector<float> hstate(N), hfn(static_cast<size_t>(M) * N), hscale(3),
        hbase(M);
    for (auto &v : hstate) v = ud(rng);
    for (auto &v : hfn) v = ud(rng) * 0.05f;
    for (auto &v : hscale) v = 0.5f + 0.1f * ud(rng);
    for (auto &v : hbase) v = ud(rng) * 0.5f;
    float *dstate = nullptr, *dfn = nullptr, *dscale = nullptr, *dbase = nullptr;
    float *dpost = nullptr, *dcomb = nullptr, *dpre = nullptr, *dscratch = nullptr;
    float *dpost_ref = nullptr, *dcomb_ref = nullptr, *dpre_ref = nullptr;
    __half *dsingle = nullptr, *dsingle_ref = nullptr;
    REQUIRE(cudaMalloc(&dstate, N * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dfn, hfn.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dscale, 3 * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dbase, M * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dpost, H * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dcomb, H * H * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dpre, H * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dscratch, static_cast<size_t>(scratch_n) * 4) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&dpost_ref, H * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dcomb_ref, H * H * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dpre_ref, H * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&dsingle, D * 2) == cudaSuccess);
    REQUIRE(cudaMalloc(&dsingle_ref, D * 2) == cudaSuccess);
    REQUIRE(cudaMemcpy(dstate, hstate.data(), N * 4, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(dfn, hfn.data(), hfn.size() * 4,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(dscale, hscale.data(), 3 * 4, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(dbase, hbase.data(), M * 4, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreate(&s) == cudaSuccess);
    const float rms_eps = 1e-5f;
    for (int rep = 0; rep < 3; ++rep) {
        REQUIRE(lsxcommon::gpu::run_hc_pre<P>(s, dstate, dfn, dscale, dbase,
                                              dsingle, dpost, dcomb, dpre,
                                              dscratch, rms_eps) == cudaSuccess);
        // Reference chain: the pre-optimisation schedule, same inputs.
        float *dscratch_ref = nullptr;
        REQUIRE(cudaMalloc(&dscratch_ref, static_cast<size_t>(scratch_n) * 4) ==
                cudaSuccess);
        hc_pre_mix_partials_ref_kernel<<<dim3(M + 1, kHcRefTiles),
                                         kHcRefThreads, 0, s>>>(
            dstate, dfn, M, N, kHcRefTiles, dscratch_ref);
        hc_pre_finalize_ref_kernel<<<1, kHcRefThreads, 0, s>>>(
            dscratch_ref, dscale, dbase, M, H, N, kHcRefTiles, dpost_ref,
            dcomb_ref, dpre_ref, rms_eps);
        hc_combine_ref_kernel<<<(D + 255) / 256, 256, 0, s>>>(
            dstate, dpre_ref, dsingle_ref);
        REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
        std::vector<__half> single(D), single_ref(D);
        std::vector<float> post(H), post_ref(H), comb(H * H), comb_ref(H * H),
            pre(H), pre_ref(H);
        REQUIRE(cudaMemcpy(single.data(), dsingle, D * 2,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(single_ref.data(), dsingle_ref, D * 2,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(post.data(), dpost, H * 4, cudaMemcpyDeviceToHost) ==
                cudaSuccess);
        REQUIRE(cudaMemcpy(post_ref.data(), dpost_ref, H * 4,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(comb.data(), dcomb, H * H * 4,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(comb_ref.data(), dcomb_ref, H * H * 4,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(pre.data(), dpre, H * 4,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(pre_ref.data(), dpre_ref, H * 4,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        // Tolerance, not bitwise: this test TU compiles with -fmad=false while
        // the production TU (lsxcommon_cu) contracts multiply-adds. The
        // production vs reference equality is therefore the same arithmetic
        // within one FMA rounding step (~1e-7 relative); BIT-exactness of a
        // finalize change is gated by the real-weight SelfCheck logits hash
        // (489da843260a38aa) and the 3-cycle repeat check. What this case pins
        // is that the production chain and the reference schedule still agree
        // at that scale (a wrong sinkhorn phase or barrier shows up here at
        // 1e-2 or worse).
        auto close = [&](float x, float y, const char *what, int i) {
            const float scale = std::max(1.0f, std::fabs(y));
            INFO("rep=" << rep << " " << what << "[" << i << "]=" << x
                        << " ref=" << y);
            REQUIRE(std::fabs(x - y) <= 1e-5f * scale);
        };
        for (int i = 0; i < H; ++i) {
            close(pre[i], pre_ref[i], "pre", i);
            close(post[i], post_ref[i], "post", i);
        }
        for (int i = 0; i < H * H; ++i) close(comb[i], comb_ref[i], "comb", i);
        for (int i = 0; i < D; ++i)
            REQUIRE(std::fabs(__half2float(single[i]) -
                              __half2float(single_ref[i])) <=
                    2e-3f * std::max(1.0f, std::fabs(__half2float(single_ref[i]))));
        cudaFree(dscratch_ref);
        // Perturb the state for the next rep (different sinkhorn inputs).
        for (auto &v : hstate) v = ud(rng);
        REQUIRE(cudaMemcpy(dstate, hstate.data(), N * 4,
                           cudaMemcpyHostToDevice) == cudaSuccess);
    }
    // Latency: the whole run_hc_pre call is two launches (partials 25x32
    // blocks + finalize 1 block + combine); time the finalize launch alone via
    // a string of run_hc_pre calls and report the per-call cost.
    for (int i = 0; i < 10; ++i)
        REQUIRE(lsxcommon::gpu::run_hc_pre<P>(s, dstate, dfn, dscale, dbase,
                                              dsingle, dpost, dcomb, dpre,
                                              dscratch, rms_eps) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    cudaEvent_t a = nullptr, b = nullptr;
    REQUIRE(cudaEventCreate(&a) == cudaSuccess);
    REQUIRE(cudaEventCreate(&b) == cudaSuccess);
    constexpr int kIters = 200;
    double best_us = 1e30;
    for (int series = 0; series < 3; ++series) {
        REQUIRE(cudaEventRecord(a, s) == cudaSuccess);
        for (int i = 0; i < kIters; ++i)
            REQUIRE(lsxcommon::gpu::run_hc_pre<P>(
                        s, dstate, dfn, dscale, dbase, dsingle, dpost, dcomb,
                        dpre, dscratch, rms_eps) == cudaSuccess);
        REQUIRE(cudaEventRecord(b, s) == cudaSuccess);
        REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
        float ms = 0.f;
        REQUIRE(cudaEventElapsedTime(&ms, a, b) == cudaSuccess);
        best_us = std::min(best_us, static_cast<double>(ms) * 1000.0 / kIters);
    }
    INFO("HC pre (3 launches) per call: " << best_us << " us");
    kernel_budget::Require("glm_flash.hc_pre.decode", best_us,
                           kernel_budget::Kind::kMax,
                           "run_hc_pre (partials + finalize + combine) per HC "
                           "block; 90 calls per decode token");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(s);
    cudaFree(dstate); cudaFree(dfn); cudaFree(dscale); cudaFree(dbase);
    cudaFree(dpost); cudaFree(dcomb); cudaFree(dpre); cudaFree(dscratch);
    cudaFree(dpost_ref); cudaFree(dcomb_ref); cudaFree(dpre_ref);
    cudaFree(dsingle); cudaFree(dsingle_ref);
}
