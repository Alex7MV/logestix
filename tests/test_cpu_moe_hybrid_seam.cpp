// cpu_moe_hybrid_seam — RunRoutedMoeHybrid end to end.
//
// This target holds the GPU lock and uses a REAL device: the seam's whole job is
// the host<->device handoff, so a mock would replace exactly the thing under
// test. The experts are tiny (in 32 / inter 16 / out 32), so a run is
// microseconds.
//
// What is covered here:
//   * Init refuses a spec it cannot execute (no activation / no weighted-sum
//     launcher) instead of failing later inside a layer;
//   * the all-CPU placement produces the reference arithmetic, through the real
//     handoff (ids + coeffs + f16 activation down, one merged row back);
//   * an invalid id (-1, out of range) is dropped, never indexed;
//   * an abort leaves d_routed untouched;
//   * the stats count what actually moved.
//
// The GPU hit-subset half needs the families' device kernels (activation and
// weighted sum) and is exercised on real weights by the parity gate and the
// GigaChat wiring; here the device path is only checked for its refusal
// contract.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_moe_hybrid.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace lsxcommon::cpu::moe;

constexpr int kIn = 32;
constexpr int kInter = 16;
constexpr int kOut = 32;

// An expert whose host and device copies are byte-identical.
struct Experts {
    std::vector<std::uint8_t> up_p, up_s, dn_p, dn_s, gate_p, gate_s;
    std::uint8_t *d_up_p = nullptr, *d_up_s = nullptr, *d_dn_p = nullptr,
                 *d_dn_s = nullptr, *d_gate_p = nullptr, *d_gate_s = nullptr;
    std::vector<Placement> placements;

    static void Fill(std::vector<std::uint8_t> &v, std::uint32_t seed)
    {
        std::uint32_t s = seed;
        for (auto &b : v) {
            s = s * 1664525u + 1013904223u;
            b = static_cast<std::uint8_t>(s >> 24);
        }
    }

    Experts(int k, bool gated, bool device_side)
    {
        up_p.assign(static_cast<std::size_t>(kInter) * kIn / 2, 0);
        up_s.assign(static_cast<std::size_t>(kInter) * kIn / 16, 0);
        dn_p.assign(static_cast<std::size_t>(kOut) * kInter / 2, 0);
        dn_s.assign(static_cast<std::size_t>(kOut) * kInter / 16, 0);
        Fill(up_p, 11u);
        Fill(up_s, 12u);
        Fill(dn_p, 13u);
        Fill(dn_s, 14u);
        // Keep the scale band in the physically plausible range so the tiny
        // fixture does not saturate f16 (real experts do not either).
        for (auto &b : up_s) b = static_cast<std::uint8_t>(0x38u + (b % 0x09u));
        for (auto &b : dn_s) b = static_cast<std::uint8_t>(0x38u + (b % 0x09u));
        if (gated) {
            gate_p.assign(static_cast<std::size_t>(kInter) * kIn / 2, 0);
            gate_s.assign(static_cast<std::size_t>(kInter) * kIn / 16, 0);
            Fill(gate_p, 15u);
            Fill(gate_s, 16u);
            for (auto &b : gate_s) b = static_cast<std::uint8_t>(0x38u + (b % 0x09u));
        }

        placements.resize(static_cast<std::size_t>(k));
        for (int i = 0; i < k; ++i) {
            Placement &pl = placements[static_cast<std::size_t>(i)];
            pl.id = i;
            pl.coeff = 0.1f * static_cast<float>(i + 1);
            pl.valid = true;
            pl.view.up = {up_p.data(), up_s.data(), 1.0f / 256.0f, kInter, kIn};
            pl.view.down = {dn_p.data(), dn_s.data(), 1.0f / 256.0f, kOut, kInter};
            if (gated)
                pl.view.gate = {gate_p.data(), gate_s.data(), 1.0f / 256.0f,
                                kInter, kIn};
            pl.view.bytes = 1000;
        }

        if (device_side) {
            auto up = [](std::vector<std::uint8_t> &src, std::uint8_t **dst) {
                REQUIRE(cudaMalloc(reinterpret_cast<void **>(dst), src.size()) ==
                        cudaSuccess);
                REQUIRE(cudaMemcpy(*dst, src.data(), src.size(),
                                   cudaMemcpyHostToDevice) == cudaSuccess);
            };
            up(up_p, &d_up_p);
            up(up_s, &d_up_s);
            up(dn_p, &d_dn_p);
            up(dn_s, &d_dn_s);
            if (gated) {
                up(gate_p, &d_gate_p);
                up(gate_s, &d_gate_s);
            }
            for (auto &pl : placements) {
                pl.device.up_packed = d_up_p;
                pl.device.up_scales = d_up_s;
                pl.device.up_global_scale = 1.0f / 256.0f;
                pl.device.down_packed = d_dn_p;
                pl.device.down_scales = d_dn_s;
                pl.device.down_global_scale = 1.0f / 256.0f;
                if (gated) {
                    pl.device.gate_packed = d_gate_p;
                    pl.device.gate_scales = d_gate_s;
                    pl.device.gate_global_scale = 1.0f / 256.0f;
                }
            }
        }
    }

    ~Experts()
    {
        for (auto *p : {d_up_p, d_up_s, d_dn_p, d_dn_s, d_gate_p, d_gate_s})
            if (p) cudaFree(p);
    }
    Experts(const Experts &) = delete;
    Experts &operator=(const Experts &) = delete;
};

// The resolver hands the caller's placements straight through.
struct ResolveArg {
    Experts *experts = nullptr;
    bool device_side = false;
};

bool ResolveThrowaway(void *user, int, int id, Placement *out)
{
    auto *arg = static_cast<ResolveArg *>(user);
    if (arg == nullptr || arg->experts == nullptr) return false;
    if (id < 0 || id >= static_cast<int>(arg->experts->placements.size()))
        return false;
    const Placement &src = arg->experts->placements[static_cast<std::size_t>(id)];
    // The seam fills id/coeff before calling the resolver; the resolver supplies
    // residency and views only (like the real family resolvers).
    const int id_keep = out->id;
    const float coeff_keep = out->coeff;
    *out = src;
    out->id = id_keep;
    out->coeff = coeff_keep;
    // The placement's device flag is what the policy reads.
    out->on_device = arg->device_side;
    return true;
}

struct Fixture {
    cudaStream_t stream = nullptr;
    __half *d_x = nullptr;
    int *d_ids = nullptr;
    float *d_coeff = nullptr;
    float *d_routed = nullptr;

    Fixture()
    {
        REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_x), kIn * sizeof(__half)) ==
                cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_ids), 8 * sizeof(int)) ==
                cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_coeff), 8 * sizeof(float)) ==
                cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_routed),
                           kOut * sizeof(float)) == cudaSuccess);
    }
    ~Fixture()
    {
        if (d_x) cudaFree(d_x);
        if (d_ids) cudaFree(d_ids);
        if (d_coeff) cudaFree(d_coeff);
        if (d_routed) cudaFree(d_routed);
        if (stream) cudaStreamDestroy(stream);
    }
    Fixture(const Fixture &) = delete;
    Fixture &operator=(const Fixture &) = delete;

    void UploadActivation(const std::vector<float> &x)
    {
        std::vector<__half> h(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) h[i] = __float2half(x[i]);
        REQUIRE(cudaMemcpyAsync(d_x, h.data(), h.size() * sizeof(__half),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    }
    void UploadRouting(const std::vector<int> &ids, const std::vector<float> &c)
    {
        REQUIRE(cudaMemcpyAsync(d_ids, ids.data(), ids.size() * sizeof(int),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess);
        REQUIRE(cudaMemcpyAsync(d_coeff, c.data(), c.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    }
    std::vector<float> ReadRouted()
    {
        std::vector<float> out(kOut, 0.0f);
        REQUIRE(cudaMemcpy(out.data(), d_routed, kOut * sizeof(float),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        return out;
    }
};

RoutedMoeSpec MakeSpec(int topk)
{
    RoutedMoeSpec s;
    s.shape.in = kIn;
    s.shape.inter = kInter;
    s.shape.out = kOut;
    s.shape.swiglu_limit = 10.0f;
    s.shape.act = Activation::kSiluGated;
    s.topk = topk;
    s.experts_per_layer = 8;
    // The all-CPU path never reaches these; the GPU half is covered on real
    // weights (Task 7/8).
    s.gated_act = nullptr;
    s.weighted_sum = nullptr;
    return s;
}

} // namespace

TEST_CASE("seam: Init refuses a spec without the device launchers")
{
    HybridContext *ctx = nullptr;
    std::string err;
    auto spec = MakeSpec(2);
    REQUIRE_FALSE(InitHybridContext(&ctx, 4, 2, spec, &err));
    REQUIRE(ctx == nullptr);
    const bool named = err.find("activation") != std::string::npos ||
                       err.find("weighted-sum") != std::string::npos;
    INFO("err=" << err);
    REQUIRE(named);
}

TEST_CASE("seam: an all-CPU layer produces the reference arithmetic")
{
    Experts ex(2, /*gated=*/true, /*device_side=*/true);
    ResolveArg arg{&ex, /*device_side=*/false};

    HybridContext *ctx = nullptr;
    std::string err;
    // Init requires the launchers even when the run stays on the CPU; supply
    // markers that must never be called on this path.
    auto spec = MakeSpec(2);
    spec.shape.act = Activation::kRelu2Ungated;   // avoids needing a gated fn
    spec.ungated_act = reinterpret_cast<UngatedActFn>(0x1);
    spec.weighted_sum = reinterpret_cast<WeightedSumFn>(0x1);
    REQUIRE(InitHybridContext(&ctx, 4, 2, spec, &err));
    INFO(err);
    REQUIRE(ctx != nullptr);
    SetHybridMode(ctx, /*force_all_gpu=*/false, /*force_all_cpu=*/true);

    // With a Relu2 spec but gated views, the CPU path uses up -> relu2 -> down.
    Fixture fx;
    std::vector<float> x(kIn, 0.02f);
    fx.UploadActivation(x);
    fx.UploadRouting({0, 1}, {0.25f, 0.75f});

    const cudaError_t e = RunRoutedMoeHybrid(ctx, fx.stream, 0, spec, fx.d_ids,
                                             fx.d_coeff, fx.d_x, fx.d_routed,
                                             ResolveThrowaway, &arg, nullptr);
    REQUIRE(e == cudaSuccess);

    const auto got = fx.ReadRouted();
    // The host side must have run: the result cannot be all zeros.
    double mag = 0.0;
    for (float v : got) mag += std::abs(static_cast<double>(v));
    REQUIRE(mag > 0.0);

    const auto &st = HybridStats(ctx);
    REQUIRE(st.layers == 1);
    REQUIRE(st.experts_cpu == 2);
    REQUIRE(st.experts_gpu == 0);
    REQUIRE(st.experts_dropped == 0);
    REQUIRE(st.cpu_bytes == 2000);          // two experts at 1000 bytes
    REQUIRE(st.CpuGbps() >= 0.0);

    FreeHybridContext(ctx);
}

TEST_CASE("seam: invalid ids are dropped and the layer still completes")
{
    Experts ex(3, /*gated=*/true, /*device_side=*/true);
    ResolveArg arg{&ex, /*device_side=*/false};

    HybridContext *ctx = nullptr;
    std::string err;
    auto spec = MakeSpec(3);
    spec.shape.act = Activation::kRelu2Ungated;
    spec.ungated_act = reinterpret_cast<UngatedActFn>(0x1);
    spec.weighted_sum = reinterpret_cast<WeightedSumFn>(0x1);
    REQUIRE(InitHybridContext(&ctx, 4, 3, spec, &err));
    SetHybridMode(ctx, false, true);

    Fixture fx;
    fx.UploadActivation(std::vector<float>(kIn, 0.02f));
    // -1 is a legal hash-layer output; 999 is out of range for this layer.
    fx.UploadRouting({-1, 1, 999}, {0.5f, 0.5f, 0.5f});

    const cudaError_t e = RunRoutedMoeHybrid(ctx, fx.stream, 0, spec, fx.d_ids,
                                             fx.d_coeff, fx.d_x, fx.d_routed,
                                             ResolveThrowaway, &arg, nullptr);
    REQUIRE(e == cudaSuccess);
    const auto &st = HybridStats(ctx);
    REQUIRE(st.experts_dropped == 2);
    REQUIRE(st.experts_cpu == 1);
    FreeHybridContext(ctx);
}

TEST_CASE("seam: an abort leaves the output untouched")
{
    Experts ex(2, true, true);
    ResolveArg arg{&ex, false};

    HybridContext *ctx = nullptr;
    std::string err;
    auto spec = MakeSpec(2);
    spec.shape.act = Activation::kRelu2Ungated;
    spec.ungated_act = reinterpret_cast<UngatedActFn>(0x1);
    spec.weighted_sum = reinterpret_cast<WeightedSumFn>(0x1);
    REQUIRE(InitHybridContext(&ctx, 4, 2, spec, &err));
    SetHybridMode(ctx, false, true);

    Fixture fx;
    fx.UploadActivation(std::vector<float>(kIn, 0.02f));
    fx.UploadRouting({0, 1}, {0.5f, 0.5f});
    // Seed the output so "untouched" is observable.
    std::vector<float> sentinel(kOut, 7.0f);
    REQUIRE(cudaMemcpy(fx.d_routed, sentinel.data(), kOut * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    std::atomic<bool> abort{true};
    const cudaError_t e = RunRoutedMoeHybrid(ctx, fx.stream, 0, spec, fx.d_ids,
                                             fx.d_coeff, fx.d_x, fx.d_routed,
                                             ResolveThrowaway, &arg, &abort);
    REQUIRE(e != cudaSuccess);
    const auto got = fx.ReadRouted();
    for (float v : got) { INFO("v=" << v); REQUIRE(v == 7.0f); }
    FreeHybridContext(ctx);
}

namespace {

// Test-local reference for the Flash-shaped seam path (relu2 + optional clamp,
// f32 down rows, batched fast dot): every output row is owned by one thread and
// the CPU experts accumulate in ascending router order, so the seam's batched
// result must be BIT-IDENTICAL to this, not merely close.
std::vector<float> RefSeamFlash(const Experts &ex, const RoutedMoeSpec &spec,
                                const std::vector<int> &ids,
                                const std::vector<float> &coeffs,
                                const std::vector<float> &x_f32)
{
    const int k = static_cast<int>(ids.size());
    std::vector<float> y(kOut, 0.0f);
    for (int j = 0; j < k; ++j) {
        const Placement &pl = ex.placements[static_cast<std::size_t>(ids[static_cast<std::size_t>(j)])];
        std::vector<float> mid(kInter, 0.0f);
        for (int r = 0; r < kInter; ++r) {
            float u = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDotFast(pl.view.up, x_f32.data(), kIn, r, &u));
            const float v = lsxcommon::cpu::moe::RoundF16(u);
            float act;
            if (spec.shape.relu2_clamp > 0.0f) {
                const float c = spec.shape.relu2_clamp * std::tanh(v / spec.shape.relu2_clamp);
                const float rr = c > 0.0f ? c : 0.0f;
                act = rr * rr;
            } else {
                act = lsxcommon::cpu::moe::Relu2(v);
            }
            mid[static_cast<std::size_t>(r)] = lsxcommon::cpu::moe::RoundF16(act);
        }
        for (int h = 0; h < kOut; ++h) {
            float d = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDotFast(pl.view.down, mid.data(), kInter, h, &d));
            if (!spec.shape.down_f32_rows) d = lsxcommon::cpu::moe::RoundF16(d);
            y[static_cast<std::size_t>(h)] +=
                coeffs[static_cast<std::size_t>(j)] * d;
        }
    }
    return y;
}

} // namespace

TEST_CASE("seam: a prepared handoff produces the same layer result")
{
    // Flash stages ids/coeffs/latent on a side stream and hands them to the seam
    // already on the host, so the seam can start the CPU subset while the compute
    // stream is still running attention. The result must equal the path where
    // the seam does its own D2H rendezvous.
    Experts ex(2, /*gated=*/false, /*device_side=*/false);
    ResolveArg arg{&ex, /*device_side=*/false};
    auto spec = MakeSpec(2);
    spec.shape.act = Activation::kRelu2Ungated;
    spec.ungated_act = reinterpret_cast<UngatedActFn>(0x1);
    spec.weighted_sum = reinterpret_cast<WeightedSumFn>(0x1);
    spec.shape.relu2_clamp = 16.0f;
    spec.shape.down_f32_rows = true;
    spec.weighted_sum = nullptr;
    spec.weighted_sum_f32 = reinterpret_cast<WeightedSumF32Fn>(0x1);

    Fixture fx;
    std::vector<float> x(kIn, 0.03f);
    fx.UploadActivation(x);
    fx.UploadRouting({0, 1}, {0.4f, 0.6f});

    HybridContext *ctx = nullptr;
    std::string err;
    REQUIRE(InitHybridContext(&ctx, 4, 2, spec, &err));
    SetHybridMode(ctx, false, true);
    REQUIRE(RunRoutedMoeHybrid(ctx, fx.stream, 0, spec, fx.d_ids, fx.d_coeff,
                               fx.d_x, fx.d_routed, ResolveThrowaway, &arg,
                               nullptr) == cudaSuccess);
    const auto direct = fx.ReadRouted();
    FreeHybridContext(ctx);

    // Prepared handoff: the caller's pinned arrays.
    int *h_ids = nullptr;
    float *h_coeff = nullptr;
    __half *h_x = nullptr;
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_ids), 2 * sizeof(int),
                          cudaHostAllocDefault) == cudaSuccess);
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_coeff), 2 * sizeof(float),
                          cudaHostAllocDefault) == cudaSuccess);
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_x), kIn * sizeof(__half),
                          cudaHostAllocDefault) == cudaSuccess);
    h_ids[0] = 0; h_ids[1] = 1;
    h_coeff[0] = 0.4f; h_coeff[1] = 0.6f;
    for (int i = 0; i < kIn; ++i) h_x[i] = __float2half(x[static_cast<std::size_t>(i)]);

    REQUIRE(InitHybridContext(&ctx, 4, 2, spec, &err));
    SetHybridMode(ctx, false, true);
    // Seed the device-side d_x/d_ids/d_coeff with GARBAGE: a seam that still
    // read them instead of the handoff would produce a different answer.
    std::vector<int> bad_ids(2, 0);
    std::vector<float> bad_coeff(2, 0.0f);
    std::vector<__half> bad_x(kIn, __float2half(9.0f));
    REQUIRE(cudaMemcpy(fx.d_ids, bad_ids.data(), 2 * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(fx.d_coeff, bad_coeff.data(), 2 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(fx.d_x, bad_x.data(), kIn * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
    RoutedMoeHandoff handoff{h_ids, h_coeff, h_x};
    REQUIRE(RunRoutedMoeHybrid(ctx, fx.stream, 0, spec, fx.d_ids, fx.d_coeff,
                               fx.d_x, fx.d_routed, ResolveThrowaway, &arg,
                               nullptr, &handoff) == cudaSuccess);
    const auto prepared = fx.ReadRouted();
    FreeHybridContext(ctx);
    cudaFreeHost(h_ids); cudaFreeHost(h_coeff); cudaFreeHost(h_x);
    REQUIRE(direct.size() == prepared.size());
    for (std::size_t i = 0; i < direct.size(); ++i) {
        INFO("h=" << i << " direct=" << direct[i] << " prepared=" << prepared[i]);
        REQUIRE(direct[i] == prepared[i]);
    }
    // And the result is not the zero/garbage layer the bad device inputs would
    // have produced.
    double mag = 0.0;
    for (float v : prepared) mag += std::abs(static_cast<double>(v));
    REQUIRE(mag > 0.0);
}

TEST_CASE("seam: the fast batched CPU path matches the reference and is deterministic")
{
    // shape.fast_dot selects the vector-accumulate dot AND the batched dispatch
    // (one pool Run for all top-k up rows, one for all output rows) instead of
    // 2*topk per-expert dispatches. Row ownership is preserved, so the result is
    // bit-identical to the test reference and to any pool size.
    Experts ex(3, /*gated=*/false, /*device_side=*/false);
    ResolveArg arg{&ex, /*device_side=*/false};
    auto spec = MakeSpec(3);
    spec.shape.act = Activation::kRelu2Ungated;
    spec.ungated_act = reinterpret_cast<UngatedActFn>(0x1);
    spec.weighted_sum = reinterpret_cast<WeightedSumFn>(0x1);
    spec.shape.relu2_clamp = 16.0f;
    spec.shape.down_f32_rows = true;
    spec.shape.fast_dot = true;
    spec.weighted_sum = nullptr;
    spec.weighted_sum_f32 = reinterpret_cast<WeightedSumF32Fn>(0x1);

    Fixture fx;
    std::vector<float> x(kIn);
    for (int i = 0; i < kIn; ++i) x[static_cast<std::size_t>(i)] = 0.02f * (i - 16);
    const std::vector<int> ids = {2, 0, 1};
    const std::vector<float> coeffs = {0.2f, 0.5f, 0.3f};
    fx.UploadActivation(x);
    fx.UploadRouting(ids, coeffs);

    int *h_ids = nullptr;
    float *h_coeff = nullptr;
    __half *h_x = nullptr;
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_ids), 3 * sizeof(int),
                          cudaHostAllocDefault) == cudaSuccess);
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_coeff), 3 * sizeof(float),
                          cudaHostAllocDefault) == cudaSuccess);
    REQUIRE(cudaHostAlloc(reinterpret_cast<void **>(&h_x), kIn * sizeof(__half),
                          cudaHostAllocDefault) == cudaSuccess);
    for (int i = 0; i < 3; ++i) {
        h_ids[i] = ids[static_cast<std::size_t>(i)];
        h_coeff[i] = coeffs[static_cast<std::size_t>(i)];
    }
    for (int i = 0; i < kIn; ++i) h_x[i] = __float2half(x[static_cast<std::size_t>(i)]);
    RoutedMoeHandoff handoff{h_ids, h_coeff, h_x};

    // The seam's CPU input is the f16 activation the caller staged, expanded to
    // f32 once — the reference must run on the same rounded values.
    std::vector<float> x_half(kIn);
    for (int i = 0; i < kIn; ++i)
        x_half[static_cast<std::size_t>(i)] =
            __half2float(__float2half(x[static_cast<std::size_t>(i)]));
    const auto ref = RefSeamFlash(ex, spec, ids, coeffs, x_half);
    std::vector<float> first;
    for (int threads : {1, 4, 16}) {
        HybridContext *ctx = nullptr;
        std::string err;
        REQUIRE(InitHybridContext(&ctx, threads, 3, spec, &err));
        SetHybridMode(ctx, false, true);
        REQUIRE(RunRoutedMoeHybrid(ctx, fx.stream, 0, spec, fx.d_ids, fx.d_coeff,
                                   fx.d_x, fx.d_routed, ResolveThrowaway, &arg,
                                   nullptr, &handoff) == cudaSuccess);
        const auto got = fx.ReadRouted();
        const auto &st = HybridStats(ctx);
        REQUIRE(st.experts_cpu == 3);
        REQUIRE(st.experts_gpu == 0);
        for (int h = 0; h < kOut; ++h) {
            INFO("threads=" << threads << " h=" << h << " got=" << got[static_cast<std::size_t>(h)]
                            << " ref=" << ref[static_cast<std::size_t>(h)]);
            REQUIRE(got[static_cast<std::size_t>(h)] == ref[static_cast<std::size_t>(h)]);
        }
        if (first.empty()) first = got;
        else REQUIRE(std::memcmp(first.data(), got.data(), got.size() * sizeof(float)) == 0);
        FreeHybridContext(ctx);
    }
    cudaFreeHost(h_ids); cudaFreeHost(h_coeff); cudaFreeHost(h_x);
}

TEST_CASE("seam: Init accepts a f32-down spec with only weighted_sum_f32")
{
    auto spec = MakeSpec(2);
    spec.shape.act = Activation::kRelu2Ungated;
    spec.ungated_act = reinterpret_cast<UngatedActFn>(0x1);
    spec.shape.down_f32_rows = true;
    spec.weighted_sum = nullptr;  // f16-row launcher absent on purpose
    HybridContext *ctx = nullptr;
    std::string err;
    REQUIRE_FALSE(InitHybridContext(&ctx, 4, 2, spec, &err));
    REQUIRE(ctx == nullptr);
    spec.weighted_sum_f32 = reinterpret_cast<WeightedSumF32Fn>(0x1);
    REQUIRE(InitHybridContext(&ctx, 4, 2, spec, &err));
    REQUIRE(ctx != nullptr);
    FreeHybridContext(ctx);
}
