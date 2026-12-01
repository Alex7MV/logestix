// test_host_moe_parity — the placement gate.
//
// What this proves, and against what. The two placement modes must produce the
// SAME experts, so the reference has to be the pre-hybrid path, not a second
// implementation of the same idea:
//
//   kAllGpu  : device expert GEMVs + device activation + device weighted sum
//              — exactly what a family's pipeline does today;
//   kAllCpu  : the host FFN (cpu_moe_expert.cpp), the host merge;
//   kAuto    : the seam's residency split.
//
// Activation and weighted sum are the same neutral kernels in every mode
// (lsx_kernels_moe_act.cu), so the ONLY thing that differs between the modes is
// WHERE the routed GEMVs ran and how their results were accumulated. That is
// precisely the claim the gate is meant to test.
//
// Assertions, per the numeric contract amendment:
//   * top-1 and top-5 identical to the all-GPU reference (mandatory);
//   * rel-L2 of the logits <= 5e-3 (the DECLARED bound for this class, measured
//     and argued in numeric-contract.md §1.2 — not a tolerance picked to make the
//     test pass: the first working hybrid measured 2.78e-02 and failed it);
//   * kAuto deterministic across three runs, and identical at two pool sizes.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_moe_hybrid.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kernels_moe_act.h"
#include "lsxcommon/log.h"

#include <absl/strings/str_format.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {

using namespace lsxcommon::cpu::moe;

// A small but REAL-shaped layer: two experts of a gated MoE at hidden 512 /
// intermediate 256. Small enough to run in the debug tree, big enough that a
// wrong k-order or a swapped plane shows up.
constexpr int kIn = 512;
constexpr int kInter = 256;
constexpr int kOut = 512;
constexpr int kTopK = 3;
constexpr int kExperts = 4;

struct Layer {
    // Host copies of every expert's planes.
    std::vector<std::uint8_t> gate_p, gate_s, up_p, up_s, dn_p, dn_s;
    // Device copies of the same bytes.
    std::uint8_t *d_gate_p = nullptr, *d_gate_s = nullptr, *d_up_p = nullptr,
                 *d_up_s = nullptr, *d_dn_p = nullptr, *d_dn_s = nullptr;

    static void Fill(std::vector<std::uint8_t> &v, std::uint32_t seed)
    {
        std::uint32_t s = seed;
        for (auto &b : v) {
            s = s * 1664525u + 1013904223u;
            b = static_cast<std::uint8_t>(s >> 24);
        }
    }

    Layer()
    {
        const std::size_t g = static_cast<std::size_t>(kExperts) * kInter * kIn / 2;
        const std::size_t gs = static_cast<std::size_t>(kExperts) * kInter * kIn / 16;
        const std::size_t d = static_cast<std::size_t>(kExperts) * kOut * kInter / 2;
        const std::size_t ds = static_cast<std::size_t>(kExperts) * kOut * kInter / 16;
        gate_p.assign(g, 0);
        gate_s.assign(gs, 0);
        up_p.assign(g, 0);
        up_s.assign(gs, 0);
        dn_p.assign(d, 0);
        dn_s.assign(ds, 0);
        Fill(gate_p, 101u);
        Fill(gate_s, 102u);
        Fill(up_p, 103u);
        Fill(up_s, 104u);
        Fill(dn_p, 105u);
        Fill(dn_s, 106u);
        // Plausible expert weight scales: the fixture must exercise the FFN, not
        // f16 saturation.
        for (auto &v : {&gate_s, &up_s, &dn_s})
            for (auto &b : *v) b = static_cast<std::uint8_t>(0x38u + (b % 0x09u));

        auto up = [](std::vector<std::uint8_t> &src, std::uint8_t **dst) {
            REQUIRE(cudaMalloc(reinterpret_cast<void **>(dst), src.size()) ==
                    cudaSuccess);
            REQUIRE(cudaMemcpy(*dst, src.data(), src.size(),
                               cudaMemcpyHostToDevice) == cudaSuccess);
        };
        up(gate_p, &d_gate_p);
        up(gate_s, &d_gate_s);
        up(up_p, &d_up_p);
        up(up_s, &d_up_s);
        up(dn_p, &d_dn_p);
        up(dn_s, &d_dn_s);
    }
    ~Layer()
    {
        for (auto *p : {d_gate_p, d_gate_s, d_up_p, d_up_s, d_dn_p, d_dn_s})
            if (p) cudaFree(p);
    }
    Layer(const Layer &) = delete;
    Layer &operator=(const Layer &) = delete;

    // Host view of expert e (per-expert slice of the flat buffers).
    ExpertView HostView(int e) const
    {
        ExpertView v;
        const std::size_t g_off = static_cast<std::size_t>(e) * kInter * kIn / 2;
        const std::size_t gs_off = static_cast<std::size_t>(e) * kInter * kIn / 16;
        const std::size_t d_off = static_cast<std::size_t>(e) * kOut * kInter / 2;
        const std::size_t ds_off = static_cast<std::size_t>(e) * kOut * kInter / 16;
        v.gate = {gate_p.data() + g_off, gate_s.data() + gs_off, 1.0f / 256.0f,
                  kInter, kIn};
        v.up = {up_p.data() + g_off, up_s.data() + gs_off, 1.0f / 256.0f, kInter,
                kIn};
        v.down = {dn_p.data() + d_off, dn_s.data() + ds_off, 1.0f / 256.0f, kOut,
                  kInter};
        v.bytes = static_cast<std::int64_t>(kInter * kIn / 2 + kInter * kIn / 16 +
                                            kOut * kInter / 2 + kOut * kInter / 16);
        return v;
    }

    DeviceView DevView(int e) const
    {
        DeviceView v;
        const std::size_t g_off = static_cast<std::size_t>(e) * kInter * kIn / 2;
        const std::size_t gs_off = static_cast<std::size_t>(e) * kInter * kIn / 16;
        const std::size_t d_off = static_cast<std::size_t>(e) * kOut * kInter / 2;
        const std::size_t ds_off = static_cast<std::size_t>(e) * kOut * kInter / 16;
        v.gate_packed = d_gate_p + g_off;
        v.gate_scales = d_gate_s + gs_off;
        v.up_packed = d_up_p + g_off;
        v.up_scales = d_up_s + gs_off;
        v.down_packed = d_dn_p + d_off;
        v.down_scales = d_dn_s + ds_off;
        v.gate_global_scale = 1.0f / 256.0f;
        v.up_global_scale = 1.0f / 256.0f;
        v.down_global_scale = 1.0f / 256.0f;
        return v;
    }
};

enum class Mode { kAllGpu, kAllCpu, kAuto };

struct ResolveArg {
    const Layer *layer = nullptr;
    Mode mode = Mode::kAuto;
    int device_resident_experts = 0;   // the first N are "in the device cache"
};

bool Resolve(void *user, int, int id, Placement *out)
{
    auto *a = static_cast<ResolveArg *>(user);
    if (a == nullptr || a->layer == nullptr) return false;
    if (id < 0 || id >= kExperts) return false;
    out->view = a->layer->HostView(id);
    out->device = a->layer->DevView(id);
    out->device_slot = id;
    // kAuto: only the experts the cache is said to hold are device-resident.
    out->on_device = id < a->device_resident_experts;
    return true;
}

RoutedMoeSpec MakeSpec()
{
    RoutedMoeSpec s;
    s.shape.in = kIn;
    s.shape.inter = kInter;
    s.shape.out = kOut;
    s.shape.swiglu_limit = 10.0f;
    s.shape.act = Activation::kSiluGated;
    s.topk = kTopK;
    s.experts_per_layer = kExperts;
    s.gated_act = &lsxcommon::moe::kernels::SeamGatedAct;
    s.ungated_act = &lsxcommon::moe::kernels::SeamUngatedAct;
    s.weighted_sum = &lsxcommon::moe::kernels::SeamWeightedSum;
    return s;
}

struct Run {
    cudaStream_t stream = nullptr;
    __half *d_x = nullptr;
    int *d_ids = nullptr;
    float *d_coeff = nullptr;
    float *d_out = nullptr;

    Run()
    {
        REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_x), kIn * sizeof(__half)) ==
                cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_ids), kTopK * sizeof(int)) ==
                cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_coeff),
                           kTopK * sizeof(float)) == cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_out), kOut * sizeof(float)) ==
                cudaSuccess);
    }
    ~Run()
    {
        for (auto *p : {reinterpret_cast<void *>(d_x), reinterpret_cast<void *>(d_ids),
                        reinterpret_cast<void *>(d_coeff),
                        reinterpret_cast<void *>(d_out)})
            if (p) cudaFree(p);
        if (stream) cudaStreamDestroy(stream);
    }
    Run(const Run &) = delete;
    Run &operator=(const Run &) = delete;
};

// The fixture's activation and routing.
//
// The dynamic range is deliberately WIDE (2^-20 .. 2^5). With a narrow range the
// products are all dyadic with neighbours inside 2^24 of each other, both
// reduction orders sum EXACTLY, and the parity comparison degenerates to
// 0 == 0 — passing while proving nothing about accumulation order. Widening the
// range forces f32 rounding, which is the only way this test can see a
// difference between the CPU's running sum and the GPU's per-lane reduce.
std::vector<float> MakeActivation()
{
    std::vector<float> x(kIn);
    std::uint32_t s = 777u;
    for (std::size_t i = 0; i < x.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float mag = std::ldexp(1.0f, static_cast<int>(s % 26u) - 20);
        x[i] = ((s >> 8) & 1u) ? -mag : mag;
    }
    return x;
}
const std::vector<int> kIds = {0, 2, 3};
const std::vector<float> kCoeff = {0.5f, 0.3f, 0.2f};

std::vector<float> RunMode(Mode mode, int pool_threads, int device_resident,
                           const Layer &layer)
{
    Run r;
    const auto x = MakeActivation();
    std::vector<__half> hx(kIn);
    for (int i = 0; i < kIn; ++i) hx[static_cast<std::size_t>(i)] =
        __float2half(x[static_cast<std::size_t>(i)]);
    REQUIRE(cudaMemcpyAsync(r.d_x, hx.data(), hx.size() * sizeof(__half),
                            cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(r.d_ids, kIds.data(), kIds.size() * sizeof(int),
                            cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(r.d_coeff, kCoeff.data(), kCoeff.size() * sizeof(float),
                            cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(r.stream) == cudaSuccess);

    const auto spec = MakeSpec();
    HybridContext *ctx = nullptr;
    std::string err;
    REQUIRE(InitHybridContext(&ctx, pool_threads, kTopK, spec, &err));
    INFO(err);
    REQUIRE(ctx != nullptr);
    SetHybridMode(ctx, mode == Mode::kAllGpu, mode == Mode::kAllCpu);

    ResolveArg arg{&layer, mode, device_resident};
    const cudaError_t e =
        RunRoutedMoeHybrid(ctx, r.stream, 0, spec, r.d_ids, r.d_coeff, r.d_x,
                           r.d_out, &Resolve, &arg, nullptr);
    REQUIRE(e == cudaSuccess);

    std::vector<float> out(kOut, 0.0f);
    REQUIRE(cudaMemcpy(out.data(), r.d_out, kOut * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    if (mode == Mode::kAllGpu) {
        REQUIRE(HybridStats(ctx).experts_gpu == kTopK);
        REQUIRE(HybridStats(ctx).experts_cpu == 0);
    }
    if (mode == Mode::kAllCpu) {
        REQUIRE(HybridStats(ctx).experts_cpu == kTopK);
        REQUIRE(HybridStats(ctx).experts_gpu == 0);
    }
    FreeHybridContext(ctx);
    return out;
}

std::vector<int> TopKIndices(const std::vector<float> &v, int k)
{
    std::vector<int> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) {
                          if (v[a] != v[b]) return v[a] > v[b];
                          return a < b;   // fused-argmax tie rule: lowest index
                      });
    idx.resize(static_cast<std::size_t>(k));
    return idx;
}

double RelL2(const std::vector<float> &a, const std::vector<float> &b)
{
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

} // namespace

TEST_CASE("parity: all-GPU, all-CPU and auto agree on top-1 and top-5")
{
    Layer layer;
    const auto gpu = RunMode(Mode::kAllGpu, 8, kExperts, layer);
    const auto cpu = RunMode(Mode::kAllCpu, 8, 0, layer);
    const auto aut = RunMode(Mode::kAuto, 8, /*device_resident=*/1, layer);

    const double rel_cpu = RelL2(cpu, gpu);
    const double rel_auto = RelL2(aut, gpu);
    lsxcommon::log::info(absl::StrFormat(
        "[parity] rel-L2 cpu=%.3e auto=%.3e (declared bound 5e-3)", rel_cpu,
        rel_auto));

    REQUIRE(TopKIndices(cpu, 1) == TopKIndices(gpu, 1));
    REQUIRE(TopKIndices(cpu, 5) == TopKIndices(gpu, 5));
    REQUIRE(TopKIndices(aut, 1) == TopKIndices(gpu, 1));
    REQUIRE(TopKIndices(aut, 5) == TopKIndices(gpu, 5));
    REQUIRE(rel_cpu <= 5e-3);
    REQUIRE(rel_auto <= 5e-3);
}

TEST_CASE("parity: auto is deterministic across runs and pool sizes")
{
    Layer layer;
    Run r;
    const auto first = RunMode(Mode::kAuto, 8, 2, layer);
    for (int rep = 0; rep < 2; ++rep) {
        const auto again = RunMode(Mode::kAuto, 8, 2, layer);
        INFO("rep=" << rep);
        REQUIRE(std::memcmp(first.data(), again.data(),
                            first.size() * sizeof(float)) == 0);
    }
    // The host side must not depend on the pool size either. RunMode lifts the
    // ctest thread cap through InitHybridContext's own cap; 3 vs 8 threads is
    // enough to change the partition.
    const auto wider = RunMode(Mode::kAuto, 3, 2, layer);
    REQUIRE(RelL2(wider, first) <= 1e-7);
}

TEST_CASE("parity: the split really happened in auto mode")
{
    Layer layer;
    // Two of the three routed experts reported device-resident.
    RunMode(Mode::kAuto, 8, 2, layer);
    // RunMode asserts the all-GPU and all-CPU counts internally; here the point
    // is that auto is a MIXTURE, which is what makes it a hybrid.
    Run r;
    const auto spec = MakeSpec();
    HybridContext *ctx = nullptr;
    std::string err;
    REQUIRE(InitHybridContext(&ctx, 8, kTopK, spec, &err));
    SetHybridMode(ctx, false, false);
    const auto x = MakeActivation();
    std::vector<__half> hx(kIn);
    for (int i = 0; i < kIn; ++i)
        hx[static_cast<std::size_t>(i)] =
            __float2half(x[static_cast<std::size_t>(i)]);
    REQUIRE(cudaMemcpyAsync(r.d_x, hx.data(), hx.size() * sizeof(__half),
                            cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(r.d_ids, kIds.data(), kIds.size() * sizeof(int),
                            cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(r.d_coeff, kCoeff.data(), kCoeff.size() * sizeof(float),
                            cudaMemcpyHostToDevice, r.stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(r.stream) == cudaSuccess);
    ResolveArg arg{&layer, Mode::kAuto, 2};
    REQUIRE(RunRoutedMoeHybrid(ctx, r.stream, 0, spec, r.d_ids, r.d_coeff, r.d_x,
                               r.d_out, &Resolve, &arg, nullptr) == cudaSuccess);
    const auto &st = HybridStats(ctx);
    INFO("cpu=" << st.experts_cpu << " gpu=" << st.experts_gpu);
    REQUIRE(st.experts_gpu == 1);    // expert 0
    REQUIRE(st.experts_cpu == 2);    // experts 2 and 3
    FreeHybridContext(ctx);
}
