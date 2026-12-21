// Qwen4-35B-A3B kernel tests. The shared kernels are the qwen4 family's; what
// this file proves is that they stay correct at THIS member's geometry, which
// the sibling's suite cannot cover: hc lowrank 256, GDN 32 value heads, QSA
// 16 heads x 256 dims, PLE 16 heads x 128 dims, and the arena plan at a
// 2048-wide gather.
//
// Each case drives the same kernel the decode path calls and compares against
// the host replica type the exp suite already uses; the point is the geometry,
// not a second oracle.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_kernel_budget.h"

#include "qwen_moe_exp_device_math.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/shared_experts.h"
#include "lsxcommon/qwen_moe_exp_inference.h"
#include "qwen_moe_v4_constants.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace F = lsxcommon::qwen_moe_v4::frozen;
namespace q4 = lsxcommon::qwen_moe_exp;

namespace {

struct CudaBuf {
    void *p = nullptr;
    size_t bytes = 0;
    explicit CudaBuf(size_t b) : bytes(b)
    {
        cudaMalloc(&p, b ? b : 1);
        cudaMemset(p, 0, b ? b : 1);
    }
    ~CudaBuf() { if (p) cudaFree(p); }
    CudaBuf(const CudaBuf &) = delete;
    CudaBuf &operator=(const CudaBuf &) = delete;
    template <typename T> T *as() { return reinterpret_cast<T *>(p); }
};

} // namespace

TEST_CASE("v4 hc GatedResidual parities at lowrank 256", "[qwen-v4-kernels]")
{
    // The member's lowrank (256) with the same H/hc the exp case uses, so the
    // only variable is the rank the checkpoint actually ships.
    namespace hr = lsxcommon::qwen_moe_exp::hostref;
    constexpr int H = 64, hc = F::kHcCount, lr = 256;
    const int n = H * hc;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> hx(n), down(static_cast<size_t>(lr) * n),
        up(static_cast<size_t>(n) * lr), inject(static_cast<size_t>(hc) * n);
    for (auto &v : hx) v = dist(rng);
    for (auto &v : down) v = dist(rng);
    for (auto &v : up) v = dist(rng);
    for (auto &v : inject) v = dist(rng);

    std::vector<float> ref_mixed(H), ref_inj(hc);
    hr::GatedResidualHost(hx.data(), down.data(), up.data(), inject.data(), H,
                          hc, lr, 1e-6f, ref_mixed.data(), ref_inj.data());

    // The kernel side (F32 twin: identical op sequence, no NVFP4 decode).
    CudaBuf d_hx(hx.size() * 4), d_down(down.size() * 4), d_up(up.size() * 4),
        d_inj(inject.size() * 4), d_mixed(H * 4), d_injout(hc * 4);
    cudaMemcpy(d_hx.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_down.p, down.data(), down.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_up.p, up.data(), up.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj.p, inject.data(), inject.size() * 4, cudaMemcpyHostToDevice);
    const cudaError_t err = q4::RunExpHcGatedResidualF32(
        nullptr, d_hx.as<float>(), d_down.as<float>(), d_up.as<float>(),
        d_inj.as<float>(), /*seq=*/1, H, hc, lr, d_mixed.as<float>(),
        d_injout.as<float>());
    REQUIRE(err == cudaSuccess);
    std::vector<float> got_mixed(H), got_inj(hc);
    cudaMemcpy(got_mixed.data(), d_mixed.p, H * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_inj.data(), d_injout.p, hc * 4, cudaMemcpyDeviceToHost);
    for (int i = 0; i < H; ++i)
        REQUIRE(got_mixed[static_cast<size_t>(i)] ==
                Catch::Approx(ref_mixed[static_cast<size_t>(i)]).epsilon(1e-5));
    for (int c = 0; c < hc; ++c)
        REQUIRE(got_inj[static_cast<size_t>(c)] ==
                Catch::Approx(ref_inj[static_cast<size_t>(c)]).epsilon(1e-5));
}

TEST_CASE("v4 PLE inject runs at 16 heads x 128 dims", "[qwen-v4-kernels]")
{
    // The member's gathered-row width is heads*head_dim = 2048, i.e. 16 x 128.
    // The kernel takes both from the caller, so this case is what proves the
    // decode path's parameterization is exercised at the real shape.
    constexpr int H = 16, hc = F::kHcCount;
    constexpr int HEADS = F::kPleHeads, HDIM = F::kPleHeadDim;
    const int n = H * hc;
    const int E = F::kPleEmbedDim;   // 2048
    q4::ExpPleState st;
    REQUIRE(q4::ExpPleStateAlloc(st, H, hc, F::kPleConvStateLen,
                                 F::kPleEmbedDim) == cudaSuccess);

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> emb(HEADS * HDIM);
    for (auto &v : emb) v = dist(rng);
    std::vector<__half> hidden(n);
    for (auto &v : hidden) v = __float2half(dist(rng));

    const int key_packed = (n * E) / 2, key_scales = (n * E) / 16;
    CudaBuf d_keyp(key_packed), d_keys(key_scales), d_valp((H * E) / 2),
        d_vals((H * E) / 16), d_nk(n * 2), d_nq(n * 2), d_nc(n * 2),
        d_conv(n * F::kPleConvKernel * 2), d_emb(emb.size() * 4),
        d_hidden(hidden.size() * 2);
    {
        std::vector<uint8_t> kp(key_packed, 0), ks(key_scales, 0);
        kp[0] = 0x10;  // nibble0 = E2M1 1.0 so the dequant fast path is not taken
        cudaMemcpy(d_keyp.p, kp.data(), key_packed, cudaMemcpyHostToDevice);
        cudaMemcpy(d_keys.p, ks.data(), key_scales, cudaMemcpyHostToDevice);
    }
    lsxcommon::lsx_nvfp4::LsxNvfp4Weight kp{}, vp{};
    kp.d_packed = d_keyp.as<uint8_t>();
    kp.d_scales = d_keys.as<uint8_t>();
    kp.global_scale = 1.f;
    kp.cols = E;
    kp.rows = n;
    vp.d_packed = d_valp.as<uint8_t>();
    vp.d_scales = d_vals.as<uint8_t>();
    vp.global_scale = 1.f;
    vp.cols = E;
    vp.rows = H;

    cudaMemcpy(d_emb.p, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hidden.p, hidden.data(), hidden.size() * 2,
               cudaMemcpyHostToDevice);
    const cudaError_t err = q4::RunExpPleInject(
        nullptr, st, kp, vp, d_nk.as<uint8_t>(), d_nq.as<uint8_t>(),
        d_nc.as<uint8_t>(), d_conv.as<uint8_t>(), nullptr, d_emb.as<float>(),
        HEADS, HDIM, 1e-6f, d_hidden.as<__half>());
    REQUIRE(err == cudaSuccess);
    std::vector<__half> got(n);
    cudaMemcpy(got.data(), d_hidden.p, n * 2, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i)
        REQUIRE(std::isfinite(__half2float(got[static_cast<size_t>(i)])));
    q4::ExpPleStateFree(st);
}

TEST_CASE("v4 PLE state alloc sizes its scratch from the member's gather width",
          "[qwen-v4-kernels]")
{
    // The scratch must hold one token's gathered row. A width taken from the
    // sibling (2560) would over-allocate here and under-allocate for a wider
    // member; both are silent until the kernel writes past the buffer.
    q4::ExpPleState small;
    REQUIRE(q4::ExpPleStateAlloc(small, 8, 4, F::kPleConvStateLen,
                                 F::kPleEmbedDim) == cudaSuccess);
    q4::ExpPleStateFree(small);

    q4::ExpPleState wide;
    REQUIRE(q4::ExpPleStateAlloc(wide, 8, 4, F::kPleConvStateLen, 2560) ==
            cudaSuccess);
    q4::ExpPleStateFree(wide);

    // An impossible width is refused rather than silently clamped.
    q4::ExpPleState none;
    REQUIRE(q4::ExpPleStateAlloc(none, 8, 4, F::kPleConvStateLen, 0) !=
            cudaSuccess);
}

TEST_CASE("v4 arena plan does not overlap at the member's gather width",
          "[qwen-v4-kernels]")
{
    // The decode-time carve uses the same plan the loader's reserve uses, so
    // this pins the layout at the real vocab and the real gather width.
    const auto p = q4::PlanExpPleArena(2688, F::kPleEmbedDim, F::kVocab);
    REQUIRE(p.ple_embed_floats == 2048);
    REQUIRE(p.logits_offset >= 2688LL * 2048);
    REQUIRE(p.logits_offset >= static_cast<int64_t>(F::kVocab));
    REQUIRE(p.total_floats == p.logits_offset + 2LL * 2688 * F::kVocab);

    // The window the member ships, not the one its config declares: sizing the
    // arena for 1048576 tokens would not fit the card.
    const auto big = q4::PlanExpPleArena(q4::kMaxContext, F::kPleEmbedDim,
                                         F::kVocab);
    REQUIRE(q4::kMaxContext == 262144);
    REQUIRE(big.total_floats > p.total_floats);
}

TEST_CASE("v4 passport geometry is internally consistent", "[qwen-v4-kernels]")
{
    // Passport arithmetic that a decoder bug would otherwise hide: the GDN
    // repeat factor, the QSA head grouping, the indexer block count and the
    // PLE row space are all derived, and all four feed kernels.
    REQUIRE(F::kLinearNumValueHeads / F::kLinearNumKeyHeads ==
            F::kLinearKvRepeat);
    REQUIRE(F::kHeadDim * F::kRotaryDim == F::kHeadDim * 64);
    REQUIRE(F::kIndexerBudget / F::kIndexerCompress == F::kIndexerBlockTopk);
    REQUIRE(F::kPleHeads * F::kPleHeadDim == F::kPleEmbedDim);
    REQUIRE(F::kPlePaddedRows / F::kPleSplitParts == F::kPleRowsPerShard);
    REQUIRE(F::kHcCount * F::kHidden == F::kHcHidden);
    REQUIRE(F::kLayers / F::kFullAttnInterval == 10);
}

// ── The residual-plane accumulate contract, at a length that reaches the
//    vectorized body ─────────────────────────────────────────────────────────
//
// `dequant_shared_nvfp4(acc=true)` folds a residual plane into a table that
// already holds the base plane. The only existing coverage for this kernel used
// ONE 16-element block, which is shorter than a thread's 32-element chunk, so it
// ran the scalar tail only. The vectorized body — the one the real 256x8192 hc
// tables take — was never exercised, and a defect there is invisible to every
// fixture test while poisoning the whole decode. This case drives four full
// chunks, so both bodies are compared against the same reference.
TEST_CASE("dequant_shared_nvfp4 accumulates the residual plane over the "
          "vectorized body", "[qwen-v4-kernels][nvfp4][residual]")
{
    const int64_t n = 128;   // four 32-element chunks: the fast path, not the tail
    std::vector<float> res_src(n);
    for (int64_t i = 0; i < n; ++i)
        res_src[i] = 0.125f * static_cast<float>(static_cast<int>(i % 5) - 2);
    std::vector<float> base_src(n);
    for (int64_t i = 0; i < n; ++i)
        base_src[i] = 1.0f + 0.25f * static_cast<float>(i % 7);

    auto to_raw = [](const std::vector<float> &v) {
        std::vector<uint8_t> raw(v.size() * sizeof(float));
        std::memcpy(raw.data(), v.data(), raw.size());
        return raw;
    };
    const auto raw_base = to_raw(base_src);
    const auto raw_res = to_raw(res_src);
    std::vector<uint8_t> p_base, s_base, p_res, s_res;
    float gs_base = 0.f, gs_res = 0.f;
    REQUIRE(lsxcommon::gpu::quantize_tensor_gpu(
        raw_base.data(), n, "F32", nullptr, {}, {}, p_base, s_base, gs_base));
    REQUIRE(lsxcommon::gpu::quantize_tensor_gpu(
        raw_res.data(), n, "F32", nullptr, {}, {}, p_res, s_res, gs_res));

    struct Buf {
        uint8_t *p = nullptr, *s = nullptr;
        explicit Buf(const std::vector<uint8_t> &packed,
                     const std::vector<uint8_t> &scales)
        {
            REQUIRE(cudaMalloc(&p, packed.size()) == cudaSuccess);
            REQUIRE(cudaMalloc(&s, scales.size()) == cudaSuccess);
            cudaMemcpy(p, packed.data(), packed.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(s, scales.data(), scales.size(), cudaMemcpyHostToDevice);
        }
        ~Buf() { cudaFree(p); cudaFree(s); }
    };
    Buf base(p_base, s_base), res(p_res, s_res);

    auto dequant = [&](const Buf &b, float gs, __half *dst, bool acc) {
        return lsxcommon::gpu::dequant_shared_nvfp4(
            nullptr, b.p, static_cast<int64_t>(p_base.size()), b.s,
            static_cast<int64_t>(s_base.size()), gs, dst, n, acc);
    };

    __half *d_base = nullptr, *d_sum = nullptr, *d_res = nullptr;
    REQUIRE(cudaMalloc(&d_base, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_sum, n * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_res, n * sizeof(__half)) == cudaSuccess);
    // The reference planes come from the OVERWRITE path (acc=false), which the
    // existing tests already prove; the accumulate path must then agree with
    // base+res computed on the host. Building the reference with acc=true would
    // make the check circular — a wrong-but-consistent mapping would pass.
    REQUIRE(dequant(base, gs_base, d_base, false) == cudaSuccess);
    REQUIRE(dequant(res, gs_res, d_res, false) == cudaSuccess);
    REQUIRE(dequant(base, gs_base, d_sum, false) == cudaSuccess);
    REQUIRE(dequant(res, gs_res, d_sum, true) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<__half> base_h(n), sum_h(n), res_h(n);
    cudaMemcpy(base_h.data(), d_base, n * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(sum_h.data(), d_sum, n * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(res_h.data(), d_res, n * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaFree(d_base); cudaFree(d_sum); cudaFree(d_res);

    // Contract: the accumulated table is exactly the fp16 sum of the two
    // dequantized planes — every element written once, none left stale.
    int mismatches = 0;
    for (int64_t i = 0; i < n; ++i) {
        const __half want = __hadd(base_h[i], res_h[i]);
        INFO("i=" << i << " base=" << __half2float(base_h[i])
                  << " res=" << __half2float(res_h[i])
                  << " sum=" << __half2float(sum_h[i]));
        if (__half_as_ushort(want) != __half_as_ushort(sum_h[i])) ++mismatches;
    }
    CHECK(mismatches == 0);
}

namespace {

template <typename F>
double MinKernelSeriesUs(F &&fn, cudaStream_t stream, void *flush,
                         int iterations = 10)
{
    double best = 1e30;
    for (int series = 0; series < 5; ++series) {
        cudaEvent_t start = nullptr, stop = nullptr;
        REQUIRE(cudaEventCreate(&start) == cudaSuccess);
        REQUIRE(cudaEventCreate(&stop) == cudaSuccess);
        double total_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            REQUIRE(cudaMemsetAsync(flush, 0, 128ull << 20, stream) ==
                    cudaSuccess);
            REQUIRE(cudaEventRecord(start, stream) == cudaSuccess);
            fn();
            REQUIRE(cudaEventRecord(stop, stream) == cudaSuccess);
            REQUIRE(cudaEventSynchronize(stop) == cudaSuccess);
            float ms = 0.f;
            REQUIRE(cudaEventElapsedTime(&ms, start, stop) == cudaSuccess);
            total_ms += ms;
        }
        best = std::min(best, total_ms * 1000.0 / iterations);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    return best;
}

struct HcCacheGuard {
    q4::ExpHcDequantCache w;
    ~HcCacheGuard() { w.Free(); }
};

struct PleStateGuard {
    q4::ExpPleState st;
    ~PleStateGuard() { q4::ExpPleStateFree(st); }
};

} // namespace

TEST_CASE("v4 expert cache sizing can use the measured post-cache floor",
          "[qwen-v4-kernels][perf]")
{
    q4::Qwen4ExpTopology top;
    top.hidden_size = F::kHidden;
    top.num_layers = F::kLayers;
    top.num_attention_heads = F::kHeads;
    top.num_key_value_heads = F::kKVHeads;
    top.head_dim = F::kHeadDim;
    top.partial_rotary_factor = F::kPartialRotaryFactor;
    top.linear_num_key_heads = F::kLinearNumKeyHeads;
    top.linear_num_value_heads = F::kLinearNumValueHeads;
    top.linear_key_head_dim = F::kLinearKeyHeadDim;
    top.linear_value_head_dim = F::kLinearValueHeadDim;
    top.num_experts_per_tok = F::kTopK;
    top.moe_intermediate_size = F::kMoeIntermediate;
    top.shared_expert_intermediate_size = F::kSharedIntermediate;
    top.vocab_size = F::kVocab;
    top.ple_embed_dim = F::kPleEmbedDim;
    top.hc_count = F::kHcCount;
    top.layer_types.assign(F::kLayers, "linear_attention");
    for (int l = F::kFullAttnInterval - 1; l < F::kLayers;
         l += F::kFullAttnInterval)
        top.layer_types[static_cast<size_t>(l)] = "full_attention";

    constexpr std::size_t kFree = 27503ull << 20;
    constexpr std::size_t kPerExpert = 1728ull << 10;
    constexpr int kTotal = 10240;
    constexpr int kSizingSeq = 2112;
    // Preserve the historical default (this is also the sibling's value).
    REQUIRE(q4::SizeExpertCacheSlots(kFree, kPerExpert, kTotal, kSizingSeq,
                                     100, 0, &top) < kTotal);
    // Qwen4's measured floor leaves enough room for every expert.
    REQUIRE(q4::SizeExpertCacheSlots(kFree, kPerExpert, kTotal, kSizingSeq,
                                     100, 0, &top, 3584ull << 20) == kTotal);
}

TEST_CASE("v4 cached HC fast path is bit-exact and faster at real geometry",
          "[qwen-v4-kernels][perf]")
{
    constexpr int H = F::kHidden;
    constexpr int hc = F::kHcCount;
    constexpr int lr = F::kHcLowrank;
    constexpr int n = H * hc;

    HcCacheGuard cache;
    REQUIRE(cudaMalloc(&cache.w.down,
                       static_cast<size_t>(lr) * n * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&cache.w.up,
                       static_cast<size_t>(n) * lr * sizeof(__half)) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&cache.w.inject,
                       static_cast<size_t>(hc) * n * sizeof(__half)) ==
            cudaSuccess);
    cache.w.down_elems = static_cast<int64_t>(lr) * n;
    cache.w.up_elems = static_cast<int64_t>(n) * lr;
    cache.w.inject_elems = static_cast<int64_t>(hc) * n;
    std::vector<__half> w(static_cast<size_t>(lr) * n);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = __float2half(0.01f * std::sin(static_cast<float>(i) * 0.001f));
    REQUIRE(cudaMemcpy(cache.w.down, w.data(), w.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = __float2half(0.01f * std::cos(static_cast<float>(i) * 0.001f));
    REQUIRE(cudaMemcpy(cache.w.up, w.data(), w.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<__half> inj_w(static_cast<size_t>(hc) * n);
    for (size_t i = 0; i < inj_w.size(); ++i)
        inj_w[i] =
            __float2half(0.01f * std::sin(static_cast<float>(i) * 0.002f));
    REQUIRE(cudaMemcpy(cache.w.inject, inj_w.data(),
                       inj_w.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    std::vector<__half> x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        x[static_cast<size_t>(i)] =
            __float2half(0.1f * std::sin(static_cast<float>(i) * 0.01f));
    CudaBuf d_x(x.size() * sizeof(__half));
    REQUIRE(cudaMemcpy(d_x.p, x.data(), x.size() * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    CudaBuf d_mixed_l(H * sizeof(float)), d_inj_l(hc * sizeof(float)),
        d_mixed_h_l(H * sizeof(__half));
    CudaBuf d_mixed_f(H * sizeof(float)), d_inj_f(hc * sizeof(float)),
        d_mixed_h_f(H * sizeof(__half));

    const auto run_legacy = [&] {
        return q4::RunExpHcGatedResidualCached(
            nullptr, d_x.as<__half>(), cache.w, nullptr, 1, H, hc, lr,
            d_mixed_l.as<float>(), d_inj_l.as<float>(),
            d_mixed_h_l.as<__half>());
    };
    const auto run_fast = [&] {
        return q4::RunExpHcGatedResidualCachedFast(
            nullptr, d_x.as<__half>(), cache.w, nullptr, 1, H, hc, lr,
            d_mixed_f.as<float>(), d_inj_f.as<float>(),
            d_mixed_h_f.as<__half>());
    };
    REQUIRE(run_legacy() == cudaSuccess);
    REQUIRE(run_fast() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> mixed_l(H), mixed_f(H), inj_l(hc), inj_f(hc);
    std::vector<__half> mixed_h_l(H), mixed_h_f(H);
    REQUIRE(cudaMemcpy(mixed_l.data(), d_mixed_l.p, H * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(mixed_f.data(), d_mixed_f.p, H * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(inj_l.data(), d_inj_l.p, hc * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(inj_f.data(), d_inj_f.p, hc * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(mixed_h_l.data(), d_mixed_h_l.p, H * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(mixed_h_f.data(), d_mixed_h_f.p, H * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(std::memcmp(mixed_l.data(), mixed_f.data(), H * sizeof(float)) ==
            0);
    REQUIRE(std::memcmp(inj_l.data(), inj_f.data(), hc * sizeof(float)) == 0);
    REQUIRE(std::memcmp(mixed_h_l.data(), mixed_h_f.data(),
                        H * sizeof(__half)) == 0);

    CudaBuf flush(128ull << 20);
    const double legacy_us =
        MinKernelSeriesUs([&] { REQUIRE(run_legacy() == cudaSuccess); },
                          nullptr, flush.p);
    const double fast_us =
        MinKernelSeriesUs([&] { REQUIRE(run_fast() == cudaSuccess); }, nullptr,
                          flush.p);
    INFO("cached HC legacy=" << legacy_us << " us fast=" << fast_us << " us");
    REQUIRE(fast_us < legacy_us * 0.75);

    const auto run_split = [&] {
        return q4::RunExpHcGatedResidualCachedSplit(
            nullptr, d_x.as<__half>(), cache.w, nullptr, 1, H, hc, lr,
            d_mixed_f.as<float>(), d_inj_f.as<float>(),
            d_mixed_h_f.as<__half>());
    };
    REQUIRE(run_split() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> split_mixed_1(H), split_inj_1(hc);
    REQUIRE(cudaMemcpy(split_mixed_1.data(), d_mixed_f.p, H * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(split_inj_1.data(), d_inj_f.p, hc * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(run_split() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> split_mixed_2(H), split_inj_2(hc);
    REQUIRE(cudaMemcpy(split_mixed_2.data(), d_mixed_f.p, H * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(split_inj_2.data(), d_inj_f.p, hc * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(std::memcmp(split_mixed_1.data(), split_mixed_2.data(),
                        H * sizeof(float)) == 0);
    REQUIRE(std::memcmp(split_inj_1.data(), split_inj_2.data(),
                        hc * sizeof(float)) == 0);
    const double split_us =
        MinKernelSeriesUs([&] { REQUIRE(run_split() == cudaSuccess); },
                          nullptr, flush.p);
    INFO("cached HC split=" << split_us << " us");
    REQUIRE(split_us < fast_us * 0.85);
}

TEST_CASE("v4 PLE inject fast path is bit-exact and faster at real geometry",
          "[qwen-v4-kernels][perf]")
{
    constexpr int H = F::kHidden;
    constexpr int hc = F::kHcCount;
    constexpr int E = F::kPleEmbedDim;
    constexpr int n = H * hc;

    PleStateGuard legacy, fast, f32;
    REQUIRE(q4::ExpPleStateAlloc(legacy.st, H, hc, F::kPleConvStateLen, E) ==
            cudaSuccess);
    REQUIRE(q4::ExpPleStateAlloc(fast.st, H, hc, F::kPleConvStateLen, E) ==
            cudaSuccess);
    REQUIRE(q4::ExpPleStateAlloc(f32.st, H, hc, F::kPleConvStateLen, E) ==
            cudaSuccess);

    const int key_packed = n * E / 2;
    const int key_scales = n * E / 16;
    const int val_packed = H * E / 2;
    const int val_scales = H * E / 16;
    CudaBuf key_p(key_packed), key_s(key_scales), val_p(val_packed),
        val_s(val_scales), key_rp(key_packed), key_rs(key_scales),
        val_rp(val_packed), val_rs(val_scales);
    // Non-uniform data: every nibble and several safe E4M3 scale exponents.
    // Uniform buffers made the earlier FP32-vs-exact check trivially pass.
    const auto packed_bytes = [](size_t count, int seed) {
        std::vector<uint8_t> v(count);
        for (size_t i = 0; i < count; ++i)
            v[i] = static_cast<uint8_t>((i * 37u + seed * 11u) & 0xFFu);
        return v;
    };
    const auto scale_bytes = [](size_t count, int seed) {
        static constexpr uint8_t kScales[8] = {0x18, 0x20, 0x28, 0x30,
                                               0x38, 0x40, 0x48, 0x50};
        std::vector<uint8_t> v(count);
        for (size_t i = 0; i < count; ++i)
            v[i] = kScales[(i * 5u + seed) & 7u];
        return v;
    };
    const auto upload = [](CudaBuf &dst, const std::vector<uint8_t> &src) {
        REQUIRE(cudaMemcpy(dst.p, src.data(), src.size(),
                           cudaMemcpyHostToDevice) == cudaSuccess);
    };
    upload(key_p, packed_bytes(key_packed, 1));
    upload(key_s, scale_bytes(key_scales, 2));
    upload(val_p, packed_bytes(val_packed, 3));
    upload(val_s, scale_bytes(val_scales, 4));
    upload(key_rp, packed_bytes(key_packed, 5));
    upload(key_rs, scale_bytes(key_scales, 6));
    upload(val_rp, packed_bytes(val_packed, 7));
    upload(val_rs, scale_bytes(val_scales, 8));

    lsxcommon::lsx_nvfp4::LsxNvfp4Weight key{}, value{}, key_res{}, val_res{};
    key.d_packed = key_p.as<uint8_t>();
    key.d_scales = key_s.as<uint8_t>();
    key.global_scale = 0.5f;
    key.rows = n;
    key.cols = E;
    value.d_packed = val_p.as<uint8_t>();
    value.d_scales = val_s.as<uint8_t>();
    value.global_scale = 0.5f;
    value.rows = H;
    value.cols = E;
    key_res.d_packed = key_rp.as<uint8_t>();
    key_res.d_scales = key_rs.as<uint8_t>();
    key_res.global_scale = 0.25f;
    key_res.rows = n;
    key_res.cols = E;
    val_res.d_packed = val_rp.as<uint8_t>();
    val_res.d_scales = val_rs.as<uint8_t>();
    val_res.global_scale = 0.25f;
    val_res.rows = H;
    val_res.cols = E;

    CudaBuf norm_key(n * 2), norm_query(n * 2), norm_conv(n * 2),
        conv_w(n * F::kPleConvKernel * 2);
    std::vector<uint8_t> norm_bytes(static_cast<size_t>(n) * 2);
    for (int i = 0; i < n; ++i) {
        const float w = 0.001f * static_cast<float>((i * 7) % 11);
        uint32_t bits;
        std::memcpy(&bits, &w, sizeof(bits));
        const uint16_t bf = static_cast<uint16_t>(bits >> 16);
        norm_bytes[static_cast<size_t>(i) * 2] = static_cast<uint8_t>(bf);
        norm_bytes[static_cast<size_t>(i) * 2 + 1] =
            static_cast<uint8_t>(bf >> 8);
    }
    REQUIRE(cudaMemcpy(norm_key.p, norm_bytes.data(), norm_bytes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(norm_query.p, norm_bytes.data(), norm_bytes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(norm_conv.p, norm_bytes.data(), norm_bytes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<uint8_t> conv_bytes(static_cast<size_t>(n) *
                                    F::kPleConvKernel * 2);
    for (int i = 0; i < n * F::kPleConvKernel; ++i) {
        const float w = 0.01f * static_cast<float>((i * 3) % 7 - 3);
        uint32_t bits;
        std::memcpy(&bits, &w, sizeof(bits));
        const uint16_t bf = static_cast<uint16_t>(bits >> 16);
        conv_bytes[static_cast<size_t>(i) * 2] = static_cast<uint8_t>(bf);
        conv_bytes[static_cast<size_t>(i) * 2 + 1] =
            static_cast<uint8_t>(bf >> 8);
    }
    REQUIRE(cudaMemcpy(conv_w.p, conv_bytes.data(), conv_bytes.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<float> emb(static_cast<size_t>(E));
    for (int i = 0; i < E; ++i)
        emb[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.01f);
    CudaBuf d_emb(emb.size() * sizeof(float));
    REQUIRE(cudaMemcpy(d_emb.p, emb.data(), emb.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<__half> hidden(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        hidden[static_cast<size_t>(i)] =
            __float2half(0.1f * std::sin(static_cast<float>(i) * 0.01f));
    CudaBuf d_hidden_l(hidden.size() * sizeof(__half)),
        d_hidden_f(hidden.size() * sizeof(__half)),
        d_hidden_f32(hidden.size() * sizeof(__half));

    const auto reset = [&](q4::ExpPleState &st, CudaBuf &d_hidden) {
        REQUIRE(cudaMemcpy(d_hidden.p, hidden.data(),
                           hidden.size() * sizeof(__half),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemset(st.d_window, 0,
                           static_cast<size_t>(st.state_len) * n *
                               sizeof(float)) == cudaSuccess);
        REQUIRE(cudaMemset(st.d_ctx, 0,
                           static_cast<size_t>(st.state_len) *
                               sizeof(int32_t)) == cudaSuccess);
    };
    const auto run_legacy = [&] {
        return q4::RunExpPleInject(
            nullptr, legacy.st, key, value, norm_key.as<uint8_t>(),
            norm_query.as<uint8_t>(), norm_conv.as<uint8_t>(),
            conv_w.as<uint8_t>(), nullptr, d_emb.as<float>(), F::kPleHeads,
            F::kPleHeadDim, 1e-6f, d_hidden_l.as<__half>(), &key_res,
            &val_res);
    };
    const auto run_fast = [&] {
        return q4::RunExpPleInjectFast(
            nullptr, fast.st, key, value, norm_key.as<uint8_t>(),
            norm_query.as<uint8_t>(), norm_conv.as<uint8_t>(),
            conv_w.as<uint8_t>(), nullptr, d_emb.as<float>(), F::kPleHeads,
            F::kPleHeadDim, 1e-6f, d_hidden_f.as<__half>(), &key_res,
            &val_res);
    };
    const auto run_f32 = [&] {
        return q4::RunExpPleInjectF32(
            nullptr, f32.st, key, value, norm_key.as<uint8_t>(),
            norm_query.as<uint8_t>(), norm_conv.as<uint8_t>(),
            conv_w.as<uint8_t>(), nullptr, d_emb.as<float>(), F::kPleHeads,
            F::kPleHeadDim, 1e-6f, d_hidden_f32.as<__half>(), &key_res,
            &val_res);
    };

    reset(legacy.st, d_hidden_l);
    REQUIRE(run_legacy() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    reset(fast.st, d_hidden_f);
    REQUIRE(run_fast() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__half> got_l(n), got_f(n);
    REQUIRE(cudaMemcpy(got_l.data(), d_hidden_l.p, n * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(got_f.data(), d_hidden_f.p, n * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(std::memcmp(got_l.data(), got_f.data(), n * sizeof(__half)) == 0);
    std::vector<float> win_l(static_cast<size_t>(F::kPleConvStateLen) * n),
        win_f(static_cast<size_t>(F::kPleConvStateLen) * n);
    REQUIRE(cudaMemcpy(win_l.data(), legacy.st.d_window,
                       win_l.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(win_f.data(), fast.st.d_window,
                       win_f.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(std::memcmp(win_l.data(), win_f.data(),
                        win_l.size() * sizeof(float)) == 0);

    CudaBuf flush(128ull << 20);
    const double legacy_us = MinKernelSeriesUs(
        [&] {
            reset(legacy.st, d_hidden_l);
            REQUIRE(run_legacy() == cudaSuccess);
        },
        nullptr, flush.p);
    const double fast_us = MinKernelSeriesUs(
        [&] {
            reset(fast.st, d_hidden_f);
            REQUIRE(run_fast() == cudaSuccess);
        },
        nullptr, flush.p);
    INFO("PLE legacy=" << legacy_us << " us fast=" << fast_us << " us");
    REQUIRE(fast_us < legacy_us * 0.50);

    // F32 projection path: deterministic and faster still. It is a tolerance
    // class, so it is not required to match the double-accumulated reference.
    reset(f32.st, d_hidden_f32);
    REQUIRE(run_f32() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__half> f32_hidden_1(n);
    REQUIRE(cudaMemcpy(f32_hidden_1.data(), d_hidden_f32.p,
                       n * sizeof(__half), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    std::vector<float> f32_win_1(static_cast<size_t>(F::kPleConvStateLen) * n);
    REQUIRE(cudaMemcpy(f32_win_1.data(), f32.st.d_window,
                       f32_win_1.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    reset(f32.st, d_hidden_f32);
    REQUIRE(run_f32() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__half> f32_hidden_2(n);
    REQUIRE(cudaMemcpy(f32_hidden_2.data(), d_hidden_f32.p,
                       n * sizeof(__half), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    std::vector<float> f32_win_2(static_cast<size_t>(F::kPleConvStateLen) * n);
    REQUIRE(cudaMemcpy(f32_win_2.data(), f32.st.d_window,
                       f32_win_2.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(std::memcmp(f32_hidden_1.data(), f32_hidden_2.data(),
                        n * sizeof(__half)) == 0);
    REQUIRE(std::memcmp(f32_win_1.data(), f32_win_2.data(),
                        f32_win_1.size() * sizeof(float)) == 0);

    // The tolerance-class path must stay close to the bit-exact projection, not
    // merely be self-consistent. Compare against the exact fast path's final
    // hidden state and rolling window.
    double se = 0.0, sr = 0.0;
    float max_abs = 0.f;
    for (int i = 0; i < n; ++i) {
        const float a = __half2float(got_f[static_cast<size_t>(i)]);
        const float b = __half2float(f32_hidden_1[static_cast<size_t>(i)]);
        const double d = static_cast<double>(a) - b;
        se += d * d;
        sr += static_cast<double>(a) * a;
        max_abs = std::max(max_abs, std::fabs(a - b));
    }
    const double rel_l2 = std::sqrt(se / std::max(sr, 1e-30));
    INFO("PLE f32-vs-exact rel_l2=" << rel_l2 << " max_abs=" << max_abs);
    REQUIRE(rel_l2 < 1e-3);
    REQUIRE(max_abs < 6.25e-2f);
    const double f32_us = MinKernelSeriesUs(
        [&] {
            reset(f32.st, d_hidden_f32);
            REQUIRE(run_f32() == cudaSuccess);
        },
        nullptr, flush.p);
    INFO("PLE f32=" << f32_us << " us");
    REQUIRE(f32_us < fast_us * 0.90);
}
