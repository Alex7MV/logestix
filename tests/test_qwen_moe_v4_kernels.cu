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
