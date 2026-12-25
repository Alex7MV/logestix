// GLM-5.4 host routed-expert FFN, bit-exact with the scalar (kOff) device
// route. The device path is:
//   w1/w3 GEMV (KP-sliced, two accumulator chains, global scale after the
//   slice sum) -> f16 -> SwiGLU with CUDA expf and an overflow-proof alpha
//   prescale -> f16 -> w2 GEMV -> f16 -> ascending-k f32 weighted sum.
// This file reproduces those operations and their order on the host so the
// 80-core AVX-512 pool can compute the same bytes without PCIe traffic.
#include "lsxcommon/glm_moe_loop_inference.h"

#include "lsxcommon/cpu_moe.h"
#include "lsxcommon/cpu_thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace lsxcommon::glm_moe_loop {
namespace {

using cpu::moe::ExpertView;
using cpu::moe::MulNoContract;
using cpu::moe::Proj;
using cpu::moe::RoundF16;

inline float Mul(float a, float b)
{
    return MulNoContract(a, b);
}

float SiluFromTable(const float *table, float g)
{
    return table[cpu::moe::HalfBitsFromFloat(g)];
}

}  // namespace

bool GlmLoopHostRoutedFfn(
    cpu::ThreadPool &pool, const ExpertView *views, const float *coeffs, int K,
    int H, int I, const __half *x, const float *silu_table,
    GlmLoopHostScratch &scratch, float *out,
    const std::atomic<bool> *abort)
{
    if (views == nullptr || coeffs == nullptr || x == nullptr ||
        silu_table == nullptr || out == nullptr || K <= 0 || K > 16 ||
        H <= 0 || I <= 0)
        return false;
    for (int k = 0; k < K; ++k)
        if (!views[k].Valid()) return false;
    const int kp_up = cpu::moe::BatchGemvKp(H, I);
    const int kp_down = cpu::moe::BatchGemvKp(I, H);
    scratch.xf.resize(static_cast<std::size_t>(H));
    scratch.sw.resize(static_cast<std::size_t>(K) * I);
    scratch.mid.resize(static_cast<std::size_t>(K) * I);
    scratch.alpha.resize(static_cast<std::size_t>(K));
    scratch.inv_alpha.resize(static_cast<std::size_t>(K));

    std::atomic<bool> failed{false};
    bool ok = pool.Run(0, H, abort, [&](std::int64_t i) {
        scratch.xf[static_cast<std::size_t>(i)] =
            __half2float(x[static_cast<std::size_t>(i)]);
    });
    if (!ok) return false;

    // gate/up GEMVs + the f16 boundaries + SwiGLU (f32).
    ok = pool.Run(0, static_cast<std::int64_t>(K) * I, abort,
                  [&](std::int64_t idx) {
        const int k = static_cast<int>(idx / I);
        const int r = static_cast<int>(idx - static_cast<std::int64_t>(k) * I);
        float g = 0.0f;
        float u = 0.0f;
        if (!cpu::moe::RowDotLsxGemv(views[k].gate, scratch.xf.data(), H, r,
                                      kp_up, &g) ||
            !cpu::moe::RowDotLsxGemv(views[k].up, scratch.xf.data(), H, r,
                                     kp_up, &u)) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        const float gf = RoundF16(g);
        const float uf = RoundF16(u);
        scratch.sw[static_cast<std::size_t>(idx)] =
            Mul(SiluFromTable(silu_table, gf), uf);
    });
    if (!ok || failed.load(std::memory_order_relaxed)) return false;

    // Overflow-proof alpha prescale, exactly as SwigluAlphaKernel computes it.
    for (int k = 0; k < K; ++k) {
        float mx = 0.0f;
        const float *sw = scratch.sw.data() + static_cast<std::size_t>(k) * I;
        for (int r = 0; r < I; ++r) mx = std::fmax(mx, std::fabs(sw[r]));
        int e = 0;
        if (mx > 16384.0f) {
            float t = 16384.0f;
            while (t < mx && e < 60) {
                t *= 2.0f;
                ++e;
            }
        }
        scratch.alpha[static_cast<std::size_t>(k)] = std::ldexp(1.0f, e);
        scratch.inv_alpha[static_cast<std::size_t>(k)] = std::ldexp(1.0f, -e);
    }

    ok = pool.Run(0, static_cast<std::int64_t>(K) * I, abort,
                  [&](std::int64_t idx) {
        const int k = static_cast<int>(idx / I);
        scratch.mid[static_cast<std::size_t>(idx)] = RoundF16(Mul(
            scratch.sw[static_cast<std::size_t>(idx)],
            scratch.inv_alpha[static_cast<std::size_t>(k)]));
    });
    if (!ok) return false;

    // Down GEMV -> f16 -> ascending-k f32 weighted sum.
    ok = pool.Run(0, H, abort, [&](std::int64_t h) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            float d = 0.0f;
            if (!cpu::moe::RowDotLsxGemv(
                    views[k].down,
                    scratch.mid.data() + static_cast<std::size_t>(k) * I, I,
                    static_cast<int>(h), kp_down, &d)) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            const float dh = RoundF16(d);
            acc += Mul(Mul(coeffs[k],
                           scratch.alpha[static_cast<std::size_t>(k)]),
                       dh);
        }
        out[static_cast<std::size_t>(h)] = acc;
    });
    return ok && !failed.load(std::memory_order_relaxed);
}

}  // namespace lsxcommon::glm_moe_loop