// cpu_moe_expert.cpp — one routed expert's FFN, host side.
//
// The whole point of this layer is that the arithmetic happens where the bytes
// already are, so the structure is: phase A reads the expert's up (and gate)
// plane once and produces the activation; phase B reads the down plane once and
// accumulates the coefficient-weighted result. Each phase is one flat
// row-parallel dispatch over a fixed slice, and a row is owned by one thread, so
// the result is bit-identical for any pool size.
//
// The four f16 boundaries are the device's, in the device's order
// (swiglu_f16_kernel / moe_weighted_sum_kernel in
// gigachat_moe_inference_pipeline.cu). Skipping any one of them moves logits far
// more than the parity bound allows, so they are applied here even where the
// intermediate has no other consumer.
#include "lsxcommon/cpu_moe.h"

#include "lsxcommon/cpu_thread_pool.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lsxcommon {
namespace cpu {
namespace moe {

bool ExpertScratch::Resize(const MoeShape &shape, int max_k)
{
    if (shape.inter <= 0 || max_k <= 0) return false;
    const std::size_t want =
        static_cast<std::size_t>(max_k) * static_cast<std::size_t>(shape.inter);
    if (mid.size() < want) mid.resize(want);
    return true;
}

void ExpertFfn(ThreadPool &pool, const ExpertView &e, const MoeShape &shape,
               const float *x, float coeff, int k, ExpertScratch &scratch,
               float *y, const std::atomic<bool> *abort)
{
    if (!e.Valid() || x == nullptr || y == nullptr) return;
    if (shape.in <= 0 || shape.inter <= 0 || shape.out <= 0) return;
    if (!scratch.Resize(shape, k + 1)) return;
    if (k < 0) return;

    float *mid = scratch.mid.data() + static_cast<std::size_t>(k) *
                                          static_cast<std::size_t>(shape.inter);

    // ── phase A: up (and gate) → activation → f16 ─────────────────────────
    // One dispatch of `inter` rows. Each row is a full reduction over `in`, so
    // a row is the natural unit of ownership: it keeps phase A a single flat
    // parallel-for with no cross-row communication.
    const bool gated = shape.act == Activation::kSiluGated;
    const bool ok_a = pool.Run(0, shape.inter, abort, [&](std::int64_t i) {
        const int row = static_cast<int>(i);
        float u = 0.0f;
        if (!RowDot(e.up, x, shape.in, row, &u)) return;
        float acc = 0.0f;
        if (gated) {
            float g = 0.0f;
            if (!RowDot(e.gate, x, shape.in, row, &g)) return;
            // Boundary 1 and 2: the device's GEMV writes __half for gate and up.
            acc = SwigluLimitElement(RoundF16(g), RoundF16(u), shape.swiglu_limit);
        } else {
            acc = Relu2(RoundF16(u));
        }
        // Boundary 3: swiglu_f16_kernel stores __half.
        mid[row] = RoundF16(acc);
    });
    if (!ok_a) return;   // aborted: publish nothing

    // ── phase B: down → f16 → accumulate ──────────────────────────────────
    // Row-owned over the OUTPUT width, so the `+=` needs no atomics: each h is
    // touched by exactly one iteration.
    pool.Run(0, shape.out, abort, [&](std::int64_t i) {
        const int h = static_cast<int>(i);
        float d = 0.0f;
        if (!RowDot(e.down, mid, shape.inter, h, &d)) return;
        // Boundary 4: the device GEMV writes __half, then the weighted sum
        // accumulates in f32 over ascending k.
        y[h] += coeff * RoundF16(d);
    });
}

} // namespace moe
} // namespace cpu
} // namespace lsxcommon
