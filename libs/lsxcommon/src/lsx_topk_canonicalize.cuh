#pragma once

// ── CanonicalizeTopK — make the K-element emission order OUR property ──────
//
// THE PROBLEM THIS SOLVES, in the design's own terms. A device-wide top-k selects
// the right SET under a `prefer_smaller_index` tie-break but does not promise an
// ORDER among equal values — and the mode that would (`stable_sorted` in the CUB
// environment) is unimplemented in CCCL 3.5.0 (measured 2026-12-05). The set is
// invisible in a set-comparing test and completely visible in the bits of the MoE
// combine, which sums the selected experts' contributions IN K-ORDER. So the
// order is restored in software, after the backend returns, by a K-element sort
// keyed on `(score descending, index ascending)`.
//
// What it is NOT: a repair for a wrong SET. If a backend selects a different set
// at a tie, no reordering can fix it — that is why the tests compare index
// SEQUENCES against the legacy oracle, and why the CUB arm is gated off on a
// toolkit whose only implemented mode picks a different set.
//
// ── The comparison, mirrored from the family kernels ──────────────────────
//
// `a.score > b.score`, else `a.score == b.score && a.index < b.index` — exactly
// alice's `router_topk_kernel` test and gemma's strictly-greater scan. That means:
//   * -0.0 and 0.0 are a TIE (lower index wins), and the sign of zero survives
//     because nothing is added, negated or reinterpreted bitwise;
//   * NaN compares false against everything, so it never leads a finite value.
// Packing (score, index) into one sortable 64-bit key would give the tie-break
// "for free" and silently change both behaviours; the bit-exact gate exists to
// prevent exactly that kind of invisible numeric edit (design §C).
//
// ── Why serial, and why K <= 16 ───────────────────────────────────────────
//
// K is the router's top-k: 2–16 across every family in this tree, and the family
// scratch arrays are sized 16. Sixteen elements is at most 120 comparisons, which
// one lane does in a few hundred nanoseconds — below the measurement noise floor
// of a decode step. A single-lane insertion sort is also the only formulation
// whose determinism needs no argument: there is no reduction order, no atomics,
// no data-dependent lane scheduling, and the compare sequence depends only on K.
// The measured cost is printed by tests/test_router_topk_dispatch.cu.
//
// A larger K is REFUSED, not truncated: silently dropping the tail would be a
// wrong answer that no set-comparison would catch.

#include <cuda_runtime.h>

#include <cstdint>

#include "lsxcommon/router_topk_dispatch.h" // TopKPair

namespace lsxcommon {
namespace topk_detail {

// The maximum K this unit canonicalizes: the family scratch bound and the
// router top-k bound, whichever is smaller. Not a performance ceiling.
inline constexpr int kMaxCanonicalizeK = 16;

// "a must precede b": higher score first, then the lower index.
//
// `>` then `==`, never a bit-pattern total order — see the header comment for why
// -0.0/0.0 must stay a TIE. NaN is the one case that needs a rule rather than a
// consequence: it compares false against everything, so a bare `>`/`==` comparator
// is not a strict weak ordering and an insertion sort leaves a NaN wherever it
// started (measured: an emitted NaN stayed at position 0 ahead of 2.0).
//
// The rule chosen here is the legacy scan's own behaviour, made explicit rather
// than left implicit: a NaN never wins over a finite value, so finite scores lead
// and NaN sorts last; among NaNs, the lower index leads. That is a strict weak
// ordering (so the sort is well-defined), and it changes nothing about what the
// legacy kernel selects, because the legacy kernel never selects a NaN while a
// finite score is available.
__device__ __forceinline__ bool PairBefore(const TopKPair &a, const TopKPair &b)
{
    const bool a_nan = !(a.score == a.score);
    const bool b_nan = !(b.score == b.score);
    if (a_nan != b_nan) return b_nan;      // finite precedes NaN
    if (a_nan) return a.index < b.index;   // NaN vs NaN: by index
    if (a.score > b.score) return true;
    if (a.score == b.score) return a.index < b.index;
    return false;
}

// Insertion sort over a register array, K <= 16.
//
// `count` may be smaller than the array bound; the loop bounds are the constant
// kMaxCanonicalizeK with a runtime guard so the array stays in registers.
__device__ __forceinline__ void CanonicalizeSerial(TopKPair *p, int k)
{
    if (k <= 1) return;
    // Insertion sort: for each element, walk left while it must precede its
    // left neighbour. The predicate is strict (`PairBefore`), so equal (score,
    // index) pairs never swap and the sort is stable in the only sense that
    // matters here — the result is a function of the input multiset alone.
    for (int i = 1; i < kMaxCanonicalizeK; ++i) {
        if (i >= k) break;
        const TopKPair cur = p[i];
        int j = i - 1;
        for (; j >= 0; --j) {
            if (!PairBefore(cur, p[j])) break;
            p[j + 1] = p[j];
        }
        p[j + 1] = cur;
    }
}

} // namespace topk_detail
} // namespace lsxcommon
