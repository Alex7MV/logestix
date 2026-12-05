#pragma once

// ── Router top-k SELECTION, one dispatcher, two backends ────────────────────
//
// The contract is deliberately narrow. Each family's router does more than select
// — gemma applies softmax, renormalisation and a per-expert scale; alice takes
// the un-biased raw score and normalises by the selected sum — and none of that
// moves here. Moving it would cross the test_model_independence_guard boundary
// and change three families' numerics at once, so this unit takes scores and
// returns indices, and the caller keeps its weight rule.
//
// ── The frozen contract (both family kernels already document it) ───────────
//
//   Selection:       repeated max-extraction, descending by score; on an exact
//                    tie the LOWEST expert index wins.
//   Emission order:  descending by score, ties by ASCENDING index.
//
//   alice_moe_kernels.cu / router_topk_kernel:
//     "Greater value wins; ties keep the smaller index (matches the legacy
//      single-thread first-max scan)."
//   gemma_moe_inference.cu / gemma_router_softmax_topk_kernel:
//     "Thread-0 scan keeps the legacy lower-index tie-break (strictly-greater
//      compare keeps the first/lowest index on exact ties)."
//
// The ORDER matters for bits, not for tidiness: the MoE combine sums the selected
// experts' contributions in k-order, so the same set in a different order is a
// different floating-point result. A set-comparing test cannot see that, which is
// why tests/test_router_topk_dispatch.cu compares sequences.
//
// ── Why the legacy kernel is a backend at all ──────────────────────────────
//
// It is the ORACLE. A later backend is accepted only by comparing against this
// one, sequence for sequence, on inputs that inject exact ties. Without the
// oracle the comparison would be against itself.
//
// `sm_86` / `sm_87` take this arm by contract: the CUDA 13.5 support matrix
// forbids the deterministic top-k below CC 9.0, so a device the tree claims to
// support must never be handed a path that faults. `TopKBackendEligible`
// (lsxcommon/topk_backend.h) is the authority; a caller passes its answer here.
//
// ── The comparison rule, mirrored rather than improved ────────────────────
//
// `sval[a] > sval[b]`, then equality — exactly the family kernels' test. This
// means -0.0 and 0.0 are a tie (lower index wins) and NaN never wins a
// comparison. Packing (score, index) into one sortable 64-bit key would give
// tie-breaking "for free" and silently change both of those; that is precisely
// the kind of invisible numeric edit the bit-exact gate exists to prevent.

#include <cuda_runtime.h>

#include <cstdint>

#include "lsxcommon/topk_backend.h"

namespace lsxcommon {

// Pure selection. `d_scores` is `[num_segments][n]` fp32 device memory (row-major,
// no padding); `d_idx` receives `[num_segments][k]`, each row descending by score
// with ties by ascending index. No weights are computed.
//
// `k <= n`, `n > 0`, `num_segments > 0` and non-null pointers are preconditions; a
// violation returns cudaErrorInvalidValue without launching, so a caller cannot
// silently read past a segment. The stream may be the legacy default stream.
// Deliberately NOT inherited from the batched-copy facade: `cudaMemcpyBatchAsync`
// rejects a null stream (measured), a kernel launch does not.
cudaError_t RunRouterTopKSelection(cudaStream_t stream, const float *d_scores,
                                   int num_segments, int n, int k,
                                   int32_t *d_idx, TopKBackend backend);

// ── CanonicalizeTopK: the K-element emission order, defined by us ──────────
//
// A selected expert: its score (already descending) and its source index. Plain
// old data so it crosses the host/device boundary as a flat array.
struct TopKPair {
    float score;
    int32_t index;
};

// Reorders `d_pairs[0..k)` within tie groups only — descending by score, ties by
// ASCENDING index — leaving every value untouched. This is what turns "a backend
// emitted the right set in some order" into "the MoE combine sees the same k-order
// it sees today".
//
// `k <= 16`; each violation (null list, k < 0 or k > 16) returns
// cudaErrorInvalidValue without launching. A null stream is the default stream. `k == 0` is a legal no-op. Implemented
// by a single-lane insertion sort whose determinism needs no argument — see
// src/lsx_topk_canonicalize.cuh for the comparison rule and why it is mirrored
// from the family kernels rather than invented.
cudaError_t CanonicalizeTopK(cudaStream_t stream, TopKPair *d_pairs, int k);

} // namespace lsxcommon
