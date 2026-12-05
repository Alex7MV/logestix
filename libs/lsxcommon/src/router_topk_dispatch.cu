// RunRouterTopKSelection — the legacy arm as the oracle.
//
// NO BEHAVIOUR CHANGE. The kernel below is alice_moe_kernels.cu's
// `router_topk_kernel` lifted into a shared unit with its arithmetic and its tie
// test unchanged, because this task's entire product is an oracle that a later
// backend can be compared against. Rewriting it "more cleanly" would destroy the
// only property it has: it is the implementation that shipped.
//
// The one adaptation: alice's kernel reads its selection scores from shared
// memory it fills from `sel[]`; here the segment's scores arrive already
// contiguous, so the fill reads the segment row instead. Nothing else moved — the
// same `>` compare, the same `== && sidx smaller` tie test, the same -INFINITY
// masking, the same per-round tree reduction.
#include "lsxcommon/router_topk_dispatch.h"

#include "lsx_topk_canonicalize.cuh"

#include <math_constants.h>

namespace lsxcommon {
namespace {

constexpr int kBlock = 256;

// One block per segment. Repeated max-extraction, descending; an exact tie keeps
// the smaller index (matches the legacy single-thread first-max scan).
//
// `ssel` is the remaining-score scratch: a winner is invalidated with -INFINITY
// so the next round cannot reselect it. Scores are only ever compared, never
// summed, so this stage introduces no floating-point drift of its own.
__global__ void router_topk_legacy_kernel(const float *__restrict__ scores,
                                          int n, int k,
                                          int32_t *__restrict__ out_idx)
{
    extern __shared__ float smem[];
    float *ssel = smem;                                      // [n]
    float *sval = smem + n;                                  // [blockDim.x]
    int *sidx = reinterpret_cast<int *>(sval + blockDim.x);  // [blockDim.x]

    const int seg = blockIdx.x;
    const float *row = scores + static_cast<size_t>(seg) * n;
    for (int e = threadIdx.x; e < n; e += blockDim.x) ssel[e] = row[e];
    __syncthreads();

    for (int ki = 0; ki < k; ++ki) {
        // Each thread's local max over its strided slice, then a tree reduction.
        // The strided form is what lets n exceed blockDim.x, which the single-
        // thread scan this replaces could not do.
        float lmax = -CUDART_INF_F;
        int lidx = -1;
        for (int e = threadIdx.x; e < n; e += blockDim.x)
            if (ssel[e] > lmax) { lmax = ssel[e]; lidx = e; }
        sval[threadIdx.x] = lmax;
        sidx[threadIdx.x] = lidx;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                // Greater value wins; ties keep the smaller index (matches the
                // legacy single-thread first-max scan).
                if (sval[threadIdx.x + s] > sval[threadIdx.x] ||
                    (sval[threadIdx.x + s] == sval[threadIdx.x] &&
                     sidx[threadIdx.x + s] < sidx[threadIdx.x])) {
                    sval[threadIdx.x] = sval[threadIdx.x + s];
                    sidx[threadIdx.x] = sidx[threadIdx.x + s];
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const int best = sidx[0];
            out_idx[static_cast<size_t>(seg) * k + ki] = best;
            if (best >= 0) ssel[best] = -CUDART_INF_F; // exclude from later rounds
        }
        __syncthreads();
    }
}

} // namespace

cudaError_t RunRouterTopKSelection(cudaStream_t stream, const float *d_scores,
                                   int num_segments, int n, int k,
                                   int32_t *d_idx, TopKBackend backend)
{
    // Preconditions, so a caller cannot read past a segment or write past its
    // output row. Named rather than left to the kernel to fault.
    //
    // A null `stream` is the legacy default stream and is LEGAL here: these are
    // kernel launches. The batched-COPY facade is the one place that rejects a
    // null stream (`cudaMemcpyBatchAsync` does, measured), and inheriting that
    // restriction here would refuse callers for a rule that does not apply.
    if (d_scores == nullptr || d_idx == nullptr)
        return cudaErrorInvalidValue;
    if (num_segments <= 0 || n <= 0 || k <= 0 || k > n)
        return cudaErrorInvalidValue;

    switch (backend) {
    case TopKBackend::kLegacyKernel:
        break;
    case TopKBackend::kCubBatched:
        // The CUB arm does not exist yet on this toolkit: measured 2026-12-05,
        // CCCL 3.5.0 implements only (not_guaranteed, unspecified, unsorted), so
        // there is no environment that gives this tree its tie-break contract.
        // `TopKBackendEligible` therefore answers kLegacyKernel even on sm_120,
        // and a caller that asks for the CUB arm here is asking for a capability
        // the toolchain cannot provide — a programming error, not a device
        // limitation.
        return cudaErrorNotSupported;
    default:
        return cudaErrorInvalidValue;
    }

    const size_t smem = static_cast<size_t>(n) * sizeof(float) +
                        static_cast<size_t>(kBlock) * (sizeof(float) +
                                                      sizeof(int));
    router_topk_legacy_kernel<<<static_cast<unsigned>(num_segments), kBlock,
                                smem, stream>>>(
        d_scores, n, k, d_idx);
    return cudaGetLastError();
}

// ── CanonicalizeTopK ────────────────────────────────────────────────────────
//
// One block, one lane: a K <= 16 insertion sort with no cross-thread ordering to
// reason about. The other 31 lanes of the block exist only so the launch shape is
// the conventional warp; they return immediately.
__global__ void canonicalize_topk_kernel(TopKPair *__restrict__ pairs, int k)
{
    if (threadIdx.x != 0) return;
    // K <= 16, so a register array covers the whole list and the global round trip
    // happens once on the way in and once on the way out.
    TopKPair local[topk_detail::kMaxCanonicalizeK];
    for (int i = 0; i < topk_detail::kMaxCanonicalizeK; ++i)
        local[i] = (i < k) ? pairs[i] : TopKPair{};
    topk_detail::CanonicalizeSerial(local, k);
    for (int i = 0; i < topk_detail::kMaxCanonicalizeK; ++i) {
        if (i >= k) break;
        pairs[i] = local[i];
    }
}

cudaError_t CanonicalizeTopK(cudaStream_t stream, TopKPair *d_pairs, int k)
{
    // A null stream is the legacy default stream: legal for a launch.
    if (d_pairs == nullptr) return cudaErrorInvalidValue;
    if (k < 0 || k > topk_detail::kMaxCanonicalizeK) return cudaErrorInvalidValue;
    if (k <= 1) return cudaSuccess; // nothing can be out of order
    canonicalize_topk_kernel<<<1, 32, 0, stream>>>(d_pairs, k);
    return cudaGetLastError();
}

} // namespace lsxcommon
