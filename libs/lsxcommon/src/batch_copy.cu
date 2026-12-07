// RunBatchCopy — the single call site of the batched-copy family.
//
// Why this is a .cu and the validator is a .cpp: the call below is the thing the
// compiler proves (arity against the shipped declaration), and it is device-facing
// in the sense that it needs the runtime headers' full surface. The arithmetic
// that decides WHETHER to call it is host-only and lives in batch_copy.cpp, so it
// can be tested with no device.
#include "lsxcommon/batch_copy.h"

#include <cstddef>
#include <vector>

namespace lsxcommon {

#if CUDART_VERSION >= 13010
namespace {

// The facade's vocabulary -> the CUDA enumeration, ONLY where the latter
// exists. `ValidateBatch` has already rejected kAny and kInvalid by the time a
// caller reaches the batched arm, so the two live cases are the ones below; the
// Invalid fallback keeps the switch total without asking the type to be
// something it is not.
constexpr cudaMemcpySrcAccessOrder ToCudaOrder(BatchCopyOrder o)
{
    switch (o) {
    case BatchCopyOrder::kStream: return cudaMemcpySrcAccessOrderStream;
    case BatchCopyOrder::kDuringApiCall:
        return cudaMemcpySrcAccessOrderDuringApiCall;
    case BatchCopyOrder::kAny: return cudaMemcpySrcAccessOrderAny;
    case BatchCopyOrder::kInvalid: break;
    }
    return cudaMemcpySrcAccessOrderInvalid;
}

} // namespace
#endif

cudaError_t RunBatchCopy(cudaStream_t stream, const BatchCopyOp *ops, size_t n,
                         BatchCopyOrder order, bool in_capture)
{
    // Preconditions first, in BOTH arms. The fallback loop below is equally
    // forbidden from carrying a dependent batch: it would happen to work in
    // issue order today and break the day the copies are split across engines.
    if (!ValidateBatch(ops, n, order, in_capture).empty())
        return cudaErrorInvalidValue;

    // Measured (P6): the API rejects the legacy NULL stream, and a caller who
    // passes it would get cudaErrorInvalidValue from the call with no clue why.
    if (stream == nullptr) return cudaErrorInvalidValue;

    if (n == 0) return cudaSuccess;

#if CUDART_VERSION >= 13010
    // ── the batched call ────────────────────────────────────────────────────
    //
    // MEASURED 2026-12-05 across 13.1, 13.2, 13.3 and 13.5: the runtime
    // declaration is EIGHT parameters in every one of them and has no `failIdx`:
    //     (dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream)
    // `failIdx` exists in the DRIVER API only, and its history is the opposite of
    // what the docs corpus says: `PFN_cuMemcpyBatchAsync_v12080` carries it (9
    // parameters) and `_v13000` does not (8). So a 9-argument call has not
    // compiled since 13.0 — do not add one.
    //
    // The floor is 13010 because that is the oldest toolkit whose headers are
    // MEASURED to declare the symbol. Anything older (the Orin's 12.6) takes the
    // loop below, which moves the same bytes.
    //
    // `numAttrs == 1` with `attrsIdxs[0] == 0` applies one attribute set to
    // every copy, which is the only shape a call site in this tree needs (one
    // access order per batch, no per-copy location hints yet). Keeping the
    // grouping here rather than at each caller is what makes "all ops share one
    // attribute set" a single statement instead of a convention.
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = ToCudaOrder(order);
    // flags = cudaMemcpyFlagDefault: the overlap-with-compute hint is a platform
    // decision this facade does not take on the caller's behalf. Tegra is where
    // SM-vs-copy-engine matters; a caller that wants it can ask for a dedicated
    // entry point later, with a measurement to justify it.
    size_t attrs_idxs[1] = {0};

    // The API takes the parallel-array form, so the caller's op list is
    // transposed into three arrays. Every call site in this tree is six ops (one
    // expert slot's blocks), so a fixed inline buffer keeps the hot path
    // allocation-free; the vector is the fallback for a larger batch, never a
    // limit that silently truncates.
    constexpr size_t kInlineOps = 16;
    void *inline_dsts[kInlineOps];
    const void *inline_srcs[kInlineOps];
    size_t inline_sizes[kInlineOps];
    std::vector<void *> heap_dsts;
    std::vector<const void *> heap_srcs;
    std::vector<size_t> heap_sizes;
    void **dsts = inline_dsts;
    const void **srcs = inline_srcs;
    size_t *sizes = inline_sizes;
    if (n > kInlineOps) {
        heap_dsts.resize(n);
        heap_srcs.resize(n);
        heap_sizes.resize(n);
        dsts = heap_dsts.data();
        srcs = heap_srcs.data();
        sizes = heap_sizes.data();
    }
    for (size_t i = 0; i < n; ++i) {
        dsts[i] = ops[i].dst;
        srcs[i] = ops[i].src;
        sizes[i] = ops[i].bytes;
    }

    return cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, attrs_idxs, 1,
                                stream);
#else
    // ── below 13.5: the same byte ranges, one call at a time ────────────────
    //
    // No attributes to honour (there is no batched call to carry them), so the
    // access-order argument is only a precondition here: `Stream` and
    // `DuringApiCall` both degrade to a stream-ordered cudaMemcpyAsync, which is
    // what each of them means for a single copy. Nothing about the destination
    // bytes differs between arms — that is the byte-identity test's claim.
    (void)order;
    for (size_t i = 0; i < n; ++i) {
        if (ops[i].bytes == 0) continue;
        const cudaError_t e = cudaMemcpyAsync(ops[i].dst, ops[i].src,
                                              ops[i].bytes,
                                              cudaMemcpyDefault, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
#endif
}

} // namespace lsxcommon
