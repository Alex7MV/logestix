#pragma once

// ── Batched 1-D copies, behind a facade that owns the fallback ──────────────
//
// CUDA 13.5 gives `cudaMemcpyBatchAsync`: N independent 1-D copies in one call,
// with access-order and location attributes. The tree's expert/slot staging is
// exactly that shape — `UploadGemmaExpertIntoSlot` issues six stream-ordered
// `cudaMemcpyAsync` into disjoint regions of one slot — so the call vanishes and
// the setup is paid once instead of six times.
//
// This header is the ONLY place that call may appear, for a reason stronger than
// tidiness: the declaration has changed shape across releases, and the measured
// 13.5.37 runtime form is NOT the one the documentation corpus describes (see
// below). A call site outside the facade is a call site the next toolkit bump can
// mis-bind.
//
// ── What the API does NOT give, stated so nobody builds on it ──────────────
//
// `srcLocHint` / `dstLocHint` are documented as **ignored unless the pointers are
// managed memory or memory allocated outside CUDA**. For this tree that means:
//   * Arrow / mmap'd expert pages  -> outside CUDA -> the hints are meaningful;
//   * `cudaMallocHost` pinned staging -> a CUDA allocation -> hints are IGNORED.
// So NUMA steering is a benefit on the mmap path only. A design that expects it
// to help pinned staging is wrong, and this comment is where that is recorded.
//
// ── The documented UB, which the facade rejects instead of tolerating ──────
//
//   "The batch as a whole executes in stream order, but copies within a batch
//    are not guaranteed to execute in any specific order. Specifying dependent
//    copies within a batch will result in undefined behavior."
//
// A dependent copy is one whose source overlaps another copy's destination.
// `ValidateBatch` refuses that at batch-construction time and names the pair,
// because at run time the symptom is corrupted bytes far from the cause.
//
// ── MEASURED 2026-12-05 on CUDA 13.5.37 (driver 620.73.04) ─────────────────
//
// 1. The RUNTIME declaration is still EIGHT parameters, with no `failIdx`:
//        cudaMemcpyBatchAsync(dsts, srcs, sizes, count,
//                             attrs, attrsIdxs, numAttrs, stream)
//    `failIdx` exists only in the DRIVER API (`cuMemcpyBatchAsync`, 9
//    parameters). The corpus claimed 13.5 inserted `failIdx` into the runtime
//    call; the shipped header does not. Pinned by probe P4 and by
//    tests/test_cuda_toolkit_guard.cu, whose 8-argument call IS the assertion.
// 2. `stream` must NOT be the legacy NULL stream: every call with `nullptr`
//    returns cudaErrorInvalidValue, including `count == 0`. So `count == 0` is
//    not an availability probe; a real batch on a real stream is.
// 3. Inside a capture region `DuringApiCall` is REJECTED
//    (cudaErrorInvalidValue) while `Stream` and `Any` are accepted. `Any` stays
//    forbidden here for its own reason (unpinned read, see below), so `Stream`
//    is the only order this facade permits under capture.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>   // std::uint8_t: the facade's BatchCopyOrder enum (line 86)
#include <string>

namespace lsxcommon {

// One 1-D copy: `bytes` from `src` to `dst`. Same layout as the API's parallel
// arrays, kept as a struct so a caller builds a list rather than three arrays
// that must stay index-aligned by hand.
struct BatchCopyOp {
    void *dst = nullptr;
    const void *src = nullptr;
    size_t bytes = 0;
};

// ── The facade's OWN access-order vocabulary, not CUDA's ───────────────────
//
// This header is included by TUs that build at the toolkit FLOOR (12.6), where
// `cudaMemcpySrcAccessOrder` does not exist: the type arrived with the batched
// copy family (measured 2026-12-07 — absent from the 12.6 headers, present from
// 12.8 in the driver API and 13.1 in the runtime). Naming it in the interface
// therefore does not "require 13.1 for the batched path", it breaks every 12.6
// build that includes the header at all — which is what happened: the guarded
// body was already correct while `libs/lsxcommon/src/batch_copy.cpp` (plain host
// code, compiled unconditionally) went red on the Orin.
//
// So the vocabulary lives here and the CUDA enumeration appears ONLY inside the
// `#if CUDART_VERSION >= kFirstBatchedCopyRuntime` arm of batch_copy.cu, which is
// the same split `topk_backend.h` makes for the CUB arm: compilability gated by
// the version, dispatch decided over data we own.
//
// The values are the four the API documents, named for their meaning:
enum class BatchCopyOrder : std::uint8_t {
    kStream,        // the source stays valid in stream order (the r3 path)
    kDuringApiCall, // the source is fully read before the call returns
    kAny,           // forbidden: permits an unpinned read after return
    kInvalid,       // never legal
};

// "" when the batch may be issued; otherwise a message naming the offending op
// indices and the rule they broke.
//
// Pure: no CUDA call, no allocation beyond the returned string's own. That is
// what lets the whole rule matrix be a host unit test on a machine with no
// device (tests/test_batch_copy_rules.cpp).
//
// Rules, each with the fact that produced it:
//   * src/src, dst/dst and src-of-one/dst-of-another ranges must not overlap
//     across ops — within-batch order is unspecified (quoted above).
//   * `cudaMemcpySrcAccessOrderAny` is rejected always: the driver may read the
//     source after the call returns, and the C++ spelling documents that the
//     choice "can change across CUDA releases" — an unpinned read, which the
//     bit-exact (r3) path does not take.
//   * `DuringApiCall` is rejected inside a capture region: capture records
//     rather than executes, so "the source was read while this call ran" has no
//     meaning at replay (measured: the API returns cudaErrorInvalidValue).
//   * `Stream` is always legal, including under capture (the only order that is).
//   * `Invalid` is never legal.
//   * A null pointer with `bytes > 0` is rejected, naming the op index.
std::string ValidateBatch(const BatchCopyOp *ops, size_t n,
                          BatchCopyOrder order, bool in_capture);

// Issues the batch on `stream`. Validates first, in EVERY arm — the arithmetic
// fallback is as forbidden from carrying dependent copies as the batched call is.
//
// Above CUDART_VERSION 13050 this is one `cudaMemcpyBatchAsync` with a single
// shared attribute set (`numAttrs == 1`), which is the shape every call site in
// the tree has; below it, a loop of `cudaMemcpyAsync` with the same byte ranges
// and the same stream. Both arms move the same bytes, which is what
// tests/test_batch_copy.cu asserts byte-for-byte.
//
// `stream` must not be NULL (the API rejects the legacy default stream); this
// returns cudaErrorInvalidValue for it rather than letting the call do so.
//
// On a precondition failure nothing is issued and the error is
// cudaErrorInvalidValue — the message from ValidateBatch is not returned through
// the error channel, so a caller who needs it calls ValidateBatch itself (the
// tests do, and so does the staging path in debug).
cudaError_t RunBatchCopy(cudaStream_t stream, const BatchCopyOp *ops, size_t n,
                         BatchCopyOrder order, bool in_capture = false);

} // namespace lsxcommon
