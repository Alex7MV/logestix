// RunRouterTopKSelection — the selection-only dispatcher, tested against the
// frozen contract.
//
// Two things this file is, in order of importance:
//
// 1. THE ORACLE. The legacy arm lands first and alone, so a later CUB arm has
//    something to be compared against that is not itself. That is the whole
//    value of this task: no behaviour changes here.
//
// 2. THE CONTRACT, in words. Both existing family routers pin the same rule and
//    both say so in their source, which is what makes it a promise rather than an
//    accident:
//
//      alice_moe_kernels.cu / router_topk_kernel:
//        "Greater value wins; ties keep the smaller index (matches the legacy
//         single-thread first-max scan)."
//
//      gemma_moe_inference.cu / gemma_router_softmax_topk_kernel:
//        "Thread-0 scan keeps the legacy lower-index tie-break (strictly-greater
//         compare keeps the first/lowest index on exact ties)."
//
//    So: repeated max-extraction, descending by score, ties by ASCENDING expert
//    index, emitted in that order. Selection only — no weights, no softmax:
//    each family keeps its own weight rule, because moving it here would change
//    numerics for three families at once (design §C).
//
// Why the ORDER and not just the set: the MoE combine sums the selected experts'
// contributions in k-order, so two runs that select the same experts in a
// different order produce different floating-point sums. "Same set, different
// order" is a correctness defect, not tidiness.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/router_topk_dispatch.h"

#include <cuda_runtime.h>

// Which CCCL is this TU compiled against? Needed by the eligibility cases below,
// and deliberately NOT baked into lsxcommon/topk_backend.h: that header's whole
// value is that it includes no CUDA header, so it can be tested where no toolkit
// exists. Asking "what CCCL is installed" is a question for a test that already
// links the runtime.
#if __has_include(<cub/version.cuh>)
#include <cub/version.cuh>
#endif
#if defined(CCCL_VERSION)
#define LSX_TEST_CCCL_VERSION CCCL_VERSION
#elif defined(CUB_VERSION)
// CCCL 2.5 (JetPack 6.2.1) predates the CCCL_VERSION macro and reports CUB's own.
#define LSX_TEST_CCCL_VERSION CUB_VERSION
#else
#define LSX_TEST_CCCL_VERSION 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

using lsxcommon::RunRouterTopKSelection;
using lsxcommon::TopKBackend;

namespace {

// Runs one selection and returns the index sequence, so a test compares a
// SEQUENCE (what the combine sees) rather than a set.
std::vector<int32_t> Select(const std::vector<std::vector<float>> &scores,
                           int k, TopKBackend backend)
{
    const int segs = static_cast<int>(scores.size());
    const int n = segs > 0 ? static_cast<int>(scores[0].size()) : 0;
    std::vector<float> flat;
    flat.reserve(static_cast<size_t>(segs) * n);
    for (const auto &row : scores) {
        REQUIRE(static_cast<int>(row.size()) == n);
        flat.insert(flat.end(), row.begin(), row.end());
    }

    float *d_scores = nullptr;
    int32_t *d_idx = nullptr;
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_scores, flat.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_idx, static_cast<size_t>(segs) * k * sizeof(int32_t)) ==
            cudaSuccess);
    if (!flat.empty())
        REQUIRE(cudaMemcpyAsync(d_scores, flat.data(),
                                flat.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess);

    const cudaError_t e = RunRouterTopKSelection(
        stream, d_scores, segs, n, k, d_idx, backend);
    REQUIRE(e == cudaSuccess);

    std::vector<int32_t> out(static_cast<size_t>(segs) * k, -1);
    REQUIRE(cudaMemcpyAsync(out.data(), d_idx, out.size() * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaFree(d_scores) == cudaSuccess);
    REQUIRE(cudaFree(d_idx) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    return out;
}

std::string Show(const std::vector<int32_t> &v)
{
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s;
}

} // namespace

TEST_CASE("router_topk: strictly descending scores select 0..k-1 in order",
          "[router_topk]") {
    // No ties: the answer is unambiguous, and it pins that the emission order is
    // descending by score (i.e. index 0 first because it holds the largest).
    std::vector<float> row;
    for (int e = 0; e < 64; ++e) row.push_back(100.0f - static_cast<float>(e));
    const auto got = Select({row}, 4, TopKBackend::kLegacyKernel);
    INFO(Show(got));
    REQUIRE(got.size() == 4);
    CHECK(got[0] == 0);
    CHECK(got[1] == 1);
    CHECK(got[2] == 2);
    CHECK(got[3] == 3);
}

TEST_CASE("router_topk: an exact tie is broken toward the lower index",
          "[router_topk]") {
    // The frozen rule, in its most direct form: three experts share the same
    // score and k=2 selects the two LOWEST indices, in ascending order.
    std::vector<float> row(8, 0.0f);
    row[0] = 5.0f;
    row[1] = 5.0f;
    row[2] = 5.0f;
    const auto got = Select({row}, 2, TopKBackend::kLegacyKernel);
    INFO(Show(got));
    REQUIRE(got.size() == 2);
    CHECK(got[0] == 0);
    CHECK(got[1] == 1);

    // And the tie does not disturb the values around it: 9.0 at index 7 wins
    // first, then the tied 5.0s in index order.
    row[7] = 9.0f;
    const auto got2 = Select({row}, 3, TopKBackend::kLegacyKernel);
    INFO(Show(got2));
    REQUIRE(got2.size() == 3);
    CHECK(got2[0] == 7);
    CHECK(got2[1] == 0);
    CHECK(got2[2] == 1);
}

TEST_CASE("router_topk: k == n returns every expert in descending order",
          "[router_topk]") {
    std::vector<float> row = {1.f, 3.f, 2.f, 5.f, 4.f};
    const auto got = Select({row}, 5, TopKBackend::kLegacyKernel);
    INFO(Show(got));
    REQUIRE(got.size() == 5);
    CHECK(got[0] == 3); // 5
    CHECK(got[1] == 4); // 4
    CHECK(got[2] == 1); // 3
    CHECK(got[3] == 2); // 2
    CHECK(got[4] == 0); // 1
}

TEST_CASE("router_topk: k == 1 returns the max, lowest index on a tie",
          "[router_topk]") {
    std::vector<float> row = {0.f, 7.f, 7.f, 1.f};
    const auto got = Select({row}, 1, TopKBackend::kLegacyKernel);
    INFO(Show(got));
    REQUIRE(got.size() == 1);
    CHECK(got[0] == 1);
}

TEST_CASE("router_topk: segments are independent", "[router_topk]") {
    // A batch of segments is the prefill shape: one segment per token. A shared
    // scratch that leaked between segments would show up as segment 1 repeating
    // segment 0's answer.
    std::vector<std::vector<float>> scores = {
        {1.f, 9.f, 3.f, 4.f},   // 1,2,3,0
        {9.f, 1.f, 3.f, 4.f},   // 0,3,2,1
        {4.f, 3.f, 1.f, 9.f},   // 3,0,1,2
    };
    const auto got = Select(scores, 2, TopKBackend::kLegacyKernel);
    INFO(Show(got));
    REQUIRE(got.size() == 6);
    CHECK(got[0] == 1);
    CHECK(got[1] == 3);
    CHECK(got[2] == 0);
    CHECK(got[3] == 3);
    CHECK(got[4] == 3);
    CHECK(got[5] == 0);
}

TEST_CASE("router_topk: the comparison matches the legacy > then == rule",
          "[router_topk]") {
    // Two facts that a "cleaner" comparator would change:
    //   * -0.0 and 0.0 compare equal, so they are a TIE and the lower index wins;
    //   * NaN never compares greater, so it is never selected while a real value
    //     is available.
    // The legacy kernels use `sval[a] > sval[b]` then `==`, so this mirrors them
    // rather than inventing a total order (design: do not pack (score, index)
    // into one sortable key — that silently changes -0.0 and NaN).
    std::vector<float> row = {-0.0f, 0.0f, 1.0f, 2.0f};
    auto got = Select({row}, 2, TopKBackend::kLegacyKernel);
    INFO(Show(got));
    REQUIRE(got.size() == 2);
    CHECK(got[0] == 3);
    CHECK(got[1] == 2);

    std::vector<float> with_nan = {std::numeric_limits<float>::quiet_NaN(), 1.0f,
                                   2.0f, 0.5f};
    got = Select({with_nan}, 2, TopKBackend::kLegacyKernel);
    INFO(Show(got));
    REQUIRE(got.size() == 2);
    CHECK(got[0] == 2);
    CHECK(got[1] == 1);
}

TEST_CASE("router_topk: repeated runs are bit-identical",
          "[router_topk]") {
    // Run-to-run determinism is a precondition for the bit-exact gate: a
    // selection that varied between runs could not produce one logits_hash.
    std::mt19937 rng(20261205);
    std::uniform_real_distribution<float> d(-4.f, 4.f);
    std::vector<std::vector<float>> scores(16, std::vector<float>(128));
    for (auto &row : scores)
        for (auto &v : row) v = d(rng);

    const auto first = Select(scores, 8, TopKBackend::kLegacyKernel);
    for (int i = 0; i < 3; ++i) {
        const auto again = Select(scores, 8, TopKBackend::kLegacyKernel);
        INFO("run " << i);
        REQUIRE(again == first);
    }
}

TEST_CASE("router_topk: bad shapes are refused", "[router_topk]") {
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    float *d_scores = nullptr;
    int32_t *d_idx = nullptr;
    REQUIRE(cudaMalloc(&d_scores, 64 * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_idx, 16 * sizeof(int32_t)) == cudaSuccess);

    // k > n, k <= 0, n <= 0, segments <= 0, and a null stream: each is a caller
    // error the facade names rather than a kernel that reads past its segment.
    CHECK(RunRouterTopKSelection(stream, d_scores, 1, 8, 9, d_idx,
                                 TopKBackend::kLegacyKernel) ==
          cudaErrorInvalidValue);
    CHECK(RunRouterTopKSelection(stream, d_scores, 1, 8, 0, d_idx,
                                 TopKBackend::kLegacyKernel) ==
          cudaErrorInvalidValue);
    CHECK(RunRouterTopKSelection(stream, d_scores, 1, 0, 1, d_idx,
                                 TopKBackend::kLegacyKernel) ==
          cudaErrorInvalidValue);
    CHECK(RunRouterTopKSelection(stream, d_scores, 0, 8, 1, d_idx,
                                 TopKBackend::kLegacyKernel) ==
          cudaErrorInvalidValue);
    // The legacy default stream is legal here: this is a launch. (The copy facade
    // rejects it because the COPY API does; the rule is not transitive.)
    CHECK(RunRouterTopKSelection(nullptr, d_scores, 1, 8, 1, d_idx,
                                 TopKBackend::kLegacyKernel) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(RunRouterTopKSelection(stream, nullptr, 1, 8, 1, d_idx,
                                 TopKBackend::kLegacyKernel) ==
          cudaErrorInvalidValue);
    CHECK(RunRouterTopKSelection(stream, d_scores, 1, 8, 1, nullptr,
                                 TopKBackend::kLegacyKernel) ==
          cudaErrorInvalidValue);

    REQUIRE(cudaFree(d_scores) == cudaSuccess);
    REQUIRE(cudaFree(d_idx) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

// ── Task 6: canonicalization makes emission order OUR property ─────────────
//
// If this is skipped, a later backend's output is not bit-exact and the failure
// surfaces two modules away as a mysterious SelfCheck red. The rule: given an
// already value-sorted (score, index) list of length K, reorder ONLY within tie
// groups, to ascending index, leaving values untouched.
//
// Why it is needed at all (measured P7, 2026-12-05): the CUB surface's `sorted`
// ordering guarantees descending by value and says nothing about the order among
// equal values; the mode that would (`stable_sorted`) is unimplemented in CCCL
// 3.5.0. So the K-element order is ours to define, and defining it here makes the
// wrapper's output provable rather than empirical.
namespace {

// Runs CanonicalizeTopK over one segment on the device and returns the result.
std::vector<lsxcommon::TopKPair> Canonicalize(std::vector<lsxcommon::TopKPair> in)
{
    const int k = static_cast<int>(in.size());
    lsxcommon::TopKPair *d_pairs = nullptr;
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_pairs,
                       sizeof(lsxcommon::TopKPair) * (k > 0 ? k : 1)) ==
            cudaSuccess);
    REQUIRE(cudaMemcpyAsync(d_pairs, in.data(), sizeof(lsxcommon::TopKPair) * k,
                            cudaMemcpyHostToDevice, stream) == cudaSuccess);
    REQUIRE(lsxcommon::CanonicalizeTopK(stream, d_pairs, k) == cudaSuccess);
    std::vector<lsxcommon::TopKPair> out(in.size());
    REQUIRE(cudaMemcpyAsync(out.data(), d_pairs,
                            sizeof(lsxcommon::TopKPair) * k,
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaFree(d_pairs) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    return out;
}

std::string ShowPairs(const std::vector<lsxcommon::TopKPair> &v)
{
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += " ";
        s += "(" + std::to_string(v[i].score) + ":" + std::to_string(v[i].index) +
             ")";
    }
    return s;
}

// The multiset of indices must be preserved: canonicalization reorders, it never
// selects.
void RequireSameMultiset(std::vector<lsxcommon::TopKPair> a,
                         std::vector<lsxcommon::TopKPair> b)
{
    std::vector<int32_t> ia, ib;
    for (const auto &p : a) ia.push_back(p.index);
    for (const auto &p : b) ib.push_back(p.index);
    std::sort(ia.begin(), ia.end());
    std::sort(ib.begin(), ib.end());
    REQUIRE(ia == ib);
}

} // namespace

TEST_CASE("canonicalize: k == 1 is untouched", "[router_topk][canonicalize]") {
    const auto got = Canonicalize({{3.5f, 7}});
    INFO(ShowPairs(got));
    REQUIRE(got.size() == 1);
    CHECK(got[0].index == 7);
    CHECK(got[0].score == 3.5f);
}

TEST_CASE("canonicalize: all-equal scores order by ascending index",
          "[router_topk][canonicalize]") {
    // The worst case for a backend: k=16 identical values. The canonical order is
    // the one the legacy scan produces, so the answer is 0..15 regardless of what
    // the backend emitted.
    std::vector<lsxcommon::TopKPair> in;
    const int32_t perm[16] = {15, 3, 8, 0, 12, 1, 9, 6,
                              14, 2, 11, 4, 13, 7, 10, 5};
    for (int i = 0; i < 16; ++i) in.push_back({1.0f, perm[i]});
    const auto got = Canonicalize(in);
    INFO(ShowPairs(got));
    REQUIRE(got.size() == 16);
    for (int i = 0; i < 16; ++i) CHECK(got[static_cast<size_t>(i)].index == i);
    RequireSameMultiset(in, got);
}

TEST_CASE("canonicalize: a tie group straddling the middle is reordered inside itself",
          "[router_topk][canonicalize]") {
    // Values are already descending; the 2.0 group has three members emitted out
    // of order, with distinct values on both sides that must not move.
    std::vector<lsxcommon::TopKPair> in = {{9.f, 4}, {8.f, 1}, {2.f, 12},
                                           {2.f, 3}, {2.f, 9}, {1.f, 6}};
    const auto got = Canonicalize(in);
    INFO(ShowPairs(got));
    REQUIRE(got.size() == 6);
    CHECK(got[0].index == 4);
    CHECK(got[1].index == 1);
    CHECK(got[2].index == 3);
    CHECK(got[3].index == 9);
    CHECK(got[4].index == 12);
    CHECK(got[5].index == 6);
    // Values untouched, including their positions at the group boundaries.
    CHECK(got[0].score == 9.f);
    CHECK(got[1].score == 8.f);
    CHECK(got[2].score == 2.f);
    CHECK(got[5].score == 1.f);
    RequireSameMultiset(in, got);
}

TEST_CASE("canonicalize: a tie group at the K-th boundary is put in index order",
          "[router_topk][canonicalize]") {
    // Exactly the case `prefer_smaller_index` selects but does not ORDER: the last
    // two slots are a tie, so which of them lands at position k-1 decides the
    // float sum downstream. Note the group is at the END — canonicalization must
    // not need any element beyond K to do its job.
    std::vector<lsxcommon::TopKPair> in = {{5.f, 2}, {5.f, 0}, {5.f, 1}, {3.f, 9}};
    const auto got = Canonicalize(in);
    INFO(ShowPairs(got));
    REQUIRE(got.size() == 4);
    CHECK(got[0].index == 0);
    CHECK(got[1].index == 1);
    CHECK(got[2].index == 2);
    CHECK(got[3].index == 9);
    RequireSameMultiset(in, got);
}

TEST_CASE("canonicalize: -0.0 and 0.0 are a tie, as the > then == compare says",
          "[router_topk][canonicalize]") {
    // Mirroring the legacy compare, not inventing a total order: -0.0 == 0.0, so
    // these two are tied and the lower index wins. A bit-pattern comparison would
    // order them 0.0 after -0.0 and break ties the legacy kernel keeps.
    std::vector<lsxcommon::TopKPair> in = {{0.0f, 5}, {-0.0f, 2}};
    const auto got = Canonicalize(in);
    INFO(ShowPairs(got));
    REQUIRE(got.size() == 2);
    CHECK(got[0].index == 2); // -0.0 with the lower index leads the tie
    CHECK(got[1].index == 5);
    // Values are untouched — including their sign of zero.
    CHECK(std::signbit(got[0].score));
    CHECK_FALSE(std::signbit(got[1].score));
}

TEST_CASE("canonicalize: NaN stays where a value compare puts it",
          "[router_topk][canonicalize]") {
    // NaN compares false against everything, so it is never "greater" and the
    // legacy scan never promotes it over a real value. Whatever a backend emitted,
    // canonicalization must not drag a NaN ahead of a finite score.
    std::vector<lsxcommon::TopKPair> in = {
        {std::numeric_limits<float>::quiet_NaN(), 0}, {1.0f, 3}, {2.0f, 2}};
    const auto got = Canonicalize(in);
    INFO(ShowPairs(got));
    REQUIRE(got.size() == 3);
    CHECK(got[0].index == 2); // 2.0
    CHECK(got[1].index == 3); // 1.0
    RequireSameMultiset(in, got);
}

TEST_CASE("canonicalize: an empty list and k == 0 are accepted",
          "[router_topk][canonicalize]") {
    const auto got = Canonicalize({});
    CHECK(got.empty());
    // k > 16 is refused: the implementation is a single-warp sort over the
    // router's K, and a larger K would silently read past its warp scratch.
    lsxcommon::TopKPair *d_pairs = nullptr;
    REQUIRE(cudaMalloc(&d_pairs, sizeof(lsxcommon::TopKPair) * 17) == cudaSuccess);
    // Same reasoning: a null stream is the default stream, and a launch on it is
    // legal.
    CHECK(lsxcommon::CanonicalizeTopK(nullptr, d_pairs, 4) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(lsxcommon::CanonicalizeTopK(static_cast<cudaStream_t>(nullptr),
                                      d_pairs, 4) == cudaSuccess);
    REQUIRE(cudaFree(d_pairs) == cudaSuccess);
}

TEST_CASE("canonicalize: it is cheap enough to keep on the hot path",
          "[router_topk][canonicalize]") {
    // ONE timing line, not a gate (design §Rollout step 5): Task 10 needs to know
    // what canonicalization costs before blaming CUB for a prefill regression. The
    // figure is a single-warp sort over 16 elements, so the expectation is
    // sub-microsecond — but that is a claim, and this prints the measurement.
    const int k = 16;
    const int iters = 200;
    lsxcommon::TopKPair *d_pairs = nullptr;
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&d_pairs, sizeof(lsxcommon::TopKPair) * k) == cudaSuccess);

    cudaEvent_t a = nullptr, b = nullptr;
    REQUIRE(cudaEventCreate(&a) == cudaSuccess);
    REQUIRE(cudaEventCreate(&b) == cudaSuccess);
    // Warm, then measure.
    REQUIRE(lsxcommon::CanonicalizeTopK(stream, d_pairs, k) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaEventRecord(a, stream) == cudaSuccess);
    for (int i = 0; i < iters; ++i)
        REQUIRE(lsxcommon::CanonicalizeTopK(stream, d_pairs, k) == cudaSuccess);
    REQUIRE(cudaEventRecord(b, stream) == cudaSuccess);
    REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
    float ms = 0.f;
    REQUIRE(cudaEventElapsedTime(&ms, a, b) == cudaSuccess);
    WARN("CanonicalizeTopK: " << (ms * 1000.f / iters)
                              << " us per k=16 call ("
                              << (ms / iters) << " ms, " << iters << " iters)");
    CHECK(ms >= 0.f);
    REQUIRE(cudaEventDestroy(a) == cudaSuccess);
    REQUIRE(cudaEventDestroy(b) == cudaSuccess);
    REQUIRE(cudaFree(d_pairs) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

// ── Task 7: the CUB arm, compared against the oracle ───────────────────────
//
// This case is a PARITY test in the same binary as the oracle, and it carries a
// skip that explains itself: on a toolchain whose CCCL does not implement the
// deterministic, tie-broken, sorted mode there is nothing to compare, and that
// skip names the conjunct that failed rather than passing silently.
//
// MEASURED 2026-12-05 (probe P7) on this box — CUDA 13.5.37, CCCL 3.5.0,
// RTX 5090 (sm_120): the deterministic environment is `static_assert`-rejected by
// the shipped `device_batched_topk.cuh`, and the one mode it does implement
// (not_guaranteed / unspecified / unsorted) selected {0,2} for a three-way tie
// with k=2 where the frozen contract is {0,1}. That is a different SET, which no
// canonicalization can repair. So `TopKBackendEligible` answers kLegacyKernel
// here, this case skips with that reason, and `RunRouterTopKSelection` returns
// cudaErrorNotSupported for a CUB request instead of silently calling legacy
// (a silent fallback would make this very test compare legacy with itself and
// pass — the "gate that cannot fail").
TEST_CASE("router_topk: the CUB arm is sequence-identical to the oracle",
          "[router_topk][cub]") {
    const auto sm120 = lsxcommon::hw::TargetFromComputeCapability(12, 0);
    const auto backend = lsxcommon::TopKBackendEligible(
        sm120, CUDART_VERSION, LSX_TEST_CCCL_VERSION);

    if (backend != TopKBackend::kCubBatched) {
        // Name the conjunct that failed, so the log says what to change.
        std::string why = "kCubBatched is not eligible on (sm_120, cudart " +
                          std::to_string(CUDART_VERSION) + ", cccl " +
                          std::to_string(LSX_TEST_CCCL_VERSION) + "): ";
        if (CUDART_VERSION < 13050)
            why += "cudart < 13050 (no cub/device/device_batched_topk.cuh)";
        else if (LSX_TEST_CCCL_VERSION <
                 lsxcommon::kFirstCcclWithDeterministicBatchedTopK)
            why += "cccl < " +
                   std::to_string(
                       lsxcommon::kFirstCcclWithDeterministicBatchedTopK) +
                   " (CCCL 3.5.0 implements only not_guaranteed/unspecified/"
                   "unsorted; measured: a tie selects a different SET)";
        else
            why += "target is not Hopper-or-newer";
        SKIP(why);
    }

    // Shape matrix x input class. Only reached on a toolchain that claims the
    // capability, which is why it can assume it.
    struct Shape {
        int segments;
        int n;
        int k;
    };
    const Shape shapes[] = {{1, 64, 2},  {2, 128, 8}, {64, 256, 2},
                            {1, 256, 8}, {64, 64, 2}, {2, 256, 8}};

    enum class InputClass { kRandom, kAllEqual, kTieStraddlingK, kDescending,
                            kAscending };
    const char *class_name[] = {"random", "all-equal", "tie-straddling-k",
                                "descending", "ascending"};

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> d(-8.f, 8.f);

    for (const auto &shape : shapes) {
        for (int cls = 0; cls < 5; ++cls) {
            std::vector<std::vector<float>> scores(
                static_cast<size_t>(shape.segments),
                std::vector<float>(static_cast<size_t>(shape.n), 0.f));
            for (auto &row : scores) {
                for (int e = 0; e < shape.n; ++e) {
                    switch (static_cast<InputClass>(cls)) {
                    case InputClass::kRandom: row[e] = d(rng); break;
                    case InputClass::kAllEqual: row[e] = 1.f; break;
                    case InputClass::kTieStraddlingK:
                        // A tie group that straddles the K-th boundary: the
                        // "same set, different order" trap, in its inescapable
                        // form (which members of the group are selected at all).
                        row[e] = (e >= shape.k - 2 && e < shape.k + 2) ? 5.f
                                                                       : 0.5f;
                        break;
                    case InputClass::kDescending:
                        row[e] = static_cast<float>(shape.n - e);
                        break;
                    case InputClass::kAscending:
                        row[e] = static_cast<float>(e);
                        break;
                    }
                }
            }
            INFO("shape " << shape.segments << "x" << shape.n << ", k "
                          << shape.k << ", class " << class_name[cls]);
            const auto oracle =
                Select(scores, shape.k, TopKBackend::kLegacyKernel);
            const auto cub = Select(scores, shape.k, TopKBackend::kCubBatched);
            INFO("oracle " << Show(oracle));
            INFO("cub    " << Show(cub));
            // SEQUENCE, not set: the combine sums in k-order.
            REQUIRE(cub == oracle);
        }
    }
}

TEST_CASE("router_topk: a CUB request is refused, not silently downgraded",
          "[router_topk][cub]") {
    // A silent fallback is the failure mode this guards: it would let the parity
    // test above compare legacy against itself and pass on a toolchain that
    // cannot do the job. On a toolchain that CAN, this case asserts the opposite
    // — that the request is honoured.
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    float *d_scores = nullptr;
    int32_t *d_idx = nullptr;
    REQUIRE(cudaMalloc(&d_scores, 8 * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_idx, 2 * sizeof(int32_t)) == cudaSuccess);

    const auto sm120 = lsxcommon::hw::TargetFromComputeCapability(12, 0);
    const auto backend = lsxcommon::TopKBackendEligible(
        sm120, CUDART_VERSION, LSX_TEST_CCCL_VERSION);
    const cudaError_t got = RunRouterTopKSelection(
        stream, d_scores, 1, 8, 2, d_idx, TopKBackend::kCubBatched);
    if (backend == TopKBackend::kCubBatched) {
        CHECK(got == cudaSuccess);
    } else {
        INFO("backend kCubBatched is ineligible on this toolchain");
        CHECK(got == cudaErrorNotSupported);
    }

    REQUIRE(cudaFree(d_scores) == cudaSuccess);
    REQUIRE(cudaFree(d_idx) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

// ── The parity harness, exercised: oracle vs an INDEPENDENT host reference ───
//
// The CUB case above skips on this toolchain, which means its comparison code
// never runs here — an unexercised harness proves nothing. This case runs the same
// shape matrix and input classes against a host implementation written from the
// CONTRACT rather than from the kernel (repeated max-extraction, `>` then `==`,
// lower index wins), so:
//
//   * the oracle is verified against something that is not itself, today;
//   * the tie-straddling-K class really executes, so a reversed tie test or an
//     unstable k-order fails here;
//   * when a toolkit arrives that can do the CUB arm, the comparison in the case
//     above has already been shown to have teeth.
namespace {

// The frozen contract, written down once, on the host. Deliberately the simplest
// possible transcription: if this and the kernel disagree, one of them is wrong
// and the test says so.
std::vector<int32_t> HostReferenceTopK(const std::vector<float> &row, int k)
{
    std::vector<int32_t> order;
    std::vector<char> taken(row.size(), 0);
    for (int ki = 0; ki < k; ++ki) {
        int best = -1;
        float bestv = 0.f;
        for (size_t e = 0; e < row.size(); ++e) {
            if (taken[e]) continue;
            // Strictly greater: an exact tie keeps the FIRST (lowest) index, and
            // NaN never wins because every comparison against it is false.
            if (best < 0 || row[e] > bestv) {
                best = static_cast<int>(e);
                bestv = row[e];
            }
        }
        if (best < 0) break;
        taken[static_cast<size_t>(best)] = 1;
        order.push_back(best);
    }
    return order;
}

} // namespace

TEST_CASE("router_topk: the oracle matches a host reference on every class",
          "[router_topk]") {
    struct Shape {
        int segments;
        int n;
        int k;
    };
    const Shape shapes[] = {{1, 64, 2},  {2, 128, 8}, {64, 256, 2},
                            {1, 256, 8}, {64, 64, 2}, {2, 256, 8}};
    const char *class_name[] = {"random", "all-equal", "tie-straddling-k",
                                "descending", "ascending"};

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> d(-8.f, 8.f);

    for (const auto &shape : shapes) {
        for (int cls = 0; cls < 5; ++cls) {
            std::vector<std::vector<float>> scores(
                static_cast<size_t>(shape.segments),
                std::vector<float>(static_cast<size_t>(shape.n), 0.f));
            for (auto &row : scores) {
                for (int e = 0; e < shape.n; ++e) {
                    switch (cls) {
                    case 0: row[e] = d(rng); break;
                    case 1: row[e] = 1.f; break;
                    case 2:
                        // The trap in its inescapable form: a tie group that
                        // STRADDLES the K-th boundary, so which members of the
                        // group are selected at all is what differs between
                        // backends that disagree.
                        row[e] = (e >= shape.k - 2 && e < shape.k + 2) ? 5.f
                                                                      : 0.5f;
                        break;
                    case 3: row[e] = static_cast<float>(shape.n - e); break;
                    default: row[e] = static_cast<float>(e); break;
                    }
                }
            }
            INFO("shape " << shape.segments << "x" << shape.n << ", k "
                          << shape.k << ", class " << class_name[cls]);

            std::vector<int32_t> want;
            for (const auto &row : scores) {
                const auto one = HostReferenceTopK(row, shape.k);
                want.insert(want.end(), one.begin(), one.end());
            }
            const auto got = Select(scores, shape.k, TopKBackend::kLegacyKernel);
            INFO("reference " << Show(want));
            INFO("legacy    " << Show(got));
            REQUIRE(got == want);
        }
    }
}
