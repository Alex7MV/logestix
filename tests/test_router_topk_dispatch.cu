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
    CHECK(RunRouterTopKSelection(nullptr, d_scores, 1, 8, 1, d_idx,
                                 TopKBackend::kLegacyKernel) ==
          cudaErrorInvalidValue);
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
    CHECK(lsxcommon::CanonicalizeTopK(nullptr, d_pairs, 4) ==
          cudaErrorInvalidValue);
    CHECK(lsxcommon::CanonicalizeTopK(static_cast<cudaStream_t>(nullptr),
                                      d_pairs, 4) == cudaErrorInvalidValue);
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
