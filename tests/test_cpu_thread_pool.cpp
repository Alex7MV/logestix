// cpu_thread_pool — contract tests for the host worker pool.
//
// What these pin, and why each one matters to the MoE layer:
//   * exact coverage  — a missed or doubled index is a silently wrong expert;
//   * static partition — the determinism claim ("bit-identical for any pool
//     size") is only true if a given index always lands on the same worker;
//   * inline Size()==1 — a 1-core container must still run correctly;
//   * abort          — cooperative cancel has to take effect inside a layer;
//   * empty range    — a layer with no cold expert must not call fn at all.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace {
std::mutex g_mu;
}

TEST_CASE("cpu thread pool: covers the range exactly once")
{
    lsxcommon::cpu::ThreadPool pool(8);
    std::vector<int> hits(1000, 0);
    REQUIRE(pool.Run(0, 1000, nullptr, [&](std::int64_t i) {
        std::lock_guard<std::mutex> lk(g_mu);
        ++hits[static_cast<std::size_t>(i)];
    }));
    REQUIRE(std::all_of(hits.begin(), hits.end(), [](int v) { return v == 1; }));
}

TEST_CASE("cpu thread pool: one thread runs inline")
{
    lsxcommon::cpu::ThreadPool pool(1);
    REQUIRE(pool.Size() == 1);
    std::vector<int> hits(64, 0);
    // No lock: with one worker everything runs on the calling thread.
    REQUIRE(pool.Run(0, 64, nullptr, [&](std::int64_t i) { ++hits[i]; }));
    REQUIRE(hits[63] == 1);
    REQUIRE(std::count(hits.begin(), hits.end(), 1) == 64);
}

TEST_CASE("cpu thread pool: the partition is static and contiguous")
{
    // For a fixed (Size, begin, end) an index must always run on the same
    // worker and each worker must own one contiguous range. Otherwise the rows
    // of one expert could be summed in different orders on different runs, and
    // the layer's determinism claim would be false.
    lsxcommon::cpu::ThreadPool pool(8);
    std::map<std::int64_t, std::thread::id> owner;
    REQUIRE(pool.Run(0, 4000, nullptr, [&](std::int64_t i) {
        std::lock_guard<std::mutex> lk(g_mu);
        owner[i] = std::this_thread::get_id();
    }));
    REQUIRE(owner.size() == 4000);
    // Contiguous: once the owner changes, it never comes back.
    std::vector<std::thread::id> order;
    for (auto &kv : owner)
        if (order.empty() || order.back() != kv.second) order.push_back(kv.second);
    REQUIRE(order.size() == std::set<std::thread::id>(order.begin(), order.end()).size());

    // And stable across calls: the same index maps to the same worker again.
    std::map<std::int64_t, std::thread::id> again;
    REQUIRE(pool.Run(0, 4000, nullptr, [&](std::int64_t i) {
        std::lock_guard<std::mutex> lk(g_mu);
        again[i] = std::this_thread::get_id();
    }));
    for (auto &kv : owner) REQUIRE(again[kv.first] == kv.second);
}

TEST_CASE("cpu thread pool: abort stops short and returns false")
{
    lsxcommon::cpu::ThreadPool pool(8);
    std::atomic<bool> abort{false};
    std::atomic<std::int64_t> calls{0};
    const bool ok = pool.Run(0, 100000, &abort, [&](std::int64_t) {
        if (calls.fetch_add(1) == 1000) abort.store(true);
    });
    REQUIRE_FALSE(ok);
    REQUIRE(calls.load() < 100000);
}

TEST_CASE("cpu thread pool: empty range is a success")
{
    lsxcommon::cpu::ThreadPool pool(4);
    REQUIRE(pool.Run(5, 5, nullptr, [](std::int64_t) { FAIL("must not call"); }));
    REQUIRE(pool.Run(9, 3, nullptr, [](std::int64_t) { FAIL("must not call"); }));
}

TEST_CASE("cpu thread pool: reported size is the number of participants")
{
    // Size() is what the kernel layer uses to compute its chunking, so it must
    // include the calling thread and be clamped into a usable range.
    REQUIRE(lsxcommon::cpu::ThreadPool(0).Size() >= 1);
    REQUIRE(lsxcommon::cpu::ThreadPool(-4).Size() >= 1);
    REQUIRE(lsxcommon::cpu::ThreadPool(1000000).Size() <= 256);
    REQUIRE(lsxcommon::cpu::PhysicalCoreCount() >= 1);
    REQUIRE(lsxcommon::cpu::PhysicalCoreCount() <=
            static_cast<int>(std::thread::hardware_concurrency()) + 1);
}
