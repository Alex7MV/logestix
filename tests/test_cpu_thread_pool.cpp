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
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace {
std::mutex g_mu;

#if defined(__linux__)
// The physical core a logical CPU belongs to: the smallest CPU id in its
// thread_siblings_list ("0,80" or "0-1"). Returns -1 when the topology file
// cannot be read.
int PhysicalCoreOf(int cpu)
{
    char path[160];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                  cpu);
    std::FILE *f = std::fopen(path, "r");
    if (f == nullptr) return -1;
    char buf[128] = {};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    int best = -1;
    const char *p = buf;
    while (*p != '\0' && *p != '\n') {
        char *end = nullptr;
        long lo = std::strtol(p, &end, 10);
        if (end == p) break;
        p = end;
        // A range "a-b" contributes only its low end (the representative).
        if (*p == '-') {
            ++p;
            (void)std::strtol(p, &end, 10);
            if (end != p) p = end;
        }
        if (best < 0 || lo < best) best = static_cast<int>(lo);
        if (*p == ',') ++p;
    }
    return best;
}
#endif
} // namespace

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

#if defined(__linux__)
TEST_CASE("cpu thread pool: every participant runs on a distinct physical core")
{
    // The pool pins one worker per physical core. Pinning to `w * 2` is only
    // correct on a topology whose SMT siblings are adjacent: on an EPYC pair
    // like "0,80" it puts half the workers on the physical cores and the other
    // half on their SMT siblings while half the cores stay idle — measured on
    // the RTX 5090 host as 270 GB/s against the 330 GB/s the same threads
    // reach on distinct cores. Each participant records the CPU it ran on.
    // The ctest target caps the pool with LSX_CPU_MOE_THREADS=8 (test
    // hygiene), so the participant count is pool.Size(), not the core count.
    lsxcommon::cpu::ThreadPool pool(lsxcommon::cpu::PhysicalCoreCount());
    const int n = pool.Size();
    REQUIRE(n >= 1);
    std::vector<int> cpus(static_cast<size_t>(n), -1);
    std::vector<int> order;
    order.reserve(static_cast<size_t>(n));
    std::map<std::thread::id, int> slot;
    REQUIRE(pool.Run(0, 4000, nullptr, [&](std::int64_t i) {
        std::lock_guard<std::mutex> lk(g_mu);
        const int cpu = sched_getcpu();
        const auto id = std::this_thread::get_id();
        auto it = slot.find(id);
        if (it == slot.end()) {
            const int s = static_cast<int>(order.size());
            slot[id] = s;
            order.push_back(s);
            it = slot.find(id);
        }
        cpus[static_cast<size_t>(it->second)] = cpu;
    }));
    REQUIRE(static_cast<int>(order.size()) == n);
    std::set<int> physical;
    for (int s = 0; s < n; ++s) {
        const int cpu = cpus[static_cast<size_t>(s)];
        INFO("participant " << s << " ran on cpu " << cpu);
        REQUIRE(cpu >= 0);
        const int core = PhysicalCoreOf(cpu);
        if (core >= 0) physical.insert(core);
    }
    // Every participant sits on a distinct physical core (no SMT siblings
    // sharing one core). When the topology files are unreadable the core ids
    // are unknown and only the CPU ids are checked; both are made distinct by
    // the test below.
    std::set<int> cpu_ids(cpus.begin(), cpus.end());
    INFO("distinct cpus=" << cpu_ids.size() << " distinct physical cores="
                          << physical.size() << " participants=" << n);
    REQUIRE(static_cast<int>(cpu_ids.size()) == n);
    if (static_cast<int>(physical.size()) == n) {
        REQUIRE(true);
    } else {
        // topology unavailable on this host (e.g. a container without sysfs):
        // every participant still ran, on distinct logical CPUs.
        REQUIRE(physical.empty());
    }
}
#endif
