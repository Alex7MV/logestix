// cpu_thread_pool — the host worker pool the AVX-512 routed-expert FFN runs on.
//
// Why not OpenMP: this tree links no OpenMP runtime, and the CPU MoE backend
// has to build on MSVC, AOCC and GCC alike without adding a compiler-runtime
// dependency for one feature.
//
// The design constraint that shapes everything below is DETERMINISM. The kernel
// layer promises bit-identical results for any pool size, and that promise only
// holds if a given index always runs on the same worker with the same
// neighbours. So the partition is STATIC and CONTIGUOUS (worker w owns one
// slice), never a work-stealing queue and never round-robin chunking — either
// would let the same row be produced in a different order on a different run.
#include "lsxcommon/cpu_thread_pool.h"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

namespace lsxcommon {
namespace cpu {

namespace {

constexpr int kMaxThreads = 256;

// About 200 us of spinning before a worker parks. Measured on this host: a
// barrier over 80 spinning workers costs ~6.9 us, which is what makes ~122
// barriers per decoded token affordable; a worker that parked immediately would
// pay a futex wake each time instead.
constexpr int kSpinRounds = 4000;

// Physical, not logical cores: an SMT sibling shares the FP pipeline with its
// neighbour, so two MoE rows on one physical core contend rather than scale.
int PhysicalCoresOnce()
{
#if defined(__linux__)
    const long online = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (online <= 0) return 1;
    // thread_siblings_list is "0-1" (two lanes) or "0" (no SMT) on each core;
    // its length tells us the lanes per core without parsing the range.
    std::FILE *f = std::fopen(
        "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r");
    if (f != nullptr) {
        char buf[64] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        if (n > 0) {
            // Count the comma-separated entries.
            int lanes = 1;
            for (size_t i = 0; i < n; ++i)
                if (buf[i] == ',') ++lanes;
            if (lanes > 1 && online >= lanes)
                return static_cast<int>(online / lanes);
        }
    }
    return static_cast<int>(online);
#elif defined(_WIN32)
    // No portable way to ask for physical cores; GetActiveProcessorCount is the
    // documented answer for "how many may this process use".
    const DWORD n = ::GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return n > 0 ? static_cast<int>(n) : 1;
#else
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 1;
#endif
}

#if defined(__linux__)
// One logical CPU per physical core, discovered from the topology files rather
// than assumed. SMT siblings are NOT adjacent on every x86 part (an EPYC pair
// is "0,80", not "0,1"), so picking `w * 2` puts half the workers on physical
// cores and half on the SMT siblings of the first half while the other cores
// sit idle — measured on the RTX 5090 host as 41 distinct cores for 80 workers
// and 270 GB/s against the 330 GB/s the same threads reach on distinct cores.
// Returns the lowest CPU id of each sibling group, ascending; empty when the
// topology cannot be read (callers then leave affinity alone).
std::vector<int> PhysicalCoreCpus()
{
    std::set<int> reps;
    const long online = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (online <= 0 || online > 4096) return {};
    for (long cpu = 0; cpu < online; ++cpu) {
        char path[160];
        std::snprintf(
            path, sizeof(path),
            "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list",
            cpu);
        std::FILE *f = std::fopen(path, "r");
        if (f == nullptr) return {};
        char buf[128] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        if (n == 0) return {};
        int first = -1;
        const char *p = buf;
        while (*p != '\0' && *p != '\n') {
            char *end = nullptr;
            const long lo = std::strtol(p, &end, 10);
            if (end == p) return {};
            p = end;
            if (*p == '-') {
                ++p;
                (void)std::strtol(p, &end, 10);
                if (end != p) p = end;
            }
            if (first < 0 || lo < first) first = static_cast<int>(lo);
            if (*p == ',') ++p;
        }
        if (first < 0) return {};
        reps.insert(first);
    }
    return std::vector<int>(reps.begin(), reps.end());
}

#endif

} // namespace

int PhysicalCoreCount()
{
    static const int cached = PhysicalCoresOnce();
    return cached;
}

int HybridThreadTarget(int physical_cores, double host_stream_gbs)
{
    // A measured knee must come from the access pattern the pool will run.
    // The old sequential-probe constant is not that measurement, so the pool
    // uses physical cores and leaves an explicit cap to LSX_CPU_MOE_THREADS.
    (void)host_stream_gbs;
    int n = physical_cores > 0 ? physical_cores : 1;
    if (n > kHybridMaxThreads) n = kHybridMaxThreads;
    return n;
}

struct ThreadPool::Impl {
    int n = 1;                        // participants INCLUDING the caller
    std::vector<std::thread> workers;  // n - 1
    // One logical CPU per physical core (Linux only; empty elsewhere or when
    // the topology could not be read). Worker w takes [w % size], and the
    // caller takes [0] for the duration of a Run.
    std::vector<int> physical_cores;

    // Task publication. The caller writes these, then bumps `gen` with release;
    // a worker's acquire load of `gen` is what makes the writes visible.
    const std::function<void(std::int64_t)> *fn = nullptr;
    std::int64_t begin = 0;
    std::int64_t end = 0;
    const std::atomic<bool> *abort = nullptr;

    std::atomic<std::uint64_t> gen{0};
    std::atomic<int> arrived{0};       // workers that finished the current gen
    std::atomic<bool> stop{false};
    std::atomic<bool> aborted{false};

    std::mutex mu;
    std::condition_variable cv;
    std::uint64_t parked_gen = 0;      // guarded by mu
    bool parked_stop = false;          // guarded by mu

    // One worker's slice, then the loop over it. `chunk` bounds how long a
    // worker can go without observing the abort flag.
    void RunSlice(int worker, std::int64_t chunk)
    {
        const std::int64_t count = end - begin;
        if (count <= 0) return;
        // Contiguous, non-overlapping, exhaustive: [lo, hi) for this worker.
        const std::int64_t lo = begin + count * worker / n;
        const std::int64_t hi = begin + count * (worker + 1) / n;
        for (std::int64_t b = lo; b < hi; b += chunk) {
            if (abort != nullptr && abort->load(std::memory_order_relaxed)) {
                aborted.store(true, std::memory_order_relaxed);
                return;
            }
            const std::int64_t e = std::min(hi, b + chunk);
            for (std::int64_t i = b; i < e; ++i) (*fn)(i);
        }
    }

    void WorkerLoop(int worker)
    {
        std::uint64_t seen = 0;
        for (;;) {
            if (stop.load(std::memory_order_acquire)) return;

            // Spin first: barriers are frequent and short.
            std::uint64_t g = gen.load(std::memory_order_acquire);
            for (int s = 0; s < kSpinRounds && g == seen; ++s) {
                if (stop.load(std::memory_order_relaxed)) return;
                std::this_thread::yield();
                g = gen.load(std::memory_order_acquire);
            }
            if (g == seen) {
                // Park until the next generation or teardown.
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] {
                    return gen.load(std::memory_order_acquire) != seen ||
                           stop.load(std::memory_order_relaxed);
                });
                if (stop.load(std::memory_order_relaxed)) return;
                g = gen.load(std::memory_order_acquire);
            }

            RunSlice(worker, chunk_);
            seen = g;
            arrived.fetch_add(1, std::memory_order_release);
        }
    }

    std::int64_t chunk_ = 1;

    // Bumping the generation and notifying must happen under the same mutex the
    // waiter's predicate is evaluated under, or the wakeup can be lost: a worker
    // that reads pred()==false and has not yet enqueued would sleep through a
    // notification issued in that window. (Bumping outside the lock passed the
    // functional tests and would have hung once in a blue moon under load.)
    void Publish()
    {
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
    }

    void StopAndWake()
    {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }
};

ThreadPool::ThreadPool(int threads) : impl_(std::make_unique<Impl>())
{
    int n = threads <= 0 ? PhysicalCoreCount() : threads;
    // LSX_CPU_MOE_THREADS is a hard cap, not a default: it exists so a test can
    // keep the pool small on a 160-thread box (the debug preset runs ~171 fast
    // targets at -j24, and one 256-thread pool per target would starve every
    // neighbour). Production sizes the pool from the machine.
    if (const char *v = std::getenv("LSX_CPU_MOE_THREADS")) {
        const long cap = std::strtol(v, nullptr, 10);
        if (cap > 0) n = std::min(n, static_cast<int>(cap));
    }
    n = std::clamp(n, 1, kMaxThreads);
    impl_->n = n;
    if (n <= 1) return;               // inline: no thread is created at all

#if defined(__linux__)
    // The physical cores, one logical CPU each, from sysfs topology. Cached for
    // the process: the topology cannot change underneath a running pool.
    static const std::vector<int> cores = PhysicalCoreCpus();
    impl_->physical_cores = cores;
#else
    impl_->physical_cores.clear();
#endif
    impl_->workers.reserve(static_cast<size_t>(n) - 1);
    for (int w = 1; w < n; ++w) {
        impl_->workers.emplace_back([this, w] {
#if defined(__linux__)
            // One thread per PHYSICAL core: pin to the w-th core's first SMT
            // lane, from the discovered list (not `w * 2` — SMT siblings are
            // not adjacent on every part; see PhysicalCoreCpus()). Workers
            // beyond the core count wrap (oversubscription is caller-chosen).
            // Errors are ignored: a container may forbid the mask, and the
            // pool is still correct without affinity.
            if (!impl_->physical_cores.empty()) {
                const size_t idx =
                    static_cast<size_t>(w) % impl_->physical_cores.size();
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(impl_->physical_cores[idx], &set);
                (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set),
                                               &set);
            }
#endif
            impl_->WorkerLoop(w);
        });
    }
}

ThreadPool::~ThreadPool()
{
    if (!impl_) return;
    impl_->StopAndWake();
    for (auto &t : impl_->workers)
        if (t.joinable()) t.join();
}

int ThreadPool::Size() const noexcept { return impl_ ? impl_->n : 1; }

bool ThreadPool::Run(std::int64_t begin, std::int64_t end,
                     const std::atomic<bool> *abort,
                     const std::function<void(std::int64_t)> &fn)
{
    if (!impl_) return true;
    if (end <= begin) return true;    // nothing to do, and fn is never called

    // Abort observed before we start: report it without touching fn.
    if (abort != nullptr && abort->load(std::memory_order_relaxed)) return false;

    const std::int64_t count = end - begin;
    // At least one abort check per slice, and enough sub-chunks that a long
    // slice still stops promptly.
    const std::int64_t chunk = std::max<std::int64_t>(
        1, count / (static_cast<std::int64_t>(impl_->n) * 8));

    impl_->fn = &fn;
    impl_->begin = begin;
    impl_->end = end;
    impl_->abort = abort;
    impl_->chunk_ = chunk;
    impl_->aborted.store(false, std::memory_order_relaxed);
    impl_->arrived.store(0, std::memory_order_relaxed);

    if (impl_->n <= 1) {
        impl_->RunSlice(0, chunk);
        return !impl_->aborted.load(std::memory_order_relaxed);
    }

    // The caller participates as worker 0 — one fewer context switch and one
    // fewer thread than a headless pool would need. Pin it to core 0 for the
    // duration of the Run (saved and restored around the barrier) so it does
    // not land on a worker's core or SMT sibling on a busy box.
#if defined(__linux__)
    cpu_set_t saved_mask;
    bool pinned_caller = false;
    if (!impl_->physical_cores.empty() &&
        ::pthread_getaffinity_np(::pthread_self(), sizeof(saved_mask),
                                 &saved_mask) == 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(impl_->physical_cores[0], &set);
        if (::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) == 0)
            pinned_caller = true;
    }
#endif

    // Publish the task and wake the workers. The release store is what makes
    // every field above visible to a worker's acquire load.
    impl_->Publish();

    impl_->RunSlice(0, chunk);

    while (impl_->arrived.load(std::memory_order_acquire) < impl_->n - 1)
        std::this_thread::yield();

#if defined(__linux__)
    if (pinned_caller)
        (void)::pthread_setaffinity_np(::pthread_self(), sizeof(saved_mask),
                                       &saved_mask);
#endif

    return !impl_->aborted.load(std::memory_order_relaxed);
}

} // namespace cpu
} // namespace lsxcommon
