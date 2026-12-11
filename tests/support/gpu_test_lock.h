// Process-wide GPU test lock. Cross-process companion to CTest's per-process
// RESOURCE_LOCK: a test process whose environment has LSX_GPU_TEST_LOCK=1 holds
// an exclusive OS lock for its whole lifetime. The lock file lives in the
// caller's cache root (LSX_CACHE_DIR) or a per-user cache location, so two
// ctest invocations on one host share it while two hosts do not. flock/LockFileEx is released by the kernel on crash, so there is no
// stale-lock recovery protocol to get wrong.
#pragma once

#include <filesystem>
#include <memory>

namespace lsx_test {

class ScopedGpuTestLock {
public:
    explicit ScopedGpuTestLock(const std::filesystem::path &path);
    ~ScopedGpuTestLock();

    ScopedGpuTestLock(const ScopedGpuTestLock &) = delete;
    ScopedGpuTestLock &operator=(const ScopedGpuTestLock &) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lsx_test