#include "gpu_test_lock.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace lsx_test {
namespace {

std::filesystem::path DefaultLockPath()
{
    // The filename is deliberately NOT namespaced by an extra store-looking
    // path segment: the path-shape guard (correctly) keeps one owner for the
    // old `logestix/<subdir>` layout, and a cache directory name must not
    // reintroduce it. LSX_CACHE_DIR is already the caller's per-user root.
    if (const char *cache = std::getenv("LSX_CACHE_DIR");
        cache && *cache)
        return std::filesystem::path(cache) / "gpu-test.lock";
#ifdef _WIN32
    if (const char *local = std::getenv("LOCALAPPDATA"); local && *local)
        return std::filesystem::path(local) / "lsx-gpu-test.lock";
    return std::filesystem::temp_directory_path() / "lsx-gpu-test.lock";
#else
    const std::string name =
        "lsx-gpu-test-" + std::to_string(::getuid()) + ".lock";
    if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg)
        return std::filesystem::path(xdg) / name;
    if (const char *home = std::getenv("HOME"); home && *home)
        return std::filesystem::path(home) / ".cache" / name;
    return std::filesystem::temp_directory_path() / name;
#endif
}

void UnsetRequest()
{
#ifdef _WIN32
    SetEnvironmentVariableA("LSX_GPU_TEST_LOCK", "");
#else
    ::unsetenv("LSX_GPU_TEST_LOCK");
#endif
}

} // namespace

struct ScopedGpuTestLock::Impl {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
    ~Impl()
    {
        if (handle != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            UnlockFileEx(handle, 0, 1, 0, &ov);
            CloseHandle(handle);
        }
    }
#else
    int fd = -1;
    ~Impl()
    {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
#endif
};

ScopedGpuTestLock::ScopedGpuTestLock(const std::filesystem::path &path)
    : impl_(std::make_unique<Impl>())
{
    std::error_code ec;
    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            throw std::runtime_error("cannot create GPU-lock directory " +
                                     parent.string() + ": " + ec.message());
        }
    }
#ifdef _WIN32
    impl_->handle = CreateFileA(
        path.string().c_str(), GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (impl_->handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open GPU-lock file " + path.string());
    }
    OVERLAPPED ov{};
    if (!LockFileEx(impl_->handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov)) {
        throw std::runtime_error("cannot lock GPU-lock file " + path.string());
    }
#else
    impl_->fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0666);
    if (impl_->fd < 0) {
        throw std::runtime_error("cannot open GPU-lock file " + path.string());
    }
    ::fcntl(impl_->fd, F_SETFD, FD_CLOEXEC);
    int rc;
    do {
        rc = ::flock(impl_->fd, LOCK_EX);
    } while (rc != 0 && errno == EINTR);
    if (rc != 0) {
        throw std::runtime_error("cannot lock GPU-lock file " + path.string());
    }
#endif
}

ScopedGpuTestLock::~ScopedGpuTestLock() = default;

namespace {

struct ProcessLock {
    ProcessLock()
    {
        const char *enabled = std::getenv("LSX_GPU_TEST_LOCK");
        if (!enabled || std::string(enabled) != "1") return;
        std::filesystem::path path;
        if (const char *file = std::getenv("LSX_GPU_TEST_LOCK_FILE");
            file && *file)
            path = file;
        else
            path = DefaultLockPath();
        // Test-harness handshake: announce that this process is about to
        // contend for the lock. It is written BEFORE the blocking call and is
        // used by test_gpu_test_lock to prove the second process is excluded.
        if (const char *ready = std::getenv("LSX_GPU_TEST_LOCK_READY_FILE");
            ready && *ready) {
            std::ofstream(ready) << "ready\n";
        }
        try {
            lock = std::make_unique<ScopedGpuTestLock>(path);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "GPU test lock: %s\n", e.what());
            std::abort();
        }
        // A test may spawn helpers. They inherit the parent's lock (or should
        // not contend with it), so do not let the request recurse into a child.
        UnsetRequest();
    }

    std::unique_ptr<ScopedGpuTestLock> lock;
};

ProcessLock g_process_lock;

} // namespace
} // namespace lsx_test