#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <thread>

#include "gpu_test_lock.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;

fs::path SelfPath()
{
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    return fs::path(std::string(buf, n));
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    return fs::path(buf);
#endif
}

std::string Quote(const std::string &s)
{
#ifdef _WIN32
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
#endif
}

bool WaitForFile(const fs::path &path, std::chrono::milliseconds budget)
{
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (std::chrono::steady_clock::now() < deadline) {
        std::error_code ec;
        if (fs::exists(path, ec)) return true;
        std::this_thread::sleep_for(10ms);
    }
    std::error_code ec;
    return fs::exists(path, ec);
}

} // namespace

int main(int argc, char **argv)
{
    // The child has already acquired the process lock in gpu_test_lock.cpp
    // before entering main. It proves a would-be second ctest process is
    // excluded by writing this marker only once it owns the lock.
    if (argc == 3 && std::string(argv[1]) == "--gpu-lock-child") {
        std::ofstream(argv[2]) << "acquired\n";
        return 0;
    }
    return Catch::Session().run(argc, argv);
}

TEST_CASE("gpu test lock excludes a second process on the same host",
          "[gpu-lock][fast]")
{
    const std::string stem =
        "lsx-gpu-lock-" +
        std::to_string(std::chrono::steady_clock::now()
                           .time_since_epoch()
                           .count());
    const fs::path dir = fs::temp_directory_path() / stem;
    const fs::path lock_path = dir / "gpu.lock";
    const fs::path ready_path = dir / "child.ready";
    const fs::path acquired_path = dir / "child.acquired";
    std::error_code ec;
    fs::create_directories(dir, ec);
    REQUIRE(!ec);

    const fs::path self = SelfPath();
    REQUIRE(!self.empty());
    REQUIRE(fs::exists(self));

    std::string cmd;
#ifdef _WIN32
    cmd = "set \"LSX_GPU_TEST_LOCK=1\" && set \"LSX_GPU_TEST_LOCK_FILE=" +
          lock_path.string() + "\" && set \"LSX_GPU_TEST_LOCK_READY_FILE=" +
          ready_path.string() + "\" && " + Quote(self.string()) +
          " --gpu-lock-child " + Quote(acquired_path.string());
#else
    cmd = "LSX_GPU_TEST_LOCK=1 LSX_GPU_TEST_LOCK_FILE=" +
          Quote(lock_path.string()) + " LSX_GPU_TEST_LOCK_READY_FILE=" +
          Quote(ready_path.string()) + " " + Quote(self.string()) +
          " --gpu-lock-child " + Quote(acquired_path.string());
#endif

    std::future<int> child;
    {
        lsx_test::ScopedGpuTestLock hold(lock_path);
        child = std::async(std::launch::async, [cmd] { return std::system(cmd.c_str()); });
        // The child announces itself before blocking in the lock constructor.
        // A parent that already holds the lock must keep it out of main().
        REQUIRE(WaitForFile(ready_path, 10s));
        CHECK_FALSE(WaitForFile(acquired_path, 750ms));
    }
    REQUIRE(child.valid());
    REQUIRE(child.wait_for(15s) == std::future_status::ready);
    CHECK(child.get() == 0);
    CHECK(fs::exists(acquired_path));

    fs::remove_all(dir, ec);
}