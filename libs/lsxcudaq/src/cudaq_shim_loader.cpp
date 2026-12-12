// Loader for the CUDA-Q C ABI shim.
//
// `liblsx_cudaq_shim.so` is compiled by the compiler the CUDA-Q package ships
// (libc++), because `libcudaq` itself is a libc++ build; this repository is a
// libstdc++ build. The shim's contract is plain C (see `../abi/`), so the two
// ABIs meet at a boundary that carries no `std::` type, no exception and no
// allocation from either side.
//
// The shared object is resolved in this order: `LSX_QUANTUM_SHIM` (absolute path,
// set by ctest and by hand runs), then the directory of the running executable,
// then `LSX_QUANTUM_SHIM_PATH` — the build-tree path baked in at configure time.
#include "cudaq_shim_loader.h"

#include <dlfcn.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#ifndef LSX_QUANTUM_SHIM_PATH
#define LSX_QUANTUM_SHIM_PATH ""
#endif

namespace lsxcudaq {
namespace {

constexpr const char *kShimFileName = "liblsx_cudaq_shim.so";

struct Shim {
    void *handle = nullptr;
    int (*probe)(const char *, char *, std::uint64_t) = nullptr;
    int (*sample)(const char *, const lsx_cudaq_op *, std::uint64_t,
                  std::uint32_t, std::uint64_t, std::uint64_t,
                  lsx_cudaq_histogram *, char *, std::uint64_t) = nullptr;
    void (*release)(lsx_cudaq_histogram *) = nullptr;
    std::string error;
};

std::string ExecutableDirectory()
{
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&ExecutableDirectory), &info) == 0 ||
        info.dli_fname == nullptr) {
        return {};
    }
    const std::string path = info.dli_fname;
    const std::size_t slash = path.rfind('/');
    if (slash == std::string::npos) return {};
    return path.substr(0, slash);
}

bool LoadFrom(const std::string &path, Shim &shim, std::string &error)
{
    if (path.empty()) return false;
    // RTLD_GLOBAL, deliberately: the NVQIR plugin that CUDA-Q loads at run time
    // resolves `getQuantumPlatform` and the QIR entry points from the global
    // scope of the loading image, and that image is this shim. Keeping it
    // RTLD_LOCAL turns every execution into "Could not load the requested
    // plugin". The symbols promoted are the shim's own entry points plus the
    // CUDA-Q libraries it links; this process was started by libstdc++, so the
    // C++ runtime entry points it already resolved stay libstdc++'s.
    void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
        const char *why = dlerror();
        error = path + ": " + (why == nullptr ? "dlopen failed" : why);
        return false;
    }
    auto probe = reinterpret_cast<decltype(shim.probe)>(
        dlsym(handle, "lsx_cudaq_shim_probe"));
    auto sample = reinterpret_cast<decltype(shim.sample)>(
        dlsym(handle, "lsx_cudaq_shim_sample"));
    auto release = reinterpret_cast<decltype(shim.release)>(
        dlsym(handle, "lsx_cudaq_shim_release"));
    if (probe == nullptr || sample == nullptr || release == nullptr) {
        dlclose(handle);
        error = path + ": shim is missing an entry point";
        return false;
    }
    shim.handle = handle;
    shim.probe = probe;
    shim.sample = sample;
    shim.release = release;
    return true;
}

Shim &Instance()
{
    static Shim shim;
    static std::once_flag once;
    std::call_once(once, [] {
        std::string error;
        const char *from_env = std::getenv("LSX_QUANTUM_SHIM");
        if (from_env != nullptr && *from_env != '\0' &&
            LoadFrom(from_env, shim, error)) {
            return;
        }
        const std::string dir = ExecutableDirectory();
        if (!dir.empty() &&
            LoadFrom(dir + "/" + kShimFileName, shim, error)) {
            return;
        }
        const std::string built = LSX_QUANTUM_SHIM_PATH;
        if (!built.empty() && LoadFrom(built, shim, error)) return;
        shim.error = error.empty()
                         ? std::string("cannot locate ") + kShimFileName +
                               " (set LSX_QUANTUM_SHIM)"
                         : error;
    });
    return shim;
}

}  // namespace

bool CudaQShimAvailable(std::string *error)
{
    Shim &shim = Instance();
    if (shim.handle != nullptr) return true;
    if (error != nullptr) *error = shim.error;
    return false;
}

bool CudaQTargetProbe(const std::string &target, std::string *error)
{
    Shim &shim = Instance();
    if (shim.handle == nullptr) {
        if (error != nullptr) *error = shim.error;
        return false;
    }
    char buffer[kShimErrorSize] = {0};
    if (shim.probe(target.c_str(), buffer, sizeof(buffer)) != 0) return true;
    if (error != nullptr) {
        *error = buffer[0] == '\0' ? "target probe failed"
                                   : std::string(buffer);
    }
    return false;
}

ShimStatus CudaQSample(const std::string &target, const lsx_cudaq_op *ops,
                       std::uint64_t op_count, std::uint32_t num_qubits,
                       std::uint64_t shots, std::uint64_t seed,
                       lsx_cudaq_histogram *histogram, std::string *error)
{
    Shim &shim = Instance();
    if (shim.handle == nullptr) {
        if (error != nullptr) *error = shim.error;
        return ShimStatus::kUnavailable;
    }
    char buffer[kShimErrorSize] = {0};
    const int status = shim.sample(target.c_str(), ops, op_count, num_qubits,
                                   shots, seed, histogram, buffer,
                                   sizeof(buffer));
    if (status == LSX_CUDAQ_STATUS_OK) return ShimStatus::kOk;
    if (error != nullptr) {
        *error = buffer[0] == '\0' ? "sample failed" : std::string(buffer);
    }
    return status == LSX_CUDAQ_STATUS_UNAVAILABLE ? ShimStatus::kUnavailable
                                                  : ShimStatus::kFailed;
}

void CudaQRelease(lsx_cudaq_histogram *histogram)
{
    Shim &shim = Instance();
    if (shim.handle != nullptr && histogram != nullptr)
        shim.release(histogram);
}

}  // namespace lsxcudaq
