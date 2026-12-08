#include <catch2/catch_test_macros.hpp>

#include <cuda_runtime.h>
#include <cuda_fp8.h>

// cuda_fp4.h arrived in CUDA 12.8, so a bare include is a COMPILE ERROR on
// JetPack 6.2.1 (CUDA 12.6) — before any SKIP can protect the case. The guard has
// to build on the oldest toolkit this tree supports, so the header and the e2m1
// cases behind it are gated on its presence, which is the fact itself.
//
// LSX_TOOLKIT_GUARD_HIDE_FP4_HEADER is a TEST hook, used by exactly one target
// (test_cuda_toolkit_guard_nofp4): it compiles this same file as if the header
// were absent, which is the only way to exercise the 12.6 branch of a guard
// written on a 13.5 host. It is never defined for the real target.
#if __has_include(<cuda_fp4.h>) && !defined(LSX_TOOLKIT_GUARD_HIDE_FP4_HEADER)
#include <cuda_fp4.h>
#define LSX_HAS_CUDA_FP4 1
#else
#define LSX_HAS_CUDA_FP4 0
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

// The floor and its arithmetic, shared with tests/test_cuda_toolkit_rules.cpp so
// the threshold is checkable where no toolkit is installed.
#include "test_cuda_toolkit_rules.h"

// The supported device set, from the ONE table that owns it (design §2.3):
// {12.0, 12.1} Blackwell consumer, {8.6, 8.7} Ampere GA10x. Asking the table is
// what stops this guard from being a second, hand-written copy that goes stale
// the day a target is added.
#include "lsxcommon/hardware_target.h"

// ── CUDA 13.5 surfaces ──────────────────────────────────────────────────────
//
// Same pattern as cuda_fp4.h above: the header is included through
// __has_include so a 12.6 / 13.4 build is a SKIP rather than a compile error.
// Measured 2026-12-05: it exists in CCCL 3.5.0 (CUDA 13.5) at
// <cccl/cub/device/device_batched_topk.cuh> and nowhere in 13.4.
#if __has_include(<cub/device/device_batched_topk.cuh>)
#include <cub/device/device_batched_topk.cuh>
#define LSX_HAS_BATCHED_TOPK 1
#else
#define LSX_HAS_BATCHED_TOPK 0
#endif

// "May this target run the CUB arm?" — asked of the one gate, never re-derived
// from prop.major here.
#if LSX_HAS_BATCHED_TOPK
#include "lsxcommon/topk_backend.h"
#endif

// ── The batched-copy facade must COMPILE at the toolkit floor ──────────────
//
// `kBatchedCopyFloor` is CUDA 13.1 in its own body, but the facade's INTERFACE
// is used by 12.6 TUs (the expert-slot staging path), so the header is compiled
// unconditionally here rather than behind __has_include: on 12.6 it must fall
// back, not vanish. Included WITHOUT a guard on purpose — that is the assertion.
// Measured 2026-12-07: `cudaMemcpySrcAccessOrder` is absent from the 12.6
// headers, so an interface that names it turns the whole 12.6 tree red at
// `libs/lsxcommon/src/batch_copy.cpp` while every 13.5 build stays green.
#include "lsxcommon/batch_copy.h"

namespace {

// "toolkit=13.5 cudart=13050 nvcc=13.5" -> "13.5"
std::string StampToolkit(const std::string &stamp)
{
    const auto at = stamp.find("toolkit=");
    if (at == std::string::npos) return {};
    const auto from = at + 8;
    const auto to = stamp.find(' ', from);
    return stamp.substr(from, to == std::string::npos ? std::string::npos
                                                      : to - from);
}

// The DRIVER half. `cudaRuntimeGetVersion` reports the cudart the binary links
// (i.e. CUDART_VERSION, always equal), so it says nothing about the driver in
// the kernel. CUDA's minor-version compatibility lets a 13.y runtime run on a
// 13.x driver with x <= y and is supported — but only for APIs that existed in
// 13.x, so it has to be VISIBLE rather than assumed. It was this host's state
// between 2026-11-05 (driver 13.4 / runtime 13.5) and 2026-12-02, when the
// driver moved to 13.5 and the pair matched. A driver in another major cannot
// run this runtime at all.
// Returns an empty string when the pair is usable.
std::string DriverCompatibility(int driverVersion, int runtimeVersion)
{
    const int d_major = driverVersion / 1000;
    const int r_major = runtimeVersion / 1000;
    if (d_major != r_major)
        return "driver supports CUDA " + std::to_string(d_major) +
               ".x but the runtime is " + std::to_string(r_major) +
               ".x — a driver in another major cannot run this runtime";
    return {};
}

} // namespace

#if defined(LSX_TOOLKIT_GUARD_HIDE_FP4_HEADER)
// The simulated-CUDA-12.6 build (test_cuda_toolkit_guard_nofp4). Its value is
// that THIS FILE COMPILED with no cuda_fp4.h in reach and the rest of the guard
// still ran; the assertion keeps the configuration from going green while
// silently taking the other branch.
TEST_CASE("cuda_toolkit_guard: built without cuda_fp4.h (simulated 12.6)",
          "[cuda_toolkit_guard]") {
    REQUIRE(LSX_HAS_CUDA_FP4 == 0);
}
#endif

TEST_CASE("cuda_toolkit_guard: runtime at or above the 12.6 floor, headers match",
          "[cuda_toolkit_guard]") {
    // No major equality: this tree builds under 12.6 (JetPack 6.2.1, Orin) and
    // 13.5 (x86). "== 13" was a vendor-release pin dressed as a compatibility
    // check, and it is the single line that made the guard fail on JetPack.
    INFO("CUDART_VERSION=" << CUDART_VERSION << " floor="
                           << cuda_toolkit::kMinCudaRuntime);
    const std::string floor_problem =
        cuda_toolkit::RuntimeFloorProblem(CUDART_VERSION);
    INFO(floor_problem);
    REQUIRE(floor_problem.empty());

    int runtime = 0;
    REQUIRE(cudaRuntimeGetVersion(&runtime) == cudaSuccess);
    INFO("CUDART_VERSION=" << CUDART_VERSION << " runtime=" << runtime);
    REQUIRE(runtime == CUDART_VERSION);
    // The LINKED runtime must clear the floor too, not just the compile-time one:
    // an older cudart found at load time is the same unsupported toolkit.
    REQUIRE(cuda_toolkit::RuntimeFloorProblem(runtime).empty());
}

// The e2m1 cases need the header, which is absent before CUDA 12.8. A SKIP with
// the reason, never a silent pass: AGENTS.md is explicit that a skipped gate is
// not a satisfied one, so the log has to say which toolkit lacks what.
TEST_CASE("cuda_toolkit_guard: cuda_fp4.h e2m1 RNE, SATFINITE, NaN to +MAXNORM",
          "[cuda_toolkit_guard]") {
#if !LSX_HAS_CUDA_FP4
    SKIP("cuda_fp4.h is not available to this translation unit (it arrived in "
         "CUDA 12.8; JetPack 6.2.1 is 12.6). CUDART_VERSION="
         << CUDART_VERSION << "; the e2m1 conversion cases need the header");
#else
    REQUIRE(__nv_cvt_float_to_fp4(6.5f, __NV_E2M1, cudaRoundNearest) == 0x7);
    REQUIRE(__nv_cvt_float_to_fp4(-6.5f, __NV_E2M1, cudaRoundNearest) == 0xF);
    REQUIRE(__nv_cvt_float_to_fp4(std::nanf(""), __NV_E2M1, cudaRoundNearest) == 0x7);

    REQUIRE(__nv_cvt_float_to_fp4(1.25f, __NV_E2M1, cudaRoundNearest) == 0x2);
    REQUIRE(__nv_cvt_float_to_fp4(1.75f, __NV_E2M1, cudaRoundNearest) == 0x4);

    __nv_fp4_e2m1 v;
    v.__x = 0x7;
    REQUIRE(static_cast<float>(v) == 6.0f);
#endif
}

TEST_CASE("cuda_toolkit_guard: cuda_fp4.h pack order a high nibble b low nibble",
          "[cuda_toolkit_guard]") {
#if !LSX_HAS_CUDA_FP4
    SKIP("cuda_fp4.h is not available to this translation unit (it arrived in "
         "CUDA 12.8; JetPack 6.2.1 is 12.6). CUDART_VERSION="
         << CUDART_VERSION << "; the fp4x2 packing case needs the header");
#else
    const auto ab = __nv_cvt_float2_to_fp4x2(make_float2(1.0f, 0.5f),
                                             __NV_E2M1, cudaRoundNearest);
    const auto ba = __nv_cvt_float2_to_fp4x2(make_float2(0.5f, 1.0f),
                                             __NV_E2M1, cudaRoundNearest);
    INFO("ab=0x" << std::hex << static_cast<int>(ab) << " ba=0x"
                 << static_cast<int>(ba));
    REQUIRE(static_cast<int>(ab) == 0x12);
    REQUIRE(static_cast<int>(ba) == 0x21);
#endif
}

TEST_CASE("cuda_toolkit_guard: present devices are in the supported set",
          "[cuda_toolkit_guard]") {
    // "prop.major == 12" was a hand-written copy of the supported set, and it
    // fails on the 3090 (8.6) and the Orin (8.7) that this tree now builds for.
    // The capability table owns that fact (design §2.3); the guard asks it, so a
    // target added there cannot leave this check behind.
    int ndev = 0;
    const cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev == 0) {
        SKIP("no CUDA device");
    }
    for (int d = 0; d < ndev; ++d) {
        cudaDeviceProp prop{};
        REQUIRE(cudaGetDeviceProperties(&prop, d) == cudaSuccess);
        const auto target =
            lsxcommon::hw::TargetFromComputeCapability(prop.major, prop.minor);
        INFO("device " << d << ": " << prop.name << " CC " << prop.major << "."
                       << prop.minor << " -> target '" << target.Id() << "'");
        // A device outside {12.0, 12.1, 8.6, 8.7} is reported BY NAME, because
        // "unsupported device" sends the operator nowhere.
        REQUIRE(target.vendor != lsxcommon::hw::Vendor::kUnknown);
        REQUIRE(lsxcommon::hw::SupportedCodecs(target) != 0);
    }
}

// The one thing CMake cannot see after the fact: an object built from an older
// toolkit's headers, linked against the newer runtime. Measured 2026-11-05 —
// 1250 of 1460 objects were 13.4 headers against a 13.5 runtime and every build
// step still "succeeded". CUDART_VERSION here is what THIS TU was compiled
// with; the stamp is what the tree was configured with; the linked runtime is
// what the loader got. All three must agree.
TEST_CASE("cuda_toolkit_guard: the build tree matches the headers I compiled with",
          "[cuda_toolkit_guard]") {
    std::FILE *f = std::fopen(LSX_CUDA_TOOLKIT_STAMP, "r");
    if (!f) {
        FAIL("no build-toolkit stamp at " << LSX_CUDA_TOOLKIT_STAMP
             << " — the tree was configured before the stamp existed, or the "
                "file was removed; wipe the build directory and reconfigure");
    }
    char buf[256] = {0};
    const auto n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    const std::string stamp(buf, n);
    INFO("stamp: " << stamp);

    const int major = CUDART_VERSION / 1000;
    const int minor = (CUDART_VERSION % 1000) / 10;
    const std::string here = std::to_string(major) + "." + std::to_string(minor);
    const std::string configured = StampToolkit(stamp);
    INFO("this TU: " << here << " (CUDART_VERSION=" << CUDART_VERSION
                     << "), tree: " << configured);
    REQUIRE(configured == here);

    // And the runtime actually linked must be that same toolkit, not a newer
    // one that the loader picked up around the objects.
    int runtime = 0;
    REQUIRE(cudaRuntimeGetVersion(&runtime) == cudaSuccess);
    REQUIRE(runtime == CUDART_VERSION);
}

TEST_CASE("cuda_toolkit_guard: driver-compatibility rule", "[cuda_toolkit_guard]") {
    // Same pair, newer driver, older driver in the same major: all usable.
    CHECK(DriverCompatibility(13040, 13050).empty());   // the 13.4-driver era
    CHECK(DriverCompatibility(13050, 13050).empty());   // this host since 2026-12-02
    CHECK(DriverCompatibility(13000, 13050).empty());
    // Another major cannot run this runtime.
    CHECK(!DriverCompatibility(12090, 13050).empty());
    CHECK(!DriverCompatibility(14000, 13050).empty());
}

TEST_CASE("cuda_toolkit_guard: the driver can run this runtime",
          "[cuda_toolkit_guard]") {
    // cudaDriverGetVersion reports the DRIVER's CUDA version through the
    // runtime API, so this needs no libcuda link (the target links cudart).
    int driver = 0;
    const cudaError_t rc = cudaDriverGetVersion(&driver);
    if (rc != cudaSuccess) SKIP("no CUDA driver on this host");
    REQUIRE(driver > 0);

    const int d_major = driver / 1000, d_minor = (driver % 1000) / 10;
    const int r_major = CUDART_VERSION / 1000, r_minor = (CUDART_VERSION % 1000) / 10;
    INFO("driver " << d_major << "." << d_minor << " (raw " << driver
                   << "), runtime " << r_major << "." << r_minor);
    if (d_minor < r_minor) {
        // Not a failure — minor-version compatibility — but it means 13.y
        // feature-specific APIs may be absent at runtime, so it must be said.
        WARN("running a " << r_major << "." << r_minor << " runtime on a "
                          << d_major << "." << d_minor
                          << " driver: minor-version compatibility, so APIs "
                             "introduced after " << d_major << "." << d_minor
                          << " are unavailable at runtime");
    }
    const std::string problem = DriverCompatibility(driver, CUDART_VERSION);
    INFO(problem);
    REQUIRE(problem.empty());
}

// ── CUDA 13.5: the batched-copy surface ────────────────────────────────────
//
// SKIPs with a reason below 13.5 rather than passing silently: a guard that
// goes green because it never ran is the "SKIP is not a pass" failure the
// lifecycle rules forbid. The `>= 13050` branch is what makes the 13.5 build
// prove something, and the CALL ITSELF is the assertion — its arity must match
// the shipped declaration, so a future toolkit that changes the signature
// breaks this compile rather than mis-binding an ABI.
TEST_CASE("cuda_toolkit_guard: the 13.5 batched-copy surface is usable",
          "[cuda_toolkit_guard]") {
    if (!cuda_toolkit::RuntimeSupportsBatchedCopies(CUDART_VERSION)) {
        SKIP("CUDART_VERSION " << CUDART_VERSION
             << " is below the batched-copy surface (13.5 / 13050): "
                "cudaMemcpyBatchAsync is a 13.5 runtime entry point");
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0)
        SKIP("no CUDA device to drive a batched copy");

    // COMPILE-TIME gate, then the runtime one above. A runtime SKIP cannot
    // protect a body that names a type the headers do not declare, and this
    // body used to be exactly that: on the Orin's 12.6 headers it failed to
    // compile before any SKIP could run, so the guard target was red at the very
    // floor it exists to defend (measured 2026-12-07).
#if CUDART_VERSION >= 13010

    // MEASURED (P4, 2026-12-05): the RUNTIME declaration is 8 parameters —
    //   (dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream)
    // `failIdx` exists in the DRIVER API (cuMemcpyBatchAsync) only, despite the
    // corpus describing a 9-parameter runtime call. Do not add a failIdx
    // argument here: on 13.5.37 that is a compile error, and THIS CALL is the
    // assertion that the arity is what the facade assumes.
    //
    // The stream must not be the legacy NULL stream (measured: NULL returns
    // cudaErrorInvalidValue even for count == 0).
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);

    void *a = nullptr, *b = nullptr;
    REQUIRE(cudaMalloc(&a, 4096) == cudaSuccess);
    REQUIRE(cudaMalloc(&b, 4096) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(a, 0xAA, 4096, stream) == cudaSuccess);

    void *dsts[1] = {b};
    const void *srcs[1] = {a};
    size_t sizes[1] = {4096};
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attrsIdxs[1] = {0};

    const cudaError_t e = cudaMemcpyBatchAsync(dsts, srcs, sizes, 1, &attr,
                                               attrsIdxs, 1, stream);
    INFO("cudaMemcpyBatchAsync -> " << cudaGetErrorName(e));
    REQUIRE(e == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    // The bytes really moved, so this is not a "the call returned 0" check.
    unsigned char got[8] = {0};
    REQUIRE(cudaMemcpy(got, b, sizeof(got), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    for (unsigned char v : got) REQUIRE(v == 0xAA);

    // DuringApiCall is rejected INSIDE capture (measured P6). Pinned here so the
    // facade's "Stream only in capture" precondition rests on a live fact.
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
            cudaSuccess);
    cudaMemcpyAttributes capture_attr{};
    capture_attr.srcAccessOrder = cudaMemcpySrcAccessOrderDuringApiCall;
    const cudaError_t cap =
        cudaMemcpyBatchAsync(dsts, srcs, sizes, 1, &capture_attr, attrsIdxs, 1,
                             stream);
    INFO("DuringApiCall in capture -> " << cudaGetErrorName(cap));
    REQUIRE(cap == cudaErrorInvalidValue);
    cudaGraph_t graph = nullptr;
    REQUIRE(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
    if (graph != nullptr) REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);

    REQUIRE(cudaFree(a) == cudaSuccess);
    REQUIRE(cudaFree(b) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
#else
    // Below the floor the surface does not exist, so there is nothing to drive.
    // The SKIP above already reported it at run time; this arm exists so the
    // translation unit compiles at 12.6 instead of failing on the identifiers.
    SUCCEED("batched-copy surface absent: CUDART_VERSION " << CUDART_VERSION
            << " < " << cuda_toolkit::kFirstBatchedCopyRuntime);
#endif
}

// ── CUDA 13.5: the top-k surface, and what the gate says about it ──────────
TEST_CASE("cuda_toolkit_guard: the 13.5 top-k header exists where the gate says",
          "[cuda_toolkit_guard]") {
    if (!cuda_toolkit::RuntimeSupportsBatchedTopK(CUDART_VERSION)) {
        SKIP("CUDART_VERSION " << CUDART_VERSION
             << " is below the top-k surface (13.5 / 13050): "
                "cub/device/device_batched_topk.cuh does not exist there");
    }
#if !LSX_HAS_BATCHED_TOPK
    FAIL("runtime claims the 13.5 top-k surface but "
         "cub/device/device_batched_topk.cuh is not includable — the header "
         "path moved or the CCCL layout changed");
#else
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0)
        SKIP("no CUDA device to ask the eligibility gate about");

    cudaDeviceProp prop{};
    REQUIRE(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    const auto target =
        lsxcommon::hw::TargetFromComputeCapability(prop.major, prop.minor);
    const auto backend = lsxcommon::TopKBackendEligible(
        target, CUDART_VERSION, CCCL_VERSION);
    INFO("device 0: " << prop.name << " CC " << prop.major << "." << prop.minor
                      << " -> target '" << target.Id() << "', CCCL "
                      << CCCL_VERSION << ", backend "
                      << (backend == lsxcommon::TopKBackend::kCubBatched
                              ? "kCubBatched"
                              : "kLegacyKernel"));

    if (prop.major < 9) {
        // CC 8.x: the deterministic mode is unsupported by contract, not slow.
        REQUIRE(backend == lsxcommon::TopKBackend::kLegacyKernel);
    } else {
        // MEASURED FACT (P7, 2026-12-05): CCCL 3.5.0 implements only
        // (not_guaranteed, unspecified, unsorted). The deterministic + sorted
        // configuration is static_assert-rejected and the implemented mode
        // picks a different SET at a tie. So on Hopper-or-newer with CCCL
        // 3.5.0 the gate must still answer legacy; a build that drops the
        // constant without re-measuring turns this into a red that says so.
        if (CCCL_VERSION < lsxcommon::kFirstCcclWithDeterministicBatchedTopK)
            REQUIRE(backend == lsxcommon::TopKBackend::kLegacyKernel);
        else
            REQUIRE(backend == lsxcommon::TopKBackend::kCubBatched);
    }
#endif
}
