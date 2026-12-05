// cuda_toolkit_guard's rules, testable where no toolkit is installed.
//
// The guard itself is a `.cu` file: it reads CUDART_VERSION, touches cuda_fp4.h
// and enumerates devices, so "does it accept CUDA 12.6 now" could only be proven
// on a JetPack machine — which is exactly the machine a change to the guard
// cannot assume. Splitting the arithmetic into test_cuda_toolkit_rules.h makes
// threshold checkable here (any host, any toolkit), and the two structural cases
// below pin the things that made the guard Blackwell-specific: a bare
// `#include <cuda_fp4.h>`, a major-equality clause, and a device-class check that
// re-derives the supported set instead of asking the capability table.
//
// The scan is the right tool for the structural half — "does this file name a
// constant" is a property of the text — while "is 12.6 above the floor" is a
// property of an evaluation, so it is a function call.
#include <catch2/catch_test_macros.hpp>

#include "test_cuda_toolkit_rules.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using cuda_toolkit::CcclBandProblem;
using cuda_toolkit::kFp4HeaderRuntime;
using cuda_toolkit::kMinCudaRuntime;
using cuda_toolkit::RuntimeFloorProblem;

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

// Handed in by tests/CMakeLists.txt from the SAME variables the configure-time
// guard uses (root CMakeLists.txt), so a drift between the two is a red test.
#ifndef LSX_CCCL_VERSION_MIN
#error "tests/CMakeLists.txt must pass LSX_CCCL_VERSION_MIN"
#endif
#ifndef LSX_CCCL_VERSION_MAX
#error "tests/CMakeLists.txt must pass LSX_CCCL_VERSION_MAX"
#endif

namespace {

std::string ReadFile(const fs::path &p)
{
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Line comments out, so a comment that EXPLAINS the old rule is not read as the
// rule. (This file's own subject matter is full of both.)
std::string StripLineComments(const std::string &text)
{
    std::string out;
    out.reserve(text.size());
    bool comment = false;
    for (size_t i = 0; i < text.size(); ++i) {
        if (comment) {
            if (text[i] == '\n') {
                comment = false;
                out.push_back('\n');
            }
            continue;
        }
        if (text[i] == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            comment = true;
            ++i;
            continue;
        }
        out.push_back(text[i]);
    }
    return out;
}

fs::path GuardFile()
{
    return fs::path(LSX_SOURCE_DIR) / "tests" / "test_cuda_toolkit_guard.cu";
}

} // namespace

// ── The threshold itself ──────────────────────────────────────────────────

TEST_CASE("toolkit rules: the floor is CUDA 12.6, not a vendor release",
          "[cuda_toolkit_rules]") {
    // 12.6 = JetPack 6.2.1 on Orin. Both supported toolkits are above it.
    CHECK(kMinCudaRuntime == 12060);
    CHECK(RuntimeFloorProblem(12060).empty());
    CHECK(RuntimeFloorProblem(12080).empty());
    CHECK(RuntimeFloorProblem(13050).empty());   // this x86 host
    CHECK(RuntimeFloorProblem(14000).empty());   // no upper bound: not this rule's job
    // Below the floor the message names both numbers so the operator knows what
    // to install, rather than reading "unsupported".
    const auto below = RuntimeFloorProblem(12050);
    CHECK_FALSE(below.empty());
    CHECK(below.find("12.5") != std::string::npos);
    CHECK(below.find("12.6") != std::string::npos);
    CHECK_FALSE(RuntimeFloorProblem(11080).empty());
    CHECK_FALSE(RuntimeFloorProblem(0).empty());
}

TEST_CASE("toolkit rules: the CCCL band spans both supported toolkit families",
          "[cuda_toolkit_rules]") {
    // Two toolkit families build this tree: JetPack 6.2.1 / CUDA 12.6 on Orin
    // (bundles CCCL 2.5.0) and CUDA 13.2-13.5 on x86 (bundles CCCL 3.2-3.5).
    // A band whose floor sat at 3.2.0 refused the JetPack toolkit at configure
    // time, so the floor moves down to the JetPack bundle — the same place the
    // CUDA-runtime floor sits (kMinCudaRuntime == 12060), for the same reason.
    CHECK(cuda_toolkit::kCcclFloor == 2005000);
    CHECK(cuda_toolkit::kCcclCeiling == 3006000);

    // Both validated toolkits inside the band.
    CHECK(CcclBandProblem(2005000).empty());   // JetPack 6.2.1 / CUDA 12.6
    CHECK(CcclBandProblem(3002000).empty());   // CUDA 13.2
    CHECK(CcclBandProblem(3005000).empty());   // CUDA 13.5

    // Below the floor and at/above the ceiling are refused, and the message
    // names the numbers so the operator learns what to install instead.
    const auto stale = CcclBandProblem(2004000);
    CHECK_FALSE(stale.empty());
    CHECK(stale.find("2005000") != std::string::npos);
    const auto ahead = CcclBandProblem(3006000);
    CHECK_FALSE(ahead.empty());
    CHECK(ahead.find("3006000") != std::string::npos);

    // ONE source of truth: the numbers the root CMakeLists.txt hands to the
    // configure-time guard (and to test_core's STATIC_REQUIREs) must be these,
    // or the two halves of the guard drift apart silently.
    CHECK(LSX_CCCL_VERSION_MIN == cuda_toolkit::kCcclFloor);
    CHECK(LSX_CCCL_VERSION_MAX == cuda_toolkit::kCcclCeiling);
}

TEST_CASE("toolkit rules: the fp4 header threshold is a fact about the header",
          "[cuda_toolkit_rules]") {
    // cuda_fp4.h arrived in 12.8. The GATE is `__has_include` (see the header);
    // this constant exists so a SKIP can explain itself, and it must therefore
    // agree with what the guard says.
    CHECK(kFp4HeaderRuntime == 12080);
    CHECK_FALSE(cuda_toolkit::kFp4HeaderExpectedAt(12060));
    CHECK(cuda_toolkit::kFp4HeaderExpectedAt(12080));
    CHECK(cuda_toolkit::kFp4HeaderExpectedAt(13050));
}

// ── CUDA 13.5 surfaces: availability vs eligibility ────────────────────────

TEST_CASE("toolkit rules: the 13.5 batched-copy and top-k surfaces appear at 13.5",
          "[cuda_toolkit_rules]") {
    // These two rules answer "does this RUNTIME ship the surface", which is the
    // compile-surface half. They do not answer "may this TARGET run it" — that
    // is TopKBackendEligible (lsxcommon/topk_backend.h), and the separation is
    // the design's "one gate, two layers".
    using cuda_toolkit::kFirstBatchedCopyRuntime;
    using cuda_toolkit::kFirstBatchedTopKSurfaceRuntime;
    using cuda_toolkit::RuntimeSupportsBatchedCopies;
    using cuda_toolkit::RuntimeSupportsBatchedTopK;

    // MEASURED across every toolkit installed here on 2026-12-05. The two
    // surfaces do NOT arrive together: the copy family is declared in 13.1
    // already (8 parameters, which is why a 9-argument call never compiled), while
    // `device_batched_topk.cuh` is absent in 13.1/13.2/13.3 and present in 13.5.
    CHECK(kFirstBatchedCopyRuntime == 13010);
    CHECK(kFirstBatchedTopKSurfaceRuntime == 13050);

    // Copies: present from 13.1 up. Below that nothing here can be measured, so
    // the Orin's 12.6 takes the fallback rather than a guess.
    CHECK_FALSE(RuntimeSupportsBatchedCopies(12060)); // Orin / JetPack 6.2.1
    CHECK_FALSE(RuntimeSupportsBatchedCopies(13000));
    CHECK(RuntimeSupportsBatchedCopies(13010));       // 13.1 headers measured
    CHECK(RuntimeSupportsBatchedCopies(13020));
    CHECK(RuntimeSupportsBatchedCopies(13030));
    CHECK(RuntimeSupportsBatchedCopies(13040));       // the 13.4 authoring host
    CHECK(RuntimeSupportsBatchedCopies(13050));       // this host
    CHECK(RuntimeSupportsBatchedCopies(14000));       // forward, no upper bound

    // Top-k: 13.5 is the first toolkit with the header, and it is absent in the
    // three releases before it.
    CHECK_FALSE(RuntimeSupportsBatchedTopK(12060));
    CHECK_FALSE(RuntimeSupportsBatchedTopK(13010));
    CHECK_FALSE(RuntimeSupportsBatchedTopK(13020));
    CHECK_FALSE(RuntimeSupportsBatchedTopK(13030));
    CHECK_FALSE(RuntimeSupportsBatchedTopK(13040));
    CHECK_FALSE(RuntimeSupportsBatchedTopK(13049));
    CHECK(RuntimeSupportsBatchedTopK(13050));
    CHECK(RuntimeSupportsBatchedTopK(14000));

    // The asymmetry is the point, and it is pinned so a future edit cannot
    // "simplify" the two constants back into one: a host can ship batched copies
    // without shipping any batched top-k (13.1 through 13.4 all do).
    CHECK(RuntimeSupportsBatchedCopies(13040));
    CHECK_FALSE(RuntimeSupportsBatchedTopK(13040));
}

TEST_CASE("toolkit rules: the guard proves the 13.5 surfaces without a device",
          "[cuda_toolkit_rules]") {
    // The >= 13050 branches must be exercised by SOMETHING on every host, or
    // they rot unnoticed until the day a 13.5 toolkit is the only one left.
    // `test_cuda_toolkit_guard` is the device-side proof (it includes the real
    // headers); this asserts that proof is still there and still guarded.
    const std::string text = StripLineComments(ReadFile(GuardFile()));
    REQUIRE_FALSE(text.empty());

    // The copy call site: the arity AND the requirement are the assertion.
    CHECK(text.find("cudaMemcpyBatchAsync") != std::string::npos);
    // Measured P4: 8 parameters, no failIdx. A `failIdx` argument here would be
    // a 9-parameter call that does not compile on 13.5.37 — and the corpus said
    // otherwise, which is why it is pinned in text.
    CHECK(text.find("failIdx") == std::string::npos);
    // The top-k header is included through __has_include, so a 12.6/13.4 build
    // is a SKIP rather than a compile error.
    CHECK(text.find("__has_include(<cub/device/device_batched_topk.cuh>)") !=
          std::string::npos);
    // And the eligibility gate is asked, not re-derived.
    CHECK(text.find("TopKBackendEligible") != std::string::npos);
}

// ── The structural half: no Blackwell/toolkit assumption in the guard ─────

TEST_CASE("toolkit rules: cuda_fp4.h is included through __has_include",
          "[cuda_toolkit_rules]") {
    const std::string text = StripLineComments(ReadFile(GuardFile()));
    REQUIRE_FALSE(text.empty());

    // A bare include is a compile error on JetPack 6.2.1 (CUDA 12.6) BEFORE any
    // SKIP can run — the case cannot protect itself from a missing header it
    // needs at preprocessing time.
    CHECK(text.find("__has_include") != std::string::npos);
    CHECK(text.find("#if __has_include(<cuda_fp4.h>)") != std::string::npos);

    // Every appearance of the include must be inside that guard: count them and
    // require the guard to be present at least as often.
    size_t includes = 0;
    for (size_t at = text.find("#include <cuda_fp4.h>"); at != std::string::npos;
         at = text.find("#include <cuda_fp4.h>", at + 1))
        ++includes;
    size_t guards = 0;
    for (size_t at = text.find("#if __has_include(<cuda_fp4.h>)");
         at != std::string::npos;
         at = text.find("#if __has_include(<cuda_fp4.h>)", at + 1))
        ++guards;
    INFO("includes=" << includes << " guards=" << guards);
    CHECK(includes == guards);
}

TEST_CASE("toolkit rules: the guard carries no major-equality or CC clause",
          "[cuda_toolkit_rules]") {
    const std::string text = StripLineComments(ReadFile(GuardFile()));
    REQUIRE_FALSE(text.empty());

    // "CUDART_VERSION / 1000 == 13" fails on JetPack. The floor above is the
    // check; a major equality is a second, contradictory gate.
    CHECK(text.find("CUDART_VERSION / 1000 == 13") == std::string::npos);
    CHECK(text.find("CUDART_VERSION/1000 == 13") == std::string::npos);

    // "prop.major == 12" re-derives the supported device set by hand. The
    // capability table is the authority (hardware_target.h), and the four
    // supported CCs are {12.0, 12.1, 8.6, 8.7} — a literal here fails on a 3090.
    CHECK(text.find("prop.major == 12") == std::string::npos);
    CHECK(text.find("major == 12") == std::string::npos);
    // And it does ask the table, through the shared predicate.
    CHECK(text.find("hw::TargetFromComputeCapability") != std::string::npos);
    CHECK(text.find("hw::Vendor::kUnknown") != std::string::npos);
}

TEST_CASE("toolkit rules: the guard uses the shared floor, not its own copy",
          "[cuda_toolkit_rules]") {
    const std::string text = StripLineComments(ReadFile(GuardFile()));
    // One constant in one place: a second `kMinCudaRuntime` in the .cu would
    // drift from the tested one the first time either moved.
    CHECK(text.find("test_cuda_toolkit_rules.h") != std::string::npos);
    CHECK(text.find("kMinCudaRuntime = ") == std::string::npos);
    CHECK(text.find("RuntimeFloorProblem") != std::string::npos);
}
