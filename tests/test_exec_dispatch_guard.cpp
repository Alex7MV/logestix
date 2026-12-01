// Structural guard: device code does not read device properties directly.
//
// Why this exists. Kernel choice is an EXECUTION decision, and every such
// decision must come from lsxcommon::exec::ResolveExecPlan(hw::HardwareTarget) —
// the one table where an arch row lives (Task 17a). A raw
// `prop.major == 12` / `prop.multiProcessorCount` / `prop.name` test inside a
// kernel TU is the failure mode this guard forbids, for three reasons:
//
//   * it makes a new architecture a hunt through `*_inference.cu` files instead
//     of one row in one table;
//   * `prop.name`/SM-count tests are device-instance decisions dressed up as
//     capability decisions, so two cards of the same target can take different
//     numeric paths (numeric-contract §1.1.4);
//   * a code path that needs `prop.multiProcessorCount` to be correct is
//     implicitly sized for one machine.
//
// Scope: every `.cu`/`.cuh` under libs/ (the whole device surface, which already
// includes every `*_inference.cu`) plus any `*_inference.cu` anywhere in libs/.
// Comments are stripped first, so documenting the ban is allowed.
//
// The two legitimate readers of `cudaDeviceProp` are host TUs —
// `hardware_target.cpp` (the one probe, feeding hw::ActiveTarget) and
// `exec_dispatch.cpp` (the table). Both are `.cpp` and therefore outside this
// scan by construction, not by allowlist: a stale allowlist is how a guard
// quietly stops guarding.
#include <catch2/catch_all.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

const std::vector<std::string> &ForbiddenSpellings()
{
    static const std::vector<std::string> v = {
        "cudaGetDeviceProperties",   // the fetch
        "cudaDeviceProp",            // the struct
        "cudaDeviceGetAttribute",    // the equivalent query
        "multiProcessorCount",       // instance count used as a capability
        "prop.name",                 // model name used as a capability
        "prop.major",                // capability spelled at the call site
        "prop.minor",
    };
    return v;
}

bool IsDeviceSource(const fs::path &p)
{
    const auto ext = p.extension().string();
    return ext == ".cu" || ext == ".cuh";
}

std::vector<fs::path> DeviceSources(const fs::path &root)
{
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto &entry : fs::recursive_directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        if (!IsDeviceSource(entry.path())) continue;
        out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string ReadFile(const fs::path &p)
{
    std::ifstream in(p);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Drop `//` and `/* */` so a documented mention is not a use.
std::string StripComments(const std::string &s)
{
    std::string out;
    out.reserve(s.size());
    bool line = false, block = false, str = false, chr = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        const char n = i + 1 < s.size() ? s[i + 1] : '\0';
        if (line) {
            if (c == '\n') {
                line = false;
                out += c;
            }
            continue;
        }
        if (block) {
            if (c == '*' && n == '/') {
                block = false;
                ++i;
            }
            continue;
        }
        if (str || chr) {
            if (c == '\\') {
                out += c;
                if (n) out += n;
                ++i;
                continue;
            }
            if ((str && c == '"') || (chr && c == '\'')) {
                str = chr = false;
            }
            out += c;
            continue;
        }
        if (c == '/' && n == '/') {
            line = true;
            ++i;
            continue;
        }
        if (c == '/' && n == '*') {
            block = true;
            ++i;
            continue;
        }
        if (c == '"') str = true;
        if (c == '\'') chr = true;
        out += c;
    }
    return out;
}

// `file:line: spelling` for every hit in one file, empty when clean.
std::vector<std::string> ViolationsIn(const fs::path &p)
{
    std::vector<std::string> hits;
    const std::string text = StripComments(ReadFile(p));
    size_t line = 1;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        const std::string row = text.substr(start, end - start);
        for (const auto &bad : ForbiddenSpellings()) {
            if (row.find(bad) != std::string::npos) {
                hits.push_back(p.string() + ":" + std::to_string(line) + ": " +
                               bad);
            }
        }
        ++line;
        start = end + 1;
    }
    return hits;
}

} // namespace

TEST_CASE("no device source reads device properties directly")
{
    const fs::path libs = fs::path(LSX_SOURCE_DIR) / "libs";
    REQUIRE(fs::exists(libs));
    std::vector<std::string> all;
    const auto files = DeviceSources(libs);
    REQUIRE(files.size() > 10);  // the scan found the tree it expected
    for (const auto &f : files) {
        const auto hits = ViolationsIn(f);
        all.insert(all.end(), hits.begin(), hits.end());
    }
    for (const auto &h : all) INFO(h);
    CHECK(all.empty());
}

TEST_CASE("the scanner can fail: a raw check is reported, a comment is not")
{
    const fs::path dir =
        fs::temp_directory_path() / "lsx_exec_dispatch_guard_selfcheck";
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "dirty_inference.cu");
        f << "// prop.major is not allowed, but this is a comment\n";
        f << "cudaDeviceProp prop{};\n";
        f << "if (prop.major != 12) return cudaErrorNotSupported;\n";
        f << "const int sms = prop.multiProcessorCount;\n";
    }
    const auto hits = ViolationsIn(dir / "dirty_inference.cu");
    REQUIRE(hits.size() == 3);  // cudaDeviceProp, prop.major, multiProcessorCount
    CHECK(hits[0].find("dirty_inference.cu:2") != std::string::npos);
    CHECK(hits[1].find("prop.major") != std::string::npos);

    {
        std::ofstream f(dir / "clean_inference.cu");
        f << "/* historic note: prop.name used to pick a kernel here */\n";
        f << "const auto &plan = exec::ActiveExecPlan();\n";
        f << "if (!plan.tc_nvfp4) return cudaErrorNotSupported;\n";
    }
    CHECK(ViolationsIn(dir / "clean_inference.cu").empty());
    fs::remove_all(dir);
}

// ── The host CPUID rule: one raw probe, in the kernel layer ───────────────
//
// `__builtin_cpu_supports` / cpuid answers "does THIS machine have AVX-512",
// which is an execution decision, so it belongs next to the table that consumes
// it — exactly like the device properties above. Two sites would let the FFN and
// the plan disagree about the host they are on (one cached at the first call, the
// other re-probed), and the disagreement would show up as a hybrid that plans a
// CPU path the kernel cannot run, or the reverse.
//
// Scope: every host source under libs/ and apps/. The ONE allowed prober is
// hardware_target.cpp — the tree's existing single CPUID, which feeds
// hw::ActiveCpuTarget(). Everything else, including the AVX-512 kernel layer
// itself and exec_dispatch.cpp, must ASK it rather than re-probe.
namespace {

bool IsHostSource(const fs::path &p)
{
    const auto ext = p.extension().string();
    return ext == ".cpp" || ext == ".cc";
}

std::vector<fs::path> HostSources(const fs::path &root)
{
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto &entry : fs::recursive_directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        if (!IsHostSource(entry.path())) continue;
        out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Returns the offending files for `root`, given the one file allowed to probe.
std::vector<std::string> RawCpuProbes(const fs::path &root,
                                      const std::string &allowed_name)
{
    std::vector<std::string> offenders;
    for (const auto &p : HostSources(root)) {
        if (p.filename() == allowed_name) continue;
        const std::string src = StripComments(ReadFile(p));
        if (src.find("__builtin_cpu_supports") != std::string::npos ||
            src.find("__cpuid") != std::string::npos ||
            src.find("__get_cpuid") != std::string::npos)
            offenders.push_back(p.filename().string());
    }
    return offenders;
}

} // namespace

TEST_CASE("only the AVX-512 kernel layer probes the host CPU") {
    const fs::path libs = fs::path(LSX_SOURCE_DIR) / "libs";
    const fs::path apps = fs::path(LSX_SOURCE_DIR) / "apps";
    const auto lib_offenders = RawCpuProbes(libs, "hardware_target.cpp");
    const auto app_offenders = RawCpuProbes(apps, "hardware_target.cpp");
    for (const auto &f : lib_offenders) INFO("libs/" << f);
    for (const auto &f : app_offenders) INFO("apps/" << f);
    REQUIRE(lib_offenders.empty());
    REQUIRE(app_offenders.empty());
}

TEST_CASE("the host CPUID scanner can fail: a raw probe is reported") {
    // Positive and negative fixtures, so a scanner that rotted into always-empty
    // is caught rather than trusted.
    const fs::path tmp = fs::temp_directory_path() / "lsx-cpuid-scan-test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    {
        std::ofstream f(tmp / "bad.cpp");
        f << "bool x(){ return __builtin_cpu_supports(\"avx512f\"); }\n";
    }
    {
        std::ofstream f(tmp / "fine.cpp");
        f << "// __builtin_cpu_supports is documented here, not called.\n"
             "bool x(){ return cpu::moe::HostHasAvx512(); }\n";
    }
    const auto offenders = RawCpuProbes(tmp, "hardware_target.cpp");
    REQUIRE(offenders.size() == 1);
    CHECK(offenders[0] == "bad.cpp");
    fs::remove_all(tmp, ec);
}
