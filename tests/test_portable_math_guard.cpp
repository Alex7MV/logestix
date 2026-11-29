// Portable <cmath> guard (host-only static scan).
//
// BUG CLASS: `std::sqrtf(x)`, `std::expf(x)` — the C99 float-suffixed math
// functions are declared in the global namespace by <math.h>, NOT as members of
// `std`. C++ supplies float overloads of the UNSUFFIXED names instead
// (`std::sqrt`/`std::exp` take a float and return a float), which are bit-for-bit
// the same operation. So `std::sqrtf` is a spelling that some standard libraries
// never declare.
//
// Found on the Jetson build: `tests/test_glm_moe_moe_compute.cpp` used
// `std::sqrtf` and `tests/test_deepseek_moe_moe.cu` used `std::expf`. GCC 11's
// libstdc++ rejects both ("'sqrtf' is not a member of 'std'"), and it is not an
// ARM-specific quirk: it is a standard-conformance matter that only shows up on a
// standard library that does not carry the extension. Measured on this host,
// G++ 11.4 / C++20, of the C99 names only hypotf/fminf/fmaxf/copysignf happen to
// resolve under `std::`; sqrtf, expf, logf, sinf, cosf, tanf, asinf, acosf,
// atanf, atan2f, powf, ceilf, floorf, roundf, truncf, fmodf, cbrtf, expm1f,
// log1pf, log2f, log10f, sinhf, coshf, tanhf, erff, fabsf, nearbyintf, rintf and
// ldexpf do not. Depending on the four survivors is depending on an extension, so
// the rule below forbids the whole family: the unsuffixed overload always exists
// and always does the same arithmetic.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

// `std::<name>f` for every C99 float math function. Deliberately broad: the
// point is portability, and the unsuffixed overload is always the right answer.
const std::regex kBadSpelling(
    R"(\bstd::(?:sqrt|exp|log|sin|cos|tan|asin|acos|atan|atan2|pow|ceil|floor)"
    R"(|round|trunc|fmod|hypot|cbrt|expm1|log1p|log2|log10|sinh|cosh|tanh|erf)"
    R"(|fabs|nearbyint|rint|ldexp|copysign)f\b)");

// Host TUs must not call `rsqrtf` either. It is a glibc/CUDA extension, not
// standard C, and it is absent from some toolchains outright: on aarch64 GCC 11
// (JetPack 6.2.1) no include path declares it, in any -std mode, so
// test_glm_moe_full_compute.cpp and test_glm_moe_inference.cpp failed to build
// with "'rsqrtf' was not declared in this scope". On x86 it happens to be a
// visible glibc extension, which is why the desktop build never noticed.
//
// The replacement is bit-identical, not merely close: glibc implements rsqrtf as
// 1.0f/sqrtf(x) (s_rsqrt_template.c), which is the spelling the tree's own
// lsx_device_math.h cites when it mirrors the device math on the host.
//
// Device TUs (.cu) keep calling rsqrtf — nvcc declares it, and there it maps to
// the hardware instruction. This rule is therefore scoped to host TUs: .cpp
// always, and a header only when it carries no device code (a `__device__` /
// `__global__` header such as qwen_device_math.h is device-facing by definition
// and is reached from .cu TUs, where rsqrtf is the right call).
const std::regex kBadHostRsqrt(R"((^|[^A-Za-z0-9_])rsqrtf\s*\()");

bool IsHostTu(const fs::path &p, const std::string &text)
{
    const std::string ext = p.extension().string();
    if (ext == ".cpp") return true;
    if (ext != ".h" && ext != ".hpp") return false;
    return text.find("__device__") == std::string::npos &&
           text.find("__global__") == std::string::npos;
}

bool IsScanned(const fs::path &p)
{
    const std::string ext = p.extension().string();
    return ext == ".h" || ext == ".hpp" || ext == ".cuh" || ext == ".cu" ||
           ext == ".cpp";
}

// Line comments, block comments and string/char literals removed. Comments
// because a comment EXPLAINING the rule (the one above, or the device-math tables
// that list `std::sqrtf` as a symbol being emulated) is not a violation of it;
// literals because this file's own cases pass the offending spelling as a
// `const char *` to the regex, and a name inside a string is never a call.
std::string StripCommentsAndLiterals(const std::string &text)
{
    std::string out;
    out.reserve(text.size());
    bool line_comment = false;
    bool block_comment = false;
    char quote = '\0';
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        const char n = i + 1 < text.size() ? text[i + 1] : '\0';
        if (quote) {
            if (c == '\\') {
                ++i;            // skip the escaped character
                continue;
            }
            if (c == quote) quote = '\0';
            continue;
        }
        if (line_comment) {
            if (c == '\n') {
                line_comment = false;
                out.push_back('\n');
            }
            continue;
        }
        if (block_comment) {
            if (c == '*' && n == '/') {
                block_comment = false;
                ++i;
            } else if (c == '\n') {
                out.push_back('\n');
            }
            continue;
        }
        if (c == '/' && n == '/') {
            line_comment = true;
            ++i;
            continue;
        }
        if (c == '/' && n == '*') {
            block_comment = true;
            ++i;
            continue;
        }
        if (c == '"' || c == '\'') {
            quote = c;
            continue;
        }
        out.push_back(c);
    }
    return out;
}

struct Violation {
    std::string file;
    int line = 0;
    std::string text;
};

std::vector<Violation> ScanTree()
{
    std::vector<Violation> out;
    const fs::path root(LSX_SOURCE_DIR);
    for (const char *dir : {"libs", "apps", "tests"}) {
        std::error_code ec;
        const fs::path base = root / dir;
        if (!fs::exists(base, ec)) continue;
        for (auto &e : fs::recursive_directory_iterator(base, ec)) {
            if (!e.is_regular_file() || !IsScanned(e.path())) continue;
            std::ifstream in(e.path());
            std::ostringstream ss;
            ss << in.rdbuf();
            const std::string text = StripCommentsAndLiterals(ss.str());
            const bool host = IsHostTu(e.path(), text);
            std::istringstream lines(text);
            std::string line;
            int no = 0;
            while (std::getline(lines, line)) {
                ++no;
                if (std::regex_search(line, kBadSpelling) ||
                    (host && std::regex_search(line, kBadHostRsqrt)))
                    out.push_back({e.path().string(), no, line});
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const Violation &a, const Violation &b) {
        return a.file != b.file ? a.file < b.file : a.line < b.line;
    });
    return out;
}

} // namespace

TEST_CASE("portable math: no `std::<name>f` (C99 names are not in namespace std)",
          "[portability][guard]")
{
    const auto bad = ScanTree();
    std::string listed;
    for (const auto &v : bad)
        listed += v.file + ":" + std::to_string(v.line) + ": " + v.text + "\n";
    INFO("C99 float-suffixed math names under std:: (use the unsuffixed overload, "
         "which is the float overload):\n"
         << listed);
    CHECK(bad.empty());
}

TEST_CASE("portable math: host TUs do not call rsqrtf",
          "[portability][guard]")
{
    // Scoped to .cpp/.h: nvcc declares rsqrtf for device TUs, and there it is the
    // hardware instruction. On a host TU it is a glibc extension that aarch64 GCC
    // 11 does not provide at all.
    std::vector<Violation> host_bad;
    for (const auto &v : ScanTree())
        if (fs::path(v.file).extension() != ".cu" &&
            fs::path(v.file).extension() != ".cuh")
            host_bad.push_back(v);

    std::string listed;
    for (const auto &v : host_bad)
        listed += v.file + ":" + std::to_string(v.line) + ": " + v.text + "\n";
    INFO("rsqrtf in a host translation unit (use 1.0f / std::sqrt(x), which glibc's "
         "rsqrtf is implemented as):\n"
         << listed);
    CHECK(host_bad.empty());

    // The rule recognises its two shapes and stays out of identifiers that merely
    // end in `rsqrtf` (lsx_device_math.h defines RsqrtfGlibc).
    CHECK(std::regex_search("return rsqrtf(v);", kBadHostRsqrt));
    CHECK(std::regex_search("const float inv = rsqrtf(ss / n + eps);",
                            kBadHostRsqrt));
    CHECK_FALSE(std::regex_search("return RsqrtfGlibc(v);", kBadHostRsqrt));
    CHECK_FALSE(std::regex_search("using lsxcommon::device::RsqrtfGlibc;",
                                  kBadHostRsqrt));
    CHECK_FALSE(std::regex_search("return 1.0f / std::sqrt(v);", kBadHostRsqrt));
}

TEST_CASE("portable math: the scan recognises the spelling it forbids",
          "[portability][guard]")
{
    // The guard is a text scan, so a broken regex would pass vacuously. These
    // pin the two shapes that actually failed the Jetson build, plus the
    // near-misses that must stay legal.
    CHECK(std::regex_search("1.0f / std::sqrtf(x);", kBadSpelling));
    CHECK(std::regex_search("std::expf(-gv)", kBadSpelling));
    CHECK(std::regex_search("std::powf(a, b)", kBadSpelling));

    // Correct spellings: the float overload of the unsuffixed name, the C names
    // in the global namespace, and the IEEE comparison/rounding helpers.
    CHECK_FALSE(std::regex_search("std::sqrt(x)", kBadSpelling));
    CHECK_FALSE(std::regex_search("std::exp(x)", kBadSpelling));
    CHECK_FALSE(std::regex_search("::sqrtf(x)", kBadSpelling));
    CHECK_FALSE(std::regex_search("sqrtf(x)", kBadSpelling));
    CHECK_FALSE(std::regex_search("std::fminf(a, b)", kBadSpelling));
    CHECK_FALSE(std::regex_search("std::isfinite(x)", kBadSpelling));

    // A member call on an unrelated type must not match.
    CHECK_FALSE(std::regex_search("config.sqrtf()", kBadSpelling));
}
