// device-TU include guard (host-only static scan).
//
// BUG CLASS: a host-only library that nvcc's device front end cannot parse
// becomes reachable from a .cu/.cuh. Two members of it are known here, and both
// were discovered the hard way:
//
//   * simdjson. Its aarch64 path includes GCC's <arm_neon.h>, whose
//     `__builtin_aarch64_*` spellings the device front end rejects. On JetPack
//     6.2.1 / CUDA 12.6 that is 100 hard errors per translation unit
//     ("identifier __Poly8x8_t is undefined"). It stopped ten device TUs on Orin
//     — two that included simdjson directly and eight more through
//     model.h -> tool_format.h, which leaked the library into its public
//     signatures via two `simdjson::dom::element` helpers. On x86 the same
//     header parses (the SSE/AVX path reaches <immintrin.h>, which nvcc
//     tolerates), so no amount of green CI on the desktop caught it.
//   * spdlog. lsxcommon/log.h states the rule in prose ("NVCC cannot parse
//     spdlog's bundled fmt headers ... .cu files must not include
//     <spdlog/spdlog.h> directly") and nothing machine-checked it.
//
// Host-only code (.cpp/.h) may use both freely — this only forbids reaching them
// from a device TU. The closure is resolved by basename, exactly as
// test_absl_container_guard does: it over-approximates, so "zero hits" is sound.
#include <catch2/catch_test_macros.hpp>

#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

const std::regex kSimpleIncludeRe(R"(^\s*#\s*include\s*[<"]([^">]+)[">])",
                                  std::regex_constants::multiline);

bool IsScanned(const fs::path &p)
{
    const std::string ext = p.extension().string();
    return ext == ".h" || ext == ".hpp" || ext == ".cuh" || ext == ".cu" ||
           ext == ".cpp";
}

std::string ReadFile(const fs::path &p)
{
    std::ifstream in(p);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<std::string> Includes(const std::string &text)
{
    std::vector<std::string> out;
    for (std::sregex_iterator it(text.begin(), text.end(), kSimpleIncludeRe), end;
         it != end; ++it)
        out.push_back((*it)[1].str());
    return out;
}

// One scan of the tree, reused by both rules.
struct Tree {
    std::vector<fs::path> files;
    absl::flat_hash_map<std::string, std::vector<fs::path>> by_name;
    absl::flat_hash_map<std::string, std::vector<std::string>> includes;

    Tree()
    {
        const fs::path root(LSX_SOURCE_DIR);
        for (const char *dir : {"libs", "apps", "tests"}) {
            std::error_code ec;
            const fs::path base = root / dir;
            if (!fs::exists(base, ec)) continue;
            for (auto &e : fs::recursive_directory_iterator(base, ec))
                if (e.is_regular_file() && IsScanned(e.path()))
                    files.push_back(e.path());
        }
        for (const auto &p : files) {
            by_name[p.filename().string()].push_back(p);
            includes[p.string()] = Includes(ReadFile(p));
        }
    }

    // Files that include one of @p poison headers directly.
    absl::flat_hash_set<std::string>
    DirectIncluders(const std::vector<std::string> &poison) const
    {
        absl::flat_hash_set<std::string> out;
        for (const auto &p : files) {
            for (const auto &inc : includes.at(p.string())) {
                const std::string name = fs::path(inc).filename().string();
                if (std::find(poison.begin(), poison.end(), name) != poison.end()) {
                    out.insert(p.string());
                    break;
                }
            }
        }
        return out;
    }

    // Device TUs (.cu/.cuh) that reach any of @p poison, with the first poison
    // file each one reaches (used for the failure message).
    std::vector<std::pair<std::string, std::string>>
    DeviceTusReaching(const std::vector<std::string> &poison) const
    {
        const auto direct = DirectIncluders(poison);
        std::vector<std::pair<std::string, std::string>> out;
        for (const auto &p : files) {
            const std::string ext = p.extension().string();
            if (ext != ".cu" && ext != ".cuh") continue;
            absl::flat_hash_set<std::string> seen;
            std::vector<fs::path> stack{p};
            std::string hit;
            while (!stack.empty() && hit.empty()) {
                const fs::path f = stack.back();
                stack.pop_back();
                if (!seen.insert(f.string()).second) continue;
                if (direct.count(f.string())) {
                    hit = f.string();
                    break;
                }
                for (const auto &nm : includes.at(f.string())) {
                    auto it = by_name.find(fs::path(nm).filename().string());
                    if (it != by_name.end())
                        for (const auto &d : it->second) stack.push_back(d);
                }
            }
            if (!hit.empty()) out.emplace_back(p.string(), hit);
        }
        std::sort(out.begin(), out.end());
        return out;
    }
};

std::string Join(const std::vector<std::pair<std::string, std::string>> &v)
{
    std::string out;
    for (const auto &[cu, via] : v) out += cu + "  <- " + via + "\n";
    return out;
}

} // namespace

TEST_CASE("device TU guard: no .cu/.cuh reaches simdjson",
          "[device_tu][guard]") {
    const Tree tree;
    // Sanity: host code does use simdjson, otherwise the rule is vacuous and
    // would pass even if the scan resolved nothing at all.
    const auto host_users = tree.DirectIncluders({"simdjson.h"});
    REQUIRE_FALSE(host_users.empty());

    const auto bad = tree.DeviceTusReaching({"simdjson.h"});
    INFO("device TUs reaching simdjson.h (nvcc cannot parse <arm_neon.h> on "
         "aarch64):\n"
         << Join(bad));
    CHECK(bad.empty());
}

TEST_CASE("device TU guard: no .cu/.cuh reaches spdlog",
          "[device_tu][guard]") {
    const Tree tree;
    // lsxcommon/log.h is the documented facade; this is the machine check of it.
    const auto host_users = tree.DirectIncluders({"spdlog.h"});
    REQUIRE_FALSE(host_users.empty());

    const auto bad = tree.DeviceTusReaching({"spdlog.h"});
    INFO("device TUs reaching spdlog/spdlog.h (use lsxcommon/log.h instead):\n"
         << Join(bad));
    CHECK(bad.empty());
}
