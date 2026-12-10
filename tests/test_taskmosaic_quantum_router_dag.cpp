#include <catch2/catch_test_macros.hpp>
#include <lsxtaskmosaic/quantum_types.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

namespace fs = std::filesystem;

std::string LowerAscii(std::string text)
{
    for (char &c : text)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return text;
}

bool ContainsBanned(const std::string &lowered, const std::string &stem)
{
    return lowered.find(stem) != std::string::npos;
}

std::string ReadFile(const fs::path &path)
{
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

std::string Join(const std::vector<std::string> &lines)
{
    std::string out;
    for (const auto &line : lines) out += line + "\n";
    return out;
}

}  // namespace

using namespace taskmosaic::quantum;

TEST_CASE("quantum types: the micro unit is an integer", "[taskmosaic][quantum]")
{
    CHECK(kMicro == 1000000);
    QuantumMeasurementResult r;
    r.probabilities_micros["11"] = 500000;
    r.probabilities_micros["00"] = 500000;
    REQUIRE(r.probabilities_micros.size() == 2);
    CHECK(r.probabilities_micros.begin()->first == "00");
}

TEST_CASE("quantum core: vendor and transport vocabulary is absent",
          "[taskmosaic][quantum]")
{
    // Positive controls: a scanner that cannot fire proves nothing.
    CHECK(ContainsBanned(LowerAscii("cudaq::cudaq"), "cudaq"));
    CHECK(ContainsBanned(LowerAscii("CUDAQ_"), "cudaq"));
    CHECK_FALSE(ContainsBanned(LowerAscii("execution_config_json"), "cudaq"));

    const std::vector<std::string> stems = {
        "cuda", "cudaq", "qcuda", "rtx5090", "epyc", "jetson",
        "custatevec", "cutensornet", "nvidia", "tensornet",
        "iostream", "printf"};

    const fs::path root{LSX_SOURCE_DIR};
    const fs::path base = root / "libs" / "taskmosaic";
    REQUIRE(fs::exists(base));

    std::vector<std::string> violations;
    std::size_t scanned = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(base, ec), end; it != end;
         it.increment(ec)) {
        if (ec) break;
        if (!it->is_regular_file()) continue;
        const std::string name = it->path().filename().string();
        const std::string ext = it->path().extension().string();
        const bool wanted = ext == ".h" || ext == ".cpp" ||
                            name == "CMakeLists.txt";
        if (!wanted) continue;
        ++scanned;
        const std::string lowered = LowerAscii(ReadFile(it->path()));
        for (const auto &stem : stems)
            if (ContainsBanned(lowered, stem))
                violations.push_back(it->path().string() + ": " + stem);
    }

    INFO("scanned " << scanned << " files");
    INFO("violations:\n" << Join(violations));
    CHECK(scanned > 0);
    CHECK(violations.empty());
}