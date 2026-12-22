#include <catch2/catch_test_macros.hpp>
#include "cli.h"

#include <string>
#include <vector>

namespace {

std::vector<char *> MakeArgv(const std::vector<std::string> &storage) {
    std::vector<char *> argv;
    argv.reserve(storage.size());
    for (const std::string &s : storage)
        argv.push_back(const_cast<char *>(s.c_str()));
    return argv;
}

lsxbenchmark::BenchmarkCliArgs Parse(const std::vector<std::string> &args) {
    std::vector<char *> argv = MakeArgv(args);
    return lsxbenchmark::ParseBenchmarkCliArgs(static_cast<int>(argv.size()),
                                               argv.data());
}

} // namespace

TEST_CASE("lsxbenchmark cli: defaults to bench mode on the vault model",
          "[lsxbenchmark][cli]") {
    const lsxbenchmark::BenchmarkCliArgs a = Parse({"lsxbenchmark"});
    REQUIRE(a.bench);
    REQUIRE_FALSE(a.selfcheck);
    REQUIRE_FALSE(a.bit_exact);
    REQUIRE(a.max_gen == 2048);
    REQUIRE(a.prompt == "The capital of France is");
    // The default is a model IDENTITY, not a path: the store is org-nested
    // (`<root>/<org>/<model>`), so a path built here would drop the org — the
    // old default did and pointed at a directory that never exists. Resolve
    // turns this name into the artifact.
    REQUIRE(a.model_path == "deepseek-v4-flash");
    REQUIRE(a.model_path.find('/') == std::string::npos);
}

TEST_CASE("lsxbenchmark cli: --selfcheck selects verification mode",
          "[lsxbenchmark][cli]") {
    const lsxbenchmark::BenchmarkCliArgs a = Parse({"lsxbenchmark", "--selfcheck"});
    REQUIRE(a.selfcheck);
    REQUIRE_FALSE(a.bench);
    REQUIRE_FALSE(a.bit_exact);
}

TEST_CASE("lsxbenchmark cli: --bit-exact pins the deterministic scalar mode",
          "[lsxbenchmark][cli]") {
    const lsxbenchmark::BenchmarkCliArgs a =
        Parse({"lsxbenchmark", "--selfcheck", "--bit-exact"});
    REQUIRE(a.selfcheck);
    REQUIRE(a.bit_exact);

    const lsxbenchmark::BenchmarkCliArgs b =
        Parse({"lsxbenchmark", "--bench", "--bit-exact"});
    REQUIRE(b.bench);
    REQUIRE(b.bit_exact);
}

TEST_CASE("lsxbenchmark cli: bench options parse", "[lsxbenchmark][cli]") {
    const lsxbenchmark::BenchmarkCliArgs a = Parse(
        {"lsxbenchmark", "--model", "/tmp/model_x", "--bench", "--prompt", "hi",
         "--max-gen", "7"});
    REQUIRE(a.model_path == "/tmp/model_x");
    REQUIRE(a.bench);
    REQUIRE(a.prompt == "hi");
    REQUIRE(a.max_gen == 7);
}

TEST_CASE("lsxbenchmark cli: --det-selfcheck selects verification mode",
          "[lsxbenchmark][cli]") {
    const lsxbenchmark::BenchmarkCliArgs a =
        Parse({"lsxbenchmark", "--det-selfcheck"});
    REQUIRE(a.det_selfcheck);
    REQUIRE_FALSE(a.bench);
    REQUIRE_FALSE(a.selfcheck);
    REQUIRE_FALSE(a.fsi_selfcheck);
    REQUIRE_FALSE(a.code_selfcheck);
}

TEST_CASE("lsxbenchmark cli: --tool-selfcheck selects verification mode",
          "[lsxbenchmark][cli]") {
    const lsxbenchmark::BenchmarkCliArgs a =
        Parse({"lsxbenchmark", "--tool-selfcheck"});
    REQUIRE(a.tool_selfcheck);
    REQUIRE_FALSE(a.bench);
    REQUIRE_FALSE(a.selfcheck);
    REQUIRE_FALSE(a.fsi_selfcheck);
    REQUIRE_FALSE(a.code_selfcheck);
    REQUIRE_FALSE(a.det_selfcheck);
    REQUIRE_FALSE(a.mcp_selfcheck);
}

TEST_CASE("lsxbenchmark cli: unknown flags are silently ignored",
          "[lsxbenchmark][cli]") {
    const lsxbenchmark::BenchmarkCliArgs a = Parse(
        {"lsxbenchmark", "--fast-math", "--calibrate", "--wat"});
    REQUIRE(a.bench);
    REQUIRE_FALSE(a.selfcheck);
    REQUIRE_FALSE(a.bit_exact);
    REQUIRE(a.max_gen == 2048);
}
