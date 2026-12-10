#include <catch2/catch_test_macros.hpp>
#include <lsxtaskmosaic/quantum_router_dag.h>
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

namespace {

const char *kBellRequestJson =
    R"J({"schema_version":1,"circuit_id":"bell","num_qubits":2,"depth":2,)J"
    R"J("two_qubit_gates":1,"required_basis":["h","cx"],)J"
    R"J("min_fidelity_micros":900000,"max_latency_us":10000,"shots":10000,)J"
    R"J("seed":1234,"strict_seed":true,"required_tags":["cpu"],)J"
    R"J("operations":[{"gate":"h","targets":[0]},)J"
    R"J({"gate":"cx","controls":[0],"targets":[1]}]})J";

std::string ReplaceOnce(std::string text, const std::string &from,
                        const std::string &to)
{
    const auto at = text.find(from);
    if (at == std::string::npos) return text;
    text.replace(at, from.size(), to);
    return text;
}

std::string ReplaceAll(std::string text, const std::string &from,
                       const std::string &to)
{
    std::size_t at = 0;
    while ((at = text.find(from, at)) != std::string::npos) {
        text.replace(at, from.size(), to);
        at += to.size();
    }
    return text;
}

std::string JoinedErrors(const std::vector<ConfigError> &errors)
{
    std::string out;
    for (const auto &e : errors)
        out += e.path + ": " + e.message + "\n";
    return out;
}

bool HasErrorPath(const std::vector<ConfigError> &errors,
                  const std::string &path_part)
{
    for (const auto &e : errors)
        if (e.path.find(path_part) != std::string::npos) return true;
    return false;
}

void ExpectRequestError(const std::string &json,
                        const std::string &path_part)
{
    const auto parsed = ParseCircuitRequest(json);
    INFO(JoinedErrors(parsed.errors));
    REQUIRE_FALSE(parsed.ok);
    CHECK(HasErrorPath(parsed.errors, path_part));
}

}  // namespace

TEST_CASE("quantum request: a valid Bell request parses with canonical operations",
          "[taskmosaic][quantum]")
{
    const auto parsed = ParseCircuitRequest(kBellRequestJson);
    INFO(JoinedErrors(parsed.errors));
    REQUIRE(parsed.ok);
    REQUIRE(parsed.value.has_value());
    const CircuitRequest &r = *parsed.value;
    CHECK(r.circuit_id == "bell");
    CHECK(r.num_qubits == 2);
    CHECK(r.depth == 2);
    CHECK(r.two_qubit_gates == 1);
    CHECK(r.required_basis == std::vector<std::string>{"h", "cx"});
    CHECK(r.min_fidelity_micros == 900000);
    CHECK(r.max_latency_us == 10000);
    CHECK(r.shots == 10000);
    CHECK(r.seed == 1234);
    CHECK(r.strict_seed);
    CHECK(r.required_tags == std::vector<std::string>{"cpu"});
    CHECK(r.operations_json.find("\"h\"") != std::string::npos);
    CHECK(r.operations_json.find("\"cx\"") != std::string::npos);

    const auto ops = ParseCircuitOperations(r.operations_json);
    INFO(JoinedErrors(ops.errors));
    REQUIRE(ops.ok);
    REQUIRE(ops.value.has_value());
    REQUIRE(ops.value->size() == 2);
    CHECK((*ops.value)[0].gate == "h");
    CHECK((*ops.value)[0].targets == std::vector<std::uint32_t>{0});
    CHECK((*ops.value)[1].gate == "cx");
    CHECK((*ops.value)[1].controls == std::vector<std::uint32_t>{0});
    CHECK((*ops.value)[1].targets == std::vector<std::uint32_t>{1});
}

TEST_CASE("quantum request: every malformed shape reports its JSON path",
          "[taskmosaic][quantum]")
{
    const std::string base = kBellRequestJson;
    ExpectRequestError("{", "json");
    ExpectRequestError(ReplaceOnce(base, "\"circuit_id\":\"bell\"",
                                   "\"circuit_id\":\"\""),
                       "circuit_id");
    ExpectRequestError(ReplaceOnce(base, "\"num_qubits\":2", "\"num_qubits\":0"),
                       "num_qubits");
    ExpectRequestError(ReplaceOnce(base, "\"shots\":10000", "\"shots\":0"),
                       "shots");
    ExpectRequestError(ReplaceOnce(base, "\"seed\":1234", "\"seed\":0"),
                       "seed");
    ExpectRequestError(
        ReplaceOnce(base, "\"required_basis\":[\"h\",\"cx\"]",
                    "\"required_basis\":[\"h\"]"),
        "required_basis");
    ExpectRequestError(
        ReplaceOnce(base, "\"gate\":\"h\"", "\"gate\":\"bogus\""),
        "operations[0].gate");
    ExpectRequestError(
        ReplaceOnce(base, "\"targets\":[0]", "\"targets\":[]"),
        "operations[0].targets");
    ExpectRequestError(
        ReplaceOnce(base, "\"controls\":[0]", "\"controls\":[]"),
        "operations[1].controls");
    ExpectRequestError(
        ReplaceOnce(base, "\"controls\":[0],\"targets\":[1]",
                    "\"controls\":[0],\"targets\":[1],\"params_micros\":[1]"),
        "operations[1].params_micros");
}

TEST_CASE("quantum request: cnot canonicalizes to cx and basis/gates are lowercase",
          "[taskmosaic][quantum]")
{
    const std::string upper = ReplaceAll(kBellRequestJson, "\"cx\"", "\"CNOT\"");
    const auto parsed = ParseCircuitRequest(upper);
    INFO(JoinedErrors(parsed.errors));
    REQUIRE(parsed.ok);
    REQUIRE(parsed.value.has_value());
    CHECK(parsed.value->required_basis == std::vector<std::string>{"h", "cx"});
    CHECK(parsed.value->operations_json.find("\"cnot\"") == std::string::npos);

    const auto ops = ParseCircuitOperations(parsed.value->operations_json);
    REQUIRE(ops.ok);
    REQUIRE(ops.value.has_value());
    REQUIRE(ops.value->size() == 2);
    CHECK((*ops.value)[1].gate == "cx");
}

TEST_CASE("quantum request: depth and two-qubit count are recomputed",
          "[taskmosaic][quantum]")
{
    std::string req = ReplaceOnce(
        kBellRequestJson, "\"required_basis\":[\"h\",\"cx\"]",
        "\"required_basis\":[\"h\",\"x\",\"cx\"]");
    req = ReplaceOnce(
        req,
        "\"operations\":[{\"gate\":\"h\",\"targets\":[0]},"
        "{\"gate\":\"cx\",\"controls\":[0],\"targets\":[1]}]}",
        "\"operations\":[{\"gate\":\"h\",\"targets\":[0]},"
        "{\"gate\":\"x\",\"targets\":[1]},"
        "{\"gate\":\"cx\",\"controls\":[0],\"targets\":[1]}]}");
    const auto valid = ParseCircuitRequest(req);
    INFO(JoinedErrors(valid.errors));
    REQUIRE(valid.ok);

    ExpectRequestError(ReplaceOnce(req, "\"depth\":2", "\"depth\":3"),
                       "depth");
    ExpectRequestError(
        ReplaceOnce(req, "\"two_qubit_gates\":1", "\"two_qubit_gates\":0"),
        "two_qubit_gates");
}

TEST_CASE("quantum request: a strict seed of zero is rejected",
          "[taskmosaic][quantum]")
{
    ExpectRequestError(ReplaceOnce(kBellRequestJson, "\"seed\":1234",
                                   "\"seed\":0"),
                       "seed");

    const std::string non_strict = ReplaceOnce(
        ReplaceOnce(kBellRequestJson, "\"strict_seed\":true",
                    "\"strict_seed\":false"),
        "\"seed\":1234", "\"seed\":0");
    const auto parsed = ParseCircuitRequest(non_strict);
    INFO(JoinedErrors(parsed.errors));
    CHECK(parsed.ok);
}

TEST_CASE("quantum request: overlapping control/target and out-of-range qubits fail",
          "[taskmosaic][quantum]")
{
    ExpectRequestError(
        ReplaceOnce(kBellRequestJson,
                    "\"controls\":[0],\"targets\":[1]",
                    "\"controls\":[0],\"targets\":[0]"),
        "operations[1].targets");
    ExpectRequestError(
        ReplaceOnce(kBellRequestJson,
                    "\"controls\":[0],\"targets\":[1]",
                    "\"controls\":[0],\"targets\":[2]"),
        "operations[1].targets");
}