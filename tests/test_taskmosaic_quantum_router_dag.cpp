#include <catch2/catch_test_macros.hpp>
#include <lsxtaskmosaic/quantum_router_dag.h>
#include <lsxtaskmosaic/quantum_types.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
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

namespace {

const char *kCatalogJson = R"JSON({
  "schema_version": 1,
  "backends": [
    {"id":"a","tags":["edge"],"supported_basis":["h","cx"],
     "max_qubits":20,"max_depth":64,"max_two_qubit_gates":128,
     "fidelity_micros":900000,"estimated_latency_us":2000,
     "dense_state_vector":false,"memory_bytes":0,
     "bytes_per_amplitude":0,
     "execution_config":{"target":"qpp-cpu"}},
    {"id":"b","tags":[],"supported_basis":["h","cx"],
     "max_qubits":18,"max_depth":64,"max_two_qubit_gates":128,
     "fidelity_micros":950000,"estimated_latency_us":5000,
     "dense_state_vector":false,"memory_bytes":0,
     "bytes_per_amplitude":0,
     "execution_config":{"target":"qpp-cpu","reported_fidelity_micros":999000}}
  ]
})JSON";

const char *kRouterSchemaJson = R"JSON({
  "schema_version": 1,
  "tolerance_micros": 0,
  "fallback_on_unavailable": true,
  "max_invariant_retries": 1,
  "criteria": [
    {"id":"fidelity","metric":"fidelity","direction":"higher_better",
     "weight":50,"lo":0,"hi":1000000},
    {"id":"latency","metric":"latency","direction":"lower_better",
     "weight":30,"lo":0,"hi":10000},
    {"id":"headroom","metric":"qubit_headroom",
     "direction":"higher_better","weight":20,"lo":0,"hi":16}
  ]
})JSON";

void ExpectCatalogError(const std::string &json,
                        const std::string &path_part)
{
    const auto parsed = ParseBackendCatalog(json);
    INFO(JoinedErrors(parsed.errors));
    REQUIRE_FALSE(parsed.ok);
    CHECK(HasErrorPath(parsed.errors, path_part));
}

void ExpectSchemaError(const std::string &json, const std::string &path_part)
{
    const auto parsed = ParseRouterSchema(json);
    INFO("expected path: " << path_part);
    INFO("json: " << json);
    INFO(JoinedErrors(parsed.errors));
    REQUIRE_FALSE(parsed.ok);
    CHECK(HasErrorPath(parsed.errors, path_part));
}

}  // namespace

TEST_CASE("quantum catalog: valid profiles parse and opaque execution config survives",
          "[taskmosaic][quantum]")
{
    const auto parsed = ParseBackendCatalog(kCatalogJson);
    INFO(JoinedErrors(parsed.errors));
    REQUIRE(parsed.ok);
    REQUIRE(parsed.value.has_value());
    REQUIRE(parsed.value->backends.size() == 2);
    CHECK(parsed.value->schema_version == 1);
    CHECK(parsed.value->backends[0].id == "a");
    CHECK(parsed.value->backends[1].id == "b");
    CHECK(parsed.value->backends[0].tags == std::vector<std::string>{"edge"});
    CHECK(parsed.value->backends[0].execution_config_json.find("qpp-cpu") !=
          std::string::npos);
    CHECK(parsed.value->backends[1].execution_config_json.find(
              "reported_fidelity_micros") != std::string::npos);
    CHECK(parsed.value->backends[1].estimated_latency_us == 5000);
}

TEST_CASE("quantum catalog: invalid profiles report paths",
          "[taskmosaic][quantum]")
{
    const std::string base = kCatalogJson;
    ExpectCatalogError(ReplaceOnce(base, "\"id\":\"b\"", "\"id\":\"a\""),
                       "backends[1].id");
    ExpectCatalogError(
        ReplaceOnce(base, "\"fidelity_micros\":900000",
                    "\"fidelity_micros\":1000001"),
        "backends[0].fidelity_micros");
    ExpectCatalogError(
        ReplaceOnce(ReplaceOnce(base, "\"dense_state_vector\":false",
                                "\"dense_state_vector\":true"),
                    "\"memory_bytes\":0", "\"memory_bytes\":1024"),
        "backends[0].bytes_per_amplitude");
    ExpectCatalogError(
        ReplaceOnce(base, "\"execution_config\":{\"target\":\"qpp-cpu\"}",
                    "\"execution_config\":7"),
        "backends[0].execution_config");
}

TEST_CASE("quantum schema: valid weights/ranges parse",
          "[taskmosaic][quantum]")
{
    const auto parsed = ParseRouterSchema(kRouterSchemaJson);
    INFO(JoinedErrors(parsed.errors));
    REQUIRE(parsed.ok);
    REQUIRE(parsed.value.has_value());
    REQUIRE(parsed.value->criteria.size() == 3);
    CHECK(parsed.value->schema_version == 1);
    CHECK(parsed.value->tolerance_micros == 0);
    CHECK(parsed.value->fallback_on_unavailable);
    CHECK(parsed.value->max_invariant_retries == 1);
    CHECK(parsed.value->criteria[0].metric == ScoreMetric::kFidelity);
    CHECK(parsed.value->criteria[0].direction == ScoreDirection::kHigherBetter);
    CHECK(parsed.value->criteria[1].metric == ScoreMetric::kLatency);
    CHECK(parsed.value->criteria[1].direction == ScoreDirection::kLowerBetter);
    CHECK(parsed.value->criteria[2].metric == ScoreMetric::kQubitHeadroom);
    CHECK(parsed.value->criteria[2].lo == 0);
    CHECK(parsed.value->criteria[2].hi == 16);
}

TEST_CASE("quantum schema: invalid policy reports paths",
          "[taskmosaic][quantum]")
{
    const std::string base = kRouterSchemaJson;
    ExpectSchemaError(
        ReplaceOnce(base, "\"weight\":50", "\"weight\":49"), "criteria");
    ExpectSchemaError(
        ReplaceOnce(base, "\"id\":\"latency\"", "\"id\":\"fidelity\""),
        "criteria[1].id");
    ExpectSchemaError(
        ReplaceOnce(base, "\"lo\":0,\"hi\":1000000", "\"lo\":1,\"hi\":1"),
        "criteria[0]");
    ExpectSchemaError(
        ReplaceOnce(base, "\"lo\":0,\"hi\":1000000",
                    "\"lo\":0,\"hi\":1000000001"),
        "criteria[0]");
    ExpectSchemaError(
        ReplaceOnce(base, "\"tolerance_micros\": 0",
                    "\"tolerance_micros\": 1000000"),
        "tolerance_micros");
    ExpectSchemaError(
        ReplaceOnce(base, "\"max_invariant_retries\": 1",
                    "\"max_invariant_retries\": 11"),
        "max_invariant_retries");
    ExpectSchemaError(
        ReplaceOnce(base, "\"metric\":\"fidelity\"", "\"metric\":\"bogus\""),
        "criteria[0].metric");
    ExpectSchemaError(
        ReplaceOnce(base, "\"direction\":\"higher_better\"",
                    "\"direction\":\"sideways\""),
        "criteria[0].direction");
}

namespace {

struct TestRequest {
    std::uint32_t num_qubits = 2;
    std::uint32_t depth = 2;
    std::uint32_t two_qubit_gates = 1;
    std::vector<std::string> basis{"h", "cx"};
    std::int64_t min_fidelity_micros = 0;
    std::int64_t max_latency_us = 10000;
    std::vector<std::string> tags;
    std::string operations =
        R"([{"gate":"h","targets":[0]},{"gate":"cx","controls":[0],"targets":[1]}])";
    std::uint64_t shots = 1000;
    std::uint64_t seed = 1234;
    bool strict_seed = true;
};

struct TestProfile {
    std::string id;
    std::vector<std::string> tags;
    std::vector<std::string> basis{"h", "cx"};
    std::uint32_t max_qubits = 32;
    std::int64_t max_depth = 64;
    std::int64_t max_two_qubit_gates = 128;
    std::int64_t fidelity_micros = 999000;
    std::int64_t estimated_latency_us = 1000;
    bool dense_state_vector = false;
    std::uint64_t memory_bytes = 0;
    std::uint64_t bytes_per_amplitude = 0;
};

std::string JsonStrings(const std::vector<std::string> &values)
{
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += "\"" + values[i] + "\"";
    }
    out += "]";
    return out;
}

std::string RequestJson(const TestRequest &r)
{
    return std::string("{") +
           "\"schema_version\":1,\"circuit_id\":\"test\","
           "\"num_qubits\":" + std::to_string(r.num_qubits) +
           ",\"depth\":" + std::to_string(r.depth) +
           ",\"two_qubit_gates\":" + std::to_string(r.two_qubit_gates) +
           ",\"required_basis\":" + JsonStrings(r.basis) +
           ",\"min_fidelity_micros\":" +
           std::to_string(r.min_fidelity_micros) +
           ",\"max_latency_us\":" + std::to_string(r.max_latency_us) +
           ",\"shots\":" + std::to_string(r.shots) +
           ",\"seed\":" + std::to_string(r.seed) +
           ",\"strict_seed\":" + (r.strict_seed ? "true" : "false") +
           ",\"required_tags\":" + JsonStrings(r.tags) +
           ",\"operations\":" + r.operations + "}";
}

std::string ProfileJson(const TestProfile &p)
{
    return std::string("{") +
           "\"id\":\"" + p.id + "\""
           ",\"tags\":" + JsonStrings(p.tags) +
           ",\"supported_basis\":" + JsonStrings(p.basis) +
           ",\"max_qubits\":" + std::to_string(p.max_qubits) +
           ",\"max_depth\":" + std::to_string(p.max_depth) +
           ",\"max_two_qubit_gates\":" +
           std::to_string(p.max_two_qubit_gates) +
           ",\"fidelity_micros\":" + std::to_string(p.fidelity_micros) +
           ",\"estimated_latency_us\":" +
           std::to_string(p.estimated_latency_us) +
           ",\"dense_state_vector\":" +
           (p.dense_state_vector ? "true" : "false") +
           ",\"memory_bytes\":" + std::to_string(p.memory_bytes) +
           ",\"bytes_per_amplitude\":" +
           std::to_string(p.bytes_per_amplitude) +
           ",\"execution_config\":{\"target\":\"qpp-cpu\"}}";
}

std::string CatalogJson(const std::vector<TestProfile> &profiles)
{
    std::string out = "{\"schema_version\":1,\"backends\":[";
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (i != 0) out += ",";
        out += ProfileJson(profiles[i]);
    }
    out += "]}";
    return out;
}

std::string RouterSchemaJson(std::int64_t tolerance = 0,
                             bool fallback = true,
                             int retries = 0)
{
    return std::string("{") +
           "\"schema_version\":1,\"tolerance_micros\":" +
           std::to_string(tolerance) +
           ",\"fallback_on_unavailable\":" +
           (fallback ? "true" : "false") +
           ",\"max_invariant_retries\":" + std::to_string(retries) +
           ",\"criteria\":["
           "{\"id\":\"fidelity\",\"metric\":\"fidelity\","
           "\"direction\":\"higher_better\",\"weight\":50,"
           "\"lo\":0,\"hi\":1000000},"
           "{\"id\":\"latency\",\"metric\":\"latency\","
           "\"direction\":\"lower_better\",\"weight\":30,"
           "\"lo\":0,\"hi\":10000},"
           "{\"id\":\"headroom\",\"metric\":\"qubit_headroom\","
           "\"direction\":\"higher_better\",\"weight\":20,"
           "\"lo\":0,\"hi\":16}]}";
}

class ScriptedBackend final : public IQuantumExecutionBackend {
public:
    std::vector<BackendExecutionResult> script;
    std::vector<std::string> seen_config;
    int calls = 0;

    BackendExecutionResult Execute(const CircuitRequest &,
                                   std::string_view config) override
    {
        ++calls;
        seen_config.emplace_back(config);
        if (script.empty())
            return {BackendExecutionResult::Status::kUnavailable, {},
                    "no script"};
        auto out = std::move(script.front());
        script.erase(script.begin());
        return out;
    }
};

std::string RepeatingOps(int h_count, bool with_rx, int cx_count)
{
    std::string out = "[";
    bool first = true;
    auto append = [&](const std::string &op) {
        if (!first) out += ",";
        first = false;
        out += op;
    };
    for (int i = 0; i < h_count; ++i)
        append("{\"gate\":\"h\",\"targets\":[0]}");
    if (with_rx)
        append(
            "{\"gate\":\"rx\",\"targets\":[2],"
            "\"params_micros\":[1570796]}");
    for (int i = 0; i < cx_count; ++i)
        append(
            "{\"gate\":\"cx\",\"controls\":[0],\"targets\":[1]}");
    out += "]";
    return out;
}

}  // namespace

TEST_CASE("quantum router: wire names are exact", "[taskmosaic][quantum]")
{
    CHECK(std::string(DagStatusCodeName(DagStatusCode::kNoFeasibleBackend)) ==
          "kNoFeasibleBackend");
    CHECK(std::string(InvariantCodeName(
              InvariantCode::kNegativeOrOverflowProbability)) ==
          "negative_or_overflow_probability");
    CHECK(std::string(InvariantCodeName(InvariantCode::kNormalizationDrift)) ==
          "normalization_drift");
    CHECK(std::string(InvariantCodeName(InvariantCode::kSeedMismatch)) ==
          "seed_mismatch");
    CHECK(std::string(InvariantCodeName(InvariantCode::kFidelityBelowSla)) ==
          "fidelity_below_sla");
    CHECK(std::string(InvariantCodeName(InvariantCode::kNone)) == "none");
}

TEST_CASE("quantum router: hard filters report all reasons and do not execute",
          "[taskmosaic][quantum]")
{
    TestRequest r;
    r.num_qubits = 70;
    r.depth = 10;
    r.two_qubit_gates = 5;
    r.basis = {"h", "rx", "cx"};
    r.tags = {"edge"};
    r.min_fidelity_micros = 990000;
    r.max_latency_us = 100;
    r.operations = RepeatingOps(5, true, 5);

    TestProfile p;
    p.id = "tight";
    p.tags = {"edge"};
    p.basis = {"h", "cx"};
    p.max_qubits = 64;
    p.max_depth = 8;
    p.max_two_qubit_gates = 4;
    p.fidelity_micros = 980000;
    p.estimated_latency_us = 200;
    p.dense_state_vector = true;
    p.memory_bytes = 34359738368ULL;
    p.bytes_per_amplitude = 8;

    ScriptedBackend backend;
    auto made = HybridQuantumClassicalDag::Create(
        CatalogJson({p}), RouterSchemaJson(), backend);
    INFO(JoinedErrors(made.errors));
    REQUIRE(made.ok);
    const auto result = (*made.value)->Run(RequestJson(r));

    CHECK(result.status == DagStatusCode::kNoFeasibleBackend);
    CHECK(backend.calls == 0);
    std::vector<std::string> codes;
    for (const auto &rejection : result.rejections)
        codes.push_back(rejection.code);
    const std::vector<std::string> expected = {
        "max_qubits_exceeded", "max_depth_exceeded",
        "two_qubit_gate_limit_exceeded", "fidelity_below_sla",
        "latency_sla_exceeded", "basis_unsupported",
        "dense_state_memory_exceeded"};
    CHECK(codes == expected);
}

TEST_CASE("quantum router: dense memory saturates at 63 and 64 qubits",
          "[taskmosaic][quantum]")
{
    for (std::uint32_t qubits : {63u, 64u}) {
        TestRequest r;
        r.num_qubits = qubits;
        r.depth = 1;
        r.two_qubit_gates = 0;
        r.basis = {"h"};
        r.operations = R"([{"gate":"h","targets":[0]}])";
        r.tags = {};

        TestProfile p;
        p.id = "dense";
        p.tags = {};
        p.basis = {"h"};
        p.max_qubits = 128;
        p.max_depth = 64;
        p.max_two_qubit_gates = 128;
        p.fidelity_micros = 999000;
        p.estimated_latency_us = 1000;
        p.dense_state_vector = true;
        p.memory_bytes = 1073741824ULL;
        p.bytes_per_amplitude = 8;

        ScriptedBackend backend;
        auto made = HybridQuantumClassicalDag::Create(
            CatalogJson({p}), RouterSchemaJson(), backend);
        REQUIRE(made.ok);
        const auto result = (*made.value)->Run(RequestJson(r));
        CHECK(result.status == DagStatusCode::kNoFeasibleBackend);
        CHECK(backend.calls == 0);
        bool memory_rejected = false;
        for (const auto &rejection : result.rejections)
            if (rejection.code == "dense_state_memory_exceeded")
                memory_rejected = true;
        CHECK(memory_rejected);
    }
}

TEST_CASE("quantum router: integer scores and total order match the hand computation",
          "[taskmosaic][quantum]")
{
    TestRequest r;
    r.num_qubits = 10;
    r.depth = 1;
    r.two_qubit_gates = 0;
    r.basis = {"h"};
    r.operations = R"([{"gate":"h","targets":[0]}])";
    r.min_fidelity_micros = 900000;
    r.max_latency_us = 10000;
    r.tags = {};

    TestProfile a;
    a.id = "a";
    a.basis = {"h"};
    a.max_qubits = 20;
    a.fidelity_micros = 900000;
    a.estimated_latency_us = 2000;

    TestProfile b;
    b.id = "b";
    b.basis = {"h"};
    b.max_qubits = 18;
    b.fidelity_micros = 950000;
    b.estimated_latency_us = 5000;

    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kUnavailable, {}, "a down"});
    backend.script.push_back(
        {BackendExecutionResult::Status::kUnavailable, {}, "b down"});
    auto made = HybridQuantumClassicalDag::Create(
        CatalogJson({a, b}), RouterSchemaJson(), backend);
    REQUIRE(made.ok);
    const std::string request_json = RequestJson(r);
    INFO(request_json);
    const auto result = (*made.value)->Run(request_json);

    CHECK(result.status == DagStatusCode::kBackendUnavailable);
    REQUIRE(result.ranking.size() == 2);
    CHECK(result.ranking[0].backend_id == "a");
    CHECK(result.ranking[0].total_micros == 815000);
    REQUIRE(result.ranking[0].breakdown.size() == 3);
    CHECK(result.ranking[0].breakdown[0].contribution_micros == 450000);
    CHECK(result.ranking[0].breakdown[1].contribution_micros == 240000);
    CHECK(result.ranking[0].breakdown[2].contribution_micros == 125000);
    CHECK(result.ranking[1].backend_id == "b");
    CHECK(result.ranking[1].total_micros == 725000);
}

TEST_CASE("quantum router: unavailable backend walks the ranking",
          "[taskmosaic][quantum]")
{
    TestRequest r;
    r.num_qubits = 10;
    r.depth = 1;
    r.two_qubit_gates = 0;
    r.basis = {"h"};
    r.operations = R"([{"gate":"h","targets":[0]}])";

    TestProfile a;
    a.id = "a";
    a.basis = {"h"};
    a.max_qubits = 20;
    a.fidelity_micros = 999000;
    a.estimated_latency_us = 1000;
    TestProfile b = a;
    b.id = "b";

    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kUnavailable, {}, "a down"});
    backend.script.push_back(
        {BackendExecutionResult::Status::kUnavailable, {}, "b down"});
    auto made = HybridQuantumClassicalDag::Create(
        CatalogJson({a, b}), RouterSchemaJson(), backend);
    REQUIRE(made.ok);
    const auto result = (*made.value)->Run(RequestJson(r));

    CHECK(result.status == DagStatusCode::kBackendUnavailable);
    CHECK(result.attempts == 2);
    CHECK_FALSE(result.measurement.has_value());
    std::vector<std::string> order;
    for (const auto &event : result.trace)
        if (event.node == "QuantumExecutionBridgeNode" &&
            event.action == "attempt")
            order.push_back(event.subject);
    CHECK(order == std::vector<std::string>{"a", "b"});
}

namespace {

TestRequest GuardRequest()
{
    TestRequest r;
    r.num_qubits = 2;
    r.depth = 2;
    r.two_qubit_gates = 1;
    r.basis = {"h", "cx"};
    r.min_fidelity_micros = 999000;
    r.max_latency_us = 10000;
    r.tags = {};
    r.operations =
        R"([{"gate":"h","targets":[0]},{"gate":"cx","controls":[0],"targets":[1]}])";
    r.shots = 1000;
    r.seed = 1234;
    r.strict_seed = true;
    return r;
}

TestProfile GuardProfile(const std::string &id)
{
    TestProfile p;
    p.id = id;
    p.tags = {};
    p.basis = {"h", "cx"};
    p.max_qubits = 32;
    p.max_depth = 64;
    p.max_two_qubit_gates = 128;
    p.fidelity_micros = 999000;
    p.estimated_latency_us = 1000;
    p.dense_state_vector = false;
    p.memory_bytes = 0;
    p.bytes_per_amplitude = 0;
    return p;
}

QuantumMeasurementResult ValidMeasurement(const std::string &backend_id,
                                          std::uint64_t seed,
                                          std::uint64_t shots,
                                          std::uint32_t qubits = 2)
{
    QuantumMeasurementResult m;
    m.backend_id = backend_id;
    m.shots = shots;
    m.applied_seed = seed;
    m.fidelity_micros = 999000;
    m.backend_time_us = 42;
    m.probabilities_micros[std::string(qubits, '0')] = 500000;
    m.probabilities_micros[std::string(qubits, '1')] = 500000;
    return m;
}

QuantumMeasurementResult DriftingMeasurement(const std::string &backend_id,
                                             std::uint64_t seed,
                                             std::uint64_t shots)
{
    QuantumMeasurementResult m =
        ValidMeasurement(backend_id, seed, shots);
    m.probabilities_micros["00"] = 499500;
    m.probabilities_micros["11"] = 499500;
    return m;
}

std::unique_ptr<HybridQuantumClassicalDag> MakeDag(
    const std::vector<TestProfile> &profiles,
    IQuantumExecutionBackend &backend, std::int64_t tolerance = 0,
    bool fallback = true, int retries = 0)
{
    auto made = HybridQuantumClassicalDag::Create(
        CatalogJson(profiles), RouterSchemaJson(tolerance, fallback, retries),
        backend);
    REQUIRE(made.ok);
    return std::move(*made.value);
}

bool HasTraceAction(const DagRunResult &result, const std::string &action)
{
    for (const auto &event : result.trace)
        if (event.action == action) return true;
    return false;
}

}  // namespace

TEST_CASE("quantum guard: a valid measurement is the only success path",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         ValidMeasurement("a", request.seed, request.shots), ""});
    auto dag = MakeDag({a}, backend);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kSuccess);
    CHECK(result.selected_backend == "a");
    CHECK(result.measurement.has_value());
    CHECK(result.invariant == InvariantCode::kNone);
    CHECK(result.attempts == 1);
}

TEST_CASE("quantum guard: fallback succeeds on the next backend after kUnavailable",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    const TestProfile b = GuardProfile("b");
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kUnavailable, {}, "a down"});
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         ValidMeasurement("b", request.seed, request.shots), ""});
    auto dag = MakeDag({a, b}, backend);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kSuccess);
    CHECK(result.selected_backend == "b");
    CHECK(result.measurement.has_value());
    CHECK(result.attempts == 2);
}

TEST_CASE("quantum guard: negative probability",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    QuantumMeasurementResult bad =
        ValidMeasurement("a", request.seed, request.shots);
    bad.probabilities_micros["00"] = -1;
    bad.probabilities_micros["11"] = 1000000;
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess, bad, ""});
    auto dag = MakeDag({a}, backend);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kInvariantViolation);
    CHECK(result.invariant ==
          InvariantCode::kNegativeOrOverflowProbability);
    CHECK_FALSE(result.measurement.has_value());
}

TEST_CASE("quantum guard: probability above one",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    QuantumMeasurementResult bad =
        ValidMeasurement("a", request.seed, request.shots);
    bad.probabilities_micros["00"] = 1000001;
    bad.probabilities_micros["11"] = 0;
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess, bad, ""});
    auto dag = MakeDag({a}, backend);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kInvariantViolation);
    CHECK(result.invariant ==
          InvariantCode::kNegativeOrOverflowProbability);
    CHECK_FALSE(result.measurement.has_value());
}

TEST_CASE("quantum guard: normalization drift uses tolerance",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");

    {
        ScriptedBackend backend;
        backend.script.push_back(
            {BackendExecutionResult::Status::kSuccess,
             DriftingMeasurement("a", request.seed, request.shots), ""});
        auto dag = MakeDag({a}, backend, 0);
        const auto result = dag->Run(RequestJson(request));
        CHECK(result.status == DagStatusCode::kInvariantViolation);
        CHECK(result.invariant == InvariantCode::kNormalizationDrift);
        CHECK_FALSE(result.measurement.has_value());
    }
    {
        ScriptedBackend backend;
        backend.script.push_back(
            {BackendExecutionResult::Status::kSuccess,
             DriftingMeasurement("a", request.seed, request.shots), ""});
        auto dag = MakeDag({a}, backend, 1000);
        const auto result = dag->Run(RequestJson(request));
        CHECK(result.status == DagStatusCode::kSuccess);
        CHECK(result.measurement.has_value());
    }
    {
        QuantumMeasurementResult empty =
            ValidMeasurement("a", request.seed, request.shots);
        empty.probabilities_micros.clear();
        ScriptedBackend backend;
        backend.script.push_back(
            {BackendExecutionResult::Status::kSuccess, empty, ""});
        auto dag = MakeDag({a}, backend, 999999);
        const auto result = dag->Run(RequestJson(request));
        CHECK(result.status == DagStatusCode::kInvariantViolation);
        CHECK(result.invariant == InvariantCode::kNormalizationDrift);
        CHECK_FALSE(result.measurement.has_value());
    }
}

TEST_CASE("quantum guard: strict seed mismatch",
          "[taskmosaic][quantum]")
{
    TestRequest request = GuardRequest();
    request.seed = 7;
    const TestProfile a = GuardProfile("a");
    QuantumMeasurementResult wrong_seed =
        ValidMeasurement("a", 8, request.shots);

    {
        ScriptedBackend backend;
        backend.script.push_back(
            {BackendExecutionResult::Status::kSuccess, wrong_seed, ""});
        auto dag = MakeDag({a}, backend);
        const auto result = dag->Run(RequestJson(request));
        CHECK(result.status == DagStatusCode::kInvariantViolation);
        CHECK(result.invariant == InvariantCode::kSeedMismatch);
        CHECK_FALSE(result.measurement.has_value());
    }
    {
        request.strict_seed = false;
        ScriptedBackend backend;
        backend.script.push_back(
            {BackendExecutionResult::Status::kSuccess, wrong_seed, ""});
        auto dag = MakeDag({a}, backend);
        const auto result = dag->Run(RequestJson(request));
        CHECK(result.status == DagStatusCode::kSuccess);
        CHECK(result.measurement.has_value());
    }
}

TEST_CASE("quantum guard: fidelity below SLA",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    QuantumMeasurementResult bad =
        ValidMeasurement("a", request.seed, request.shots);
    bad.fidelity_micros = request.min_fidelity_micros - 1;
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess, bad, ""});
    auto dag = MakeDag({a}, backend);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kInvariantViolation);
    CHECK(result.invariant == InvariantCode::kFidelityBelowSla);
    CHECK_FALSE(result.measurement.has_value());
}

TEST_CASE("quantum guard: retry then success",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         DriftingMeasurement("a", request.seed, request.shots), ""});
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         ValidMeasurement("a", request.seed, request.shots), ""});
    auto dag = MakeDag({a}, backend, 0, true, 1);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kSuccess);
    CHECK(result.measurement.has_value());
    CHECK(result.attempts == 2);
    CHECK(HasTraceAction(result, "retry"));
}

TEST_CASE("quantum guard: retry exhaustion never leaks a distribution",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         DriftingMeasurement("a", request.seed, request.shots), ""});
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         DriftingMeasurement("a", request.seed, request.shots), ""});
    auto dag = MakeDag({a}, backend, 0, true, 1);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.attempts == 2);
    CHECK(result.status == DagStatusCode::kInvariantViolation);
    CHECK(result.invariant == InvariantCode::kNormalizationDrift);
    CHECK_FALSE(result.measurement.has_value());
    CHECK(backend.calls == 2);
}

TEST_CASE("quantum guard: shape violations are backend contract failures",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");

    auto expect_failure = [&](const QuantumMeasurementResult &bad) {
        ScriptedBackend backend;
        backend.script.push_back(
            {BackendExecutionResult::Status::kSuccess, bad, ""});
        auto dag = MakeDag({a}, backend);
        const auto result = dag->Run(RequestJson(request));
        CHECK(result.status == DagStatusCode::kBackendFailed);
        CHECK_FALSE(result.measurement.has_value());
    };

    {
        QuantumMeasurementResult bad =
            ValidMeasurement("a", request.seed, request.shots);
        bad.probabilities_micros.clear();
        bad.probabilities_micros["0"] = 1000000;
        expect_failure(bad);
    }
    {
        QuantumMeasurementResult bad =
            ValidMeasurement("a", request.seed, request.shots);
        bad.shots = request.shots + 1;
        expect_failure(bad);
    }
    {
        QuantumMeasurementResult bad =
            ValidMeasurement("a", request.seed, request.shots);
        bad.fidelity_micros = 1000001;
        expect_failure(bad);
    }
    {
        QuantumMeasurementResult bad =
            ValidMeasurement("a", request.seed, request.shots);
        bad.backend_time_us = -1;
        expect_failure(bad);
    }
}

TEST_CASE("quantum request: error paths keep the original operation index",
          "[taskmosaic][quantum]")
{
    TestRequest r;
    r.num_qubits = 2;
    r.depth = 1;
    r.two_qubit_gates = 0;
    r.basis = {"h"};
    r.operations =
        R"([{"gate":"bogus","targets":[0]},{"gate":"h","targets":[5]}])";
    const auto parsed = ParseCircuitRequest(RequestJson(r));
    INFO(JoinedErrors(parsed.errors));
    REQUIRE_FALSE(parsed.ok);
    CHECK(HasErrorPath(parsed.errors, "operations[1].targets"));
    CHECK_FALSE(HasErrorPath(parsed.errors, "operations[0].targets"));
}

namespace {

class AlwaysValidBackend final : public IQuantumExecutionBackend {
public:
    int calls = 0;

    BackendExecutionResult Execute(const CircuitRequest &request,
                                   std::string_view) override
    {
        ++calls;
        return {BackendExecutionResult::Status::kSuccess,
                ValidMeasurement("", request.seed, request.shots), ""};
    }
};

}  // namespace

TEST_CASE("quantum decision: 100 runs have one byte-identical fingerprint",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    AlwaysValidBackend backend;
    auto dag = MakeDag({a}, backend);

    const auto first = dag->Run(RequestJson(request));
    REQUIRE(first.status == DagStatusCode::kSuccess);
    const std::string fingerprint = DescribeDecision(first);
    CHECK(fingerprint.find("micros") == std::string::npos);
    for (int i = 0; i < 100; ++i) {
        const auto run = dag->Run(RequestJson(request));
        REQUIRE(run.status == DagStatusCode::kSuccess);
        CHECK(run.selected_backend == "a");
        CHECK(DescribeDecision(run) == fingerprint);
    }
}

TEST_CASE("quantum retry: unavailable backend after a violation falls through",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    const TestProfile b = GuardProfile("b");
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         DriftingMeasurement("a", request.seed, request.shots), ""});
    backend.script.push_back(
        {BackendExecutionResult::Status::kUnavailable, {}, "retry down"});
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         ValidMeasurement("b", request.seed, request.shots), ""});
    auto dag = MakeDag({a, b}, backend, 0, true, 1);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kSuccess);
    CHECK(result.selected_backend == "b");
    CHECK(result.measurement.has_value());
    CHECK(result.attempts == 3);
    std::vector<std::string> actions;
    for (const auto &event : result.trace) {
        if (event.action == "violation" || event.action == "retry" ||
            event.action == "fallback" || event.action == "pass")
            actions.push_back(event.action);
    }
    CHECK(actions == std::vector<std::string>{
                          "violation", "retry", "fallback", "pass"});
}

TEST_CASE("quantum retry: unavailable backend without fallback stays blocked",
          "[taskmosaic][quantum]")
{
    const TestRequest request = GuardRequest();
    const TestProfile a = GuardProfile("a");
    const TestProfile b = GuardProfile("b");
    ScriptedBackend backend;
    backend.script.push_back(
        {BackendExecutionResult::Status::kSuccess,
         DriftingMeasurement("a", request.seed, request.shots), ""});
    backend.script.push_back(
        {BackendExecutionResult::Status::kUnavailable, {}, "retry down"});
    auto dag = MakeDag({a, b}, backend, 0, false, 1);
    const auto result = dag->Run(RequestJson(request));

    CHECK(result.status == DagStatusCode::kBackendUnavailable);
    CHECK_FALSE(result.measurement.has_value());
    CHECK(result.attempts == 2);
    CHECK(backend.calls == 2);
}

namespace {

std::string GhRequest(std::uint32_t qubits,
                      const std::vector<std::string> &tags,
                      std::int64_t min_fidelity_micros,
                      std::int64_t max_latency_us)
{
    TestRequest r;
    r.num_qubits = qubits;
    r.depth = qubits;
    r.two_qubit_gates = qubits - 1;
    r.basis = {"h", "cx"};
    r.min_fidelity_micros = min_fidelity_micros;
    r.max_latency_us = max_latency_us;
    r.tags = tags;
    r.shots = 10000;
    r.seed = 1234;
    r.strict_seed = true;

    std::string ops = "[{\"gate\":\"h\",\"targets\":[0]}";
    for (std::uint32_t q = 1; q < qubits; ++q) {
        ops += ",{\"gate\":\"cx\",\"controls\":[" +
               std::to_string(q - 1) + "],\"targets\":[" +
               std::to_string(q) + "]}";
    }
    ops += "]";
    r.operations = ops;
    return RequestJson(r);
}

class RoutingBackend final : public IQuantumExecutionBackend {
public:
    BackendExecutionResult Execute(const CircuitRequest &request,
                                   std::string_view) override
    {
        return {BackendExecutionResult::Status::kSuccess,
                ValidMeasurement("", request.seed, request.shots,
                                 request.num_qubits),
                ""};
    }
};

std::unique_ptr<HybridQuantumClassicalDag> MakeExampleDag(
    IQuantumExecutionBackend &backend)
{
    const fs::path root{LSX_SOURCE_DIR};
    auto made = HybridQuantumClassicalDag::CreateFromFiles(
        (root / "examples/cudaq_hybrid_router/backends_catalog.json").string(),
        (root / "examples/cudaq_hybrid_router/router_schema.json").string(),
        backend);
    REQUIRE(made.ok);
    return std::move(*made.value);
}

}  // namespace

TEST_CASE("quantum example: catalog and schema validate",
          "[taskmosaic][quantum]")
{
    const fs::path root{LSX_SOURCE_DIR};
    const auto catalog = ParseBackendCatalog(ReadFile(
        root / "examples/cudaq_hybrid_router/backends_catalog.json"));
    INFO(JoinedErrors(catalog.errors));
    REQUIRE(catalog.ok);
    REQUIRE(catalog.value.has_value());
    REQUIRE(catalog.value->backends.size() == 4);
    std::vector<std::string> ids;
    for (const auto &profile : catalog.value->backends) {
        ids.push_back(profile.id);
        CHECK(profile.execution_config_json.find("target") !=
              std::string::npos);
    }
    std::sort(ids.begin(), ids.end());
    CHECK(ids == std::vector<std::string>{
                     "epyc_mps_768gb", "jetson_orin_15w_sim",
                     "qpp_cpu_sim", "rtx5090_statevec"});

    const auto schema = ParseRouterSchema(ReadFile(
        root / "examples/cudaq_hybrid_router/router_schema.json"));
    INFO(JoinedErrors(schema.errors));
    REQUIRE(schema.ok);
    REQUIRE(schema.value.has_value());
    CHECK(schema.value->criteria.size() == 3);
    CHECK(schema.value->max_invariant_retries == 1);
}

TEST_CASE("quantum example: 26-qubit dense route",
          "[taskmosaic][quantum]")
{
    RoutingBackend backend;
    auto dag = MakeExampleDag(backend);
    const auto result = dag->Run(GhRequest(26, {"dense_state"}, 990000, 10000));
    CHECK(result.status == DagStatusCode::kSuccess);
    CHECK(result.selected_backend == "rtx5090_statevec");
}

TEST_CASE("quantum example: 42-qubit route rejects the 32 GiB dense profile",
          "[taskmosaic][quantum]")
{
    RoutingBackend backend;
    auto dag = MakeExampleDag(backend);
    const auto result =
        dag->Run(GhRequest(42, {"tensor_network"}, 980000, 10000));
    CHECK(result.status == DagStatusCode::kSuccess);
    CHECK(result.selected_backend == "epyc_mps_768gb");

    bool found = false;
    for (const auto &rejection : result.rejections) {
        if (rejection.backend_id != "rtx5090_statevec") continue;
        if (rejection.code != "dense_state_memory_exceeded") continue;
        CHECK(rejection.detail.find("35184372088832") != std::string::npos);
        CHECK(rejection.detail.find("34359738368") != std::string::npos);
        found = true;
    }
    CHECK(found);
}

TEST_CASE("quantum example: 18-qubit edge route",
          "[taskmosaic][quantum]")
{
    RoutingBackend backend;
    auto dag = MakeExampleDag(backend);
    const auto result = dag->Run(GhRequest(18, {"edge"}, 990000, 20000));
    CHECK(result.status == DagStatusCode::kSuccess);
    CHECK(result.selected_backend == "jetson_orin_15w_sim");
}

TEST_CASE("quantum request: unknown basis gates are rejected",
          "[taskmosaic][quantum]")
{
    TestRequest r;
    r.num_qubits = 2;
    r.depth = 1;
    r.two_qubit_gates = 0;
    r.basis = {"h", "bogus"};
    r.operations = R"([{"gate":"h","targets":[0]}])";
    const auto parsed = ParseCircuitRequest(RequestJson(r));
    INFO(JoinedErrors(parsed.errors));
    REQUIRE_FALSE(parsed.ok);
    CHECK(HasErrorPath(parsed.errors, "required_basis[1]"));
}

TEST_CASE("quantum request: full uint64 seed round-trips",
          "[taskmosaic][quantum]")
{
    TestRequest r;
    r.num_qubits = 2;
    r.depth = 1;
    r.two_qubit_gates = 0;
    r.basis = {"h"};
    r.operations = R"([{"gate":"h","targets":[0]}])";
    r.seed = std::numeric_limits<std::uint64_t>::max();
    const auto parsed = ParseCircuitRequest(RequestJson(r));
    INFO(JoinedErrors(parsed.errors));
    REQUIRE(parsed.ok);
    REQUIRE(parsed.value.has_value());
    CHECK(parsed.value->seed == std::numeric_limits<std::uint64_t>::max());
    const auto ops =
        ParseCircuitOperations(parsed.value->operations_json);
    REQUIRE(ops.ok);
}

TEST_CASE("quantum strict json: unknown fields are rejected",
          "[taskmosaic][quantum]")
{
    std::string request = kBellRequestJson;
    request.pop_back();
    request += ",\"future_field\":1}";
    ExpectRequestError(request, "future_field");

    ExpectRequestError(
        ReplaceOnce(kBellRequestJson, "\"targets\":[0]",
                    "\"targets\":[0],\"surprise\":1"),
        "operations[0].surprise");

    std::string catalog = kCatalogJson;
    const auto second = catalog.find("\"id\":\"b\"");
    REQUIRE(second != std::string::npos);
    catalog.insert(second, "\"extra\":1,");
    ExpectCatalogError(catalog, "backends[1].extra");

    ExpectSchemaError(
        ReplaceOnce(kRouterSchemaJson, "\"id\":\"latency\"",
                    "\"surprise\":1,\"id\":\"latency\""),
        "criteria[1].surprise");
}