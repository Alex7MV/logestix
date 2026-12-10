#include <catch2/catch_test_macros.hpp>

#ifndef LSX_HAS_CUDAQ
TEST_CASE("cudaq backend: runtime is optional", "[taskmosaic][cudaq]")
{
    SKIP("CUDA-Q adapter disabled: configure with "
         "LOGESTIX_ENABLE_CUDAQ=ON and CUDAQ_DIR");
}
#else

#include <lsxcudaq/cudaq_execution_backend.h>
#include <lsxtaskmosaic/quantum_router_dag.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

namespace fs = std::filesystem;
using namespace taskmosaic::quantum;

std::string RequestJson(std::uint32_t qubits,
                        const std::vector<std::string> &tags,
                        std::int64_t min_fidelity_micros,
                        std::int64_t max_latency_us,
                        std::uint64_t shots, std::uint64_t seed)
{
    std::string ops = "[{\"gate\":\"h\",\"targets\":[0]}";
    for (std::uint32_t q = 1; q < qubits; ++q) {
        ops += ",{\"gate\":\"cx\",\"controls\":[" +
               std::to_string(q - 1) + "],\"targets\":[" +
               std::to_string(q) + "]}";
    }
    ops += "]";

    std::string tag_json = "[";
    for (std::size_t i = 0; i < tags.size(); ++i) {
        if (i != 0) tag_json += ",";
        tag_json += "\"" + tags[i] + "\"";
    }
    tag_json += "]";

    return std::string("{") +
           "\"schema_version\":1,\"circuit_id\":\"cudaq-parity\","
           "\"num_qubits\":" + std::to_string(qubits) +
           ",\"depth\":" + std::to_string(qubits) +
           ",\"two_qubit_gates\":" + std::to_string(qubits - 1) +
           ",\"required_basis\":[\"h\",\"cx\"],"
           "\"min_fidelity_micros\":" +
           std::to_string(min_fidelity_micros) +
           ",\"max_latency_us\":" + std::to_string(max_latency_us) +
           ",\"shots\":" + std::to_string(shots) +
           ",\"seed\":" + std::to_string(seed) +
           ",\"strict_seed\":true,"
           "\"required_tags\":" + tag_json +
           ",\"operations\":" + ops + "}";
}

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

std::int64_t SumProbabilities(
    const std::map<std::string, std::int64_t> &probabilities)
{
    std::int64_t sum = 0;
    for (const auto &[state, probability] : probabilities) {
        (void)state;
        sum += probability;
    }
    return sum;
}

void CheckParity(std::uint32_t qubits,
                 const std::vector<std::string> &expected_states)
{
    lsxcudaq::CudaQExecutionBackend backend;
    auto dag = MakeExampleDag(backend);
    const std::string request = RequestJson(
        qubits, {"cpu"}, 990000, 10000, 10000, 1234);

    std::map<std::string, std::int64_t> first;
    for (int run = 0; run < 3; ++run) {
        const auto result = dag->Run(request);
        REQUIRE(result.status == DagStatusCode::kSuccess);
        REQUIRE(result.selected_backend == "qpp_cpu_sim");
        REQUIRE(result.measurement.has_value());
        CHECK(result.invariant == InvariantCode::kNone);
        CHECK(result.measurement->fidelity_micros >= 990000);
        CHECK(result.measurement->probabilities_micros.size() ==
              expected_states.size());
        for (const auto &state : expected_states) {
            const auto it = result.measurement->probabilities_micros.find(
                state);
            REQUIRE(it != result.measurement->probabilities_micros.end());
            CHECK(it->second > 0);
        }
        CHECK(SumProbabilities(result.measurement->probabilities_micros) ==
              1000000);
        if (run == 0)
            first = result.measurement->probabilities_micros;
        else
            CHECK(result.measurement->probabilities_micros == first);
    }
}

}  // namespace

TEST_CASE("cudaq backend: Bell parity is fixed-seed reproducible",
          "[taskmosaic][cudaq]")
{
    CheckParity(2, {"00", "11"});
}

TEST_CASE("cudaq backend: GHZ parity is fixed-seed reproducible",
          "[taskmosaic][cudaq]")
{
    CheckParity(3, {"000", "111"});
}

TEST_CASE("cudaq backend: largest remainder is deterministic at 3 shots",
          "[taskmosaic][cudaq]")
{
    const std::map<std::string, std::uint64_t> counts = {
        {"00", 1}, {"11", 2}};
    const auto first = lsxcudaq::CountsToProbabilityMicros(counts, 3);
    REQUIRE(first.size() == 2);
    CHECK(first.at("00") == 333333);
    CHECK(first.at("11") == 666667);
    CHECK(first.at("00") + first.at("11") == 1000000);

    std::map<std::string, std::uint64_t> reversed;
    reversed["11"] = 2;
    reversed["00"] = 1;
    const auto second = lsxcudaq::CountsToProbabilityMicros(reversed, 3);
    CHECK(second == first);
}

TEST_CASE("cudaq backend: bad count totals fail closed",
          "[taskmosaic][cudaq]")
{
    CHECK_THROWS_AS(lsxcudaq::CountsToProbabilityMicros({}, 3),
                    std::invalid_argument);
    CHECK_THROWS_AS(lsxcudaq::CountsToProbabilityMicros({{"00", 0}}, 0),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        lsxcudaq::CountsToProbabilityMicros({{"00", 1}, {"11", 1}}, 3),
        std::invalid_argument);
}
#endif