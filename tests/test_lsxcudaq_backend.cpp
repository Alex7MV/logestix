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

#include <algorithm>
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

std::string GhzChainJson(std::uint32_t qubits)
{
    std::string ops = "[{\"gate\":\"h\",\"targets\":[0]}";
    for (std::uint32_t q = 1; q < qubits; ++q) {
        ops += ",{\"gate\":\"cx\",\"controls\":[" +
               std::to_string(q - 1) + "],\"targets\":[" +
               std::to_string(q) + "]}";
    }
    ops += "]";
    return ops;
}

std::string RequestJson(std::uint32_t qubits,
                        const std::vector<std::string> &tags,
                        std::int64_t min_fidelity_micros,
                        std::int64_t max_latency_us,
                        std::uint64_t shots, std::uint64_t seed,
                        const std::string &ops = {}, int depth = 0,
                        int two_qubit_gates = -1)
{
    const std::string gates = ops.empty() ? GhzChainJson(qubits) : ops;
    const int request_depth =
        depth == 0 ? static_cast<int>(qubits) : depth;
    const int request_two_qubit = two_qubit_gates < 0
                                      ? static_cast<int>(qubits) - 1
                                      : two_qubit_gates;

    std::string tag_json = "[";
    for (std::size_t i = 0; i < tags.size(); ++i) {
        if (i != 0) tag_json += ",";
        tag_json += "\"" + tags[i] + "\"";
    }
    tag_json += "]";

    return std::string("{") +
           "\"schema_version\":1,\"circuit_id\":\"cudaq-parity\","
           "\"num_qubits\":" + std::to_string(qubits) +
           ",\"depth\":" + std::to_string(request_depth) +
           ",\"two_qubit_gates\":" + std::to_string(request_two_qubit) +
           ",\"required_basis\":[\"h\",\"cx\"],"
           "\"min_fidelity_micros\":" +
           std::to_string(min_fidelity_micros) +
           ",\"max_latency_us\":" + std::to_string(max_latency_us) +
           ",\"shots\":" + std::to_string(shots) +
           ",\"seed\":" + std::to_string(seed) +
           ",\"strict_seed\":true,"
           "\"required_tags\":" + tag_json +
           ",\"operations\":" + gates + "}";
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

// The `nvidia` target needs a CUDA device *and* the SDK's cuStateVec NVQIR
// plugin. A host without either cannot run the GPU profile, so the GPU cases
// SKIP with the reason (a visible skip, never a silent pass) instead of
// failing a build that has no GPU in it.
std::string GpuSimulatorUnavailableReason()
{
    std::string reason;
    if (lsxcudaq::GpuTargetAvailable(&reason)) return {};
    return reason;
}

std::string Stats(std::vector<std::int64_t> values)
{
    std::sort(values.begin(), values.end());
    return std::string("min=") + std::to_string(values.front()) +
           " med=" + std::to_string(values[values.size() / 2]) +
           " p95=" + std::to_string(values[(values.size() * 95) / 100]) +
           " max=" + std::to_string(values.back());
}

// Runs the same 2-qubit Bell request `runs` times and reports the DAG total,
// the backend's own measurement and every node's accumulated time. The bridge
// covers CUDA-Q's kernel build, JIT and sampling; the other three nodes are the
// router's own integer work and are reported in the same unit.
void MeasureRuns(const char *label, const std::vector<std::string> &tags,
                 const std::string &expected_backend, std::uint32_t qubits,
                 int runs = 25, const std::string &ops = {},
                 int depth = 0, int two_qubit_gates = -1)
{
    lsxcudaq::CudaQExecutionBackend backend;
    auto dag = MakeExampleDag(backend);
    const std::string request =
        RequestJson(qubits, tags, 990000, 10000, 10000, 1234, ops, depth,
                    two_qubit_gates);

    std::vector<std::int64_t> totals;
    std::vector<std::int64_t> backend_us;
    std::map<std::string, std::vector<std::int64_t>> node_us;
    totals.reserve(static_cast<std::size_t>(runs));
    backend_us.reserve(static_cast<std::size_t>(runs));

    for (int run = 0; run < runs; ++run) {
        const auto result = dag->Run(request);
        REQUIRE(result.status == DagStatusCode::kSuccess);
        REQUIRE(result.selected_backend == expected_backend);
        REQUIRE(result.measurement.has_value());
        totals.push_back(static_cast<std::int64_t>(result.total_micros));
        backend_us.push_back(result.measurement->backend_time_us);
        for (const auto &timing : result.timings)
            node_us[timing.node].push_back(
                static_cast<std::int64_t>(timing.micros));
    }

    WARN("cudaq " << label << " Bell routing+simulation over " << runs
                  << " runs (us): dag " << Stats(totals));
    WARN("cudaq " << label << " Bell backend measurement (us): "
                  << Stats(backend_us));
    for (const auto &[node, values] : node_us)
        WARN("cudaq " << label << " Bell node " << node << " (us): "
                      << Stats(values));
}

void CheckParity(std::uint32_t qubits,
                 const std::vector<std::string> &expected_states,
                 const std::vector<std::string> &required_tags,
                 const std::string &expected_backend)
{
    lsxcudaq::CudaQExecutionBackend backend;
    auto dag = MakeExampleDag(backend);
    const std::string request = RequestJson(
        qubits, required_tags, 990000, 10000, 10000, 1234);

    std::map<std::string, std::int64_t> first;
    for (int run = 0; run < 3; ++run) {
        const auto result = dag->Run(request);
        REQUIRE(result.status == DagStatusCode::kSuccess);
        REQUIRE(result.selected_backend == expected_backend);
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
    CheckParity(2, {"00", "11"}, {"cpu"}, "qpp_cpu_sim");
}

TEST_CASE("cudaq backend: GHZ parity is fixed-seed reproducible",
          "[taskmosaic][cudaq]")
{
    CheckParity(3, {"000", "111"}, {"cpu"}, "qpp_cpu_sim");
}

// The dense-state profile in the example catalog is the one whose
// execution_config names CUDA-Q's GPU simulator (`target: nvidia`), so a
// request that requires the `dense_state` tag is the path that actually
// executes on the host GPU instead of the CPU state vector.
TEST_CASE("cudaq backend: Bell parity runs on the GPU state-vector profile",
          "[taskmosaic][cudaq][gpu]")
{
    const std::string reason = GpuSimulatorUnavailableReason();
    if (!reason.empty()) SKIP(reason);
    CheckParity(2, {"00", "11"}, {"dense_state"}, "rtx5090_statevec");
}

TEST_CASE("cudaq backend: GHZ parity runs on the GPU state-vector profile",
          "[taskmosaic][cudaq][gpu]")
{
    const std::string reason = GpuSimulatorUnavailableReason();
    if (!reason.empty()) SKIP(reason);
    CheckParity(3, {"000", "111"}, {"dense_state"}, "rtx5090_statevec");
}

TEST_CASE("cudaq backend: GPU routing and simulation timings",
          "[taskmosaic][cudaq][gpu]")
{
    const std::string reason = GpuSimulatorUnavailableReason();
    if (!reason.empty()) SKIP(reason);
    MeasureRuns("GPU", {"dense_state"}, "rtx5090_statevec", 2);
}

// The same protocol on the CPU state-vector profile, so the GPU number has a
// reference next to it instead of being an isolated figure.
TEST_CASE("cudaq backend: CPU routing and simulation timings",
          "[taskmosaic][cudaq]")
{
    MeasureRuns("CPU", {"cpu"}, "qpp_cpu_sim", 2);
}

// At 2 qubits the CUDA-Q round trip (kernel build, JIT, launch) dominates both
// runtimes, so the two medians sit next to each other. A 20-qubit register is
// the smallest ladder rung where the state-vector work is large enough to show
// which simulator is doing it, and it is the widest profile the CPU catalog row
// allows, so the comparison stays like-for-like.
TEST_CASE("cudaq backend: 20-qubit GHZ timing, GPU state vector",
          "[taskmosaic][cudaq][gpu]")
{
    const std::string reason = GpuSimulatorUnavailableReason();
    if (!reason.empty()) SKIP(reason);
    MeasureRuns("GPU-20q", {"dense_state"}, "rtx5090_statevec", 20, 10);
}

TEST_CASE("cudaq backend: 20-qubit GHZ timing, CPU state vector",
          "[taskmosaic][cudaq]")
{
    MeasureRuns("CPU-20q", {"cpu"}, "qpp_cpu_sim", 20, 10);
}

// Attribution run: the same 20-qubit register with a 5-gate circuit instead of
// 20. If the bridge cost tracked the state-vector arithmetic it would barely
// move (2^20 amplitudes, ~1 ms of work either way); if it tracks the number of
// gates it is CUDA-Q's per-run kernel construction and JIT that the DAG is
// paying for. The two numbers differ by much more than jitter, so the report
// says which one it is instead of guessing.
TEST_CASE("cudaq backend: 20-qubit 5-gate attribution run",
          "[taskmosaic][cudaq][gpu]")
{
    const std::string reason = GpuSimulatorUnavailableReason();
    if (!reason.empty()) SKIP(reason);
    const std::string short_circuit =
        "[{\"gate\":\"h\",\"targets\":[0]},"
        "{\"gate\":\"cx\",\"controls\":[0],\"targets\":[1]},"
        "{\"gate\":\"cx\",\"controls\":[1],\"targets\":[2]},"
        "{\"gate\":\"cx\",\"controls\":[2],\"targets\":[3]},"
        "{\"gate\":\"cx\",\"controls\":[3],\"targets\":[4]}]";
    MeasureRuns("GPU-20q-5gate", {"dense_state"}, "rtx5090_statevec", 20, 10,
                short_circuit, 5, 4);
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