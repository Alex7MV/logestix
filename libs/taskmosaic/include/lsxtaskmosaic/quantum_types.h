#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace taskmosaic::quantum {

inline constexpr std::int64_t kMicro = 1'000'000;

struct QuantumOperation {
    std::string gate;
    std::vector<std::uint32_t> controls;
    std::vector<std::uint32_t> targets;
    std::vector<std::int64_t> params_micros;
};

struct CircuitRequest {
    std::string circuit_id;
    std::uint32_t num_qubits = 0;
    std::uint32_t depth = 0;
    std::uint32_t two_qubit_gates = 0;
    std::vector<std::string> required_basis;
    std::int64_t min_fidelity_micros = 0;
    std::int64_t max_latency_us = 0;
    std::uint64_t shots = 1000;
    std::uint64_t seed = 0;
    bool strict_seed = true;
    std::vector<std::string> required_tags;
    std::string operations_json = "[]";
};

struct QuantumMeasurementResult {
    std::string backend_id;
    std::uint64_t shots = 0;
    std::map<std::string, std::int64_t> probabilities_micros;
    std::uint64_t applied_seed = 0;
    std::int64_t fidelity_micros = 0;
    std::int64_t backend_time_us = 0;
};

struct BackendExecutionResult {
    enum class Status { kSuccess, kUnavailable, kFailed };

    Status status = Status::kFailed;
    std::optional<QuantumMeasurementResult> measurement;
    std::string error;
};

class IQuantumExecutionBackend {
public:
    virtual ~IQuantumExecutionBackend() = default;
    virtual BackendExecutionResult Execute(
        const CircuitRequest &request,
        std::string_view backend_config_json) = 0;
};

}  // namespace taskmosaic::quantum