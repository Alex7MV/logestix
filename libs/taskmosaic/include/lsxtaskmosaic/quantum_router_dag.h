#pragma once

#include <lsxtaskmosaic/quantum_types.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace taskmosaic::quantum {

struct ConfigError {
    std::string path;
    std::string message;
};

template <typename T>
struct LoadResult {
    bool ok = false;
    std::optional<T> value;
    std::vector<ConfigError> errors;
};

LoadResult<CircuitRequest> ParseCircuitRequest(std::string_view json);
LoadResult<std::vector<QuantumOperation>> ParseCircuitOperations(
    std::string_view json);

struct BackendProfile {
    std::string id;
    std::vector<std::string> tags;
    std::vector<std::string> supported_basis;
    std::uint32_t max_qubits = 0;
    std::int64_t max_depth = 0;
    std::int64_t max_two_qubit_gates = 0;
    std::int64_t fidelity_micros = 0;
    std::int64_t estimated_latency_us = 0;
    bool dense_state_vector = false;
    std::uint64_t memory_bytes = 0;
    std::uint64_t bytes_per_amplitude = 0;
    std::string execution_config_json = "{}";
};

struct BackendCatalog {
    int schema_version = 1;
    std::vector<BackendProfile> backends;
};

enum class ScoreMetric { kFidelity, kLatency, kQubitHeadroom };
enum class ScoreDirection { kHigherBetter, kLowerBetter };

struct ScoreCriterion {
    std::string id;
    ScoreMetric metric = ScoreMetric::kFidelity;
    ScoreDirection direction = ScoreDirection::kHigherBetter;
    std::int64_t weight = 0;
    std::int64_t lo = 0;
    std::int64_t hi = 0;
};

struct RouterSchema {
    int schema_version = 1;
    std::int64_t tolerance_micros = 0;
    bool fallback_on_unavailable = true;
    int max_invariant_retries = 0;
    std::vector<ScoreCriterion> criteria;
};

LoadResult<BackendCatalog> ParseBackendCatalog(std::string_view json);
LoadResult<RouterSchema> ParseRouterSchema(std::string_view json);

}  // namespace taskmosaic::quantum