#pragma once

#include <lsxtaskmosaic/quantum_types.h>

#include <cstdint>
#include <memory>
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

enum class DagStatusCode {
    kSuccess,
    kInvalidRequest,
    kNoFeasibleBackend,
    kBackendUnavailable,
    kBackendFailed,
    kInvariantViolation
};

enum class InvariantCode {
    kNone,
    kNegativeOrOverflowProbability,
    kNormalizationDrift,
    kSeedMismatch,
    kFidelityBelowSla
};

struct RejectionReason {
    std::string backend_id;
    std::string code;
    std::string detail;
};

struct CriterionScore {
    std::string criterion_id;
    std::int64_t norm_micros = 0;
    std::int64_t contribution_micros = 0;
};

struct RankedBackend {
    std::string backend_id;
    std::int64_t total_micros = 0;
    std::vector<CriterionScore> breakdown;
    int rank = 0;
};

struct TraceEvent {
    std::string node;
    std::string action;
    std::string subject;
    std::string detail;
    std::uint64_t micros = 0;
};

struct NodeTiming {
    std::string node;
    std::uint64_t micros = 0;
};

struct DagRunResult {
    DagStatusCode status = DagStatusCode::kInvalidRequest;
    InvariantCode invariant = InvariantCode::kNone;
    std::optional<QuantumMeasurementResult> measurement;
    std::string selected_backend;
    std::vector<RankedBackend> ranking;
    std::vector<RejectionReason> rejections;
    std::vector<NodeTiming> timings;
    std::vector<TraceEvent> trace;
    std::uint64_t total_micros = 0;
    int attempts = 0;
};

const char *DagStatusCodeName(DagStatusCode code);
const char *InvariantCodeName(InvariantCode code);
std::string DescribeDecision(const DagRunResult &result);

class HybridQuantumClassicalDag {
public:
    static LoadResult<std::unique_ptr<HybridQuantumClassicalDag>> Create(
        std::string_view catalog_json, std::string_view schema_json,
        IQuantumExecutionBackend &backend);
    static LoadResult<std::unique_ptr<HybridQuantumClassicalDag>> CreateFromFiles(
        const std::string &catalog_path, const std::string &schema_path,
        IQuantumExecutionBackend &backend);

    DagRunResult Run(std::string_view circuit_request_json);
    DagRunResult Run(const CircuitRequest &request);

    const BackendCatalog &catalog() const noexcept { return catalog_; }
    const RouterSchema &schema() const noexcept { return schema_; }

private:
    HybridQuantumClassicalDag(BackendCatalog catalog, RouterSchema schema,
                              IQuantumExecutionBackend &backend);

    BackendCatalog catalog_;
    RouterSchema schema_;
    IQuantumExecutionBackend &backend_;
};

}  // namespace taskmosaic::quantum