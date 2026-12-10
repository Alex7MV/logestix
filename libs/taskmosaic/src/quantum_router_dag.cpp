#include "lsxtaskmosaic/quantum_router_dag.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace taskmosaic::quantum {
namespace {

constexpr const char *kExtractorNode = "CircuitConstraintExtractorNode";
constexpr const char *kRouterNode = "DeterministicBackendRouterNode";
constexpr const char *kBridgeNode = "QuantumExecutionBridgeNode";
constexpr const char *kGuardNode = "QuantumInvariantGuardNode";

std::uint64_t NowMicros()
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::uint64_t SinceMicros(std::uint64_t start)
{
    const std::uint64_t now = NowMicros();
    return now >= start ? now - start : 0;
}

void AddTrace(DagRunResult &result, const std::string &node,
              const std::string &action, const std::string &subject,
              const std::string &detail, std::uint64_t micros)
{
    result.trace.push_back(
        TraceEvent{node, action, subject, detail, micros});
}

void AddTiming(DagRunResult &result, const std::string &node,
               std::uint64_t micros)
{
    result.timings.push_back(NodeTiming{node, micros});
}

std::string JsonEscape(std::string_view text)
{
    std::string out;
    out.reserve(text.size() + 2);
    for (char c : text) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xf]);
                    out.push_back(kHex[c & 0xf]);
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

std::string JsonStringArray(const std::vector<std::string> &values)
{
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += "\"" + JsonEscape(values[i]) + "\"";
    }
    out += "]";
    return out;
}

std::string RequestToJson(const CircuitRequest &request)
{
    std::string out = "{";
    out += "\"schema_version\":1,";
    out += "\"circuit_id\":\"" + JsonEscape(request.circuit_id) + "\",";
    out += "\"num_qubits\":" + std::to_string(request.num_qubits) + ",";
    out += "\"depth\":" + std::to_string(request.depth) + ",";
    out += "\"two_qubit_gates\":" +
           std::to_string(request.two_qubit_gates) + ",";
    out += "\"required_basis\":" +
           JsonStringArray(request.required_basis) + ",";
    out += "\"min_fidelity_micros\":" +
           std::to_string(request.min_fidelity_micros) + ",";
    out += "\"max_latency_us\":" +
           std::to_string(request.max_latency_us) + ",";
    out += "\"shots\":" + std::to_string(request.shots) + ",";
    out += "\"seed\":" + std::to_string(request.seed) + ",";
    out += std::string("\"strict_seed\":") +
           (request.strict_seed ? "true" : "false") + ",";
    out += "\"required_tags\":" + JsonStringArray(request.required_tags) +
           ",";
    out += "\"operations\":" +
           (request.operations_json.empty() ? std::string("[]")
                                            : request.operations_json) +
           "}";
    return out;
}

std::string JoinValues(const std::vector<std::string> &values)
{
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += values[i];
    }
    return out;
}

std::vector<std::string> MissingBasis(const CircuitRequest &request,
                                      const BackendProfile &profile)
{
    std::vector<std::string> missing;
    for (const std::string &gate : request.required_basis) {
        if (std::find(profile.supported_basis.begin(),
                      profile.supported_basis.end(),
                      gate) == profile.supported_basis.end())
            missing.push_back(gate);
    }
    return missing;
}

std::vector<std::string> MissingTags(const CircuitRequest &request,
                                     const BackendProfile &profile)
{
    std::vector<std::string> missing;
    for (const std::string &tag : request.required_tags) {
        if (std::find(profile.tags.begin(), profile.tags.end(), tag) ==
            profile.tags.end())
            missing.push_back(tag);
    }
    return missing;
}

std::uint64_t DenseStateBytes(std::uint32_t num_qubits,
                              std::uint64_t bytes_per_amplitude)
{
    if (bytes_per_amplitude == 0) return 0;
    if (num_qubits >= 64) return std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t amplitudes = std::uint64_t{1} << num_qubits;
    if (amplitudes >
        std::numeric_limits<std::uint64_t>::max() / bytes_per_amplitude)
        return std::numeric_limits<std::uint64_t>::max();
    return amplitudes * bytes_per_amplitude;
}

CriterionScore ScoreOne(const ScoreCriterion &criterion,
                        const BackendProfile &profile,
                        const CircuitRequest &request)
{
    std::int64_t metric = 0;
    switch (criterion.metric) {
        case ScoreMetric::kFidelity:
            metric = profile.fidelity_micros;
            break;
        case ScoreMetric::kLatency:
            metric = profile.estimated_latency_us;
            break;
        case ScoreMetric::kQubitHeadroom:
            metric = static_cast<std::int64_t>(profile.max_qubits) -
                     static_cast<std::int64_t>(request.num_qubits);
            break;
    }

    const std::int64_t clamped =
        std::max(criterion.lo, std::min(criterion.hi, metric));
    const std::int64_t span = criterion.hi - criterion.lo;
    const std::int64_t forward =
        ((clamped - criterion.lo) * kMicro) / span;
    const std::int64_t norm =
        criterion.direction == ScoreDirection::kHigherBetter
            ? forward
            : kMicro - forward;
    const std::int64_t weight_micros = criterion.weight * 10000;
    CriterionScore score;
    score.criterion_id = criterion.id;
    score.norm_micros = norm;
    score.contribution_micros =
        (weight_micros * norm + kMicro / 2) / kMicro;
    return score;
}

struct Candidate {
    const BackendProfile *profile = nullptr;
    RankedBackend ranked;
};

std::string ReadFileText(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

template <typename T>
LoadResult<T> Failure(std::vector<ConfigError> errors)
{
    LoadResult<T> result;
    result.ok = false;
    result.errors = std::move(errors);
    return result;
}

template <typename T>
LoadResult<T> Success(T value)
{
    LoadResult<T> result;
    result.ok = true;
    result.value = std::move(value);
    return result;
}

struct GuardCheck {
    enum class Kind { kPass, kShapeFailure, kInvariantViolation };
    Kind kind = Kind::kPass;
    InvariantCode invariant = InvariantCode::kNone;
    std::string detail;
};

GuardCheck CheckMeasurement(const QuantumMeasurementResult &measurement,
                            const CircuitRequest &request,
                            std::int64_t tolerance_micros)
{
    GuardCheck check;
    auto shape_failure = [&](const std::string &detail) {
        check.kind = GuardCheck::Kind::kShapeFailure;
        check.detail = detail;
        return check;
    };
    auto violation = [&](InvariantCode code, const std::string &detail) {
        check.kind = GuardCheck::Kind::kInvariantViolation;
        check.invariant = code;
        check.detail = detail;
        return check;
    };

    if (measurement.shots == 0 || measurement.shots != request.shots)
        return shape_failure("shots=" +
                             std::to_string(measurement.shots) +
                             " expected=" +
                             std::to_string(request.shots));
    if (measurement.fidelity_micros < 0 ||
        measurement.fidelity_micros > kMicro)
        return shape_failure("fidelity_micros=" +
                             std::to_string(measurement.fidelity_micros));
    if (measurement.backend_time_us < 0)
        return shape_failure("backend_time_us=" +
                             std::to_string(measurement.backend_time_us));

    for (const auto &[state, probability] :
         measurement.probabilities_micros) {
        if (state.size() != request.num_qubits)
            return shape_failure("state '" + state + "' has " +
                                 std::to_string(state.size()) +
                                 " bits, expected " +
                                 std::to_string(request.num_qubits));
        for (char bit : state) {
            if (bit != '0' && bit != '1')
                return shape_failure("state '" + state +
                                     "' is not a bit string");
        }
    }

    for (const auto &[state, probability] :
         measurement.probabilities_micros) {
        if (probability < 0 || probability > kMicro)
            return violation(
                InvariantCode::kNegativeOrOverflowProbability,
                "state=" + state + " probability=" +
                    std::to_string(probability));
    }

    std::uint64_t sum = 0;
    bool overflow = false;
    for (const auto &[state, probability] :
         measurement.probabilities_micros) {
        const auto p = static_cast<std::uint64_t>(probability);
        if (p > std::numeric_limits<std::uint64_t>::max() - sum) {
            overflow = true;
            break;
        }
        sum += p;
    }
    const std::uint64_t lower =
        static_cast<std::uint64_t>(kMicro - tolerance_micros);
    const std::uint64_t upper =
        static_cast<std::uint64_t>(kMicro + tolerance_micros);
    if (overflow || sum < lower || sum > upper)
        return violation(InvariantCode::kNormalizationDrift,
                         "sum=" + std::to_string(sum) + " expected=" +
                             std::to_string(kMicro) + " tolerance=" +
                             std::to_string(tolerance_micros));

    if (request.strict_seed && measurement.applied_seed != request.seed)
        return violation(InvariantCode::kSeedMismatch,
                         "applied=" +
                             std::to_string(measurement.applied_seed) +
                             " requested=" +
                             std::to_string(request.seed));
    if (measurement.fidelity_micros < request.min_fidelity_micros)
        return violation(InvariantCode::kFidelityBelowSla,
                         "measured=" +
                             std::to_string(measurement.fidelity_micros) +
                             " required=" +
                             std::to_string(request.min_fidelity_micros));
    return check;
}

}  // namespace

const char *DagStatusCodeName(DagStatusCode code)
{
    switch (code) {
        case DagStatusCode::kSuccess: return "kSuccess";
        case DagStatusCode::kInvalidRequest: return "kInvalidRequest";
        case DagStatusCode::kNoFeasibleBackend: return "kNoFeasibleBackend";
        case DagStatusCode::kBackendUnavailable: return "kBackendUnavailable";
        case DagStatusCode::kBackendFailed: return "kBackendFailed";
        case DagStatusCode::kInvariantViolation: return "kInvariantViolation";
    }
    return "unknown";
}

const char *InvariantCodeName(InvariantCode code)
{
    switch (code) {
        case InvariantCode::kNone: return "none";
        case InvariantCode::kNegativeOrOverflowProbability:
            return "negative_or_overflow_probability";
        case InvariantCode::kNormalizationDrift:
            return "normalization_drift";
        case InvariantCode::kSeedMismatch: return "seed_mismatch";
        case InvariantCode::kFidelityBelowSla: return "fidelity_below_sla";
    }
    return "unknown";
}

std::string DescribeDecision(const DagRunResult &result)
{
    std::string out = "status=";
    out += DagStatusCodeName(result.status);
    out += ";selected=" + result.selected_backend;
    for (const RankedBackend &ranked : result.ranking) {
        out += ";rank" + std::to_string(ranked.rank) + "=" +
               ranked.backend_id + ":" +
               std::to_string(ranked.total_micros);
        for (const CriterionScore &criterion : ranked.breakdown) {
            out += ":" + criterion.criterion_id + "=" +
                   std::to_string(criterion.contribution_micros);
        }
    }
    for (const RejectionReason &rejection : result.rejections) {
        out += ";reject=" + rejection.backend_id + ":" + rejection.code;
    }
    out += ";invariant=";
    out += InvariantCodeName(result.invariant);
    out += ";attempts=" + std::to_string(result.attempts);
    return out;
}

HybridQuantumClassicalDag::HybridQuantumClassicalDag(
    BackendCatalog catalog, RouterSchema schema,
    IQuantumExecutionBackend &backend)
    : catalog_(std::move(catalog)),
      schema_(std::move(schema)),
      backend_(backend)
{
}

LoadResult<std::unique_ptr<HybridQuantumClassicalDag>>
HybridQuantumClassicalDag::Create(std::string_view catalog_json,
                                  std::string_view schema_json,
                                  IQuantumExecutionBackend &backend)
{
    auto catalog = ParseBackendCatalog(catalog_json);
    auto schema = ParseRouterSchema(schema_json);
    if (!catalog.ok || !schema.ok) {
        std::vector<ConfigError> errors;
        errors.insert(errors.end(), catalog.errors.begin(),
                      catalog.errors.end());
        errors.insert(errors.end(), schema.errors.begin(), schema.errors.end());
        return Failure<std::unique_ptr<HybridQuantumClassicalDag>>(
            std::move(errors));
    }

    std::unique_ptr<HybridQuantumClassicalDag> dag(
        new HybridQuantumClassicalDag(std::move(*catalog.value),
                                      std::move(*schema.value), backend));
    return Success(std::move(dag));
}

LoadResult<std::unique_ptr<HybridQuantumClassicalDag>>
HybridQuantumClassicalDag::CreateFromFiles(const std::string &catalog_path,
                                           const std::string &schema_path,
                                           IQuantumExecutionBackend &backend)
{
    std::vector<ConfigError> errors;
    const std::string catalog_json = ReadFileText(catalog_path);
    const std::string schema_json = ReadFileText(schema_path);
    if (catalog_json.empty())
        errors.push_back(
            ConfigError{"file", "cannot read catalog: " + catalog_path});
    if (schema_json.empty())
        errors.push_back(
            ConfigError{"file", "cannot read schema: " + schema_path});
    if (!errors.empty())
        return Failure<std::unique_ptr<HybridQuantumClassicalDag>>(
            std::move(errors));
    return Create(catalog_json, schema_json, backend);
}

DagRunResult HybridQuantumClassicalDag::Run(std::string_view json)
{
    const std::uint64_t total_started = NowMicros();
    const std::uint64_t extract_started = NowMicros();
    auto parsed = ParseCircuitRequest(json);
    DagRunResult result;
    result.total_micros = 0;
    if (!parsed.ok) {
        result.status = DagStatusCode::kInvalidRequest;
        for (const ConfigError &error : parsed.errors)
            AddTrace(result, kExtractorNode, "reject", error.path,
                     error.message, 0);
        AddTiming(result, kExtractorNode, SinceMicros(extract_started));
        result.total_micros = SinceMicros(total_started);
        return result;
    }
    const std::uint64_t extract_micros = SinceMicros(extract_started);

    const CircuitRequest &request = *parsed.value;
    AddTrace(result, kExtractorNode, "parsed", request.circuit_id,
             "qubits=" + std::to_string(request.num_qubits) +
                 " depth=" + std::to_string(request.depth) +
                 " two_qubit=" +
                 std::to_string(request.two_qubit_gates),
             extract_micros);
    AddTiming(result, kExtractorNode, extract_micros);

    const std::uint64_t route_started = NowMicros();
    std::vector<RejectionReason> rejections;
    std::vector<Candidate> candidates;
    for (const BackendProfile &profile : catalog_.backends) {
        bool eligible = true;
        auto reject = [&](const std::string &code,
                          const std::string &detail) {
            rejections.push_back(
                RejectionReason{profile.id, code, detail});
            eligible = false;
        };

        if (request.num_qubits > profile.max_qubits)
            reject("max_qubits_exceeded",
                   "required=" + std::to_string(request.num_qubits) +
                       " max=" + std::to_string(profile.max_qubits));
        if (request.depth > profile.max_depth)
            reject("max_depth_exceeded",
                   "required=" + std::to_string(request.depth) +
                       " max=" + std::to_string(profile.max_depth));
        if (request.two_qubit_gates > profile.max_two_qubit_gates)
            reject("two_qubit_gate_limit_exceeded",
                   "required=" + std::to_string(request.two_qubit_gates) +
                       " max=" +
                       std::to_string(profile.max_two_qubit_gates));
        if (profile.fidelity_micros < request.min_fidelity_micros)
            reject("fidelity_below_sla",
                   "profile=" +
                       std::to_string(profile.fidelity_micros) +
                       " required=" +
                       std::to_string(request.min_fidelity_micros));
        if (profile.estimated_latency_us > request.max_latency_us)
            reject("latency_sla_exceeded",
                   "profile=" +
                       std::to_string(profile.estimated_latency_us) +
                       " required<=" +
                       std::to_string(request.max_latency_us));

        const std::vector<std::string> missing_basis =
            MissingBasis(request, profile);
        if (!missing_basis.empty())
            reject("basis_unsupported",
                   "missing=" + JoinValues(missing_basis));
        const std::vector<std::string> missing_tags =
            MissingTags(request, profile);
        if (!missing_tags.empty())
            reject("tag_mismatch",
                   "missing=" + JoinValues(missing_tags));

        if (profile.dense_state_vector) {
            const std::uint64_t required = DenseStateBytes(
                request.num_qubits, profile.bytes_per_amplitude);
            if (required > profile.memory_bytes)
                reject("dense_state_memory_exceeded",
                       "required=" + std::to_string(required) +
                           " memory=" +
                           std::to_string(profile.memory_bytes));
        }

        if (!eligible) continue;

        RankedBackend ranked;
        ranked.backend_id = profile.id;
        for (const ScoreCriterion &criterion : schema_.criteria) {
            CriterionScore score =
                ScoreOne(criterion, profile, request);
            ranked.total_micros += score.contribution_micros;
            ranked.breakdown.push_back(std::move(score));
        }
        candidates.push_back(Candidate{&profile, std::move(ranked)});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate &a, const Candidate &b) {
                  if (a.ranked.total_micros != b.ranked.total_micros)
                      return a.ranked.total_micros > b.ranked.total_micros;
                  return a.ranked.backend_id < b.ranked.backend_id;
              });

    std::vector<const BackendProfile *> ordered;
    ordered.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        candidates[i].ranked.rank = static_cast<int>(i + 1);
        ordered.push_back(candidates[i].profile);
        result.ranking.push_back(std::move(candidates[i].ranked));
    }
    result.rejections = std::move(rejections);
    for (const RejectionReason &rejection : result.rejections)
        AddTrace(result, kRouterNode, "reject", rejection.backend_id,
                 rejection.code + " " + rejection.detail, 0);
    for (const RankedBackend &ranked : result.ranking)
        AddTrace(result, kRouterNode, "rank", ranked.backend_id,
                 "total=" + std::to_string(ranked.total_micros), 0);
    AddTiming(result, kRouterNode, SinceMicros(route_started));

    if (ordered.empty()) {
        result.status = DagStatusCode::kNoFeasibleBackend;
        result.total_micros = SinceMicros(total_started);
        return result;
    }

    const std::uint64_t bridge_started = NowMicros();
    bool saw_unavailable = false;
    bool terminal = false;
    bool any_guard = false;
    std::uint64_t guard_micros = 0;

    for (std::size_t i = 0; i < ordered.size() && !terminal; ++i) {
        const BackendProfile *profile = ordered[i];
        int invariant_retries = 0;
        while (true) {
            ++result.attempts;
            result.selected_backend = profile->id;
            const std::uint64_t attempt_started = NowMicros();
            BackendExecutionResult execution =
                backend_.Execute(request, profile->execution_config_json);
            AddTrace(result, kBridgeNode, "attempt", profile->id,
                     execution.error, SinceMicros(attempt_started));

            if (execution.status ==
                BackendExecutionResult::Status::kUnavailable) {
                saw_unavailable = true;
                if (!schema_.fallback_on_unavailable) {
                    result.status = DagStatusCode::kBackendUnavailable;
                    result.invariant = InvariantCode::kNone;
                    terminal = true;
                    break;
                }
                result.invariant = InvariantCode::kNone;
                if (i + 1 < ordered.size()) {
                    AddTrace(result, kBridgeNode, "fallback",
                             ordered[i + 1]->id,
                             "from=" + profile->id, 0);
                }
                break;  // next candidate
            }
            if (execution.status ==
                BackendExecutionResult::Status::kFailed) {
                result.status = DagStatusCode::kBackendFailed;
                result.invariant = InvariantCode::kNone;
                terminal = true;
                break;
            }
            if (!execution.measurement.has_value()) {
                result.status = DagStatusCode::kBackendFailed;
                result.invariant = InvariantCode::kNone;
                AddTrace(result, kBridgeNode, "invalid", profile->id,
                         "successful backend call carried no measurement", 0);
                terminal = true;
                break;
            }

            QuantumMeasurementResult measurement =
                std::move(*execution.measurement);
            if (measurement.backend_id.empty()) {
                measurement.backend_id = profile->id;
            } else if (measurement.backend_id != profile->id) {
                AddTrace(result, kBridgeNode, "invalid", profile->id,
                         "backend id mismatch: " + measurement.backend_id, 0);
                result.status = DagStatusCode::kBackendFailed;
                result.invariant = InvariantCode::kNone;
                terminal = true;
                break;
            }

            const std::uint64_t guard_started = NowMicros();
            const GuardCheck check =
                CheckMeasurement(measurement, request,
                                 schema_.tolerance_micros);
            guard_micros += SinceMicros(guard_started);
            any_guard = true;

            if (check.kind == GuardCheck::Kind::kShapeFailure) {
                AddTrace(result, kGuardNode, "reject", profile->id,
                         check.detail, 0);
                result.status = DagStatusCode::kBackendFailed;
                result.invariant = InvariantCode::kNone;
                terminal = true;
                break;
            }
            if (check.kind == GuardCheck::Kind::kInvariantViolation) {
                result.invariant = check.invariant;
                AddTrace(result, kGuardNode, "violation", profile->id,
                         std::string(InvariantCodeName(check.invariant)) +
                             " " + check.detail,
                         0);
                if (invariant_retries < schema_.max_invariant_retries) {
                    ++invariant_retries;
                    AddTrace(result, kGuardNode, "retry", profile->id,
                             "retry=" +
                                 std::to_string(invariant_retries),
                             0);
                    continue;
                }
                result.status = DagStatusCode::kInvariantViolation;
                terminal = true;
                break;
            }

            AddTrace(result, kGuardNode, "pass", profile->id,
                     "distribution verified", 0);
            result.status = DagStatusCode::kSuccess;
            result.invariant = InvariantCode::kNone;
            result.measurement = std::move(measurement);
            terminal = true;
            break;
        }
    }

    if (!terminal) {
        if (saw_unavailable)
            result.status = DagStatusCode::kBackendUnavailable;
        else if (result.status == DagStatusCode::kInvalidRequest)
            result.status = DagStatusCode::kBackendFailed;
    }
    AddTiming(result, kBridgeNode, SinceMicros(bridge_started));
    if (any_guard) AddTiming(result, kGuardNode, guard_micros);
    result.total_micros = SinceMicros(total_started);
    return result;
}

DagRunResult HybridQuantumClassicalDag::Run(const CircuitRequest &request)
{
    return Run(RequestToJson(request));
}

}  // namespace taskmosaic::quantum