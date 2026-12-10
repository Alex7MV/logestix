// taskmosaic_quantum_demo — routing and invariant-proof demonstration.
//
// This is deliberately a replay driver, not a quantum simulator: it runs the
// real deterministic DAG over the real example catalog/schema and emits a
// synthetic valid (or deliberately invalid) measurement per selected route.
// It exists so the routing, trace and guard are observable without a quantum
// runtime. All process-global runtime concerns stay in the optional adapter.
#include <lsxtaskmosaic/quantum_router_dag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

using taskmosaic::quantum::BackendExecutionResult;
using taskmosaic::quantum::BackendProfile;
using taskmosaic::quantum::CircuitRequest;
using taskmosaic::quantum::DagRunResult;
using taskmosaic::quantum::DagStatusCode;
using taskmosaic::quantum::HybridQuantumClassicalDag;
using taskmosaic::quantum::IQuantumExecutionBackend;
using taskmosaic::quantum::InvariantCode;
using taskmosaic::quantum::QuantumMeasurementResult;

struct Options {
    std::string catalog;
    std::string schema;
    std::string inject;
    bool check = false;
};

const char *kDefaultCatalog =
    LSX_SOURCE_DIR "/examples/cudaq_hybrid_router/backends_catalog.json";
const char *kDefaultSchema =
    LSX_SOURCE_DIR "/examples/cudaq_hybrid_router/router_schema.json";

bool KnownInjection(const std::string &code)
{
    return code == "negative_or_overflow_probability" ||
           code == "normalization_drift" || code == "seed_mismatch" ||
           code == "fidelity_below_sla";
}

bool ParseArgs(int argc, char **argv, Options &out, std::string &error)
{
    out.catalog = kDefaultCatalog;
    out.schema = kDefaultSchema;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](std::string &dest) {
            if (i + 1 >= argc) {
                error = "missing value for " + arg;
                return false;
            }
            dest = argv[++i];
            return true;
        };
        if (arg == "--catalog") {
            if (!value(out.catalog)) return false;
        } else if (arg == "--schema") {
            if (!value(out.schema)) return false;
        } else if (arg == "--check") {
            out.check = true;
        } else if (arg == "--inject-invariant-violation") {
            if (!value(out.inject)) return false;
            if (!KnownInjection(out.inject)) {
                error = "unknown invariant code: " + out.inject;
                return false;
            }
        } else {
            error = "unknown argument: " + arg;
            return false;
        }
    }
    return true;
}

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

std::string GhRequest(std::uint32_t qubits,
                      const std::vector<std::string> &tags,
                      std::int64_t min_fidelity_micros,
                      std::int64_t max_latency_us)
{
    std::string ops = "[{\"gate\":\"h\",\"targets\":[0]}";
    for (std::uint32_t q = 1; q < qubits; ++q) {
        ops += ",{\"gate\":\"cx\",\"controls\":[" +
               std::to_string(q - 1) + "],\"targets\":[" +
               std::to_string(q) + "]}";
    }
    ops += "]";

    std::string out = "{";
    out += "\"schema_version\":1,";
    out += "\"circuit_id\":\"demo-" + std::to_string(qubits) + "\",";
    out += "\"num_qubits\":" + std::to_string(qubits) + ",";
    out += "\"depth\":" + std::to_string(qubits) + ",";
    out += "\"two_qubit_gates\":" + std::to_string(qubits - 1) + ",";
    out += "\"required_basis\":[\"h\",\"cx\"],";
    out += "\"min_fidelity_micros\":" +
           std::to_string(min_fidelity_micros) + ",";
    out += "\"max_latency_us\":" + std::to_string(max_latency_us) + ",";
    out += "\"shots\":10000,";
    out += "\"seed\":1234,";
    out += "\"strict_seed\":true,";
    out += "\"required_tags\":" + JsonStrings(tags) + ",";
    out += "\"operations\":" + ops + "}";
    return out;
}

class ReplayBackend final : public IQuantumExecutionBackend {
public:
    explicit ReplayBackend(std::string injection)
        : injection_(std::move(injection))
    {
    }

    BackendExecutionResult Execute(
        const CircuitRequest &request,
        std::string_view) override
    {
        QuantumMeasurementResult measurement;
        measurement.backend_id.clear();  // the DAG stamps the selected id
        measurement.shots = request.shots;
        measurement.applied_seed = request.seed;
        measurement.fidelity_micros = 999000;
        measurement.backend_time_us =
            100 + static_cast<std::int64_t>(request.num_qubits);
        const std::string zeros(request.num_qubits, '0');
        const std::string ones(request.num_qubits, '1');
        measurement.probabilities_micros[zeros] = 500000;
        measurement.probabilities_micros[ones] = 500000;

        if (injection_ == "negative_or_overflow_probability") {
            measurement.probabilities_micros[zeros] = 1000001;
            measurement.probabilities_micros[ones] = -1;
        } else if (injection_ == "normalization_drift") {
            measurement.probabilities_micros[zeros] = 400000;
            measurement.probabilities_micros[ones] = 400000;
        } else if (injection_ == "seed_mismatch") {
            measurement.applied_seed = request.seed + 1;
        } else if (injection_ == "fidelity_below_sla") {
            measurement.fidelity_micros =
                request.min_fidelity_micros > 0
                    ? request.min_fidelity_micros - 1
                    : 0;
        }
        return {BackendExecutionResult::Status::kSuccess,
                std::move(measurement), ""};
    }

private:
    std::string injection_;
};

void DumpResult(const std::string &title, const DagRunResult &result)
{
    std::cout << "\n=== " << title << " ===\n";
    std::cout << "selected=" << result.selected_backend
              << " status=" << DagStatusCodeName(result.status)
              << " invariant=" << InvariantCodeName(result.invariant)
              << " attempts=" << result.attempts << "\n";
    std::cout << "measurement="
              << (result.measurement.has_value() ? "verified" : "blocked")
              << "\n";

    std::cout << "rejections:\n";
    if (result.rejections.empty()) std::cout << "  (none)\n";
    for (const auto &rejection : result.rejections) {
        std::cout << "  " << rejection.backend_id << " "
                  << rejection.code << " " << rejection.detail << "\n";
    }

    std::cout << "ranking:\n";
    if (result.ranking.empty()) std::cout << "  (none)\n";
    for (const auto &ranked : result.ranking) {
        std::cout << "  #" << ranked.rank << " " << ranked.backend_id
                  << " total=" << ranked.total_micros;
        for (const auto &criterion : ranked.breakdown) {
            std::cout << " " << criterion.criterion_id << "="
                      << criterion.contribution_micros;
        }
        std::cout << "\n";
    }

    std::cout << "trace:\n";
    for (const auto &event : result.trace) {
        std::cout << "  " << event.node << " " << event.action;
        if (!event.subject.empty()) std::cout << " [" << event.subject << "]";
        if (!event.detail.empty()) std::cout << " " << event.detail;
        std::cout << " (" << event.micros << " us)\n";
    }

    std::cout << "timings:\n";
    for (const auto &timing : result.timings) {
        std::cout << "  " << timing.node << " " << timing.micros
                  << " us\n";
    }
    std::cout << "total " << result.total_micros << " us\n";
}

struct Scenario {
    const char *title;
    std::uint32_t qubits;
    std::vector<std::string> tags;
    std::int64_t min_fidelity_micros;
    std::int64_t max_latency_us;
    const char *expected_backend;
};

}  // namespace

int main(int argc, char **argv)
{
    Options options;
    std::string error;
    if (!ParseArgs(argc, argv, options, error)) {
        std::cerr << "taskmosaic_quantum_demo: " << error << "\n";
        return 2;
    }

    ReplayBackend backend(options.inject);
    auto loaded = HybridQuantumClassicalDag::CreateFromFiles(
        options.catalog, options.schema, backend);
    if (!loaded.ok) {
        std::cerr << "taskmosaic_quantum_demo: invalid example files\n";
        for (const auto &item : loaded.errors)
            std::cerr << "  " << item.path << ": " << item.message << "\n";
        return 2;
    }

    if (options.check) {
        std::cout << "valid: " << (*loaded.value)->catalog().backends.size()
                  << " backends, "
                  << (*loaded.value)->schema().criteria.size()
                  << " criteria\n";
        return 0;
    }

    const Scenario scenarios[] = {
        {"26-qubit dense route", 26, {"dense_state"}, 990000, 10000,
         "rtx5090_statevec"},
        {"42-qubit tensor-network route", 42, {"tensor_network"}, 980000,
         10000, "epyc_mps_768gb"},
        {"18-qubit edge route", 18, {"edge"}, 990000, 20000,
         "jetson_orin_15w_sim"},
    };

    bool ok = true;
    for (const Scenario &scenario : scenarios) {
        const DagRunResult result = (*loaded.value)->Run(GhRequest(
            scenario.qubits, scenario.tags, scenario.min_fidelity_micros,
            scenario.max_latency_us));
        DumpResult(scenario.title, result);
        if (options.inject.empty()) {
            if (result.status != DagStatusCode::kSuccess ||
                result.selected_backend != scenario.expected_backend) {
                ok = false;
            }
        } else {
            if (result.status != DagStatusCode::kInvariantViolation ||
                std::string(InvariantCodeName(result.invariant)) !=
                    options.inject) {
                ok = false;
            }
        }
    }

    if (options.inject.empty()) {
        std::cout << "\nreplay note: routing and guard are real; the "
                     "measurement source is a replay, not a simulator.\n";
    } else {
        std::cout << "\ninjection note: expected " << options.inject
                  << "; unverified distributions are blocked.\n";
    }
    return ok ? 0 : 2;
}