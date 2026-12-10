#include "lsxcudaq/cudaq_execution_backend.h"

#include <cudaq.h>
#include <cudaq/builder.h>
#include <cudaq/host_config.h>
#include <simdjson.h>

#include <lsxtaskmosaic/quantum_router_dag.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lsxcudaq {
namespace {

using taskmosaic::quantum::BackendExecutionResult;
using taskmosaic::quantum::CircuitRequest;
using taskmosaic::quantum::QuantumMeasurementResult;

struct MulDivResult {
    std::uint64_t quotient = 0;
    std::uint64_t remainder = 0;
};

// floor(value * multiplier / divisor) and the remainder, for value < divisor
// and multiplier <= 1_000_000. Binary long multiplication keeps every
// intermediate below 2^64, so the conversion never needs a wider type.
MulDivResult MulDivSmall(std::uint64_t value, std::uint64_t multiplier,
                         std::uint64_t divisor)
{
    MulDivResult result;
    for (int bit = 19; bit >= 0; --bit) {
        const bool doubled_carry = result.remainder >= divisor - result.remainder;
        result.quotient = result.quotient * 2 + (doubled_carry ? 1 : 0);
        result.remainder =
            doubled_carry
                ? result.remainder - (divisor - result.remainder)
                : result.remainder + result.remainder;
        if (((multiplier >> bit) & 1ULL) != 0) {
            if (result.remainder >= divisor - value) {
                ++result.quotient;
                result.remainder -= divisor - value;
            } else {
                result.remainder += value;
            }
        }
    }
    return result;
}

BackendExecutionResult Failure(BackendExecutionResult::Status status,
                               const std::string &error)
{
    BackendExecutionResult result;
    result.status = status;
    result.error = error;
    return result;
}

std::string JoinErrors(
    const std::vector<taskmosaic::quantum::ConfigError> &errors)
{
    std::string out;
    for (const auto &error : errors) {
        if (!out.empty()) out += "; ";
        out += error.path + ": " + error.message;
    }
    return out;
}

std::uint64_t NowMicros()
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

}  // namespace

std::map<std::string, std::int64_t> CountsToProbabilityMicros(
    const std::map<std::string, std::uint64_t> &counts,
    std::uint64_t shots)
{
    if (shots == 0)
        throw std::invalid_argument("shots must be positive");
    if (counts.empty())
        throw std::invalid_argument("counts must not be empty");

    std::uint64_t total = 0;
    for (const auto &[state, count] : counts) {
        (void)state;
        if (count > shots - total)
            throw std::invalid_argument("counts do not sum to shots");
        total += count;
    }
    if (total != shots)
        throw std::invalid_argument("counts do not sum to shots");

    struct Share {
        std::string state;
        std::uint64_t base = 0;
        std::uint64_t remainder = 0;
    };
    std::vector<Share> shares;
    shares.reserve(counts.size());
    std::uint64_t base_total = 0;
    for (const auto &[state, count] : counts) {
        const std::uint64_t whole = count / shots;
        const std::uint64_t remainder = count % shots;
        const MulDivResult scaled =
            MulDivSmall(remainder, 1000000, shots);
        Share share;
        share.state = state;
        share.base = whole * 1000000 + scaled.quotient;
        share.remainder = scaled.remainder;
        base_total += share.base;
        shares.push_back(std::move(share));
    }

    if (base_total > 1000000)
        throw std::invalid_argument("probability conversion overflow");
    const std::uint64_t missing = 1000000 - base_total;
    if (missing > shares.size())
        throw std::invalid_argument("probability conversion underflow");

    std::vector<std::size_t> order(shares.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) {
                  if (shares[a].remainder != shares[b].remainder)
                      return shares[a].remainder > shares[b].remainder;
                  return shares[a].state < shares[b].state;
              });

    std::map<std::string, std::int64_t> probabilities;
    for (const Share &share : shares)
        probabilities[share.state] =
            static_cast<std::int64_t>(share.base);
    for (std::size_t i = 0; i < missing; ++i)
        ++probabilities[shares[order[i]].state];
    return probabilities;
}

BackendExecutionResult CudaQExecutionBackend::Execute(
    const CircuitRequest &request, std::string_view backend_config_json)
{
    std::string target;
    std::int64_t reported_fidelity = 1000000;
    {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        if (parser.parse(backend_config_json).get(root) !=
                simdjson::SUCCESS ||
            root.type() != simdjson::dom::element_type::OBJECT) {
            return Failure(BackendExecutionResult::Status::kFailed,
                           "execution_config must be a JSON object");
        }
        std::string_view target_view;
        if (root["target"].get_string().get(target_view) !=
                simdjson::SUCCESS ||
            target_view.empty()) {
            return Failure(BackendExecutionResult::Status::kFailed,
                           "execution_config.target must be a non-empty string");
        }
        target.assign(target_view);

        if (root["reported_fidelity_micros"].error() !=
            simdjson::NO_SUCH_FIELD) {
            if (root["reported_fidelity_micros"].get_int64().get(
                    reported_fidelity) != simdjson::SUCCESS ||
                reported_fidelity < 0 || reported_fidelity > 1000000) {
                return Failure(
                    BackendExecutionResult::Status::kFailed,
                    "reported_fidelity_micros must be in [0, 1000000]");
            }
        }
    }

    auto operations =
        taskmosaic::quantum::ParseCircuitOperations(request.operations_json);
    if (!operations.ok) {
        return Failure(BackendExecutionResult::Status::kFailed,
                       JoinErrors(operations.errors));
    }

    std::optional<cudaq::detail::TargetSetter> target_setter;
    try {
        target_setter.emplace(target.c_str());
        (void)target_setter;
    } catch (const std::exception &error) {
        return Failure(BackendExecutionResult::Status::kUnavailable,
                       std::string("target selection failed: ") +
                           error.what());
    }

    try {
        const std::uint64_t started = NowMicros();
        cudaq::set_random_seed(static_cast<std::size_t>(request.seed));
        auto kernel = cudaq::make_kernel();
        auto qubits = kernel.qalloc(
            static_cast<std::size_t>(request.num_qubits));

        for (const auto &op : *operations.value) {
            if (op.gate == "h") {
                kernel.h(qubits[op.targets[0]]);
            } else if (op.gate == "x") {
                kernel.x(qubits[op.targets[0]]);
            } else if (op.gate == "y") {
                kernel.y(qubits[op.targets[0]]);
            } else if (op.gate == "z") {
                kernel.z(qubits[op.targets[0]]);
            } else if (op.gate == "rx") {
                kernel.rx(static_cast<double>(op.params_micros[0]) / 1e6,
                          qubits[op.targets[0]]);
            } else if (op.gate == "ry") {
                kernel.ry(static_cast<double>(op.params_micros[0]) / 1e6,
                          qubits[op.targets[0]]);
            } else if (op.gate == "rz") {
                kernel.rz(static_cast<double>(op.params_micros[0]) / 1e6,
                          qubits[op.targets[0]]);
            } else if (op.gate == "cx") {
                kernel.x<cudaq::ctrl>(qubits[op.controls[0]],
                                      qubits[op.targets[0]]);
            } else {
                return Failure(BackendExecutionResult::Status::kFailed,
                               "unsupported operation: " + op.gate);
            }
        }
        kernel.mz(qubits);

        auto counts = cudaq::sample(
            static_cast<std::size_t>(request.shots), kernel);
        const auto raw = counts.to_map();
        std::map<std::string, std::uint64_t> sorted;
        for (const auto &[state, count] : raw)
            sorted.emplace(state, static_cast<std::uint64_t>(count));
        std::map<std::string, std::int64_t> probabilities =
            CountsToProbabilityMicros(sorted, request.shots);

        QuantumMeasurementResult measurement;
        measurement.shots = request.shots;
        measurement.probabilities_micros = std::move(probabilities);
        measurement.applied_seed = request.seed;
        measurement.fidelity_micros = reported_fidelity;
        measurement.backend_time_us =
            static_cast<std::int64_t>(NowMicros() - started);

        BackendExecutionResult result;
        result.status = BackendExecutionResult::Status::kSuccess;
        result.measurement = std::move(measurement);
        return result;
    } catch (const std::exception &error) {
        return Failure(BackendExecutionResult::Status::kFailed,
                       std::string("execution failed: ") + error.what());
    }
}

}  // namespace lsxcudaq