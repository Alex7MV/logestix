#include "lsxcudaq/cudaq_execution_backend.h"

#include "cudaq_shim_loader.h"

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

bool GpuTargetAvailable(std::string *reason)
{
    std::string error;
    if (!CudaQShimAvailable(&error)) {
        if (reason != nullptr) *reason = error;
        return false;
    }
    if (CudaQTargetProbe("nvidia", &error)) return true;
    if (reason != nullptr) *reason = error;
    return false;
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

    // Translate the validated operation list into the shim's flat C form. Gate
    // names and index rules were already checked by ParseCircuitOperations; an
    // unknown name here would mean the two disagree, so it fails closed.
    std::vector<lsx_cudaq_op> shim_ops;
    shim_ops.reserve(operations.value->size());
    for (const auto &op : *operations.value) {
        lsx_cudaq_op translated{};
        translated.target =
            op.targets.empty() ? 0U : op.targets.front();
        translated.control =
            op.controls.empty() ? 0U : op.controls.front();
        translated.angle_micros =
            op.params_micros.empty() ? 0 : op.params_micros.front();
        if (op.gate == "h") {
            translated.gate = LSX_CUDAQ_GATE_H;
        } else if (op.gate == "x") {
            translated.gate = LSX_CUDAQ_GATE_X;
        } else if (op.gate == "y") {
            translated.gate = LSX_CUDAQ_GATE_Y;
        } else if (op.gate == "z") {
            translated.gate = LSX_CUDAQ_GATE_Z;
        } else if (op.gate == "rx") {
            translated.gate = LSX_CUDAQ_GATE_RX;
        } else if (op.gate == "ry") {
            translated.gate = LSX_CUDAQ_GATE_RY;
        } else if (op.gate == "rz") {
            translated.gate = LSX_CUDAQ_GATE_RZ;
        } else if (op.gate == "cx") {
            translated.gate = LSX_CUDAQ_GATE_CX;
        } else {
            return Failure(BackendExecutionResult::Status::kFailed,
                           "unsupported operation: " + op.gate);
        }
        shim_ops.push_back(translated);
    }

    const std::uint64_t started = NowMicros();
    lsx_cudaq_histogram histogram{};
    std::string error;
    const ShimStatus status =
        CudaQSample(target, shim_ops.data(), shim_ops.size(),
                    request.num_qubits, request.shots, request.seed,
                    &histogram, &error);
    if (status != ShimStatus::kOk) {
        return Failure(status == ShimStatus::kUnavailable
                           ? BackendExecutionResult::Status::kUnavailable
                           : BackendExecutionResult::Status::kFailed,
                       error);
    }

    std::map<std::string, std::uint64_t> counts;
    for (std::uint64_t i = 0; i < histogram.size; ++i)
        counts.emplace(histogram.entries[i].state, histogram.entries[i].count);
    CudaQRelease(&histogram);

    std::map<std::string, std::int64_t> probabilities =
        CountsToProbabilityMicros(counts, request.shots);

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
}

}  // namespace lsxcudaq