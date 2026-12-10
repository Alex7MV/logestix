#include "lsxtaskmosaic/quantum_router_dag.h"

#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace taskmosaic::quantum {
namespace {

using simdjson::dom::array;
using simdjson::dom::element;

void Fail(std::vector<ConfigError> &errs, const std::string &path,
          const std::string &message)
{
    errs.push_back(ConfigError{path, message});
}

std::string Index(const std::string &base, std::size_t i)
{
    return base + "[" + std::to_string(i) + "]";
}

bool Field(const element &obj, std::string_view key, element &out)
{
    return obj[key].get(out) == simdjson::SUCCESS;
}

bool Str(const element &obj, std::string_view key, std::string &out)
{
    element value;
    if (!Field(obj, key, value)) return false;
    std::string_view text;
    if (value.get_string().get(text) != simdjson::SUCCESS) return false;
    out.assign(text);
    return true;
}

bool Int(const element &obj, std::string_view key, std::int64_t &out)
{
    element value;
    if (!Field(obj, key, value)) return false;
    return value.get_int64().get(out) == simdjson::SUCCESS;
}

bool Bool(const element &obj, std::string_view key, bool &out)
{
    element value;
    if (!Field(obj, key, value)) return false;
    return value.get_bool().get(out) == simdjson::SUCCESS;
}

bool Arr(const element &obj, std::string_view key, array &out)
{
    element value;
    if (!Field(obj, key, value)) return false;
    return value.get_array().get(out) == simdjson::SUCCESS;
}

std::string LowerAscii(std::string_view text)
{
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (c >= 'A' && c <= 'Z')
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        else
            out.push_back(c);
    }
    return out;
}

std::string CanonicalGate(std::string_view gate)
{
    std::string out = LowerAscii(gate);
    if (out == "cnot") out = "cx";
    return out;
}

bool IsKnownGate(const std::string &gate)
{
    return gate == "h" || gate == "x" || gate == "y" || gate == "z" ||
           gate == "rx" || gate == "ry" || gate == "rz" || gate == "cx";
}

bool IsOneQubitGate(const std::string &gate)
{
    return gate == "h" || gate == "x" || gate == "y" || gate == "z";
}

bool IsRotationGate(const std::string &gate)
{
    return gate == "rx" || gate == "ry" || gate == "rz";
}

bool ReadIndexArray(const element &obj, std::string_view key,
                    std::vector<std::uint32_t> &out,
                    const std::string &path, std::vector<ConfigError> &errs)
{
    array values;
    if (!Arr(obj, key, values)) {
        if (obj[key].error() != simdjson::NO_SUCH_FIELD)
            Fail(errs, path, std::string(key) + " must be an array");
        return true;  // absent is empty
    }
    std::size_t index = 0;
    for (element value : values) {
        std::int64_t q = 0;
        if (value.get_int64().get(q) != simdjson::SUCCESS || q < 0 ||
            q > std::numeric_limits<std::uint32_t>::max()) {
            Fail(errs, Index(path, index),
                 std::string(key) + " entry must be a non-negative integer");
        } else {
            out.push_back(static_cast<std::uint32_t>(q));
        }
        ++index;
    }
    return true;
}

bool ReadParams(const element &obj, std::vector<std::int64_t> &out,
                const std::string &path, std::vector<ConfigError> &errs)
{
    array values;
    if (!Arr(obj, "params_micros", values)) {
        if (obj["params_micros"].error() != simdjson::NO_SUCH_FIELD)
            Fail(errs, path, "params_micros must be an array");
        return true;
    }
    std::size_t index = 0;
    for (element value : values) {
        std::int64_t param = 0;
        if (value.get_int64().get(param) != simdjson::SUCCESS) {
            Fail(errs, Index(path, index), "parameter must be an integer");
        } else {
            out.push_back(param);
        }
        ++index;
    }
    return true;
}

bool HasDuplicateQubit(const std::vector<std::uint32_t> &qubits)
{
    for (std::size_t i = 0; i < qubits.size(); ++i)
        for (std::size_t j = i + 1; j < qubits.size(); ++j)
            if (qubits[i] == qubits[j]) return true;
    return false;
}

std::vector<QuantumOperation> ParseOperationsArray(
    array operations, std::vector<ConfigError> &errs)
{
    std::vector<QuantumOperation> out;
    std::size_t index = 0;
    for (element item : operations) {
        const std::string base = Index("operations", index);
        QuantumOperation op;
        std::string gate;
        if (item.type() != simdjson::dom::element_type::OBJECT ||
            !Str(item, "gate", gate) || gate.empty()) {
            Fail(errs, base + ".gate", "operation needs a gate name");
            ++index;
            continue;
        }
        op.gate = CanonicalGate(gate);
        if (!IsKnownGate(op.gate)) {
            Fail(errs, base + ".gate", "unknown gate '" + op.gate + "'");
            ++index;
            continue;
        }

        ReadIndexArray(item, "controls", op.controls, base + ".controls",
                       errs);
        ReadIndexArray(item, "targets", op.targets, base + ".targets", errs);
        ReadParams(item, op.params_micros, base + ".params_micros", errs);

        if (IsOneQubitGate(op.gate)) {
            if (!op.controls.empty())
                Fail(errs, base + ".controls",
                     op.gate + " takes no controls");
            if (op.targets.size() != 1)
                Fail(errs, base + ".targets",
                     op.gate + " takes exactly one target");
            if (!op.params_micros.empty())
                Fail(errs, base + ".params_micros",
                     op.gate + " takes no parameters");
        } else if (IsRotationGate(op.gate)) {
            if (!op.controls.empty())
                Fail(errs, base + ".controls",
                     op.gate + " takes no controls");
            if (op.targets.size() != 1)
                Fail(errs, base + ".targets",
                     op.gate + " takes exactly one target");
            if (op.params_micros.size() != 1)
                Fail(errs, base + ".params_micros",
                     op.gate + " takes exactly one angle");
        } else {  // cx
            if (op.controls.size() != 1)
                Fail(errs, base + ".controls",
                     "cx takes exactly one control");
            if (op.targets.size() != 1)
                Fail(errs, base + ".targets",
                     "cx takes exactly one target");
            if (!op.params_micros.empty())
                Fail(errs, base + ".params_micros",
                     "cx takes no parameters");
        }

        std::vector<std::uint32_t> all = op.controls;
        all.insert(all.end(), op.targets.begin(), op.targets.end());
        if (HasDuplicateQubit(all))
            Fail(errs, base + ".targets",
                 "control and target qubits must be distinct");
        out.push_back(std::move(op));
        ++index;
    }
    return out;
}

std::string OperationsJson(const std::vector<QuantumOperation> &ops)
{
    std::string out = "[";
    for (std::size_t i = 0; i < ops.size(); ++i) {
        if (i != 0) out += ", ";
        const QuantumOperation &op = ops[i];
        out += "{\"gate\":\"" + op.gate + "\"";
        if (!op.controls.empty()) {
            out += ",\"controls\":[";
            for (std::size_t c = 0; c < op.controls.size(); ++c) {
                if (c != 0) out += ",";
                out += std::to_string(op.controls[c]);
            }
            out += "]";
        }
        out += ",\"targets\":[";
        for (std::size_t t = 0; t < op.targets.size(); ++t) {
            if (t != 0) out += ",";
            out += std::to_string(op.targets[t]);
        }
        out += "]";
        if (!op.params_micros.empty()) {
            out += ",\"params_micros\":[";
            for (std::size_t p = 0; p < op.params_micros.size(); ++p) {
                if (p != 0) out += ",";
                out += std::to_string(op.params_micros[p]);
            }
            out += "]";
        }
        out += "}";
    }
    out += "]";
    return out;
}

template <typename T>
LoadResult<T> Failure(std::vector<ConfigError> errs)
{
    LoadResult<T> result;
    result.ok = false;
    result.errors = std::move(errs);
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

}  // namespace

LoadResult<std::vector<QuantumOperation>> ParseCircuitOperations(
    std::string_view json)
{
    std::vector<ConfigError> errs;
    simdjson::dom::parser parser;
    element root;
    if (parser.parse(json).get(root) != simdjson::SUCCESS ||
        root.type() != simdjson::dom::element_type::ARRAY) {
        Fail(errs, "json", "operations must be a JSON array");
        return Failure<std::vector<QuantumOperation>>(std::move(errs));
    }

    array operations;
    if (root.get_array().get(operations) != simdjson::SUCCESS) {
        Fail(errs, "json", "operations must be a JSON array");
        return Failure<std::vector<QuantumOperation>>(std::move(errs));
    }
    std::vector<QuantumOperation> out =
        ParseOperationsArray(operations, errs);
    if (!errs.empty())
        return Failure<std::vector<QuantumOperation>>(std::move(errs));
    return Success(std::move(out));
}

LoadResult<CircuitRequest> ParseCircuitRequest(std::string_view json)
{
    std::vector<ConfigError> errs;
    simdjson::dom::parser parser;
    element root;
    if (parser.parse(json).get(root) != simdjson::SUCCESS ||
        root.type() != simdjson::dom::element_type::OBJECT) {
        Fail(errs, "json", "document is not a JSON object");
        return Failure<CircuitRequest>(std::move(errs));
    }

    CircuitRequest request;
    std::int64_t version = 0;
    if (!Int(root, "schema_version", version) || version != 1)
        Fail(errs, "schema_version", "only schema_version 1 is understood");
    if (!Str(root, "circuit_id", request.circuit_id) ||
        request.circuit_id.empty())
        Fail(errs, "circuit_id", "circuit_id must be a non-empty string");

    std::int64_t num_qubits = 0;
    if (!Int(root, "num_qubits", num_qubits) || num_qubits <= 0 ||
        num_qubits > std::numeric_limits<std::uint32_t>::max())
        Fail(errs, "num_qubits", "num_qubits must be a positive integer");
    else
        request.num_qubits = static_cast<std::uint32_t>(num_qubits);

    std::int64_t depth = 0;
    if (!Int(root, "depth", depth) || depth < 0 ||
        depth > std::numeric_limits<std::uint32_t>::max())
        Fail(errs, "depth", "depth must be a non-negative integer");
    else
        request.depth = static_cast<std::uint32_t>(depth);

    std::int64_t two_qubit = 0;
    if (!Int(root, "two_qubit_gates", two_qubit) || two_qubit < 0 ||
        two_qubit > std::numeric_limits<std::uint32_t>::max())
        Fail(errs, "two_qubit_gates",
             "two_qubit_gates must be a non-negative integer");
    else
        request.two_qubit_gates = static_cast<std::uint32_t>(two_qubit);

    if (!Int(root, "min_fidelity_micros", request.min_fidelity_micros) ||
        request.min_fidelity_micros < 0 ||
        request.min_fidelity_micros > kMicro)
        Fail(errs, "min_fidelity_micros",
             "min_fidelity_micros must be in [0, 1000000]");
    if (!Int(root, "max_latency_us", request.max_latency_us) ||
        request.max_latency_us <= 0)
        Fail(errs, "max_latency_us", "max_latency_us must be positive");

    std::int64_t shots = 0;
    if (!Int(root, "shots", shots) || shots < 1 || shots > 1000000000)
        Fail(errs, "shots", "shots must be in [1, 1000000000]");
    else
        request.shots = static_cast<std::uint64_t>(shots);

    std::int64_t seed = 0;
    if (!Int(root, "seed", seed) || seed < 0)
        Fail(errs, "seed", "seed must be a non-negative integer");
    else
        request.seed = static_cast<std::uint64_t>(seed);
    if (!Bool(root, "strict_seed", request.strict_seed))
        Fail(errs, "strict_seed", "strict_seed must be a boolean");
    if (request.strict_seed && request.seed == 0)
        Fail(errs, "seed", "a strict request needs a non-zero seed");

    array basis;
    if (!Arr(root, "required_basis", basis))
        Fail(errs, "required_basis", "required_basis must be an array");
    else {
        std::size_t index = 0;
        for (element value : basis) {
            std::string_view text;
            if (value.get_string().get(text) != simdjson::SUCCESS ||
                text.empty()) {
                Fail(errs, Index("required_basis", index),
                     "basis entry must be a non-empty string");
            } else {
                const std::string gate = CanonicalGate(text);
                if (std::find(request.required_basis.begin(),
                              request.required_basis.end(),
                              gate) != request.required_basis.end())
                    Fail(errs, Index("required_basis", index),
                         "duplicate basis gate '" + gate + "'");
                else
                    request.required_basis.push_back(gate);
            }
            ++index;
        }
    }

    array tags;
    if (Arr(root, "required_tags", tags)) {
        std::size_t index = 0;
        for (element value : tags) {
            std::string_view text;
            if (value.get_string().get(text) != simdjson::SUCCESS ||
                text.empty()) {
                Fail(errs, Index("required_tags", index),
                     "tag must be a non-empty string");
            } else {
                request.required_tags.push_back(LowerAscii(text));
            }
            ++index;
        }
    } else if (root["required_tags"].error() != simdjson::NO_SUCH_FIELD) {
        Fail(errs, "required_tags", "required_tags must be an array");
    }

    array operations;
    if (!Arr(root, "operations", operations))
        Fail(errs, "operations", "operations must be an array");

    std::vector<QuantumOperation> parsed_ops;
    if (errs.empty() || num_qubits > 0) {
        if (Arr(root, "operations", operations))
            parsed_ops = ParseOperationsArray(operations, errs);
    }

    for (std::size_t i = 0; i < parsed_ops.size(); ++i) {
        const QuantumOperation &op = parsed_ops[i];
        for (std::size_t c = 0; c < op.controls.size(); ++c) {
            if (request.num_qubits > 0 && op.controls[c] >= request.num_qubits)
                Fail(errs, Index(Index("operations", i) + ".controls", c),
                     "qubit index is outside num_qubits");
        }
        for (std::size_t t = 0; t < op.targets.size(); ++t) {
            if (request.num_qubits > 0 && op.targets[t] >= request.num_qubits)
                Fail(errs, Index(Index("operations", i) + ".targets", t),
                     "qubit index is outside num_qubits");
        }
        if (std::find(request.required_basis.begin(),
                      request.required_basis.end(),
                      op.gate) == request.required_basis.end())
            Fail(errs, "required_basis",
                 "required_basis is missing operation gate '" + op.gate + "'");
    }

    std::map<std::uint32_t, std::uint64_t> last_layer;
    std::uint64_t computed_depth = 0;
    std::uint64_t computed_two_qubit = 0;
    for (const QuantumOperation &op : parsed_ops) {
        std::uint64_t layer = 0;
        for (std::uint32_t q : op.controls)
            layer = std::max(layer, last_layer[q]);
        for (std::uint32_t q : op.targets)
            layer = std::max(layer, last_layer[q]);
        ++layer;
        for (std::uint32_t q : op.controls) last_layer[q] = layer;
        for (std::uint32_t q : op.targets) last_layer[q] = layer;
        computed_depth = std::max(computed_depth, layer);
        if (op.controls.size() + op.targets.size() == 2)
            ++computed_two_qubit;
    }

    if (request.num_qubits > 0 && depth >= 0 &&
        static_cast<std::uint64_t>(depth) != computed_depth)
        Fail(errs, "depth", "declared depth does not match the operations");
    if (request.num_qubits > 0 && two_qubit >= 0 &&
        static_cast<std::uint64_t>(two_qubit) != computed_two_qubit)
        Fail(errs, "two_qubit_gates",
             "declared two_qubit_gates does not match the operations");

    if (!errs.empty()) return Failure<CircuitRequest>(std::move(errs));
    request.operations_json = OperationsJson(parsed_ops);
    request.depth = static_cast<std::uint32_t>(computed_depth);
    request.two_qubit_gates = static_cast<std::uint32_t>(computed_two_qubit);
    return Success(std::move(request));
}

}  // namespace taskmosaic::quantum