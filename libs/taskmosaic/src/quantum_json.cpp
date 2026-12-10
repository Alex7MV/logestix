#include "lsxtaskmosaic/quantum_router_dag.h"

#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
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

void RejectUnknownFields(const element &object,
                         std::initializer_list<std::string_view> allowed,
                         const std::string &base,
                         std::vector<ConfigError> &errs)
{
    if (object.type() != simdjson::dom::element_type::OBJECT) return;
    for (auto field : object.get_object()) {
        bool known = false;
        for (std::string_view key : allowed) {
            if (field.key == key) {
                known = true;
                break;
            }
        }
        if (known) continue;
        const std::string key(field.key);
        Fail(errs, base.empty() ? key : base + "." + key,
             "unknown field");
    }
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
    array operations, std::vector<ConfigError> &errs,
    std::vector<std::size_t> *source_indices = nullptr)
{
    std::vector<QuantumOperation> out;
    std::size_t index = 0;
    for (element item : operations) {
        const std::string base = Index("operations", index);
        QuantumOperation op;
        std::string gate;
        if (item.type() == simdjson::dom::element_type::OBJECT)
            RejectUnknownFields(item,
                                {"gate", "controls", "targets",
                                 "params_micros"},
                                base, errs);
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
        if (source_indices != nullptr) source_indices->push_back(index);
        out.push_back(std::move(op));
        ++index;
    }
    return out;
}

std::string OperationsJson(const std::vector<QuantumOperation> &ops)
{
    std::string out = "[";
    for (std::size_t i = 0; i < ops.size(); ++i) {
        if (i != 0) out += ",";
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

bool UInt(const element &obj, std::string_view key, std::uint64_t &out)
{
    element value;
    if (!Field(obj, key, value)) return false;
    if (value.get_uint64().get(out) == simdjson::SUCCESS) return true;
    std::int64_t signed_value = 0;
    if (value.get_int64().get(signed_value) != simdjson::SUCCESS ||
        signed_value < 0)
        return false;
    out = static_cast<std::uint64_t>(signed_value);
    return true;
}

bool FieldMissing(const element &obj, std::string_view key)
{
    return obj[key].error() == simdjson::NO_SUCH_FIELD;
}

bool ParseScoreMetric(const std::string &text, ScoreMetric &out)
{
    if (text == "fidelity") {
        out = ScoreMetric::kFidelity;
        return true;
    }
    if (text == "latency") {
        out = ScoreMetric::kLatency;
        return true;
    }
    if (text == "qubit_headroom") {
        out = ScoreMetric::kQubitHeadroom;
        return true;
    }
    return false;
}

bool ParseScoreDirection(const std::string &text, ScoreDirection &out)
{
    if (text == "higher_better") {
        out = ScoreDirection::kHigherBetter;
        return true;
    }
    if (text == "lower_better") {
        out = ScoreDirection::kLowerBetter;
        return true;
    }
    return false;
}

bool ValidSpan(std::int64_t lo, std::int64_t hi)
{
    if (lo >= hi) return false;
    // Avoid signed overflow in hi - lo; any overflowing span is greater than
    // the permitted one billion and is rejected.
    if (lo < 0 &&
        hi > std::numeric_limits<std::int64_t>::max() + lo)
        return false;
    return hi - lo <= 1000000000;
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
    RejectUnknownFields(root,
                        {"schema_version", "circuit_id", "num_qubits",
                         "depth", "two_qubit_gates", "required_basis",
                         "min_fidelity_micros", "max_latency_us", "shots",
                         "seed", "strict_seed", "required_tags",
                         "operations"},
                        "", errs);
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

    std::uint64_t seed = 0;
    if (!UInt(root, "seed", seed))
        Fail(errs, "seed", "seed must be a non-negative integer");
    else
        request.seed = seed;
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
                if (!IsKnownGate(gate)) {
                    Fail(errs, Index("required_basis", index),
                         "unknown basis gate '" + gate + "'");
                } else if (std::find(request.required_basis.begin(),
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
    std::vector<std::size_t> operation_indices;
    if (errs.empty() || num_qubits > 0) {
        if (Arr(root, "operations", operations))
            parsed_ops = ParseOperationsArray(operations, errs,
                                              &operation_indices);
    }

    for (std::size_t i = 0; i < parsed_ops.size(); ++i) {
        const QuantumOperation &op = parsed_ops[i];
        const std::size_t operation_index = operation_indices[i];
        for (std::size_t c = 0; c < op.controls.size(); ++c) {
            if (request.num_qubits > 0 && op.controls[c] >= request.num_qubits)
                Fail(errs,
                     Index(Index("operations", operation_index) + ".controls",
                           c),
                     "qubit index is outside num_qubits");
        }
        for (std::size_t t = 0; t < op.targets.size(); ++t) {
            if (request.num_qubits > 0 && op.targets[t] >= request.num_qubits)
                Fail(errs,
                     Index(Index("operations", operation_index) + ".targets",
                           t),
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

LoadResult<BackendCatalog> ParseBackendCatalog(std::string_view json)
{
    std::vector<ConfigError> errs;
    simdjson::dom::parser parser;
    element root;
    if (parser.parse(json).get(root) != simdjson::SUCCESS ||
        root.type() != simdjson::dom::element_type::OBJECT) {
        Fail(errs, "json", "document is not a JSON object");
        return Failure<BackendCatalog>(std::move(errs));
    }

    BackendCatalog catalog;
    std::int64_t version = 0;
    RejectUnknownFields(root, {"schema_version", "backends"}, "", errs);
    if (!Int(root, "schema_version", version) || version != 1)
        Fail(errs, "schema_version", "only schema_version 1 is understood");
    else
        catalog.schema_version = static_cast<int>(version);

    array backends;
    if (!Arr(root, "backends", backends)) {
        Fail(errs, "backends", "backends must be an array");
        return Failure<BackendCatalog>(std::move(errs));
    }

    std::size_t index = 0;
    for (element item : backends) {
        const std::string base = Index("backends", index);
        BackendProfile profile;
        if (item.type() != simdjson::dom::element_type::OBJECT) {
            Fail(errs, base, "backend must be an object");
            ++index;
            continue;
        }
        RejectUnknownFields(item,
                            {"id", "tags", "supported_basis", "max_qubits",
                             "max_depth", "max_two_qubit_gates",
                             "fidelity_micros", "estimated_latency_us",
                             "dense_state_vector", "memory_bytes",
                             "bytes_per_amplitude", "execution_config"},
                            base, errs);
        if (!Str(item, "id", profile.id) || profile.id.empty()) {
            Fail(errs, base + ".id", "backend needs a non-empty id");
        } else {
            for (const BackendProfile &seen : catalog.backends) {
                if (seen.id == profile.id) {
                    Fail(errs, base + ".id",
                         "duplicate backend id '" + profile.id + "'");
                    break;
                }
            }
        }

        array tags;
        if (Arr(item, "tags", tags)) {
            std::size_t tag_index = 0;
            for (element tag : tags) {
                std::string_view text;
                if (tag.get_string().get(text) != simdjson::SUCCESS ||
                    text.empty()) {
                    Fail(errs, Index(base + ".tags", tag_index),
                         "tag must be a non-empty string");
                } else {
                    profile.tags.push_back(LowerAscii(text));
                }
                ++tag_index;
            }
        } else if (!FieldMissing(item, "tags")) {
            Fail(errs, base + ".tags", "tags must be an array");
        }

        array basis;
        if (!Arr(item, "supported_basis", basis)) {
            Fail(errs, base + ".supported_basis",
                 "supported_basis must be an array");
        } else {
            std::size_t basis_index = 0;
            for (element value : basis) {
                std::string_view text;
                if (value.get_string().get(text) != simdjson::SUCCESS ||
                    text.empty()) {
                    Fail(errs, Index(base + ".supported_basis", basis_index),
                         "basis entry must be a non-empty string");
                } else {
                    const std::string gate = CanonicalGate(text);
                    if (!IsKnownGate(gate)) {
                        Fail(errs,
                             Index(base + ".supported_basis", basis_index),
                             "unknown basis gate '" + gate + "'");
                    } else if (std::find(profile.supported_basis.begin(),
                                         profile.supported_basis.end(),
                                         gate) !=
                               profile.supported_basis.end()) {
                        Fail(errs,
                             Index(base + ".supported_basis", basis_index),
                             "duplicate basis gate '" + gate + "'");
                    } else {
                        profile.supported_basis.push_back(gate);
                    }
                }
                ++basis_index;
            }
        }

        std::int64_t max_qubits = 0;
        if (!Int(item, "max_qubits", max_qubits) || max_qubits < 0 ||
            max_qubits > std::numeric_limits<std::uint32_t>::max())
            Fail(errs, base + ".max_qubits",
                 "max_qubits must be a non-negative integer");
        else
            profile.max_qubits = static_cast<std::uint32_t>(max_qubits);

        if (!Int(item, "max_depth", profile.max_depth) ||
            profile.max_depth < 0)
            Fail(errs, base + ".max_depth",
                 "max_depth must be a non-negative integer");
        if (!Int(item, "max_two_qubit_gates", profile.max_two_qubit_gates) ||
            profile.max_two_qubit_gates < 0)
            Fail(errs, base + ".max_two_qubit_gates",
                 "max_two_qubit_gates must be a non-negative integer");
        if (!Int(item, "fidelity_micros", profile.fidelity_micros) ||
            profile.fidelity_micros < 0 ||
            profile.fidelity_micros > kMicro)
            Fail(errs, base + ".fidelity_micros",
                 "fidelity_micros must be in [0, 1000000]");
        if (!Int(item, "estimated_latency_us",
                 profile.estimated_latency_us) ||
            profile.estimated_latency_us < 0)
            Fail(errs, base + ".estimated_latency_us",
                 "estimated_latency_us must be non-negative");

        if (!Bool(item, "dense_state_vector", profile.dense_state_vector))
            Fail(errs, base + ".dense_state_vector",
                 "dense_state_vector must be a boolean");
        if (!UInt(item, "memory_bytes", profile.memory_bytes))
            Fail(errs, base + ".memory_bytes",
                 "memory_bytes must be a non-negative integer");
        if (!UInt(item, "bytes_per_amplitude",
                  profile.bytes_per_amplitude))
            Fail(errs, base + ".bytes_per_amplitude",
                 "bytes_per_amplitude must be a non-negative integer");

        element execution;
        if (Field(item, "execution_config", execution)) {
            if (execution.type() != simdjson::dom::element_type::OBJECT)
                Fail(errs, base + ".execution_config",
                     "execution_config must be an object");
            else
                profile.execution_config_json = simdjson::minify(execution);
        }

        if (profile.dense_state_vector) {
            if (profile.memory_bytes == 0)
                Fail(errs, base + ".memory_bytes",
                     "a dense-state profile needs memory_bytes > 0");
            if (profile.bytes_per_amplitude == 0)
                Fail(errs, base + ".bytes_per_amplitude",
                     "a dense-state profile needs bytes_per_amplitude > 0");
        }

        catalog.backends.push_back(std::move(profile));
        ++index;
    }

    if (!errs.empty()) return Failure<BackendCatalog>(std::move(errs));
    return Success(std::move(catalog));
}

LoadResult<RouterSchema> ParseRouterSchema(std::string_view json)
{
    std::vector<ConfigError> errs;
    simdjson::dom::parser parser;
    element root;
    if (parser.parse(json).get(root) != simdjson::SUCCESS ||
        root.type() != simdjson::dom::element_type::OBJECT) {
        Fail(errs, "json", "document is not a JSON object");
        return Failure<RouterSchema>(std::move(errs));
    }

    RouterSchema schema;
    std::int64_t version = 0;
    RejectUnknownFields(
        root,
        {"schema_version", "tolerance_micros", "fallback_on_unavailable",
         "max_invariant_retries", "criteria"},
        "", errs);
    if (!Int(root, "schema_version", version) || version != 1)
        Fail(errs, "schema_version", "only schema_version 1 is understood");
    else
        schema.schema_version = static_cast<int>(version);

    std::int64_t tolerance = 0;
    if (Int(root, "tolerance_micros", tolerance)) {
        if (tolerance < 0 || tolerance > 999999)
            Fail(errs, "tolerance_micros",
                 "tolerance_micros must be in [0, 999999]");
        else
            schema.tolerance_micros = tolerance;
    } else if (!FieldMissing(root, "tolerance_micros")) {
        Fail(errs, "tolerance_micros", "tolerance_micros must be an integer");
    }

    bool fallback = true;
    if (Bool(root, "fallback_on_unavailable", fallback))
        schema.fallback_on_unavailable = fallback;
    else if (!FieldMissing(root, "fallback_on_unavailable"))
        Fail(errs, "fallback_on_unavailable",
             "fallback_on_unavailable must be a boolean");

    std::int64_t retries = 0;
    if (Int(root, "max_invariant_retries", retries)) {
        if (retries < 0 || retries > 10)
            Fail(errs, "max_invariant_retries",
                 "max_invariant_retries must be in [0, 10]");
        else
            schema.max_invariant_retries = static_cast<int>(retries);
    } else if (!FieldMissing(root, "max_invariant_retries")) {
        Fail(errs, "max_invariant_retries",
             "max_invariant_retries must be an integer");
    }

    array criteria;
    if (!Arr(root, "criteria", criteria)) {
        Fail(errs, "criteria", "criteria must be an array");
        return Failure<RouterSchema>(std::move(errs));
    }

    std::int64_t weight_sum = 0;
    std::size_t index = 0;
    for (element item : criteria) {
        const std::string base = Index("criteria", index);
        ScoreCriterion criterion;
        if (item.type() != simdjson::dom::element_type::OBJECT) {
            Fail(errs, base, "criterion must be an object");
            ++index;
            continue;
        }
        RejectUnknownFields(item,
                            {"id", "metric", "direction", "weight", "lo",
                             "hi"},
                            base, errs);
        if (!Str(item, "id", criterion.id) || criterion.id.empty()) {
            Fail(errs, base + ".id", "criterion needs a non-empty id");
        } else {
            for (const ScoreCriterion &seen : schema.criteria) {
                if (seen.id == criterion.id) {
                    Fail(errs, base + ".id",
                         "duplicate criterion id '" + criterion.id + "'");
                    break;
                }
            }
        }

        std::string metric;
        if (!Str(item, "metric", metric) ||
            !ParseScoreMetric(metric, criterion.metric))
            Fail(errs, base + ".metric",
                 "metric must be fidelity|latency|qubit_headroom");
        std::string direction;
        if (!Str(item, "direction", direction) ||
            !ParseScoreDirection(direction, criterion.direction))
            Fail(errs, base + ".direction",
                 "direction must be higher_better|lower_better");

        std::int64_t weight = 0;
        if (!Int(item, "weight", weight) || weight < 1 || weight > 100) {
            Fail(errs, base + ".weight",
                 "weight must be an integer in [1, 100]");
        } else {
            criterion.weight = weight;
            weight_sum += weight;
        }

        std::int64_t lo = 0;
        std::int64_t hi = 0;
        const bool lo_ok = Int(item, "lo", lo);
        const bool hi_ok = Int(item, "hi", hi);
        if (!lo_ok)
            Fail(errs, base + ".lo", "lo must be an integer");
        else
            criterion.lo = lo;
        if (!hi_ok)
            Fail(errs, base + ".hi", "hi must be an integer");
        else
            criterion.hi = hi;
        if (lo_ok && hi_ok) {
            if (lo >= hi)
                Fail(errs, base + ".lo", "range needs lo < hi");
            else if (!ValidSpan(lo, hi))
                Fail(errs, base + ".hi",
                     "range width must not exceed 1000000000");
        }

        schema.criteria.push_back(std::move(criterion));
        ++index;
    }

    if (weight_sum != 100)
        Fail(errs, "criteria",
             "criterion weights must sum to 100 (got " +
                 std::to_string(weight_sum) + ")");

    if (!errs.empty()) return Failure<RouterSchema>(std::move(errs));
    return Success(std::move(schema));
}

}  // namespace taskmosaic::quantum