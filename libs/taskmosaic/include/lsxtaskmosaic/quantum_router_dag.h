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

}  // namespace taskmosaic::quantum