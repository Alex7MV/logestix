#pragma once

#include <lsxtaskmosaic/quantum_types.h>

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace lsxcudaq {

// Integer-only conversion of a shot histogram to micro-probabilities. The
// largest-remainder rule makes the output sum to exactly 1_000_000 whenever
// the input counts sum to `shots`. Throws std::invalid_argument for an empty
// histogram, a zero shot count, a sum mismatch, or a multiplication overflow.
std::map<std::string, std::int64_t> CountsToProbabilityMicros(
    const std::map<std::string, std::uint64_t> &counts,
    std::uint64_t shots);

// True when the CUDA-Q `nvidia` (GPU state-vector) target can be selected on
// this host: a CUDA device plus the SDK's cuStateVec NVQIR plugin. The SDK
// headers stay in this library's implementation, so callers probe by name
// instead of including them. `reason` is filled in when the answer is false.
bool GpuTargetAvailable(std::string *reason = nullptr);

class CudaQExecutionBackend final
    : public taskmosaic::quantum::IQuantumExecutionBackend {
public:
    taskmosaic::quantum::BackendExecutionResult Execute(
        const taskmosaic::quantum::CircuitRequest &request,
        std::string_view backend_config_json) override;
};

}  // namespace lsxcudaq