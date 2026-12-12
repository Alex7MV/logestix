#pragma once

#include "../abi/lsx_cudaq_shim.h"

#include <cstdint>
#include <string>

namespace lsxcudaq {

// Buffer size for a shim error message; the shim writes at most this many bytes
// including the terminator.
inline constexpr std::uint64_t kShimErrorSize = 512;

enum class ShimStatus { kOk, kFailed, kUnavailable };

// True when the C ABI shim could be loaded. `error` names every path tried when
// the answer is false.
bool CudaQShimAvailable(std::string *error = nullptr);

// True when the shim can select `target` on this host (e.g. `nvidia` needs a
// CUDA device and the cuStateVec NVQIR plugin).
bool CudaQTargetProbe(const std::string &target, std::string *error = nullptr);

// Run one circuit through the shim. On `ShimStatus::kOk` the caller owns
// `histogram` and must hand it back to `CudaQRelease`.
ShimStatus CudaQSample(const std::string &target, const lsx_cudaq_op *ops,
                       std::uint64_t op_count, std::uint32_t num_qubits,
                       std::uint64_t shots, std::uint64_t seed,
                       lsx_cudaq_histogram *histogram, std::string *error);

void CudaQRelease(lsx_cudaq_histogram *histogram);

}  // namespace lsxcudaq
