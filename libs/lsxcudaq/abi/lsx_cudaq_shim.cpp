/* CUDA-Q side of the shim. Built by the compiler the CUDA-Q package ships,
 * with `-stdlib=libc++`, because `libcudaq` is a libc++ build (see the header).
 *
 * Only the plain C contract in `lsx_cudaq_shim.h` escapes this file: no
 * exception, no `std::` type and no allocation crosses the boundary. Errors
 * are copied into the caller's buffer, and the histogram is allocated here and
 * released by `lsx_cudaq_shim_release`.
 */
#include "lsx_cudaq_shim.h"

#include <cudaq.h>
#include <cudaq/builder.h>
#include <cudaq/host_config.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <new>
#include <string>
#include <vector>

namespace {

void WriteError(char *error, std::uint64_t error_size, const std::string &text)
{
    if (error == nullptr || error_size == 0) return;
    const std::size_t room = static_cast<std::size_t>(error_size - 1);
    const std::size_t take = text.size() < room ? text.size() : room;
    std::memcpy(error, text.data(), take);
    error[take] = '\0';
}

// Applies the target for the duration of one call and restores the previous
// one afterwards: parsing a catalog must not leak a device selection into the
// next backend attempt.
class ScopedTarget {
public:
    explicit ScopedTarget(const char *target)
        : setter_(target == nullptr ? "" : target)
    {
    }

private:
    cudaq::detail::TargetSetter setter_;
};

}  // namespace

extern "C" int lsx_cudaq_shim_probe(const char *target, char *error,
                                    std::uint64_t error_size)
{
    if (target == nullptr || *target == '\0') {
        WriteError(error, error_size, "target must be a non-empty string");
        return 0;
    }
    try {
        ScopedTarget selection(target);
        (void)selection;
    } catch (const std::exception &failure) {
        WriteError(error, error_size,
                   std::string("target selection failed: ") + failure.what());
        return 0;
    } catch (...) {
        WriteError(error, error_size, "target selection failed");
        return 0;
    }
    return 1;
}

extern "C" int lsx_cudaq_shim_sample(const char *target,
                                     const lsx_cudaq_op *ops,
                                     std::uint64_t op_count,
                                     std::uint32_t num_qubits,
                                     std::uint64_t shots, std::uint64_t seed,
                                     lsx_cudaq_histogram *histogram, char *error,
                                     std::uint64_t error_size)
{
    if (histogram == nullptr) {
        WriteError(error, error_size, "histogram must not be null");
        return LSX_CUDAQ_STATUS_FAILED;
    }
    histogram->entries = nullptr;
    histogram->size = 0;
    if (shots == 0) {
        WriteError(error, error_size, "shots must be positive");
        return LSX_CUDAQ_STATUS_FAILED;
    }
    if (num_qubits == 0 || num_qubits >= LSX_CUDAQ_STATE_MAX) {
        WriteError(error, error_size,
                   "num_qubits out of range for a state label");
        return LSX_CUDAQ_STATUS_FAILED;
    }
    if (op_count != 0 && ops == nullptr) {
        WriteError(error, error_size, "operations must not be null");
        return LSX_CUDAQ_STATUS_FAILED;
    }

    try {
        ScopedTarget selection(target);
        (void)selection;
    } catch (const std::exception &failure) {
        WriteError(error, error_size,
                   std::string("target selection failed: ") + failure.what());
        return LSX_CUDAQ_STATUS_UNAVAILABLE;
    } catch (...) {
        WriteError(error, error_size, "target selection failed");
        return LSX_CUDAQ_STATUS_UNAVAILABLE;
    }

    try {
        cudaq::set_random_seed(static_cast<std::size_t>(seed));
        auto kernel = cudaq::make_kernel();
        auto qubits = kernel.qalloc(static_cast<std::size_t>(num_qubits));

        for (std::uint64_t i = 0; i < op_count; ++i) {
            const lsx_cudaq_op &op = ops[i];
            if (op.target >= num_qubits || op.control >= num_qubits) {
                WriteError(error, error_size,
                           "operation references a qubit outside the register");
                return LSX_CUDAQ_STATUS_FAILED;
            }
            const double angle = static_cast<double>(op.angle_micros) / 1e6;
            switch (op.gate) {
                case LSX_CUDAQ_GATE_H:
                    kernel.h(qubits[op.target]);
                    break;
                case LSX_CUDAQ_GATE_X:
                    kernel.x(qubits[op.target]);
                    break;
                case LSX_CUDAQ_GATE_Y:
                    kernel.y(qubits[op.target]);
                    break;
                case LSX_CUDAQ_GATE_Z:
                    kernel.z(qubits[op.target]);
                    break;
                case LSX_CUDAQ_GATE_RX:
                    kernel.rx(angle, qubits[op.target]);
                    break;
                case LSX_CUDAQ_GATE_RY:
                    kernel.ry(angle, qubits[op.target]);
                    break;
                case LSX_CUDAQ_GATE_RZ:
                    kernel.rz(angle, qubits[op.target]);
                    break;
                case LSX_CUDAQ_GATE_CX:
                    kernel.x<cudaq::ctrl>(qubits[op.control],
                                          qubits[op.target]);
                    break;
                default:
                    WriteError(error, error_size, "unsupported gate code");
                    return LSX_CUDAQ_STATUS_FAILED;
            }
        }
        kernel.mz(qubits);

        auto counts = cudaq::sample(static_cast<std::size_t>(shots), kernel);
        const auto raw = counts.to_map();
        std::map<std::string, std::uint64_t> sorted;
        for (const auto &[state, count] : raw) {
            if (state.size() != num_qubits) {
                WriteError(error, error_size,
                           "measured state width does not match num_qubits");
                return LSX_CUDAQ_STATUS_FAILED;
            }
            sorted.emplace(state, static_cast<std::uint64_t>(count));
        }
        if (sorted.empty()) {
            WriteError(error, error_size, "sample returned no states");
            return LSX_CUDAQ_STATUS_FAILED;
        }

        auto *entries = new (std::nothrow) lsx_cudaq_count[sorted.size()];
        if (entries == nullptr) {
            WriteError(error, error_size, "histogram allocation failed");
            return LSX_CUDAQ_STATUS_FAILED;
        }
        std::uint64_t index = 0;
        for (const auto &[state, count] : sorted) {
            std::memset(&entries[index], 0, sizeof(lsx_cudaq_count));
            std::memcpy(entries[index].state, state.data(), state.size());
            entries[index].count = count;
            ++index;
        }
        histogram->entries = entries;
        histogram->size = static_cast<std::uint64_t>(sorted.size());
        return LSX_CUDAQ_STATUS_OK;
    } catch (const std::exception &failure) {
        WriteError(error, error_size,
                   std::string("execution failed: ") + failure.what());
        return LSX_CUDAQ_STATUS_FAILED;
    } catch (...) {
        WriteError(error, error_size, "execution failed");
        return LSX_CUDAQ_STATUS_FAILED;
    }
}

extern "C" void lsx_cudaq_shim_release(lsx_cudaq_histogram *histogram)
{
    if (histogram == nullptr) return;
    delete[] histogram->entries;
    histogram->entries = nullptr;
    histogram->size = 0;
}
