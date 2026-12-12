/* C ABI between the repository's GCC/libstdc++ build and the CUDA-Q runtime.
 *
 * NVIDIA ships the CUDA-Q binaries built against libc++ (`std::__1`), while
 * this repository builds with libstdc++. A C++ TU cannot link `libcudaq`
 * directly: every `std::string`/`std::vector` in that ABI would mismatch. The
 * shim therefore lives behind a plain C contract — no std type, no exception,
 * no allocation crosses it — and is compiled by the compiler the CUDA-Q
 * package ships (`lib/llvm/bin/clang++`, `-stdlib=libc++`).
 *
 * Everything is integer or byte-string: the adapter converts a circuit request
 * to `lsx_cudaq_op[]`, the shim returns a histogram of bit strings and shot
 * counts, and the adapter (in the repository's own ABI) turns that into
 * micro-probabilities. The shim never logs, never throws across the boundary
 * and reports failure through its return code plus `error`.
 */
#ifndef LSX_CUDAQ_SHIM_H
#define LSX_CUDAQ_SHIM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Room for 32 measured qubits plus a terminator; wider circuits are rejected
 * by the shim instead of truncating a state label. */
#define LSX_CUDAQ_STATE_MAX 34

/* Return codes. `kFailed` means the request was rejected or execution threw;
 * `kUnavailable` means the named target cannot run on this host at all. */
#define LSX_CUDAQ_STATUS_OK 0
#define LSX_CUDAQ_STATUS_FAILED 1
#define LSX_CUDAQ_STATUS_UNAVAILABLE 2

enum lsx_cudaq_gate {
    LSX_CUDAQ_GATE_H = 0,
    LSX_CUDAQ_GATE_X = 1,
    LSX_CUDAQ_GATE_Y = 2,
    LSX_CUDAQ_GATE_Z = 3,
    LSX_CUDAQ_GATE_RX = 4,
    LSX_CUDAQ_GATE_RY = 5,
    LSX_CUDAQ_GATE_RZ = 6,
    LSX_CUDAQ_GATE_CX = 7
};

typedef struct lsx_cudaq_op {
    int32_t gate;          /* enum lsx_cudaq_gate */
    uint32_t target;       /* target qubit index */
    uint32_t control;      /* control qubit index, LSX_CUDAQ_GATE_CX only */
    int64_t angle_micros;  /* RX/RY/RZ rotation angle in micro-radians */
} lsx_cudaq_op;

typedef struct lsx_cudaq_count {
    char state[LSX_CUDAQ_STATE_MAX];
    uint64_t count;
} lsx_cudaq_count;

typedef struct lsx_cudaq_histogram {
    lsx_cudaq_count *entries;
    uint64_t size;
} lsx_cudaq_histogram;

/* 1 when `target` can be selected on this host, 0 otherwise. Writes the reason
 * into `error` when it returns 0. */
int lsx_cudaq_shim_probe(const char *target, char *error, uint64_t error_size);

/* Run one circuit and fill `histogram` (owned by the shim until released).
 * Returns one of the LSX_CUDAQ_STATUS_* codes. */
int lsx_cudaq_shim_sample(const char *target, const lsx_cudaq_op *ops,
                          uint64_t op_count, uint32_t num_qubits,
                          uint64_t shots, uint64_t seed,
                          lsx_cudaq_histogram *histogram, char *error,
                          uint64_t error_size);

/* Release a histogram previously filled by lsx_cudaq_shim_sample. */
void lsx_cudaq_shim_release(lsx_cudaq_histogram *histogram);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LSX_CUDAQ_SHIM_H */
