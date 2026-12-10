# HybridQuantumClassicalDag — deterministic quantum/classical router (design)

Date: 2026-12-10. Status: **awaiting operator approval**.
Branch: `feat/taskmosaic-quantum-router-dag`.
Approach chosen by the operator: **B — complete the domain-neutral core and an
optional CUDA-Q adapter; do not build CUDA-Q in this phase.**

## 1. Intent and why

Post-AI Inference needs a control plane that can send a circuit to a suitable
execution target without making the routing policy part of a vendor SDK. The
valuable part is not a simulator; it is the deterministic decision and the
proof that a result was allowed to cross the boundary:

* `libs/taskmosaic/` owns a four-node, in-process DAG: extract and validate a
  circuit request, filter and rank execution backends, execute through a narrow
  SPI, and verify the returned distribution before releasing it.
* Every probability, fidelity, score, comparison and tolerance is an integer
  micro-unit (`1_000_000 == 1.0`). No floating-point value participates in a
  routing, retry, fallback or invariant decision.
* Hardware and SDK vocabulary is data in JSON, never code in the library. A
  second execution provider is a new adapter, not a change to the DAG.
* `libs/lsxcudaq/` is the optional adapter to the already-pinned CUDA-Q source
  stack. It is built only when the operator supplies a usable CUDA-Q
  installation. The default build remains source-only and does not pretend that
  a quantum runtime exists.

The result should be useful in three modes: a mock-backed deterministic test,
a routing/trace demo that needs no quantum runtime, and an optional real
simulation through CUDA-Q when one is supplied.

## 2. Goals, non-goals, anti-goals

### Goals

1. Four deterministic nodes in this order: `CircuitConstraintExtractorNode`,
   `DeterministicBackendRouterNode`, `QuantumExecutionBridgeNode`,
   `QuantumInvariantGuardNode`.
2. Strict JSON parsing with JSON-path errors for the circuit request, backend
   catalog and router schema.
3. Hard filtering with a complete rejection reason for every rejected backend,
   integer scoring, and total order `(total_micros desc, backend_id asc)`.
4. Deterministic fallback on `kUnavailable`, then independent verification of
   the first valid result. An unverified distribution is never returned.
5. Four invariant verdicts: `negative_or_overflow_probability`,
   `normalization_drift`, `seed_mismatch`, `fidelity_below_sla`; schema-bound
   retry of a violated execution.
6. A separate `lsxcudaq` target implementing the SPI with CUDA-Q's dynamic
   `kernel_builder`, selected by JSON at runtime, with fixed-seed Bell and GHZ
   parity tests compiled in when CUDA-Q is available.
7. `examples/cudaq_hybrid_router/` containing the four requested profiles, the
   declarative routing policy, a runnable trace demo and a README.
8. Strict TDD: every core behavior is a failing test before implementation.

### Non-goals

* Building, downloading or installing CUDA-Q, LLVM/MLIR, cuQuantum or any other
  quantum runtime in this phase.
* Adding CUDA-Q to the default CMake graph or making any default target depend
  on it.
* Executing the 26-, 42- or 18-qubit demonstration circuits on a real device.
  The demo proves routing and guarding; the optional Bell/GHZ tests prove the
  adapter.
* A circuit optimizer, transpiler, noise model, scheduler service, persistence
  layer, network protocol or asynchronous job queue.
* Changing the existing `taskmosaic::advisory` API or its behavior.
* Claiming that the adapter's fidelity number is measured by CUDA-Q. CUDA-Q's
  sampling API reports counts, not fidelity (see §8.4).

### Anti-goals (success would be a failure)

* `lsxtaskmosaic` gaining any dependency beyond simdjson and absl.
* A hardware/vendor name appearing in `libs/taskmosaic/` source or CMake.
* A fallback that returns a distribution which failed an invariant.
* A silent fallback to another backend after an invariant violation, hiding a
  defective first result.
* A default test target that reports success while doing no check, or an
  absent-runtime test that reports PASS instead of SKIP.
* Float/double arithmetic in scoring or normalization, including a "temporary"
  `double` that is rounded back to integer.
* Timing noise making the selected backend or its proof non-reproducible.

## 3. Repository constraints

| Rule | Consequence for this design |
|---|---|
| `lsxtaskmosaic` is domain-neutral and links only JSON + absl | Add new sources to the existing target; no new public link dependency. The current `simdjson::simdjson`, `absl::strings`, `absl::flat_hash_map`, `absl::btree` closure is enough. |
| No logging in `libs/taskmosaic` | Nodes return `TraceEvent` and `NodeTiming`; caller renders them. No `std::cout`/`printf` is added to the library. |
| Host C++ prefers absl containers; headers reachable from `.cu` must not include absl containers | Quantum headers use `std::vector`, `std::map`, `std::string` only. `absl::flat_hash_map` stays in existing advisory internals. |
| CTest categories are `fast/convert/inference/perf`; model labels are separate | The core test is labelled `fast`; the optional adapter test is labelled `inference` and holds `RESOURCE_LOCK gpu`; `taskmosaic` is used as a Catch2 tag, not a CTest category. |
| Every `tests/test_*.cpp` must be claimed | Add `test_taskmosaic_quantum_router_dag` and `test_lsxcudaq_backend` to `_NON_MODEL_TESTS`; they are infrastructure, not model gates. |
| One GPU workload at a time, and the lock is per ctest process | `test_lsxcudaq_backend` declares `RESOURCE_LOCK gpu`; no GPU test is started while another is running. |
| CUDA-Q is pinned by gitlink and tag | Keep the exact 0.17.0 pin and the existing pin scanner. Replace only the "no CMake integration" assertion: integration is allowed **under `libs/lsxcudaq/`** and nowhere else. |
| `absl::StrFormat` is printf-style | Use `%s`/`%d`/`%lld`, no `{}` placeholders. |
| Fixture paths are absolute | Compile `LSX_SOURCE_DIR` into tests/demo target; load `${LSX_SOURCE_DIR}/examples/cudaq_hybrid_router/*.json`. |
| New `.cpp` files belong to an app/library CMake target | Core sources go in `libs/taskmosaic/CMakeLists.txt`; adapter sources in `libs/lsxcudaq/CMakeLists.txt`; demo target in `apps/taskmosaic/CMakeLists.txt`. |

## 4. Approaches considered

### A. Build a complete CUDA-Q toolchain/runtime in this phase

Rejected by the operator for this phase. It would require initializing CUDA-Q's
nested submodules, providing LLVM/MLIR 22.1 (the host has LLVM 21 and no MLIR
package), building/installing CUDA-Q, and then solving GPU backend dependencies.
It remains the follow-up if real CUDA-Q execution becomes a local requirement.

### B. Domain-neutral core + optional adapter (chosen)

The core, mock-backed tests, replay demo and adapter source are all produced now.
CUDA-Q is not built. `LOGESTIX_ENABLE_CUDAQ=OFF` is the default and is a valid,
fully tested configuration. Setting `LOGESTIX_ENABLE_CUDAQ=ON` plus a real
`CUDAQ_DIR` compiles the adapter and turns its SKIP into real parity tests.

This buys an immediately verifiable deterministic core and a clean integration
contract without fabricating a quantum runtime. Its explicit cost: the
`cudaq`-enabled compile and Bell/GHZ execution are not evidenced on this host
until an installation is supplied.

### C. Drive a Python quantum package from C++

Rejected. It would add process transport, a second packaging/runtime problem
and a JSON serialization boundary, while still requiring the same unavailable
runtime. It does not exercise the C++ CUDA-Q API that the adapter is meant to
prove.

## 5. Architecture

```text
examples/cudaq_hybrid_router/*.json
              |
              v
  CircuitConstraintExtractorNode  ---- rejects malformed request/operations
              |
              v
  DeterministicBackendRouterNode  ---- all hard rejections + integer ranking
              |
              v
  QuantumExecutionBridgeNode ----> IQuantumExecutionBackend
              |                         |
              |                         +-- mock/scripted backend (tests)
              |                         +-- replay backend (demo, not a simulator)
              |                         +-- CudaQExecutionBackend (optional)
              v
  QuantumInvariantGuardNode ------ releases only a verified distribution
              |
              v
        DagRunResult
```

`lsxtaskmosaic` owns everything above the SPI. It has no conditional
compilation for a vendor, no `dlopen`, no dynamic library loading and no global
runtime state. `lsxcudaq` includes the SDK headers and links the SDK libraries.

## 6. Core API and data model

All core types and functions live in `taskmosaic::quantum`; the optional
adapter lives in `lsxcudaq`. Public headers are
`lsxtaskmosaic/quantum_types.h` and `lsxtaskmosaic/quantum_router_dag.h`.

### 6.1 Integer conventions

`quantum_types.h` defines:

```cpp
inline constexpr std::int64_t kMicro = 1'000'000;

struct QuantumOperation {
    std::string gate;                       // canonical lower-case: h/x/y/z/rx/ry/rz/cx
    std::vector<std::uint32_t> controls;
    std::vector<std::uint32_t> targets;
    std::vector<std::int64_t> params_micros; // rotation angle, micro-radians
};

struct CircuitRequest {
    std::string circuit_id;
    std::uint32_t num_qubits = 0;
    std::uint32_t depth = 0;
    std::uint32_t two_qubit_gates = 0;
    std::vector<std::string> required_basis;
    std::int64_t min_fidelity_micros = 0;
    std::int64_t max_latency_us = 0;
    std::uint64_t shots = 1000;
    std::uint64_t seed = 0;
    bool strict_seed = true;
    std::vector<std::string> required_tags;
    std::string operations_json = "[]";
};

struct QuantumMeasurementResult {
    std::string backend_id;
    std::uint64_t shots = 0;
    std::map<std::string, std::int64_t> probabilities_micros; // sorted by state
    std::uint64_t applied_seed = 0;
    std::int64_t fidelity_micros = 0;
    std::int64_t backend_time_us = 0;
};

struct BackendExecutionResult {
    enum class Status { kSuccess, kUnavailable, kFailed } status =
        Status::kFailed;
    std::optional<QuantumMeasurementResult> measurement;
    std::string error;
};

class IQuantumExecutionBackend {
public:
    virtual ~IQuantumExecutionBackend() = default;
    virtual BackendExecutionResult Execute(
        const CircuitRequest& request,
        std::string_view backend_config_json) = 0;
};
```

`shot` count is part of the request because it is required to turn counts into
probabilities; it was missing from the original sketch and is added here as a
builder call. `shots` is in `[1, 1_000_000_000]`, which keeps
`count * 1_000_000` inside signed 64-bit arithmetic.

Rotation angles are carried as integer micro-radians in
`params_micros`; the adapter alone converts them to `double` for the SDK. They
never enter a decision.

### 6.2 Backend catalog

```cpp
struct BackendProfile {
    std::string id;
    std::vector<std::string> tags;
    std::vector<std::string> supported_basis;
    std::uint32_t max_qubits = 0;
    std::int64_t max_depth = 0;
    std::int64_t max_two_qubit_gates = 0;
    std::int64_t fidelity_micros = 0;       // advertised/expected fidelity
    std::int64_t estimated_latency_us = 0;  // used by router and filter
    bool dense_state_vector = false;
    std::uint64_t memory_bytes = 0;
    std::uint64_t bytes_per_amplitude = 0;  // 8 for fp32 complex, 16 for fp64
    std::string execution_config_json = "{}"; // opaque to the core
};

struct BackendCatalog {
    int schema_version = 1;
    std::vector<BackendProfile> backends;
};
```

`execution_config_json` is validated as a JSON object and preserved, but its
fields are not interpreted by the core. That is how `target: qpp-cpu` or
`target: tensornet-mps` stays out of the library's vocabulary.

### 6.3 Router schema

```cpp
enum class ScoreMetric { kFidelity, kLatency, kQubitHeadroom };
enum class ScoreDirection { kHigherBetter, kLowerBetter };

struct ScoreCriterion {
    std::string id;
    ScoreMetric metric = ScoreMetric::kFidelity;
    ScoreDirection direction = ScoreDirection::kHigherBetter;
    std::int64_t weight = 0;  // integer points; all criteria sum to 100
    std::int64_t lo = 0;
    std::int64_t hi = 0;      // hi > lo
};

struct RouterSchema {
    int schema_version = 1;
    std::int64_t tolerance_micros = 0; // [0, 999999]
    bool fallback_on_unavailable = true;
    int max_invariant_retries = 0;     // extra executions after a violation, [0, 10]
    std::vector<ScoreCriterion> criteria;
};
```

The three metrics are derived without vendor knowledge:

* `fidelity` = `BackendProfile::fidelity_micros`;
* `latency` = `BackendProfile::estimated_latency_us`;
* `qubit_headroom` = `max_qubits - requested_qubits` (non-negative after the
  hard filter).

For each criterion:

```text
raw      = clamp(metric, lo, hi)
span     = hi - lo
forward  = (raw - lo) * 1_000_000 / span          // non-negative floor division
norm     = direction == higher_better ? forward : 1_000_000 - forward
weight_m = weight * 10_000                        // 100 points -> 1_000_000
contrib  = (weight_m * norm + 500_000) / 1_000_000 // nearest micro, half up
total    = sum(contrib)                           // weights already total 1e6
```

All intermediate products are non-negative and bounded: `hi - lo <= 1_000_000_000`
is a schema validation rule, so `(raw - lo) * 1_000_000 <= 10^15`; the weight
product is at most `100 * 10_000 * 1_000_000 = 10^12`. Both fit `int64_t`. Ties
are resolved by `backend_id` ascending byte-wise. The ranking is a stable, total
order.

### 6.4 Parse/validation API

```cpp
struct ConfigError { std::string path, message; };

template <typename T>
struct LoadResult {
    bool ok = false;
    std::optional<T> value;
    std::vector<ConfigError> errors;
};

LoadResult<CircuitRequest> ParseCircuitRequest(std::string_view json);
LoadResult<std::vector<QuantumOperation>> ParseCircuitOperations(
    std::string_view json);
LoadResult<BackendCatalog> ParseBackendCatalog(std::string_view json);
LoadResult<RouterSchema> ParseRouterSchema(std::string_view json);

class HybridQuantumClassicalDag {
public:
    static LoadResult<std::unique_ptr<HybridQuantumClassicalDag>> Create(
        std::string_view catalog_json, std::string_view schema_json,
        IQuantumExecutionBackend& backend);
    static LoadResult<std::unique_ptr<HybridQuantumClassicalDag>> CreateFromFiles(
        const std::string& catalog_path, const std::string& schema_path,
        IQuantumExecutionBackend& backend);

    DagRunResult Run(std::string_view circuit_request_json);
    DagRunResult Run(const CircuitRequest& request);
    const BackendCatalog& catalog() const noexcept;
    const RouterSchema& schema() const noexcept;
private:
    HybridQuantumClassicalDag(BackendCatalog, RouterSchema,
                              IQuantumExecutionBackend&);
    BackendCatalog catalog_;
    RouterSchema schema_;
    IQuantumExecutionBackend& backend_;
};
```

Validation is strict and path-addressed. Examples:

* root is an object, schema version is exactly 1, required fields exist with the
  right JSON type;
* `circuit_id` is non-empty, `num_qubits > 0`, `shots` is in range,
  `min_fidelity_micros` in `[0, 1e6]`, `max_latency_us > 0`, and a
  `strict_seed` request has `seed != 0` (CUDA-Q treats seed 0 as unseeded);
* `required_basis`, tags and operation gates are normalized ASCII lower-case;
  `cnot` is canonicalized to `cx`;
* every operation is an object with an allowed gate, exact arity, unique
  in-range qubit indices, disjoint controls/targets, and exactly one integer
  angle parameter for `rx/ry/rz` and none for the others;
* `required_basis` contains every operation gate;
* the declared `depth` equals the deterministic ASAP depth computed by walking
  operations in array order and tracking the last layer on each touched qubit;
  `two_qubit_gates` equals the number of two-qubit operations;
* catalog ids are non-empty and unique; limits are non-negative; fidelity is in
  `[0, 1e6]`; a dense-state profile has `bytes_per_amplitude > 0`; a non-dense
  profile may leave byte fields zero;
* schema criterion ids are unique, weights are in `[1, 100]` and sum to 100,
  lo < hi`, `hi - lo <= 1_000_000_000`, tolerance is in `[0, 999999]`, retries in `[0, 10]`.

The request's `operations_json` is a canonical compact JSON array rebuilt from
the validated operations, preserving their order. `Run(const CircuitRequest&)`
reparses it, so a caller cannot bypass the extractor by constructing a struct
directly.

### 6.5 Result, trace and proof

```cpp
enum class DagStatusCode {
    kSuccess, kInvalidRequest, kNoFeasibleBackend,
    kBackendUnavailable, kBackendFailed, kInvariantViolation
};
enum class InvariantCode {
    kNone, kNegativeOrOverflowProbability, kNormalizationDrift,
    kSeedMismatch, kFidelityBelowSla
};

struct RejectionReason {
    std::string backend_id;
    std::string code;    // max_qubits_exceeded, basis_unsupported,
                         // dense_state_memory_exceeded, tag_mismatch, ...
    std::string detail;  // expected and actual integers, never a rounded float
};
struct CriterionScore {
    std::string criterion_id;
    std::int64_t norm_micros = 0;
    std::int64_t contribution_micros = 0;
};
struct RankedBackend {
    std::string backend_id;
    std::int64_t total_micros = 0;
    std::vector<CriterionScore> breakdown;
    int rank = 0;
};
struct TraceEvent {
    std::string node, action, subject, detail;
    std::uint64_t micros = 0;
};
struct NodeTiming { std::string node; std::uint64_t micros = 0; };

struct DagRunResult {
    DagStatusCode status = DagStatusCode::kInvalidRequest;
    InvariantCode invariant = InvariantCode::kNone;
    std::optional<QuantumMeasurementResult> measurement; // success only
    std::string selected_backend;
    std::vector<RankedBackend> ranking;
    std::vector<RejectionReason> rejections;
    std::vector<NodeTiming> timings;
    std::vector<TraceEvent> trace;
    std::uint64_t total_micros = 0;
    int attempts = 0;
};

const char* DagStatusCodeName(DagStatusCode);
const char* InvariantCodeName(InvariantCode);
std::string DescribeDecision(const DagRunResult&); // no timings, stable bytes
```

`DescribeDecision` is the 100-run reproducibility oracle: status, selected
backend, every rank/score, every rejection, invariant and attempt count, with
no clock reads. Node timings stay in the result for observability but do not
participate in equality.

## 7. The four nodes

### 7.1 `CircuitConstraintExtractorNode`

`Run(json)` calls `ParseCircuitRequest`; `Run(struct)` validates the struct and
reparses `operations_json`. On failure the status is `kInvalidRequest`, the
errors are in `trace[].detail`, and no backend is called.

On success the trace records the circuit id, qubits, computed depth, two-qubit
count, basis and tags. The node is timed with `steady_clock`.

### 7.2 `DeterministicBackendRouterNode`

For every catalog backend, all hard checks run and all failures are recorded;
there is no early-exit that would hide the 32 GiB dense-state rejection behind a
less interesting tag mismatch.

| Check | Rejection code |
|---|---|
| `num_qubits <= max_qubits` | `max_qubits_exceeded` |
| `depth <= max_depth` | `max_depth_exceeded` |
| `two_qubit_gates <= max_two_qubit_gates` | `two_qubit_gate_limit_exceeded` |
| `fidelity_micros >= request.min_fidelity_micros` | `fidelity_below_sla` |
| `estimated_latency_us <= request.max_latency_us` | `latency_sla_exceeded` |
| every required basis entry supported | `basis_unsupported` |
| every required tag present | `tag_mismatch` |
| dense-state capacity fits | `dense_state_memory_exceeded` |

Dense-state capacity uses saturating integer arithmetic:

```text
if num_qubits >= 63: required = UINT64_MAX
else: required = 2^num_qubits * bytes_per_amplitude   // saturating multiply
fits = required <= memory_bytes
```

`2^42 * 8 = 35_184_372_088_832` bytes, so a 32 GiB dense profile is rejected
for 42 qubits even when its tag also does not match. A tensor-network profile
has `dense_state_vector=false`, so this check does not apply to it.

Eligible profiles are scored exactly as §6.3 and sorted by
`(total_micros desc, backend_id asc)`. Every rejection and every ranked score is
written to the trace. Empty ranking produces `kNoFeasibleBackend` and the full
rejection list; no execution occurs.

### 7.3 `QuantumExecutionBridgeNode`

Walks `ranking` in order:

1. call `backend.Execute(request, profile.execution_config_json)`;
2. record `attempt` with backend id and elapsed microseconds;
3. on `kUnavailable`, record the error and continue to the next candidate when
   `fallback_on_unavailable` is true; otherwise stop;
4. on `kFailed`, stop with `kBackendFailed` (no fallback: this is not a
   capacity signal);
5. on success, require the measurement's `backend_id` to be empty or equal to
   the selected id, then stamp the selected id if empty;
6. hand the result to the guard node.

If all candidates are unavailable, the status is `kBackendUnavailable` and the
measurement is empty. The trace contains the complete fallback sequence.

### 7.4 `QuantumInvariantGuardNode`

The guard is the only path to `kSuccess`. Checks run in this fixed order and
the first violation is the reported code:

1. **shape preconditions** (a backend contract failure, status
   `kBackendFailed`, not an invariant verdict): non-empty state map, states are
   non-empty equal-length bit strings of exactly `num_qubits`, `shots > 0` and
   equal to the request, `fidelity_micros` in `[0, 1e6]`, `backend_time_us >= 0`;
2. `negative_or_overflow_probability`: any probability `< 0` or `> 1_000_000`;
3. `normalization_drift`: non-empty distribution whose checked integer sum
   (overflow maps to drift) is outside `1_000_000 ± tolerance_micros`; an empty
   distribution always drifts;
4. `seed_mismatch`: only when `strict_seed` is true and
   `applied_seed != request.seed`;
5. `fidelity_below_sla`: `fidelity_micros < request.min_fidelity_micros`.

On violation:

* record the code, backend, attempt and exact values in the trace;
* if `attempt <= max_invariant_retries`, re-execute the **same** candidate and
  verify again; a backend that becomes unavailable may continue to the next
  ranked candidate only when fallback is enabled;
* otherwise return `kInvariantViolation` with the exact `InvariantCode` and an
  empty `measurement`.

An invariant-violating result is never used as a fallback candidate and is
never returned. If all retries pass, `attempts` and the trace retain the failed
history, and the final verified distribution is returned.

## 8. Optional CUDA-Q adapter (`libs/lsxcudaq`)

### 8.1 CMake boundary

`libs/CMakeLists.txt` may add the `lsxcudaq` subdirectory, but the target does
not exist unless explicitly enabled. The option belongs at top-level scope
(root `CMakeLists.txt`, next to the other consumer switches), so `tests/` sees
the same value:

```cmake
option(LOGESTIX_ENABLE_CUDAQ
       "Build the optional taskmosaic execution adapter against a CUDA-Q install" OFF)
```

Inside `libs/lsxcudaq/CMakeLists.txt` when enabled:

```cmake
set(CUDAQ_DIR "" CACHE PATH "CUDA-Q package directory or install prefix")
set(CUDAQ_ENABLE_LANGUAGE OFF CACHE BOOL "" FORCE) # library-only consumer
# Link the CPU runtime by default; a caller may override this cache entry.
set(CUDAQ_TARGET "qpp-cpu" CACHE STRING "CUDA-Q runtime target")
find_package(CUDAQ CONFIG REQUIRED)
add_library(lsxcudaq STATIC src/cudaq_execution_backend.cpp)
target_link_libraries(lsxcudaq
    PUBLIC lsxtaskmosaic
    PRIVATE cudaq::cudaq cudaq::cudaq-builder)
target_include_directories(lsxcudaq SYSTEM PRIVATE ${CUDAQ_INCLUDE_DIR})
```

`CUDAQ_ENABLE_LANGUAGE=OFF` is set before `find_package` because this adapter
uses runtime `kernel_builder`s and does not compile `__qpu__` translation units
with `nvq++`. `find_package` failure is a hard configure error in this mode,
not a silent downgrade.

The infrastructure guard is changed to allow SDK markers only under
`libs/lsxcudaq/`. A marker in `libs/taskmosaic`, `apps/taskmosaic`, `tests`, or
any other CMake file remains a failure.

### 8.2 Runtime target selection

The adapter parses `execution_config_json`:

```json
{"target": "qpp-cpu", "reported_fidelity_micros": 1000000}
```

`target` is required. `reported_fidelity_micros` defaults to `1_000_000` for an
ideal simulator and must be in `[0, 1_000_000]`. The adapter uses
`cudaq::detail::TargetSetter` (the runtime target hook in the pinned 0.17.0
tree, declared in `cudaq/host_config.h`) to select `target` for each execution,
then `cudaq::set_random_seed(seed)` and `cudaq::sample(shots, kernel)`.

This uses a version-pinned internal target-selection hook because the public
C++ target is normally a compile/link-time choice, while this SPI deliberately
makes it a runtime JSON property. That coupling is acceptable only behind the
exact-version guard; the adapter is not claimed to be source-compatible with an
arbitrary CUDA-Q version.

Target-selection failure returns `kUnavailable` so the DAG may fall back.
Compilation/execution exceptions after a target was selected return `kFailed`
with the exception text as data.

The adapter has no logging and is not thread-safe: CUDA-Q target and seed are
process-global. The tests hold the GPU lock and execute serially.

### 8.3 Circuit translation

`ParseCircuitOperations` produces the same typed operations as the core. The
adapter builds one dynamic kernel:

```cpp
auto kernel = cudaq::make_kernel();
auto q = kernel.qalloc(request.num_qubits);
// h/x/y/z:       kernel.h(q[t]); ...
// rx/ry/rz:      kernel.rx(static_cast<double>(params_micros[0]) / 1e6, q[t]);
// cx (cnot):     kernel.x<cudaq::ctrl>(q[control], q[target]);
kernel.mz(q);
auto counts = cudaq::sample(request.shots, kernel);
```

The adapter converts `counts.to_map()` to the sorted integer distribution:

1. require the counts to sum exactly to the requested `shots`;
2. `base[state] = count * 1_000_000 / shots`, `remainder = ...`;
3. distribute the missing micros (`1_000_000 - sum(base)`) one each by
   `(remainder desc, state asc)`;
4. set `applied_seed`, backend time from `steady_clock`, and the reported
   fidelity.

This largest-remainder rule is integer-only and makes the probabilities sum to
exactly `1_000_000` even when `shots` does not divide it, with deterministic
state ordering.

### 8.4 Fidelity limitation

CUDA-Q sampling returns counts, not a process/state fidelity. The adapter puts
the configured `reported_fidelity_micros` into the result (default `1.0` for an
ideal simulation) and marks it as backend-reported in the README. The invariant
guard's fidelity SLA is real as a policy check, but it must not be described as
an independently measured physical fidelity. A future noisy backend should
supply a measured value through the same field.

## 9. Example (`examples/cudaq_hybrid_router/`)

### 9.1 Files

* `backends_catalog.json` — four profiles:
  * `rtx5090_statevec`: dense state vector, tags `["dense_state"]`,
    `max_qubits = 42` (the memory check, not the qubit counter, is the
    42-qubit cutoff), `memory_bytes = 34359738368`, `bytes_per_amplitude = 8`,
    target `nvidia`;
  * `epyc_mps_768gb`: tensor-network/MPS profile, tags
    `["tensor_network"]`, `dense_state_vector=false`, 768 GiB memory, target
    `tensornet-mps`;
  * `jetson_orin_15w_sim`: edge profile, tags `["edge"]`, target `qpp-cpu`,
    bounded qubits/latency suitable for the 18-qubit scenario;
  * `qpp_cpu_sim`: CPU profile, tags `["dense_state", "cpu"]`, target
    `qpp-cpu`.
* `router_schema.json` — `{fidelity: 50, latency: 30, qubit_headroom: 20}`,
  tolerance 0, fallback on unavailable, one invariant retry.
* `main.cpp` — target `taskmosaic_quantum_demo`; it loads the two files from
  `LSX_SOURCE_DIR`, constructs a deterministic `ReplayBackend` (explicitly not
  a simulator), runs the three scenarios, prints each routing rejection,
  ranking, node timing and guard verdict, and supports
  `--inject-invariant-violation <code>` plus `--check`.
* `README.md` — exact commands, what is and is not simulated, and how to enable
  the real adapter with `LOGESTIX_ENABLE_CUDAQ=ON -DCUDAQ_DIR=...`.

Hardware names and target strings are confined to this directory and
`libs/lsxcudaq` as appropriate. The demo source uses ordinary console output
because it lives in `examples/`, outside the logging-guarded `libs/` and
`apps/` trees; the library itself remains silent.

### 9.2 Routed scenarios

| Scenario | Required tags | Expected route | What the trace must show |
|---|---|---|---|
| 26-qubit dense circuit | `dense_state` | `rtx5090_statevec` | smaller profiles rejected by qubits/tags |
| 42-qubit circuit | `tensor_network` | `epyc_mps_768gb` | the dense 32 GiB candidate carries `dense_state_memory_exceeded` (`35_184_372_088_832 > 34_359_738_368`) |
| 18-qubit edge circuit | `edge` | `jetson_orin_15w_sim` | non-edge profiles rejected by tag |
| injected violation | scenario-dependent | same route, blocked result | the injected code, retry event, final `kInvariantViolation`, empty measurement |

The replay backend returns a valid two-state distribution (`00…0` and `11…1`,
500000 each) and a chosen fidelity, so the demo can exercise the full DAG
without allocating an exponentially large state. The injected mode perturbs
the distribution/seed/fidelity/latency-independent fields according to the
selected code. It does not claim to simulate the circuit.

## 10. Tests and TDD plan

### 10.1 `tests/test_taskmosaic_quantum_router_dag.cpp`

Label `fast`, links `lsxtaskmosaic`, no GPU lock. It contains the mock/scripted
backend and covers, in RED-before-GREEN order:

1. **Schema validation** — minimal valid request/catalog/schema; one mutation
   per error path: bad JSON, wrong types, unknown gate, bad arity, repeated or
   out-of-range qubit, missing basis entry, depth/count mismatch, duplicate
   backend id, weights not summing to 100, bad range, bad tolerance.
2. **Hard filtering** — every rejection code, with all reasons for a candidate
   that fails more than one; `kNoFeasibleBackend` returns every reason and does
   not call the backend.
3. **Integer scoring** — hand-computed A=815000/B=725000 fixture from §6.3
   (fidelity 50, latency 30, headroom 20; A: 900000/2000us/10 headroom;
   B: 950000/5000us/8 headroom), breakdown values, weight/normalization sums.
4. **Determinism** — 100 runs with a scripted backend: identical
   `DescribeDecision`, ranking and selected backend; timings may differ.
5. **Fallback** — first backend returns `kUnavailable`, second succeeds; trace
   records both attempts and the fallback; `fallback_on_unavailable=false`
   stops at the first.
6. **Invariant guards** — one case per exact code: negative and over-unity
   probability, normalization drift beyond tolerance, strict seed mismatch,
   fidelity below SLA. Measurement is always empty on failure.
7. **Retry** — a backend returns a bad distribution once then a valid one;
   `attempts == 2`, retry event present, final status success. Exhausting the
   retry budget returns `kInvariantViolation` with the exact code and no
   measurement. An invalid result is never passed to a different backend.
8. **Result shape guard** — wrong state length/empty distribution/`shots`
   mismatch/fidelity out of range returns `kBackendFailed`, never success.
9. **Real example files** — load `examples/cudaq_hybrid_router/*.json`, assert
   four unique profiles, expected routes for all three scenarios and the 32 GiB
   rejection detail on the 42-qubit route; validate `router_schema.json`.
10. **Neutrality scan** — recursively scan every `CMakeLists.txt`, `.h` and
    `.cpp` under `libs/taskmosaic` (including existing advisory files) for
    case-insensitive `cuda`, `cudaq`, `qcuda`, `rtx5090`, `epyc`, `jetson`,
    `custatevec`, `cutensornet`, `nvidia`, `tensornet`, `iostream`, `printf`.
    The existing CMake comment naming a GPU API is changed to neutral wording
    so the scan starts from a clean tree. A synthetic positive control proves
    the scanner catches each stem.
11. **Timing/no-float checks** — a successful result has four ordered node
    timings and per-event micros; a source scan of the new quantum files
    rejects `double`, `float` and `<cmath>` in the decision code.

### 10.2 `tests/test_lsxcudaq_backend.cpp`

The target always exists and declares `SKIP_RETURN_CODE 4`, label `inference`,
`RESOURCE_LOCK gpu`, `TIMEOUT 120`. With `LOGESTIX_ENABLE_CUDAQ=OFF` it contains
one test that calls `SKIP("CUDA-Q adapter disabled: configure ...")`; the CTest
result is skipped, not passed.

With the option ON it links `lsxcudaq` and compiles the real cases:

* load the example catalog/schema and select the `qpp_cpu_sim` profile by
  requiring the unique `cpu` tag (and using it as the execution target);
* Bell Φ⁺ (2 qubits, H + CX): three runs with seed `1234`, shots `10000`
  each produce only states `00` and `11`, probabilities summing to
  `1_000_000` with both nonzero, and byte-identical maps across all three
  runs (finite-shot counts are seed-determined, not exactly 500000 each);
* GHZ (3 qubits, H + CX chain): same fixed-seed reproducibility with only
  `000`/`111`, sum `1_000_000`, and identical maps across runs;
* the same runs go through `HybridQuantumClassicalDag::Run`, proving the SPI
  and invariant guard rather than calling `cudaq::sample` only in a test.

### 10.3 Demo check

`taskmosaic_quantum_demo --check --catalog ... --schema ...` is a `fast` test
with timeout 60. The manual demo run (normal and injected) prints the trace and
microsecond timings.

### 10.4 Registration

* `tests/CMakeLists.txt`: `lsx_add_test(NAME test_taskmosaic_quantum_router_dag
  LINK lsxtaskmosaic DEFINE "LSX_SOURCE_DIR=..." LABEL fast)`.
* `tests/CMakeLists.txt`: the adapter test target, `SKIP`, label `inference`,
  GPU lock; add `lsxcudaq` + `LSX_HAS_CUDAQ` only in the enabled branch.
* `apps/taskmosaic/CMakeLists.txt`: `taskmosaic_quantum_demo` from
  `examples/cudaq_hybrid_router/main.cpp`, linking `lsxtaskmosaic` only.
* `tools/gen_model_manifest.py`: add both test source names to
  `_NON_MODEL_TESTS`.
* `test_infrastructure_guard`: allow SDK CMake markers only below
  `libs/lsxcudaq/`; pin/checkout checks unchanged.
* Update `README.md`, `AGENTS.md`, `DEPENDENCIES.md`, `THIRD_PARTY_NOTICES` and
  `CHANGELOG.md`: CUDA-Q remains source-only and unbuilt by default, with one
  optional adapter confined to `libs/lsxcudaq/`; the old blanket "no CMake
  integration" wording must not outlive the guard.

## 11. Verification

Default (no CUDA-Q runtime):

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target \
  test_taskmosaic_quantum_router_dag test_lsxcudaq_backend \
  taskmosaic_quantum_demo -j 160
ctest --test-dir build/linux-debug \
  -R 'test_taskmosaic_quantum_router_dag|test_lsxcudaq_backend|taskmosaic_quantum_demo_check' \
  --output-on-failure
ctest --preset linux-debug -j 24
ctest --test-dir build/linux-debug -R \
  'test_manifest_sync|test_ctest_labels_guard|test_logging_guard|test_absl_format_guard|test_absl_container_guard|test_infrastructure_guard|test_model_suite_guard' \
  --output-on-failure
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo \
  --catalog examples/cudaq_hybrid_router/backends_catalog.json \
  --schema examples/cudaq_hybrid_router/router_schema.json
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo ... \
  --inject-invariant-violation normalization_drift
```

Required outcomes: core tests pass, adapter test **SKIPs**, demo routes all
three scenarios and blocks the injected result, all old fast tests and guards
pass. A skip is reported as a skip, never as proof of the adapter.

Optional adapter verification, only when an install is supplied:

```bash
cmake --preset linux-debug -DLOGESTIX_ENABLE_CUDAQ=ON \
  -DCUDAQ_DIR=/path/to/cudaq/lib/cmake/cudaq
cmake --build --preset linux-debug --target test_lsxcudaq_backend -j 160
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
ctest --test-dir build/linux-debug -R '^test_lsxcudaq_backend$' -V
```

Not run in this phase: the real adapter, any quantum `inference` sweep, and
all model-conversion/perf sweeps (no model, converter or inference kernel is
touched).

## 12. Builder check (self-review; subagents are forbidden here)

Read as a fresh builder, the following points were resolved in this document:

1. **The adapter cannot be compiled against an imaginary API.** The design
   names the pinned 0.17.0 headers and mechanisms: `cudaq::make_kernel`,
   `kernel_builder` gate calls, `cudaq::sample`, `set_random_seed`, and the
   internal `TargetSetter` required for runtime target selection.
2. **A default build must not fail because CUDA-Q is absent.** The option
   defaults OFF, the test target is a real SKIP, and only the optional target
   references the SDK.
3. **The demo cannot allocate a 42-qubit state.** It uses a labelled replay
   backend; routing is still real, execution is explicitly not simulated.
4. **Rounding cannot drift.** All score and probability conversions are
   integer formulas with total tie-breaks; sums are checked for overflow.
5. **An invalid result cannot leak.** The result optional is populated only
   after the guard passes, and retry exhaustion leaves it empty.
6. **The existing guard conflicts are real.** The design changes the CTest
   label to `fast`/`inference`, claims both test files in the manifest, and
   narrows the CUDA-Q infrastructure guard to the adapter directory.
7. **An empty distribution must not pass with a large tolerance.** Empty
   distributions always fail normalization, and tolerance is `< 1_000_000`.

Builder calls the operator may overrule:

* `shots` defaults to 1000 and is added to `CircuitRequest`;
* rotation angles use integer micro-radians;
* `required_tags` is added to make the three example routes deterministic;
* demo source lives at the requested `examples/cudaq_hybrid_router/main.cpp`
  and uses console output outside `libs/`/`apps/`; the replay backend is not a
  simulator;
* the optional adapter reports configured, not measured, fidelity because the
  CUDA-Q sampling API exposes counts only;
* `taskmosaic` is a Catch2 tag; CTest labels are `fast` and `inference` to
  satisfy the repository guard.