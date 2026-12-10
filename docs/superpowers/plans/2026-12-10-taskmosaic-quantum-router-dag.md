# HybridQuantumClassicalDag Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **This repository forbids subagents** (`AGENTS.md`, "Autonomous Mode: No parallel/subagents"). Use `superpowers:executing-plans` inline only.

**Goal:** Build a deterministic, vendor-neutral quantum/classical routing and verification DAG in `lsxtaskmosaic`, with an optional CUDA-Q adapter whose absence is reported honestly as SKIP.

**Architecture:** `lsxtaskmosaic` owns strict JSON parsing, integer micro-unit routing, execution through a narrow SPI, and the invariant gate. `libs/lsxcudaq` is the only CMake-accessible SDK adapter and is OFF by default. Examples contain all vendor/hardware names; the demo uses a replay backend and never claims to simulate.

**Tech Stack:** C++20, CMake, simdjson, abseil, Catch2 v3, optional CUDA-Q 0.17.0 (`kernel_builder`, `cudaq::sample`).

**Spec:** `docs/superpowers/specs/2026-12-10-taskmosaic-quantum-router-dag-design.md`

## Global Constraints

- Branch: `feat/taskmosaic-quantum-router-dag`. Do not merge or push. The operator asks to finish on a clean working tree, so each task ends with a commit.
- Commit messages are English with `feat:`/`test:`/`fix:`/`docs:` prefixes. Do not amend or force-push.
- `lsxtaskmosaic` links only `simdjson::simdjson`, `absl::strings`, `absl::flat_hash_map`, `absl::btree`. No `lsxcommon`, Arrow, CUDA, a vendor SDK, logging or stdio.
- `libs/taskmosaic/**` must contain no case-insensitive `cuda`, `cudaq`, `qcuda`, `rtx5090`, `epyc`, `jetson`, `custatevec`, `cutensornet`, `nvidia`, `tensornet`, `iostream` or `printf` in `.h`, `.cpp` or `CMakeLists.txt`.
- Core namespace `taskmosaic::quantum`; adapter namespace `lsxcudaq`. Public headers are `<lsxtaskmosaic/quantum_types.h>` and `<lsxtaskmosaic/quantum_router_dag.h>`.
- Integer micro-units everywhere in decisions: `kMicro = 1_000_000`. No `double`, `float` or `<cmath>` in quantum core decision code.
- Tests: core label `fast`; adapter label `inference` with `RESOURCE_LOCK gpu`, `SKIP_RETURN_CODE 4`; `taskmosaic` is a Catch2 tag, not a CTest label.
- New root `tests/test_*.cpp` files must be added to `_NON_MODEL_TESTS` in `tools/gen_model_manifest.py`.
- Fixture paths are absolute through `LSX_SOURCE_DIR`; never depend on the process cwd.
- `LOGESTIX_ENABLE_CUDAQ=OFF` is the default. A missing runtime must produce SKIP, never a fake PASS.
- One GPU workload at a time. Check `nvidia-smi --query-compute-apps` before any GPU-labelled run.
- `absl::StrFormat`, if used, is printf-style (`%s`/`%d`), never `{}`.

## Review Focus

1. `num_qubits >= 63` must saturate dense-state byte requirements, not shift a 64-bit value into UB/zero and accidentally admit an impossible backend — add the 63/64-qubit test to Task 4.
2. Odd shot counts and remainder ties must still produce a sum of exactly `1_000_000`, with deterministic state order — add the 3-shot largest-remainder unit test to Task 10.
3. An empty distribution must fail even with a large tolerance; `tolerance_micros = 999999` must not make an empty map acceptable — add the case to Task 5.
4. ASAP depth must use all touched qubits, not array length: `H(q0), X(q1), CX(q0,q1)` has depth 2, while a declared depth 3 is an error — add the case to Task 2.
5. A backend that becomes unavailable during the invariant retry must not be silently treated as a successful retry; with fallback enabled the next ranked backend is tried, otherwise the result stays empty — add the case to Task 6.

---

## File Structure

| Path | Responsibility |
|---|---|
| `libs/taskmosaic/include/lsxtaskmosaic/quantum_types.h` | integer constants, request/result/operation/SPI types |
| `libs/taskmosaic/include/lsxtaskmosaic/quantum_router_dag.h` | parser contracts, catalog/schema/result types, DAG class |
| `libs/taskmosaic/src/quantum_json.cpp` | all strict JSON parsing and canonical operation serialization |
| `libs/taskmosaic/src/quantum_router_dag.cpp` | four nodes, integer router, execution state machine, retry, proof |
| `tests/test_taskmosaic_quantum_router_dag.cpp` | mock-backed TDD suite, example tests, neutrality scan |
| `libs/lsxcudaq/CMakeLists.txt` | opt-in SDK discovery and `lsxcudaq` target only |
| `libs/lsxcudaq/include/lsxcudaq/cudaq_execution_backend.h` | `CudaQExecutionBackend` and integer count conversion declaration |
| `libs/lsxcudaq/src/cudaq_execution_backend.cpp` | dynamic-kernel translation, target/seed setup, counts conversion |
| `tests/test_lsxcudaq_backend.cpp` | honest SKIP by default; real Bell/GHZ tests when enabled |
| `examples/cudaq_hybrid_router/{backends_catalog.json,router_schema.json}` | the four requested profiles and policy |
| `examples/cudaq_hybrid_router/main.cpp` | replay-backed trace demo and invariant injection |
| `examples/cudaq_hybrid_router/README.md` | exact commands and explicit simulation limits |
| `tests/test_infrastructure_guard.cpp` | narrows SDK CMake integration to `libs/lsxcudaq/` |

---

### Task 1: Core types, test target and vendor-neutrality guard

**Files:**
- Create: `libs/taskmosaic/include/lsxtaskmosaic/quantum_types.h`
- Modify: `libs/taskmosaic/CMakeLists.txt:1-7` (neutral comment only)
- Create: `tests/test_taskmosaic_quantum_router_dag.cpp`
- Modify: `tests/CMakeLists.txt:81-85` (register core test)
- Modify: `tools/gen_model_manifest.py:1210-1212` (claim the test)

**Interfaces:**
- Consumes: existing `lsxtaskmosaic` target and its include directory.
- Produces: `taskmosaic::quantum::kMicro`, `CircuitRequest`, `QuantumMeasurementResult`, `BackendExecutionResult`, `IQuantumExecutionBackend`. Later tasks include this header and compile/link against these exact names.

- [ ] **Step 1: Write the failing tests and register the target**

Add `tests/test_taskmosaic_quantum_router_dag.cpp` with:

```cpp
#include <catch2/catch_test_macros.hpp>
#include <lsxtaskmosaic/quantum_types.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace taskmosaic::quantum;

TEST_CASE("quantum types: the micro unit is an integer", "[taskmosaic][quantum]") {
    CHECK(kMicro == 1000000);
    QuantumMeasurementResult r;
    r.probabilities_micros["11"] = 500000;
    r.probabilities_micros["00"] = 500000;
    REQUIRE(r.probabilities_micros.size() == 2);
    CHECK(r.probabilities_micros.begin()->first == "00");
}
```

Add a second test, `quantum core: vendor and transport vocabulary is absent`,
which recursively reads `libs/taskmosaic` for `.h`, `.cpp` and
`CMakeLists.txt`, lowercases ASCII, and fails on each hit from the Global
Constraints banned list. Include a positive control, e.g. the test's own
`ContainsBanned("cudaq::cudaq")` helper returns true for `cudaq::cudaq` and
`CUDAQ_`, and false for `execution_config_json`. The scan must report the file
and the stem.

Register:

```cmake
lsx_add_test(NAME test_taskmosaic_quantum_router_dag
    LINK lsxtaskmosaic
    DEFINE "LSX_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\""
    LABEL fast)
```

Add `"test_taskmosaic_quantum_router_dag"` to `_NON_MODEL_TESTS` beside the
advisory DAG entry.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
```

Expected: compilation fails because `lsxtaskmosaic/quantum_types.h` does not
exist. If the header is created first, the neutrality test must fail on the
existing CMake comment containing `CUDA`.

- [ ] **Step 3: Write the minimal public types**

Create `quantum_types.h` with `<cstdint>`, `<map>`, `<optional>`, `<string>`,
`<string_view>`, `<vector>` and the declarations from Spec §6.1:

```cpp
namespace taskmosaic::quantum {
inline constexpr std::int64_t kMicro = 1'000'000;
// QuantumOperation, CircuitRequest, QuantumMeasurementResult,
// BackendExecutionResult, IQuantumExecutionBackend
}  // namespace taskmosaic::quantum
```

Use `std::map<std::string, std::int64_t>` for probabilities, `std::uint64_t`
for shots/seed, and no SDK types. `BackendExecutionResult::Status` is
`kSuccess/kUnavailable/kFailed`.

Change the existing CMake comment `Arrow or CUDA` to `Arrow or accelerator
runtimes` so the new scanner starts from a clean tree.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: both tests pass; the scan reports a non-zero file count and no hits.

- [ ] **Step 5: Commit**

```bash
git add libs/taskmosaic tests/test_taskmosaic_quantum_router_dag.cpp tests/CMakeLists.txt tools/gen_model_manifest.py
git commit -m "feat: add taskmosaic quantum types and neutrality guard"
```

---

### Task 2: Strict circuit request and operation parsing

**Files:**
- Modify: `libs/taskmosaic/include/lsxtaskmosaic/quantum_types.h` (add `QuantumOperation`)
- Create: `libs/taskmosaic/include/lsxtaskmosaic/quantum_router_dag.h`
- Create: `libs/taskmosaic/src/quantum_json.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt` (add `src/quantum_json.cpp`)
- Modify: `tests/test_taskmosaic_quantum_router_dag.cpp`

**Interfaces:**
- Consumes: `taskmosaic::quantum::kMicro`, `CircuitRequest` from Task 1.
- Produces:
  - `struct ConfigError { std::string path, message; };`
  - `template <typename T> struct LoadResult { bool ok; std::optional<T> value; std::vector<ConfigError> errors; };`
  - `LoadResult<CircuitRequest> ParseCircuitRequest(std::string_view json);`
  - `LoadResult<std::vector<QuantumOperation>> ParseCircuitOperations(std::string_view json);`
  - `QuantumOperation { gate, controls, targets, params_micros }`.

- [ ] **Step 1: Write the failing tests**

Add a helper that builds the canonical valid request JSON:

```json
{"schema_version":1,"circuit_id":"bell","num_qubits":2,"depth":2,
 "two_qubit_gates":1,"required_basis":["h","cx"],
 "min_fidelity_micros":900000,"max_latency_us":10000,"shots":10000,
 "seed":1234,"strict_seed":true,"required_tags":["cpu"],
 "operations":[{"gate":"h","targets":[0]},
               {"gate":"cx","controls":[0],"targets":[1]}]}
```

Tests:

1. `quantum request: a valid Bell request parses with canonical operations` —
   `ok`, no errors, all fields equal, `operations_json` contains `"h"`/`"cx"`,
   and `ParseCircuitOperations(request.operations_json)` reproduces two ops.
2. `quantum request: every malformed shape reports its JSON path` — table of
   mutations and expected path fragments: `json` for invalid JSON,
   `circuit_id`, `num_qubits`, `shots`, `seed`, `required_basis`,
   `operations[0].gate`, `operations[0].targets`, `operations[1].controls`,
   `operations[1].params_micros`.
3. `quantum request: cnot canonicalizes to cx and basis/gates are lowercase`.
4. `quantum request: depth and two-qubit count are recomputed` —
   `H(q0), X(q1), CX(q0,q1)` with `depth=2,two_qubit_gates=1` parses;
   declaring depth 3 or two_qubit_gates 0 fails at `depth`/`two_qubit_gates`.
5. `quantum request: a strict seed of zero is rejected`; the same request with
   `strict_seed=false, seed=0` parses.
6. `quantum request: overlapping control/target and out-of-range qubits fail`.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
```

Expected: compile/link failure for missing `quantum_router_dag.h` and parser
symbols.

- [ ] **Step 3: Implement the parsers**

`quantum_types.h` adds:

```cpp
struct QuantumOperation {
    std::string gate;
    std::vector<std::uint32_t> controls;
    std::vector<std::uint32_t> targets;
    std::vector<std::int64_t> params_micros;
};
```

`quantum_router_dag.h` declares the two parsers and, in later tasks, the
catalog/schema/result types. `quantum_json.cpp` uses
`simdjson::dom::parser` over `padded_string` and builds path-addressed errors.

Parser rules:

- required root fields and exact types; schema version exactly 1;
- `circuit_id` non-empty; `num_qubits > 0`; `shots` in `[1, 1_000_000_000]`;
  `min_fidelity_micros` in `[0, 1e6]`; `max_latency_us > 0`;
- `strict_seed == true` requires `seed != 0`;
- gate names and basis entries are ASCII-lowercased; `cnot` becomes `cx`;
  basis entries are unique after canonicalization;
- supported gate arities: `h/x/y/z` one target/no controls/no params;
  `rx/ry/rz` one target/no controls/one integer param;
  `cx` one control/one target/no params;
- all qubit indices are `< num_qubits`, unique and disjoint;
- every operation gate appears in `required_basis`;
- regenerate `operations_json` as a canonical compact array in operation order
  (the SPI must be able to parse it again);
- recompute ASAP depth: for each op, `layer = 1 + max(last[q])` over touched
  qubits, update `last[q]`, take the maximum; require declared `depth` equal;
- recompute two-qubit count as operations whose control+target count is two;
  require declared `two_qubit_gates` equal.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: all request parser cases pass, including the depth-2 positive control
and depth-3/count-0 negatives.

- [ ] **Step 5: Commit**

```bash
git add libs/taskmosaic tests/test_taskmosaic_quantum_router_dag.cpp
git commit -m "feat: parse and validate quantum circuit requests"
```

---

### Task 3: Backend catalog and router schema parsers

**Files:**
- Modify: `libs/taskmosaic/include/lsxtaskmosaic/quantum_router_dag.h`
- Modify: `libs/taskmosaic/src/quantum_json.cpp`
- Modify: `tests/test_taskmosaic_quantum_router_dag.cpp`

**Interfaces:**
- Consumes: `ConfigError`, `LoadResult` from Task 2.
- Produces: `BackendProfile`, `BackendCatalog`, `ScoreMetric`,
  `ScoreDirection`, `ScoreCriterion`, `RouterSchema`,
  `ParseBackendCatalog(std::string_view)`,
  `ParseRouterSchema(std::string_view)`. Task 4 stores these by value.

- [ ] **Step 1: Write the failing tests**

Valid catalog fixture (two non-dense profiles):

```json
{"schema_version":1,"backends":[
 {"id":"a","tags":["edge"],"supported_basis":["h","cx"],
  "max_qubits":20,"max_depth":64,"max_two_qubit_gates":128,
  "fidelity_micros":900000,"estimated_latency_us":2000,
  "dense_state_vector":false,"memory_bytes":0,"bytes_per_amplitude":0,
  "execution_config":{"target":"qpp-cpu"}},
 {"id":"b","tags":[],"supported_basis":["h","cx"],
  "max_qubits":18,"max_depth":64,"max_two_qubit_gates":128,
  "fidelity_micros":950000,"estimated_latency_us":5000,
  "dense_state_vector":false,"memory_bytes":0,"bytes_per_amplitude":0,
  "execution_config":{"target":"qpp-cpu","reported_fidelity_micros":999000}}
]}
```

Valid schema:

```json
{"schema_version":1,"tolerance_micros":0,
 "fallback_on_unavailable":true,"max_invariant_retries":1,
 "criteria":[
  {"id":"fidelity","metric":"fidelity","direction":"higher_better","weight":50,"lo":0,"hi":1000000},
  {"id":"latency","metric":"latency","direction":"lower_better","weight":30,"lo":0,"hi":10000},
  {"id":"headroom","metric":"qubit_headroom","direction":"higher_better","weight":20,"lo":0,"hi":16}
 ]}
```

Tests:

1. `quantum catalog: valid profiles parse and opaque execution config survives`
   — size 2, ids `a/b`, `execution_config_json` contains `qpp-cpu` and
   `reported_fidelity_micros`.
2. `quantum catalog: invalid profiles report paths` — cases for
   `backends[1].id` duplicate, `backends[0].fidelity_micros` out of range,
   `backends[0].bytes_per_amplitude` zero when dense, `execution_config` not
   an object.
3. `quantum schema: valid weights/ranges parse` — all three metric enum values
   and directions round-trip, tolerance and retry values equal the document.
4. `quantum schema: invalid policy reports paths` — weight sum 99,
   duplicate criterion id, `lo == hi`, `hi - lo = 1_000_000_001`, tolerance
   `1_000_000`, retries `11`, unknown metric/direction.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
```

Expected: compile/link failure for missing catalog/schema types and parsers.

- [ ] **Step 3: Implement**

Add the exact structs from Spec §6.2/§6.3 and parser declarations. In
`quantum_json.cpp`:

- preserve `execution_config` as a compact JSON object string without
  interpreting its fields;
- validate backend id uniqueness, non-negative limits, fidelity `[0,1e6]`,
  positive `bytes_per_amplitude` only when dense, and positive memory only
  when dense;
- validate schema version, weight sum exactly 100, criterion id uniqueness,
  `lo < hi`, `hi - lo <= 1_000_000_000`, tolerance `[0, 999999]`, retries
  `[0, 10]`, known metric/direction strings.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: all parser cases pass.

- [ ] **Step 5: Commit**

```bash
git add libs/taskmosaic tests/test_taskmosaic_quantum_router_dag.cpp
git commit -m "feat: parse backend catalogs and routing policies"
```

---

### Task 4: DAG factory, hard filtering, integer ranking and safe execution boundary

**Files:**
- Modify: `libs/taskmosaic/include/lsxtaskmosaic/quantum_router_dag.h`
- Create: `libs/taskmosaic/src/quantum_router_dag.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt` (add `src/quantum_router_dag.cpp`)
- Modify: `tests/test_taskmosaic_quantum_router_dag.cpp`

**Interfaces:**
- Consumes: parser types/functions from Tasks 2–3, `IQuantumExecutionBackend`
  from Task 1.
- Produces: `DagStatusCode`, `InvariantCode`, `RejectionReason`,
  `CriterionScore`, `RankedBackend`, `TraceEvent`, `NodeTiming`, `DagRunResult`,
  `DagStatusCodeName`, `InvariantCodeName`, `HybridQuantumClassicalDag::{Create,
  CreateFromFiles,Run,catalog,schema}`. Task 5 uses the same `Run` and result
  type to add verification/success.

- [ ] **Step 1: Write the failing tests with a scripted backend**

Add this test helper (declarations only in the test):

```cpp
class ScriptedBackend final : public IQuantumExecutionBackend {
public:
    std::vector<BackendExecutionResult> script;
    std::vector<std::string> seen_config;
    int calls = 0;
    BackendExecutionResult Execute(const CircuitRequest&,
                                   std::string_view config) override {
        ++calls;
        seen_config.emplace_back(config);
        if (script.empty()) return {BackendExecutionResult::Status::kUnavailable, {}, "no script"};
        auto out = std::move(script.front());
        script.erase(script.begin());
        return out;
    }
};
```

Tests:

1. `quantum router: wire names are exact` — `DagStatusCodeName` and
   `InvariantCodeName` return the spec strings including
   `kNoFeasibleBackend`, `negative_or_overflow_probability`,
   `normalization_drift`, `seed_mismatch`, `fidelity_below_sla`.
2. `quantum router: hard filters report all reasons and do not execute` —
   request uses five `h(q0)` operations, one `rx(q2, 1570796)` and five
   `cx(q0,q1)` operations (ASAP depth 10, 5 two-qubit gates), `num_qubits=70`,
   basis `h/rx/cx`, tag `edge`, min fidelity 990000, max latency 100us. One
   dense backend has max 64 qubits, depth 8, two-qubit limit 4, fidelity
   980000, latency 200us, basis `h/cx`, 32 GiB memory, 8 bytes/amplitude.
   Assert status `kNoFeasibleBackend`, backend `calls == 0`, and the rejection
   set contains exactly `max_qubits_exceeded`, `max_depth_exceeded`,
   `two_qubit_gate_limit_exceeded`, `fidelity_below_sla`,
   `latency_sla_exceeded`, `basis_unsupported`,
   `dense_state_memory_exceeded` (tags match).
3. `quantum router: dense memory saturates at 63 and 64 qubits` — two
   profiles, both fail; use 63 and 64 qubit requests and assert a
   `dense_state_memory_exceeded` reason exists and no shift-by-overflow is
   needed. Do not assert a numeric byte count for the saturated cases.
4. `quantum router: integer scores and total order match the hand computation`
   — request is the 10-qubit/depth-1 H circuit from Task 2 helpers, min
   fidelity 900000, max latency 10000, no tags. Backend A: max_qubits 20,
   fidelity 900000, latency 2000; backend B: max_qubits 18, fidelity 950000,
   latency 5000. Both non-dense. Script `kUnavailable` for both so the
   result status is `kBackendUnavailable` but ranking is present. Assert
   `ranking[0].backend_id == "a"`, total `815000`, breakdown
   `fidelity=450000, latency=240000, headroom=125000`; B total `725000`.
4. `quantum router: unavailable backend walks the ranking` — two eligible
   profiles with equal scores and ids `a`, `b`; script two `kUnavailable`
   results, assert `attempts == 2`, trace order `a` then `b`, empty
   measurement, status `kBackendUnavailable`.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
```

Expected: compile/link failure for missing DAG class and result types.

- [ ] **Step 3: Implement the DAG skeleton, router and fail-closed execution**

Implement the exact declarations from Spec §6.4/§6.5 and a private helper
structure in `quantum_router_dag.cpp`:

- `DagStatusCodeName` returns the exact enumerator text (`kNoFeasibleBackend`,
  `kUnavailable`, etc.), and `InvariantCodeName` returns the required wire
  strings `negative_or_overflow_probability`, `normalization_drift`,
  `seed_mismatch`, `fidelity_below_sla` (and `none` for `kNone`). Node timing
  and trace `node` fields use the four exact node names from Spec §1;
- `Create` parses both documents; on error returns
  `LoadResult<std::unique_ptr<...>>{false, nullopt, errors}`; on success
  constructs the DAG with the caller's backend reference;
- `CreateFromFiles` reads files and delegates, reporting `io` errors as
  `ConfigError{"file", ...}`;
- `Run(json)` parses first; `Run(struct)` validates struct fields and reparses
  `operations_json`; both record extractor timing/trace;
- router evaluates **all** hard checks for every backend before appending
  reasons, then scores and sorts eligible backends by `(total desc, id asc)`;
  empty ranking yields `kNoFeasibleBackend` and no backend call;
- score formulas are exactly Spec §6.3 with `hi-lo <= 1e9`, floor division
  for norm and half-up for contribution;
- for this task only, the execution node calls the backend and handles
  unavailable/failed statuses. A `kSuccess` response is **fail-closed**:
  status `kBackendFailed`, trace detail `invariant guard not installed`, and
  empty `measurement`. Task 5 replaces this branch with the real guard; no
  intermediate state may expose an unverified distribution.

Depth/ASAP detail is already in `CircuitRequest`; the router only consumes the
validated values.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: all filtering/scoring/unavailable cases pass; the fail-closed branch
is not exercised by these tests.

- [ ] **Step 5: Commit**

```bash
git add libs/taskmosaic tests/test_taskmosaic_quantum_router_dag.cpp
git commit -m "feat: route quantum requests with integer scoring"
```

---

### Task 5: Invariant guard, retry and verified success

**Files:**
- Modify: `libs/taskmosaic/src/quantum_router_dag.cpp`
- Modify: `tests/test_taskmosaic_quantum_router_dag.cpp`

**Interfaces:**
- Consumes: router result, `RouterSchema::tolerance_micros`,
  `max_invariant_retries`, `IQuantumExecutionBackend`.
- Produces: `DagRunResult::status == kSuccess` only when
  `measurement.has_value()` and `invariant == kNone`; exact
  `InvariantCode` on rejection.

- [ ] **Step 1: Write the failing tests**

Add a `ValidMeasurement(backend_id, seed, shots)` helper returning
`{{zero:500000, one:500000}}` with fidelity 999000 and backend time 42us.
Use a one-backend catalog whose request carries the same seed and a
999000/10000 SLA.

Tests:

1. `quantum guard: a valid measurement is the only success path` — status
   `kSuccess`, selected id `a`, `measurement.has_value()`, attempts 1,
   invariant `kNone`.
2. `quantum guard: fallback succeeds on the next backend after kUnavailable`
   — two eligible ids `a/b`, script `kUnavailable` then valid measurement;
   final status `kSuccess`, selected `b`, attempts 2.
3. `quantum guard: negative probability` and
   `quantum guard: probability above one` — assert
   `kInvariantViolation`, `kNegativeOrOverflowProbability`, empty measurement.
4. `quantum guard: normalization drift uses tolerance` — sum 999000 with
   tolerance 0 fails `kNormalizationDrift`; the same sum with
   `tolerance_micros = 1000` passes. An empty map with tolerance 999999 must
   still fail `kNormalizationDrift`.
5. `quantum guard: strict seed mismatch` — request seed 7, backend
   `applied_seed=8`, strict true fails `kSeedMismatch`; strict false passes.
6. `quantum guard: fidelity below SLA` — measured `min_fidelity_micros - 1`
   fails `kFidelityBelowSla`.
7. `quantum guard: retry then success` — schema retries 1; backend returns an
   invalid distribution then a valid one; assert `attempts == 2`, final
   success and trace contains a retry event.
8. `quantum guard: retry exhaustion never leaks a distribution` — backend
   always returns normalization drift; retries 1; assert `attempts == 2`,
   status `kInvariantViolation`, invariant `kNormalizationDrift`,
   `measurement == std::nullopt`, and only backend `a` was called.
9. `quantum guard: shape violations are backend contract failures` — mutate
   state length, empty map, shots mismatch, fidelity `1_000_001`, negative
   backend time; expect `kBackendFailed` and empty measurement.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: the new cases fail because the success branch still returns
`kBackendFailed` and no invariant codes are set.

- [ ] **Step 3: Implement the guard and retry state machine**

Replace the fail-closed success branch with the Spec §7.4 state machine:

- validate shape preconditions first (non-empty map, exact bit-string length
  `num_qubits`, `shots == request.shots`, fidelity in `[0,1e6]`,
  `backend_time_us >= 0`, empty/mismatched backend id handling);
- then check `negative_or_overflow_probability`, `normalization_drift`
  (checked sum, empty always drifts), `seed_mismatch` only when strict, and
  `fidelity_below_sla`;
- `kSuccess` is set only after all checks pass, and only here is
  `result.measurement` populated;
- retry the same candidate while `attempt <= max_invariant_retries`; record
  each violation and retry event;
- if the retry budget is exhausted, return `kInvariantViolation`, exact
  `InvariantCode`, and no measurement;
- initial `kUnavailable` walks to the next ranked candidate only when
  `fallback_on_unavailable` is true; `kFailed` never falls back;
- for this task, any non-success during a retry is terminal for that
  candidate. Task 6 adds the unavailable-during-retry fallback case.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: all guard/retry/fallback cases pass; failure results have
`measurement == std::nullopt`.

- [ ] **Step 5: Commit**

```bash
git add libs/taskmosaic/src/quantum_router_dag.cpp tests/test_taskmosaic_quantum_router_dag.cpp
git commit -m "feat: gate quantum results with invariants and retry"
```

---

### Task 6: Retry fallback and deterministic decision proof

**Files:**
- Modify: `libs/taskmosaic/include/lsxtaskmosaic/quantum_router_dag.h` (declare `DescribeDecision`)
- Modify: `libs/taskmosaic/src/quantum_router_dag.cpp`
- Modify: `tests/test_taskmosaic_quantum_router_dag.cpp`

**Interfaces:**
- Consumes: full `DagRunResult` and retry state machine from Task 5.
- Produces: `std::string DescribeDecision(const DagRunResult&)` containing
  status, selected backend, ranking/score details, rejection reasons,
  invariant and attempts, but no `micros` field.

- [ ] **Step 1: Write the failing tests**

1. `quantum decision: 100 runs have one byte-identical fingerprint` — one
   eligible backend using a small `AlwaysValidBackend` helper (not the
   consuming `ScriptedBackend` queue); call `Run` 100 times with the same
   request. Assert all `DescribeDecision(run)` strings equal
   the first, all selected ids are `a`, and no timing value appears in the
   fingerprint (the word `micros` is absent, or a well-formed timing field is
   absent by construction).
2. `quantum retry: unavailable backend after a violation falls through` —
   two eligible ids `a/b`, fallback enabled, retries 1. Script: A returns a
   normalization-violating success; A returns `kUnavailable`; B returns a
   valid measurement. Assert final `kSuccess`, selected `b`, attempts 3,
   measurement present, trace order `violation -> retry -> fallback -> guard
   pass`.
3. `quantum retry: unavailable backend without fallback stays blocked` —
   fallback false, same first two scripted results; assert
   `kBackendUnavailable`, empty measurement, attempts 2.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
```

Expected: compile/link failure for `DescribeDecision`, and the unavailable
retry case returns terminal `kBackendUnavailable` instead of trying B.

- [ ] **Step 3: Implement**

- Add `DescribeDecision` using `absl::StrCat`/integer-to-string conversions in
  a fixed order: status name, selected id, each rank/score, each rejection,
  invariant name, attempts. Do not include `micros`, trace timing, or
  backend time.
- In retry handling, distinguish `kUnavailable`: if
  `fallback_on_unavailable` is true, continue with the next ranked candidate
  (recording the event); if false, return `kBackendUnavailable` with no
  measurement. `kFailed` remains terminal.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: all cases pass, including the 100-run byte-identical fingerprint.

- [ ] **Step 5: Commit**

```bash
git add libs/taskmosaic tests/test_taskmosaic_quantum_router_dag.cpp
git commit -m "feat: prove deterministic quantum routing decisions"
```

---

### Task 7: The declarative example and its route tests

**Files:**
- Create: `examples/cudaq_hybrid_router/backends_catalog.json`
- Create: `examples/cudaq_hybrid_router/router_schema.json`
- Create: `examples/cudaq_hybrid_router/README.md`
- Modify: `tests/test_taskmosaic_quantum_router_dag.cpp`

**Interfaces:**
- Consumes: `CreateFromFiles`, `Run`, `DescribeDecision`.
- Produces: paths
  `${LSX_SOURCE_DIR}/examples/cudaq_hybrid_router/backends_catalog.json` and
  `router_schema.json`. Task 8 uses the same paths as defaults.

- [ ] **Step 1: Write the failing example tests**

Add a `GhRequest(num_qubits, required_tags, min_fidelity_micros,
max_latency_us)` helper that creates a GHZ-chain JSON: `h(q0)`, then
`cx(q[i-1], q[i])` for `i=1..n-1`, so `depth=n`, `two_qubit_gates=n-1`, basis
`h/cx`, shots 10000, seed 1234, strict seed true.

Tests:

1. `quantum example: catalog and schema validate` — load both files from
   `LSX_SOURCE_DIR`, assert four unique ids, every profile has an
   `execution_config_json` containing `target`, and all three criteria exist.
2. `quantum example: 26-qubit dense route` — `GhRequest(26, {"dense_state"},
   990000, 10000)` through a backend that returns a valid measurement for the
   selected profile; assert `selected_backend == "rtx5090_statevec"`.
3. `quantum example: 42-qubit route rejects the 32 GiB dense profile` —
   `GhRequest(42, {"tensor_network"}, 980000, 10000)`; assert selected
   `epyc_mps_768gb`; find a rejection for `rtx5090_statevec` with code
   `dense_state_memory_exceeded` and a detail containing
   `35184372088832` and `34359738368`.
4. `quantum example: 18-qubit edge route` — `GhRequest(18, {"edge"}, 990000,
   20000)`; assert selected `jetson_orin_15w_sim`.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: failure because the two JSON files do not exist.

- [ ] **Step 3: Write the example files**

Profiles (all limits/values in the JSON itself):

| id | tags | max_qubits | fidelity | latency us | dense | memory bytes | bytes/amplitude | execution target |
|---|---|---|---|---|---|---|---|---|
| `rtx5090_statevec` | `dense_state` | 42 | 995000 | 1500 | true | 34359738368 | 8 | `nvidia` |
| `epyc_mps_768gb` | `tensor_network` | 42 | 985000 | 4000 | false | 824633720832 | 0 | `tensornet-mps` |
| `jetson_orin_15w_sim` | `edge` | 24 | 990000 | 8000 | true | 17179869184 | 8 | `qpp-cpu` |
| `qpp_cpu_sim` | `dense_state`,`cpu` | 20 | 999000 | 5000 | true | 1073741824 | 8 | `qpp-cpu` |

All support basis `["h","x","y","z","rx","ry","rz","cx"]`, max depth
64, max two-qubit gates 128. `execution_config` contains `target`, and for
`qpp_cpu_sim` also `reported_fidelity_micros: 999000`.

`router_schema.json` has criteria fidelity 50 (`[0,1000000]`), latency 30
(`[0,20000]`, lower better), headroom 20 (`[0,32]`), tolerance 0, fallback
true, one invariant retry.

README states: values are illustrative; default build has no CUDA-Q runtime;
demo uses replay; real adapter requires `LOGESTIX_ENABLE_CUDAQ=ON` and
`CUDAQ_DIR`; expected routes and the 42-qubit memory rejection.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag -j 160
ctest --test-dir build/linux-debug -R '^test_taskmosaic_quantum_router_dag$' --output-on-failure
```

Expected: all example tests pass and the RTX 32 GiB rejection is present.

- [ ] **Step 5: Commit**

```bash
git add examples/cudaq_hybrid_router tests/test_taskmosaic_quantum_router_dag.cpp
git commit -m "feat: add quantum router profiles and policy"
```

---

### Task 8: Replay demo executable and `--check`

**Files:**
- Create: `examples/cudaq_hybrid_router/main.cpp`
- Modify: `apps/taskmosaic/CMakeLists.txt`
- Modify: `apps/taskmosaic/tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `HybridQuantumClassicalDag`, `CreateFromFiles`, `Run`,
  `DescribeDecision`, `DagStatusCodeName`, `InvariantCodeName`.
- Produces: executable `taskmosaic_quantum_demo`, CTest check
  `taskmosaic_quantum_demo_check`.

- [ ] **Step 1: Write the failing check**

In `apps/taskmosaic/CMakeLists.txt`, add a target referencing
`examples/cudaq_hybrid_router/main.cpp`:

```cmake
add_executable(taskmosaic_quantum_demo
    "${CMAKE_SOURCE_DIR}/examples/cudaq_hybrid_router/main.cpp")
target_link_libraries(taskmosaic_quantum_demo PRIVATE lsxtaskmosaic)
target_compile_definitions(taskmosaic_quantum_demo PRIVATE
    "LSX_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\"")
install(TARGETS taskmosaic_quantum_demo RUNTIME DESTINATION bin)
```

In `apps/taskmosaic/tests/CMakeLists.txt`:

```cmake
add_test(NAME taskmosaic_quantum_demo_check
    COMMAND taskmosaic_quantum_demo --check)
set_tests_properties(taskmosaic_quantum_demo_check PROPERTIES
    LABELS fast TIMEOUT 60)
```

Run:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target taskmosaic_quantum_demo -j 160
```

Expected: RED because `main.cpp` does not exist (or the target is unknown if
the CMake edit is applied first).

- [ ] **Step 2: Implement `main.cpp`**

Implement:

- CLI: `--catalog <path>`, `--schema <path>`, `--check`,
  `--inject-invariant-violation <negative_or_overflow_probability|normalization_drift|seed_mismatch|fidelity_below_sla>`;
  defaults point at `${LSX_SOURCE_DIR}/examples/cudaq_hybrid_router/*.json`;
- `ReplayBackend final : IQuantumExecutionBackend` in an anonymous namespace:
  - returns `zero...0` and `one...1` with 500000 each, request shots/seed,
    fidelity 999000, backend time `100 + num_qubits`;
  - injection `negative_or_overflow_probability` uses `{1000001, -1}`,
    `normalization_drift` uses `{400000,400000}`,
    `seed_mismatch` adds 1 to applied seed,
    `fidelity_below_sla` subtracts 1 from request min fidelity;
  - every string is clearly labelled in output as replay, not simulation;
- run the three scenarios (26/dense_state, 42/tensor_network, 18/edge) and
  print selected backend, all rejection codes/details, ranking/breakdown,
  node timings and invariant verdict using iostream (allowed only because
  this source is under `examples/`, not `libs/`/`apps/`);
- `--check` loads both files using a no-op/valid replay backend, prints
  `valid`, and exits 0; malformed files exit 2;
- injection applies to all scenarios and exits 0 only if the observed
  invariant code equals the requested one; otherwise exits 2;
- normal execution exits 0 only if all three routes match the expected ids.

- [ ] **Step 3: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target taskmosaic_quantum_demo -j 160
ctest --test-dir build/linux-debug -R '^taskmosaic_quantum_demo_check$' --output-on-failure
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo \
  --inject-invariant-violation normalization_drift
```

Expected: check exits 0; normal run prints the three expected backend ids;
injected run prints retry events, `kInvariantViolation`,
`normalization_drift` and an empty/blocked measurement while exiting 0.

- [ ] **Step 4: Commit**

```bash
git add examples/cudaq_hybrid_router/main.cpp apps/taskmosaic/CMakeLists.txt apps/taskmosaic/tests/CMakeLists.txt
git commit -m "feat: add the quantum router replay demo"
```

---

### Task 9: Optional adapter CMake boundary, honest SKIP and narrowed guard

**Files:**
- Modify: `CMakeLists.txt` (top-level `LOGESTIX_ENABLE_CUDAQ` option)
- Modify: `libs/CMakeLists.txt` (add `lsxcudaq` subdirectory)
- Create: `libs/lsxcudaq/CMakeLists.txt`
- Modify: `tests/CMakeLists.txt` (register `test_lsxcudaq_backend`)
- Create: `tests/test_lsxcudaq_backend.cpp`
- Modify: `tools/gen_model_manifest.py` (claim `test_lsxcudaq_backend`)
- Modify: `tests/test_infrastructure_guard.cpp`

**Interfaces:**
- Consumes: `lsxtaskmosaic` and the pinned-source scanner.
- Produces: `LOGESTIX_ENABLE_CUDAQ` (default OFF), an always-registered
  `test_lsxcudaq_backend` that SKIPs in the default configuration, and an
  infrastructure guard that permits SDK markers only under `libs/lsxcudaq/`.

- [ ] **Step 1: Add the CMake/test scaffolding (RED for the old guard)**

Top-level option:

```cmake
option(LOGESTIX_ENABLE_CUDAQ
       "Build the optional taskmosaic execution adapter against a CUDA-Q install" OFF)
```

`libs/CMakeLists.txt` adds `add_subdirectory(lsxcudaq)` after `taskmosaic`.

`libs/lsxcudaq/CMakeLists.txt` contains the full eventual shape, but the
source file is added in Task 10:

```cmake
if(NOT LOGESTIX_ENABLE_CUDAQ)
    return()
endif()
set(CUDAQ_DIR "" CACHE PATH "CUDA-Q package directory or install prefix")
set(CUDAQ_ENABLE_LANGUAGE OFF CACHE BOOL "" FORCE)
# Link the CPU runtime by default; a caller may override this cache entry.
set(CUDAQ_TARGET "qpp-cpu" CACHE STRING "CUDA-Q runtime target")
find_package(CUDAQ CONFIG REQUIRED)
add_library(lsxcudaq STATIC src/cudaq_execution_backend.cpp)
target_include_directories(lsxcudaq
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    SYSTEM PRIVATE ${CUDAQ_INCLUDE_DIR})
target_link_libraries(lsxcudaq
    PUBLIC lsxtaskmosaic
    PRIVATE cudaq::cudaq cudaq::cudaq-builder)
```

The literal `cudaq::` markers in this new file are the RED input for the old
`test_infrastructure_guard` case.

`tests/test_lsxcudaq_backend.cpp`:

```cpp
#include <catch2/catch_test_macros.hpp>
#ifndef LSX_HAS_CUDAQ
TEST_CASE("cudaq backend: runtime is optional", "[taskmosaic][cudaq]") {
    SKIP("CUDA-Q adapter disabled: configure with LOGESTIX_ENABLE_CUDAQ=ON and CUDAQ_DIR");
}
#else
// Real cases are added in Task 10.
#endif
```

`tests/CMakeLists.txt` (variable names deliberately lowercase so they do not
create a `CUDAQ_` marker in a CMake file outside the adapter):

```cmake
set(lsx_adapter_test_link lsxtaskmosaic)
set(lsx_adapter_test_define)
if(LOGESTIX_ENABLE_CUDAQ)
    set(lsx_adapter_test_link lsxcudaq)
    set(lsx_adapter_test_define LSX_HAS_CUDAQ=1)
endif()
lsx_add_test(NAME test_lsxcudaq_backend
    LINK ${lsx_adapter_test_link}
    DEFINE "LSX_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\"" ${lsx_adapter_test_define}
    LABEL inference SKIP TIMEOUT 120)
set_tests_properties(test_lsxcudaq_backend PROPERTIES RESOURCE_LOCK gpu)
```

Add `"test_lsxcudaq_backend"` to `_NON_MODEL_TESTS`.

- [ ] **Step 2: Run to verify RED**

Run:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_infrastructure_guard test_lsxcudaq_backend -j 160
./build/linux-debug/tests/test_infrastructure_guard "*CUDA-Q*"
```

Expected: the old "CUDA-Q stays out of the CMake graph" case fails on
`libs/lsxcudaq/CMakeLists.txt`. Then run:

```bash
ctest --test-dir build/linux-debug -R '^test_lsxcudaq_backend$' --output-on-failure
```

Expected: a yellow SKIP with the documented message (not a pass).

- [ ] **Step 3: Narrow the guard to the adapter directory**

Add to the anonymous namespace:

```cpp
bool CudaQuantumCmakePathAllowed(const std::string& relative_path) {
    return relative_path.rfind("libs/lsxcudaq/", 0) == 0;
}
```

Change the real scan to skip exactly that relative prefix. Rename the case to
`infra guard: CUDA-Q CMake integration is confined to the adapter` and add a
unit case:

```cpp
TEST_CASE("infra guard: CUDA-Q CMake allowlist", "[guard][infra]") {
    CHECK(CudaQuantumCmakePathAllowed("libs/lsxcudaq/CMakeLists.txt"));
    CHECK_FALSE(CudaQuantumCmakePathAllowed("libs/taskmosaic/CMakeLists.txt"));
    CHECK_FALSE(CudaQuantumCmakePathAllowed("apps/taskmosaic/CMakeLists.txt"));
    CHECK_FALSE(CudaQuantumCmakePathAllowed("tests/CMakeLists.txt"));
}
```

Keep the exact gitlink/tag checks unchanged.

- [ ] **Step 4: Run to verify GREEN**

Run:

```bash
cmake --build --preset linux-debug --target test_infrastructure_guard test_lsxcudaq_backend test_manifest_sync -j 160
./build/linux-debug/tests/test_infrastructure_guard "*CUDA-Q*"
ctest --test-dir build/linux-debug -R '^(test_lsxcudaq_backend|test_manifest_sync)$' --output-on-failure
```

Expected: guard cases pass, manifest sync passes, adapter test SKIPs.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt libs/CMakeLists.txt libs/lsxcudaq tests/CMakeLists.txt tests/test_lsxcudaq_backend.cpp tests/test_infrastructure_guard.cpp tools/gen_model_manifest.py
git commit -m "build: gate the optional cudaq adapter boundary"
```

---

### Task 10: `CudaQExecutionBackend` implementation and conditional parity tests

**Files:**
- Create: `libs/lsxcudaq/include/lsxcudaq/cudaq_execution_backend.h`
- Create: `libs/lsxcudaq/src/cudaq_execution_backend.cpp`
- Modify: `tests/test_lsxcudaq_backend.cpp`

**Interfaces:**
- Consumes: `IQuantumExecutionBackend`, `CircuitRequest`,
  `ParseCircuitOperations`, `QuantumMeasurementResult`.
- Produces:
  - `class CudaQExecutionBackend final : public IQuantumExecutionBackend`;
  - `std::map<std::string, std::int64_t> CountsToProbabilityMicros(
      const std::map<std::string, std::uint64_t>& counts, std::uint64_t shots);`
  - the SDK-only Bell/GHZ cases and the deterministic largest-remainder case.

**TDD boundary under approach B:** the real test code below is authored before
the implementation, but this host has no CUDA-Q, so the SDK branch cannot be
compiled or executed here. Do not claim a RED/GREEN result for this branch.
The default-configuration RED/GREEN (Task 9) is real; the enabled build is an
operator-supplied gate and must be reported as unrun.

- [ ] **Step 1: Write the SDK-branch tests first**

Replace the `#else` body of `tests/test_lsxcudaq_backend.cpp` with cases:

1. `cudaq backend: Bell parity is fixed-seed reproducible`:
   - build the DAG from the example files with a `CudaQExecutionBackend`;
   - request `GhRequest`-equivalent Bell JSON (H q0, CX q0→q1; depth 2,
     two-qubit 1), required tags `{"cpu"}` so `qpp_cpu_sim` is selected;
   - run 3 times with seed 1234, shots 10000;
   - each result is `kSuccess`, backend `qpp_cpu_sim`, only states `00`/`11`,
     probabilities sum to `1e6`, both nonzero, all three maps identical;
   - assert the guard saw `fidelity_micros >= 990000`.
2. `cudaq backend: GHZ parity is fixed-seed reproducible` — H q0, CX 0→1,
   CX 1→2, depth 3, two-qubit 2; only `000`/`111`, sum `1e6`, three maps
   identical.
3. `cudaq backend: largest remainder is deterministic at 3 shots` — call
   `CountsToProbabilityMicros({{"00",1},{"11",2}}, 3)`; expect
   `00=333333`, `11=666667`, sum `1e6`. Repeat with different insertion order
   and assert the same map.
4. `cudaq backend: bad count totals fail closed` — shots 0, sum mismatch,
   and an empty count map throw `std::invalid_argument` (or the chosen error
   contract) and never produce a distribution.

Use `CreateFromFiles` + `Run` for cases 1–2 so the assertion covers the
DAG/guard path, not only `cudaq::sample`.

- [ ] **Step 2: Default-configuration verification (the only local RED/GREEN)**

Run:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_lsxcudaq_backend -j 160
ctest --test-dir build/linux-debug -R '^test_lsxcudaq_backend$' --output-on-failure
```

Expected: it still builds and SKIPs because `LSX_HAS_CUDAQ` is undefined.
Inspect the test source to confirm the real cases are inside the `#else`
branch and were authored before the implementation.

If a CUDA-Q install becomes available, the real RED/GREEN commands are:

```bash
cmake --preset linux-debug -DLOGESTIX_ENABLE_CUDAQ=ON \
  -DCUDAQ_DIR=/path/to/cudaq/lib/cmake/cudaq
cmake --build --preset linux-debug --target test_lsxcudaq_backend -j 160
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
ctest --test-dir build/linux-debug -R '^test_lsxcudaq_backend$' -V
```

Do not run these while another GPU job is active. On this host they remain
unrun.

- [ ] **Step 3: Implement the adapter**

Header `cudaq_execution_backend.h`:

```cpp
#pragma once
#include <lsxtaskmosaic/quantum_types.h>
#include <cstdint>
#include <map>
#include <string>

namespace lsxcudaq {
std::map<std::string, std::int64_t> CountsToProbabilityMicros(
    const std::map<std::string, std::uint64_t>& counts,
    std::uint64_t shots);

class CudaQExecutionBackend final
    : public taskmosaic::quantum::IQuantumExecutionBackend {
public:
    taskmosaic::quantum::BackendExecutionResult Execute(
        const taskmosaic::quantum::CircuitRequest& request,
        std::string_view backend_config_json) override;
};
}  // namespace lsxcudaq
```

Source includes `<cudaq.h>` and `<cudaq/host_config.h>` only here, plus
simdjson for the opaque execution config.

`CountsToProbabilityMicros`:

- validates `shots > 0`, non-empty counts and `sum(counts) == shots`;
- computes `base = count * 1_000_000 / shots` and remainder;
- distributes missing micros by `(remainder desc, state asc)` exactly once per
  missing unit; result sums to `1_000_000`;
- throws `std::invalid_argument` on invalid input; no floats.

`Execute`:

1. parse `execution_config_json`: required string `target`, optional
   `reported_fidelity_micros` (default `1_000_000`, range `[0,1e6]`);
   malformed config returns `kFailed` with error data;
2. parse `request.operations_json` with `ParseCircuitOperations`; any failure
   returns `kFailed`;
3. select the runtime target with `cudaq::detail::TargetSetter`. Target
   construction failure returns `kUnavailable`; subsequent SDK exceptions
   return `kFailed`;
4. call `cudaq::set_random_seed(request.seed)`;
5. build a dynamic kernel:
   `qalloc(num_qubits)`, `h/x/y/z`, `rx/ry/rz` with
   `static_cast<double>(params_micros[0]) / 1e6`,
   `x<cudaq::ctrl>(control,target)` for `cx`, then `mz`;
6. call `cudaq::sample(request.shots, kernel)`, measure elapsed microseconds;
7. convert `counts.to_map()` to a sorted `std::map<std::string,
   std::uint64_t>`, require total shots, call `CountsToProbabilityMicros`,
   set shots/applied seed/fidelity/backend time. Leave `backend_id` empty so
   the DAG stamps the selected id;
8. catch `std::exception` and return `kFailed` with `what()` as data. No
   logging and no stdout/stderr.

- [ ] **Step 4: Default-configuration regression check**

Run:

```bash
cmake --build --preset linux-debug --target test_taskmosaic_quantum_router_dag test_lsxcudaq_backend -j 160
ctest --test-dir build/linux-debug -R '^(test_taskmosaic_quantum_router_dag|test_lsxcudaq_backend)$' --output-on-failure
```

Expected: core passes; adapter target still SKIPs in the default build. No
claim is made about compiling the SDK branch.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcudaq tests/test_lsxcudaq_backend.cpp
git commit -m "feat: implement the optional cudaq execution adapter"
```

---

### Task 11: Documentation, open-task record and final verification

**Files:**
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `DEPENDENCIES.md`
- Modify: `THIRD_PARTY_NOTICES`
- Modify: `CHANGELOG.md`
- Create: `docs/open-tasks/live/taskmosaic-quantum-router.md`
- Modify: `docs/OPEN_TASKS.md` (one live-index row)
- Track: `docs/superpowers/specs/2026-12-10-taskmosaic-quantum-router-dag-design.md`
- Track: `docs/superpowers/plans/2026-12-10-taskmosaic-quantum-router-dag.md`

**Interfaces:**
- Consumes: final behavior and the exact commands from Tasks 1–10.
- Produces: documentation that does not claim an unbuilt CUDA-Q runtime and
  records the remaining adapter-verification gap.

- [ ] **Step 1: Update the registries and notices**

Required wording:

- `README.md`/`AGENTS.md` dependency row: CUDA-Q 0.17.0 is pinned
  source-only and unbuilt by default; the optional adapter lives in
  `libs/lsxcudaq` and is never part of `lsxtaskmosaic`.
- `DEPENDENCIES.md` CUDA-Q section: integration is the optional adapter
  behind `LOGESTIX_ENABLE_CUDAQ` + `CUDAQ_DIR`; default CMake does not build
  it; guard now checks confinement rather than absence;
- `THIRD_PARTY_NOTICES`: keep the Apache-2.0/provenance text, change only the
  "not built or linked" wording to "not built by default; an explicitly
  enabled adapter may link it";
- `CHANGELOG.md` Added section: deterministic 4-node router, integer scoring
  and invariant gate, example, replay demo, optional adapter (unverified on
  this host);
- `docs/open-tasks/live/taskmosaic-quantum-router.md`: status **open** —
  `LOGESTIX_ENABLE_CUDAQ=ON` compile and real Bell/GHZ execution are blocked
  by the absence of a CUDA-Q install/LLVM 22.1 runtime; the default test is
  SKIP, not a pass. Link the design and exact enable command.
- `docs/OPEN_TASKS.md`: add one row pointing at that file. Do not mark any
  other open item as changed.

- [ ] **Step 2: Run the complete default verification**

Run from a checked-in state after the previous task commits:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
cmake --preset linux-debug
cmake --build --preset linux-debug -j 160
ctest --preset linux-debug -j 24 --output-on-failure
```

Expected: no competing GPU process at start; build succeeds; every fast test
passes. The new core test and `taskmosaic_quantum_demo_check` are in this
sweep; `test_lsxcudaq_backend` is `inference`, not `fast`.

Then:

```bash
ctest --test-dir build/linux-debug \
  -R 'test_manifest_sync|test_ctest_labels_guard|test_logging_guard|test_absl_format_guard|test_absl_container_guard|test_infrastructure_guard|test_model_suite_guard' \
  --output-on-failure
ctest --test-dir build/linux-debug -R '^test_lsxcudaq_backend$' --output-on-failure
```

Expected: all guards pass; adapter test SKIP (exit code 4 mapped to skipped by
CTest), explicitly recorded as unrun.

Then:

```bash
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo \
  --inject-invariant-violation normalization_drift
```

Expected: normal run routes 26→`rtx5090_statevec`, 42→`epyc_mps_768gb`,
18→`jetson_orin_15w_sim`; the 42 trace contains
`dense_state_memory_exceeded`; injected run prints the retry and
`kInvariantViolation/normalization_drift`, with no distribution emitted.

- [ ] **Step 3: Diff hygiene and commit**

Run:

```bash
git diff --check
git status --short
git add README.md AGENTS.md DEPENDENCIES.md THIRD_PARTY_NOTICES CHANGELOG.md \
  docs/open-tasks/live/taskmosaic-quantum-router.md docs/OPEN_TASKS.md \
  docs/superpowers/specs/2026-12-10-taskmosaic-quantum-router-dag-design.md \
  docs/superpowers/plans/2026-12-10-taskmosaic-quantum-router-dag.md
git commit -m "docs: record the quantum router and optional adapter boundary"
git status --short --branch
git log -1 --oneline
```

Expected: `git diff --check` clean; after the commit the working tree is clean
and the branch is still `feat/taskmosaic-quantum-router-dag`.

---

## Self-Review

1. **Spec coverage:** every section maps to a task — types/neutrality (1),
   request/operations (2), catalog/schema (3), hard routing + safe execution
   (4), invariants/retry/success (5), fallback + deterministic proof (6),
   example files/routes (7), demo (8), optional CMake boundary + SKIP + guard
   (9), adapter/Bell/GHZ (10), docs and full verification (11).
2. **Step scan:** each task has failing tests, an explicit RED command, one
   implementation responsibility, a GREEN command and a commit. No task says
   "add validation" without naming the exact paths/values.
3. **Type consistency:** `CircuitRequest`, `QuantumMeasurementResult`,
   `BackendExecutionResult`, `IQuantumExecutionBackend`, `ConfigError`,
   `LoadResult`, `BackendCatalog`, `RouterSchema`, `DagRunResult`,
   `HybridQuantumClassicalDag` and `DescribeDecision` have one spelling and
   namespace throughout.
4. **Review Focus:** all five risk cases are assigned to concrete tests
   (Tasks 4, 10, 5, 2, 6 respectively).
5. **Known limit:** Task 10's SDK branch cannot be compiled or run under
   approach B. The plan says so explicitly, keeps the default test as SKIP,
   and Task 11 records the open item instead of claiming parity.