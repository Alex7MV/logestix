# CUDA-Q hybrid router example

This directory is the declarative instantiation of
`taskmosaic::quantum::HybridQuantumClassicalDag`.

## What is real here

- `backends_catalog.json` describes four execution profiles: an RTX 5090
  state-vector target, an EPYC MPS target, an edge Jetson Orin simulator and
  a CPU simulator. These names are data; the library contains no
  vendor/device vocabulary.
- `router_schema.json` is the integer-only scoring policy: fidelity 50,
  latency 30 and qubit headroom 20, with zero normalization tolerance, one
  invariant retry and fallback on an unavailable backend.
- The three example routes are checked by
  `tests/test_taskmosaic_quantum_router_dag.cpp`:
  - 26 qubits with tag `dense_state` -> `rtx5090_statevec`;
  - 42 qubits with tag `tensor_network` -> `epyc_mps_768gb`, while the
    32 GiB dense profile is rejected because a dense 42-qubit state needs
    `35,184,372,088,832` bytes at 8 bytes/amplitude;
  - 18 qubits with tag `edge` -> `jetson_orin_15w_sim`.

## What is not real

The default build does not build or link CUDA-Q. The demo uses a **replay
backend** that emits a valid two-state distribution; it is not a quantum
simulator and the 26/42/18-qubit circuits are not executed. The optional
`lsxcudaq` adapter is the only place the SDK can be linked. It is built only
when `LOGESTIX_ENABLE_CUDAQ=ON` and `CUDAQ_DIR` point at a real CUDA-Q
installation, and its tests stay SKIP until then.

## Commands

From the repository root:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target taskmosaic_quantum_demo -j 160

build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo \
  --inject-invariant-violation normalization_drift
build/linux-debug/apps/taskmosaic/taskmosaic_quantum_demo --check
```

The first command prints the selected backend, the integer ranking, every
rejection and per-node microsecond timings. The injection command shows the
normalization violation, a retry and the blocked output: the distribution is
never returned. `--check` validates only the two JSON documents.

## Optional CUDA-Q adapter

```bash
cmake --preset linux-debug \
  -DLOGESTIX_ENABLE_CUDAQ=ON \
  -DCUDAQ_DIR=/path/to/cudaq/lib/cmake/cudaq
cmake --build --preset linux-debug --target test_lsxcudaq_backend -j 160
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
ctest --test-dir build/linux-debug -R '^test_lsxcudaq_backend$' -V
```

The adapter selects the runtime target from each profile's
`execution_config.target`, sets the seed, builds the circuit with CUDA-Q's
dynamic `kernel_builder` and converts counts to integer micro-probabilities.
CUDA-Q sampling does not report physical fidelity; `reported_fidelity_micros`
is a backend-reported configuration value, not an independent measurement.