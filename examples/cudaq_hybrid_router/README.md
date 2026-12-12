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
installation, and its tests stay SKIP until then. Installing that runtime and
running the real Bell/GHZ parity gate is
[`docs/CUDAQ_INTEGRATION.md`](../../docs/CUDAQ_INTEGRATION.md).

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

The full guide — install without root, the libc++/libstdc++ boundary, build,
parity gate and troubleshooting — is **[`docs/CUDAQ_INTEGRATION.md`](../../docs/CUDAQ_INTEGRATION.md)**.
Short form:

```bash
export CUDA_QUANTUM_PATH="$HOME/.local/opt/cudaq-0.17.0"
source "$CUDA_QUANTUM_PATH/set_env.sh"
cmake --preset linux-release-sm86 -B build/linux-release-sm86-cudaq \
  -DLOGESTIX_ENABLE_CUDAQ=ON \
  -DCUDAQ_DIR="$CUDA_QUANTUM_PATH/lib/cmake/cudaq"
cmake --build build/linux-release-sm86-cudaq -j 12 --target test_lsxcudaq_backend
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
ctest --test-dir build/linux-release-sm86-cudaq -R '^test_lsxcudaq_backend$' -V
```

The adapter selects the runtime target from each profile's
`execution_config.target`, sets the seed, builds the circuit with CUDA-Q's
dynamic `kernel_builder` and converts counts to integer micro-probabilities.
CUDA-Q sampling does not report physical fidelity; `reported_fidelity_micros`
is a backend-reported configuration value, not an independent measurement.

With the **prebuilt binary SDK** installed (not the pip wheel, which is a Python
frontend only), the gate is no longer a SKIP: Bell 2q and GHZ 3q pass on both
the `qpp_cpu_sim` and the `rtx5090_statevec` (`target: nvidia`) profile — 11
cases, 397 assertions, verified on an RTX 3090 on 2026-12-12.