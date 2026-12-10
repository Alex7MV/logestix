# TaskMosaic quantum router — open items

## Q1. The optional CUDA-Q adapter has not been compiled or executed against a real runtime

**Status: open.** Approach B was approved on 2026-12-10: implement the
`lsxcudaq` adapter and its tests, but do not build CUDA-Q in this phase.

**Evidence.** `third_party/cuda-quantum` is pinned source-only at `0.17.0`
(`1750574c92c613ff76c52fdbaa9289d864a3d640`). This host has no `nvq++`, no
installed `libcudaq`/CMake package and no LLVM/MLIR 22.1 package; the pinned
submodule's nested `llvm`, `qpp` and other submodules are not initialized.
Therefore `LOGESTIX_ENABLE_CUDAQ=ON` cannot configure here, and
`test_lsxcudaq_backend` reports **Skipped** in the default build.

The adapter and its SDK-branch tests exist. The SDK branch was syntax- and
conversion-smoke-tested against stub headers outside the repository
(`/tmp/opencode/cudaq_stubs/smoke`: `CountsToProbabilityMicros` and its error
paths), which is not a CUDA-Q parity run. The exact unrun gate is:

```bash
cmake --preset linux-debug \
  -DLOGESTIX_ENABLE_CUDAQ=ON \
  -DCUDAQ_DIR=/path/to/cudaq/lib/cmake/cudaq
cmake --build --preset linux-debug --target test_lsxcudaq_backend -j 160
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
ctest --test-dir build/linux-debug -R '^test_lsxcudaq_backend$' -V
```

Expected when a runtime is supplied: Bell (2q) and GHZ (3q) each run three
times with seed 1234 and 10000 shots through
`HybridQuantumClassicalDag::Run`; the selected backend is `qpp_cpu_sim`; only
the two expected states appear, probabilities sum to `1_000_000`, and the
three runs are bit-identical.

Design: [`../superpowers/specs/2026-12-10-taskmosaic-quantum-router-dag-design.md`](../superpowers/specs/2026-12-10-taskmosaic-quantum-router-dag-design.md).
Plan: [`../superpowers/plans/2026-12-10-taskmosaic-quantum-router-dag.md`](../superpowers/plans/2026-12-10-taskmosaic-quantum-router-dag.md).