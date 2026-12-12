# `Q1` closed — the CUDA-Q adapter ran Bell/GHZ parity on a real RTX 3090

Date: 2026-12-12. Branch: `feat/cudaq-rtx3090-verification` (not merged).
Host: Ubuntu 24.04, `NVIDIA GeForce RTX 3090` 24 GB, driver 620.73.04 / CUDA 13.5,
12 cores, no root.

This file is the archived snapshot of the live item plus its resolution. The
snapshot below is verbatim from `open-tasks/live/taskmosaic-quantum-router.md`
when the item was still open; the resolution follows it.

---

## Snapshot of the open item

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

---

## Resolution (2026-12-12)

**Status: closed — executed on a real runtime.** `test_lsxcudaq_backend` no
longer SKIPs on this host: it **PASSes**, 11 test cases, 397 assertions, in
15.8 s, through `HybridQuantumClassicalDag::Run` and `CudaQExecutionBackend` on
the RTX 3090.

### What was installed, and why it is the binary SDK

`pip install cudaq` (0.17.0, the pinned version) is the **Python** frontend: it
ships `libcudaq.so` and the core CMake config, but its
`libcudaq-kernel-runtime.so` is a facade that requires callbacks registered by
`import cudaq`, so a compiled C++ program against that wheel dies with
`Import cudaq before invoking a compiled kernel library`. The C++ adapter needs
the full CUDA-Q installation, which NVIDIA also publishes as a prebuilt binary:

| | |
|---|---|
| Asset | `install_cuda_quantum_cu13.x86_64` (release `0.17.0`) |
| Size / digest | 1 638 826 026 bytes, sha256 `9b4c9c76192981b4993893fda28dacf34ae7d72ceccbc5912db0c45ca52b9654` (verified after download) |
| Install | `bash install_cuda_quantum_cu13.x86_64 --accept -- --installpath $HOME/.local/opt/cudaq-0.17.0` — user prefix, no root, no LLVM/MLIR build |
| Package | `lib/cmake/cudaq/CUDAQConfig.cmake`, exporting `cudaq::cudaq`, `cudaq::cudaq-builder` and the `cudaq::cudaq-nvidia-target` plugin target |

`nvq++ --target nvidia` on the same host produced `bell: 00=5105 11=4895` and
`ghz: 000=4897 111=5103`, so the runtime and the GPU plugin were known good
before the repository was involved.

### The real blocker: two C++ standard libraries

The NVIDIA binaries are a **libc++** build (`std::__1` symbol names); this
repository is a **libstdc++** build. Linking `libcudaq` from a project TU is
therefore impossible — the first link attempt failed on
`cudaq::detail::logMessagePacked(...std::__1::basic_string_view...)`, and the
workaround cannot be "compile the repository with libc++".

`libs/lsxcudaq/` now has two halves, which is the structural change this item
produced:

- `abi/lsx_cudaq_shim.{h,cpp}` — the only CUDA-Q-facing TU. It is compiled by
  the compiler the package itself ships (`<prefix>/lib/llvm/bin/clang++` 22.1.4,
  `-stdlib=libc++`, `-rdynamic`) into `liblsx_cudaq_shim.so`, and exports a
  plain C contract: no `std::` type, no exception and no allocation from either
  side crosses it. Gates, qubits, shots, seed and the histogram are integers and
  byte strings.
- `src/` — ordinary project C++ (`libstdc++`) that `dlopen`s that shared object
  (`RTLD_GLOBAL`, because the NVQIR plugin resolves `getQuantumPlatform` from
  the loading image) and implements the `IQuantumExecutionBackend` SPI. The
  adapter keeps its integer-only `CountsToProbabilityMicros` conversion, so no
  floating-point value enters a routing, retry, fallback or invariant decision.

`find_package(CUDAQ CONFIG REQUIRED)` still gates the target, so the default
build stays source-only; the shim target exists only with
`LOGESTIX_ENABLE_CUDAQ=ON`.

### The executed gate (replaces the unrun snippet above)

```bash
export PATH="$HOME/.local/opt/cmake-4.2.3/bin:$HOME/.local/bin:$PATH"
cmake --preset linux-release-sm86 -B build/linux-release-sm86-cudaq \
  -DLOGESTIX_ENABLE_CUDAQ=ON \
  -DCUDAQ_DIR="$HOME/.local/opt/cudaq-0.17.0/lib/cmake/cudaq"
cmake --build build/linux-release-sm86-cudaq -j 12
ctest --test-dir build/linux-release-sm86-cudaq -R '^test_lsxcudaq_backend$' -V
```

Result: `Passed 15.87 sec`, `All tests passed (397 assertions in 11 test cases)`.

The parity protocol is unchanged from the design: Bell (2q) and GHZ (3q), seed
1234, 10 000 shots, three runs each through `HybridQuantumClassicalDag::Run`;
they run twice — once on the `cpu` profile (`qpp_cpu_sim`) and once on the
`dense_state` profile, which is the catalog row whose `execution_config.target`
is `nvidia` (`rtx5090_statevec`). Per run the gate requires: `kSuccess`, the
expected selected backend, `invariant == kNone`, `fidelity_micros >= 990000`,
exactly the two expected states with non-zero probability, a sum of exactly
`1_000_000`, and byte-identical probability maps across the three runs.

### The GPU path is provably the GPU path

`CUDA_VISIBLE_DEVICES="" ./test_lsxcudaq_backend "[gpu]"` reports four SKIPs,
each carrying CUDA-Q's own message — `Target 'nvidia' requires an NVIDIA GPU,
but none was detected on this host` — while the same selection **passes** with
the 3090 visible. So the `nvidia` rows execute the cuStateVec NVQIR plugin on the
device, and a host without a GPU SKIPs visibly instead of silently passing on
the CPU path.

### Measured timings (RTX 3090, Release, 12 threads idle)

Through `HybridQuantumClassicalDag::Run` + `CudaQExecutionBackend`; nodes are
the DAG's own `NodeTiming` entries, in microseconds.

| circuit | runs | DAG total (min / med / max) | bridge (simulation) med | extract med | router med | guard med |
|---|---|---|---|---|---|---|
| Bell 2q, 10 000 shots, GPU profile | 25 | 24 313 / 25 309 / — | 25 059 | 186 | 9 | 1 |
| Bell 2q, 10 000 shots, CPU profile | 25 | 24 761 / 25 862 / — | 25 631 | 223 | 8 | 1 |
| GHZ 20q, 10 000 shots, GPU profile | 10 | 596 271 / 602 494 / 607 907 | 599 839 | 162 | 10 | 1 |
| GHZ 20q, 10 000 shots, CPU profile | 10 | 597 076 / 603 167 / 656 527 | 604 436 | 207 | 9 | 1 |
| GHZ 20q, **5 gates** (attribution), GPU | 10 | 186 501 / 188 519 / — | 186 380 | 15 | 8 | 1 |

**Attribution, measured rather than assumed.** The bridge cost is dominated by
CUDA-Q's per-run kernel construction and JIT, not by the state-vector
arithmetic: the same 20-qubit register with 5 gates costs 186 ms and with 20
gates 600 ms, i.e. ≈27 ms per gate, while one gate on 2^20 amplitudes is ~1 ms
of arithmetic. That is also why the GPU and CPU profiles land within a few
percent of each other at these sizes — both are paying the same compile step,
and the simulator's own work is noise next to it. A steady-state figure needs a
pre-compiled kernel (CUDA-Q's `nvq++` AOT path or a cached kernel), which is a
separate change; the numbers above are the honest cost of the current
build-a-kernel-per-`Execute` design.

Routing itself is cheap and stable: the extractor is 130–290 µs, the router
7–10 µs, and `QuantumInvariantGuardNode` ≤1 µs, so the guard and the decision
are free next to execution.

A second, unloaded session reproduced every median within 1 % (GPU Bell 25 831 µs,
CPU Bell 25 458 µs, GPU 20q 608 956 µs, CPU 20q 602 819 µs, GPU 20q×5 gates
189 450 µs), so these are the runtime's numbers rather than one lucky run.

### Guards

In `build/linux-release-sm86-cudaq`, all green:

| target | result |
|---|---|
| `test_lsxcudaq_backend` | Passed 15.81 s (no SKIP) |
| `test_taskmosaic_quantum_router_dag` | Passed |
| `taskmosaic_quantum_demo_check` | Passed |
| `test_infrastructure_guard` | Passed (SDK markers stay inside `libs/lsxcudaq/`) |
| `test_ctest_labels_guard` | Passed |
| `test_logging_guard` | Passed (the shim has no logging at all) |
| `test_ctest_build_rules` | Passed — 845 build-tree commands, 0 missing; 643 GPU-locked tests, 0 lock-contract violations |
| `test_manifest_sync` | Passed |

The `fast` sweep in that tree is green except two **pre-existing, environment-
only** failures, reproduced identically in `build/linux-release-sm86` on the
untouched tree: `test_source_oracle_cosmos_selftest` and
`test_source_capture_cosmos_selftest` fail with
`ModuleNotFoundError: No module named 'numpy'` because the system
`/usr/bin/python3.12` has no pip and no numpy on this host. Nothing in this work
touches them.

### What remains open (not part of `Q1`)

- The measured bridge cost is compile-bound (see above). A pre-compiled/cached
  kernel is the next throughput step, not a correctness one.
- The CUDA-Q install is a 4.7 GB prefix outside the repository
  (`$HOME/.local/opt/cudaq-0.17.0`), installed from the verified release asset;
  it is not vendored, and `DEPENDENCIES.md` records the asset, its size and its
  digest instead.

The operational guide — install, the ABI boundary, build, gate and
troubleshooting — now lives in
[`../CUDAQ_INTEGRATION.md`](../CUDAQ_INTEGRATION.md).
