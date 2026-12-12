# CUDA-Q integration

How this repository talks to NVIDIA CUDA-Q: what is installed, why the adapter
is split in two halves, how to build and run the parity gate, and what to do
when it does not load.

CUDA-Q is **optional**. The default build never configures, links or installs
it; `test_lsxcudaq_backend` reports a visible SKIP. Everything below is the
opted-in path (`LOGESTIX_ENABLE_CUDAQ=ON` + a real runtime).

| | |
|---|---|
| Runtime version | CUDA-Q **0.17.0** (matches the `third_party/cuda-quantum` pin, commit `1750574c…`) |
| Distribution used | NVIDIA's prebuilt binary SDK, release asset `install_cuda_quantum_cu13.x86_64` |
| Verified on | Ubuntu 24.04, `NVIDIA GeForce RTX 3090` 24 GB, driver 620.73.04 / CUDA 13.5, 12 cores, no root |
| Verdict | `test_lsxcudaq_backend` **Passed** — 11 cases / 397 assertions, Bell 2q + GHZ 3q on both the CPU and the GPU profile |
| Last verified | 2026-12-12 — [`open-tasks/2026-12-12-cudaq-rtx3090-verification-closed.md`](open-tasks/2026-12-12-cudaq-rtx3090-verification-closed.md) |

---

## 1. Where CUDA-Q lives in this tree

| path | role |
|---|---|
| `third_party/cuda-quantum/` | Source pin (`0.17.0`, commit `1750574c…`). Never built, never patched; its `.gitmodules` entry, gitlink and checked-out tag are guarded |
| `libs/lsxcudaq/abi/lsx_cudaq_shim.{h,cpp}` | **The only CUDA-Q-facing code.** Compiled by CUDA-Q's own clang++ against libc++; exports a plain C contract |
| `libs/lsxcudaq/src/cudaq_shim_loader.{h,cpp}` | `dlopen`s the shim (`RTLD_GLOBAL`) and answers "is the runtime here, and can this target run?" |
| `libs/lsxcudaq/src/cudaq_execution_backend.cpp` | The `IQuantumExecutionBackend` implementation: JSON config, gate translation, shot histogram → integer micro-probabilities |
| `libs/taskmosaic/` | `HybridQuantumClassicalDag` — extraction, routing, execution bridge, invariant guard. Contains **no** SDK or vendor vocabulary |
| `examples/cudaq_hybrid_router/` | The catalog and scoring policy the tests and the replay demo use |
| `tests/test_lsxcudaq_backend.cpp` | The parity gate (SKIPs without a runtime) |
| `apps/taskmosaic/` (`taskmosaic_quantum_demo`) | Replay demo: real routing and guard, synthetic measurement, no runtime needed |

`test_infrastructure_guard` enforces the confinement: a build file outside
`libs/lsxcudaq/` that names `third_party/cuda-quantum`, `cudaq::` or `CUDAQ_`
fails the fast sweep.

---

## 2. Install the runtime (no root)

### 2.1 Use the binary SDK, not the pip wheel

`pip install cudaq` is the **Python** distribution. It ships `libcudaq.so` and a
core-only CMake config, but its `libcudaq-kernel-runtime.so` is a facade that
needs callbacks registered by `import cudaq`, so a compiled C++ program dies
with:

```
Import cudaq before invoking a compiled kernel library.
```

The Python API itself is fine on this host (`cudaq.set_target("nvidia")`, Bell
and GHZ sample correctly), and it is what `cudaq-logical` and the simulators use.
It is simply not a C++ SDK, and `libs/lsxcudaq` needs the latter.

### 2.2 Download and verify

```bash
mkdir -p ~/.local/opt && cd /tmp
curl -fL -o install_cuda_quantum_cu13.x86_64 \
  https://github.com/NVIDIA/cuda-quantum/releases/download/0.17.0/install_cuda_quantum_cu13.x86_64
sha256sum install_cuda_quantum_cu13.x86_64
# 9b4c9c76192981b4993893fda28dacf34ae7d72ceccbc5912db0c45ca52b9654
# 1 638 826 026 bytes
```

The digest above is the one GitHub's release API reports for this asset; check
it before running the installer. The asset is a Makeself archive: its own header
carries an MD5 and a SHA-512 as well.

### 2.3 Install into a user prefix

```bash
bash install_cuda_quantum_cu13.x86_64 --accept -- --installpath "$HOME/.local/opt/cudaq-0.17.0"
```

No `sudo`, no LLVM/MLIR build — the 1.6 GB archive expands to ~4.7 GB. The
installer appends a `CUDAQ_INSTALL_PATH` + `source …/set_env.sh` block to
`~/.bashrc`; remove it if you would rather source the environment by hand:

```bash
export CUDA_QUANTUM_PATH="$HOME/.local/opt/cudaq-0.17.0"
source "$CUDA_QUANTUM_PATH/set_env.sh"
```

### 2.4 Sanity-check the runtime before involving the repository

```bash
printf '#include <cudaq.h>\nstruct bell { void operator()() __qpu__ { cudaq::qvector q(2); h(q[0]); x<cudaq::ctrl>(q[0], q[1]); mz(q); } };\n#include <iostream>\nint main() { for (auto &[s, c] : cudaq::sample(10000, bell{}).to_map()) std::cout << s << "=" << c << "\\n"; }\n' > /tmp/bell.cpp
nvq++ -O2 --target nvidia -o /tmp/bell /tmp/bell.cpp && /tmp/bell
```

Expected shape (shots are seeded by CUDA-Q's default RNG, so the split moves):
`00=5105 11=4895`. A failure here is an SDK/driver problem, not a repository
one — fix it before configuring.

### 2.5 What the prefix must contain

| item | path |
|---|---|
| CMake package | `<prefix>/lib/cmake/cudaq/CUDAQConfig.cmake` (this is `CUDAQ_DIR`) |
| The compiler used for the shim | `<prefix>/lib/llvm/bin/clang++` (22.1.4) with its bundled libc++ |
| Runtime libraries | `<prefix>/lib/libcudaq*.so` |
| Simulator plugins | `<prefix>/lib/libnvqir-{qpp,custatevec-fp32,…}.so`, loaded by name at run time |

---

## 3. The ABI boundary

NVIDIA's binaries are a **libc++** build — every signature carries `std::__1`.
This repository is a **libstdc++** build. Linking `libcudaq` from a project TU
is therefore impossible, and it fails at the first symbol, not subtly:

```
undefined reference to `cudaq::detail::logMessagePacked(cudaq::detail::LogLevel,
  std::__1::basic_string_view<char, …>, …)'
```

Compiling the repository with libc++ is not an option either (abseil, Arrow,
Catch2 and NVCC's host path are all built here with libstdc++). So the adapter
has exactly one CUDA-Q-facing translation unit, and the two C++ ABIs meet at a
**plain C** contract:

```
libstdc++ world                    C boundary              libc++ world
src/cudaq_execution_backend.cpp ─► lsx_cudaq_shim.h ─► abi/lsx_cudaq_shim.cpp ─► libcudaq
   (GCC, project ABI)              (ints, bytes, no std)   (CUDA-Q's clang++)
                                          ▲
src/cudaq_shim_loader.cpp ── dlopen(RTLD_NOW|RTLD_GLOBAL) ┘
```

Rules the boundary keeps, and why:

- **No `std::` type, no exception and no allocation crosses it.** Gates, qubit
  indices, shots, seed and angles are integers; a state label is a fixed
  `char[34]`; the histogram is allocated inside the shim and handed back through
  `lsx_cudaq_shim_release`.
- **Errors are copied into the caller's buffer** and reported as a status code
  (`kOk` / `kFailed` / `kUnavailable`), never thrown.
- **`RTLD_GLOBAL`, deliberately.** The NVQIR plugin resolves `getQuantumPlatform`
  and the QIR entry points from the loading image. With `RTLD_LOCAL` the first
  execution fails with `Could not load the requested plugin. undefined symbol:
  getQuantumPlatform`. The shim is linked `-rdynamic` so its own symbols are
  exported for that lookup.
- **Selection is scoped.** The shim applies the requested target for the
  duration of one call and restores the previous one, so parsing a catalog
  cannot leak a device choice into the next backend attempt.
- **Integer-only results.** `CountsToProbabilityMicros` (largest remainder) turns
  the histogram into micro-probabilities summing to exactly `1_000_000`; no
  floating-point value reaches a routing, retry, fallback or invariant decision.

The shim is built by `<prefix>/lib/llvm/bin/clang++` with `-stdlib=libc++`,
`-fPIC -shared -rdynamic`. If that compiler is missing (a source build without
the bundle), configure stops with a reason instead of failing at link time:
override the cache entry `CUDAQ_SHIM_COMPILER`.

---

## 4. Build

```bash
export PATH="$HOME/.local/opt/cmake-4.2.3/bin:$HOME/.local/bin:$PATH"   # this tree needs CMake 4.x
export CUDA_QUANTUM_PATH="$HOME/.local/opt/cudaq-0.17.0"
source "$CUDA_QUANTUM_PATH/set_env.sh"

cmake --preset linux-release-sm86 -B build/linux-release-sm86-cudaq \
  -DLOGESTIX_ENABLE_CUDAQ=ON \
  -DCUDAQ_DIR="$CUDA_QUANTUM_PATH/lib/cmake/cudaq"
cmake --build build/linux-release-sm86-cudaq -j 12 \
  --target lsxcudaq test_lsxcudaq_backend taskmosaic_quantum_demo
```

Use a separate binary directory: the shim's compiler and flags differ from the
default tree's, and a shared cache would rebuild everything both ways.

Knobs:

| variable | default | meaning |
|---|---|---|
| `LOGESTIX_ENABLE_CUDAQ` | `OFF` | Build the adapter at all |
| `CUDAQ_DIR` | empty | Directory of `CUDAQConfig.cmake` (or an install prefix) |
| `CUDAQ_TARGET` | `qpp-cpu` | Which NVQIR plugin is pinned at link time. `nvidia` links `libnvqir-custatevec-fp32` (verified working); `qpp-cpu` links `libnvqir-qpp`. CUDA-Q still `dlopen`s other plugins from the same prefix at run time, which is why the `nvidia` catalog row executes even in a `qpp-cpu` tree |
| `CUDAQ_SHIM_COMPILER` | `<prefix>/lib/llvm/bin/clang++` | Compiler for the shim; must ship a libc++ matching the runtime |
| `LSX_QUANTUM_SHIM` (env) | unset | Absolute path to `liblsx_cudaq_shim.so`; the loader also tries the executable's directory, then the path baked in at configure time |

Artifacts:

| artifact | path |
|---|---|
| Adapter | `build/<preset>/libs/lsxcudaq/liblsxcudaq.a` |
| Shim | `build/<preset>/libs/lsxcudaq/liblsx_cudaq_shim.so` |
| Gate | `build/<preset>/tests/test_lsxcudaq_backend` |
| Demo | `build/<preset>/apps/taskmosaic/taskmosaic_quantum_demo` |

The gate is registered with `RESOURCE_LOCK gpu` and the cross-process lock
environment, and ctest sets `LSX_QUANTUM_SHIM` for it.

---

## 5. Run the parity gate

```bash
ctest --test-dir build/linux-release-sm86-cudaq -R '^test_lsxcudaq_backend$' -V
```

Expected on a working host: `Passed` (~16 s — most of it is two 20-qubit timing
cases) with `All tests passed (397 assertions in 11 test cases)`.

By hand, without ctest:

```bash
LSX_QUANTUM_SHIM=$PWD/build/linux-release-sm86-cudaq/libs/lsxcudaq/liblsx_cudaq_shim.so \
  ./build/linux-release-sm86-cudaq/tests/test_lsxcudaq_backend
```

Before a GPU-labelled run, check the card is free — one GPU workload at a time:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```

### 5.1 What the gate asserts

Bell (2 qubits, `h`, `cx`) and GHZ (3 qubits, `h`, `cx`, `cx`) each run **three
times** with seed `1234` and 10 000 shots, through
`HybridQuantumClassicalDag::Run` → `CudaQExecutionBackend`, on **two** catalog
rows:

| request | required tags | selected backend | runtime target |
|---|---|---|---|
| Bell / GHZ | `cpu` | `qpp_cpu_sim` | `qpp-cpu` |
| Bell / GHZ | `dense_state` | `rtx5090_statevec` | `nvidia` |

Per run the gate requires: `status == kSuccess`, the expected selected backend,
`invariant == kNone`, `fidelity_micros >= 990000`, exactly the two expected
states with non-zero probability (`00`/`11`, `000`/`111`), a probability sum of
exactly `1_000_000`, and **byte-identical** probability maps across the three
runs. Plus three unit cases on the integer conversion (largest remainder at
3 shots, order independence, fail-closed on bad totals) and four timing cases.

Fidelity note: CUDA-Q does not measure physical fidelity. `reported_fidelity_micros`
comes from the catalog's `execution_config`; it is a declared value, not an
independent measurement, and the guard treats it as such.

---

## 6. Proving the GPU path is the GPU path

The `nvidia` row must not quietly fall back to the CPU simulator. The probe is
CUDA-Q's own device check, so this is a real exclusion:

```bash
CUDA_VISIBLE_DEVICES="" ./build/linux-release-sm86-cudaq/tests/test_lsxcudaq_backend "[gpu]"
```

Four SKIPs, each with CUDA-Q's message — `Target 'nvidia' requires an NVIDIA GPU,
but none was detected on this host` — and with the 3090 visible the same tag
**passes**. That is why the GPU cases SKIP rather than fail on a GPU-less host,
and why a SKIP here is never counted as a pass.

---

## 7. Measured timings

RTX 3090, Release, idle machine, through `HybridQuantumClassicalDag::Run` +
`CudaQExecutionBackend`. Microseconds; nodes are the DAG's own `NodeTiming`.

| circuit | profile | runs | DAG total (min / med / max) | bridge (simulation) med | extractor | router | guard |
|---|---|---|---|---|---|---|---|
| Bell 2q, 10 000 shots | GPU (`nvidia`) | 25 | 24 313 / 25 309 / — | 25 059 | 186 | 9 | 1 |
| Bell 2q, 10 000 shots | CPU (`qpp-cpu`) | 25 | 24 761 / 25 862 / — | 25 631 | 223 | 8 | 1 |
| GHZ 20q, 10 000 shots | GPU (`nvidia`) | 10 | 596 271 / 602 494 / 607 907 | 599 839 | 162 | 10 | 1 |
| GHZ 20q, 10 000 shots | CPU (`qpp-cpu`) | 10 | 597 076 / 603 167 / 656 527 | 604 436 | 207 | 9 | 1 |
| GHZ 20q, **5 gates** | GPU (`nvidia`) | 10 | 186 501 / 188 519 / — | 186 380 | 15 | 8 | 1 |

A second session reproduced every median within 1 %, so these are the runtime's
numbers, not one lucky run.

**Attribution.** The bridge dominates, and it is **compile-bound, not
state-vector-bound**: 20 qubits with 5 gates cost 188 ms, with 20 gates 600 ms —
≈27 ms of wall time per gate, while one gate over 2²⁰ amplitudes is ≈1 ms of
arithmetic. That is also why the GPU and CPU profiles land within a few percent
of each other at these sizes: both pay CUDA-Q's per-`Execute` kernel build and
JIT, and the simulator's own work is noise beside it.

Routing is cheap and stable: extractor 130–290 µs, router 7–10 µs, invariant
guard ≤1 µs. With a pre-compiled kernel (see §9) the guard and the decision
would remain free while the bridge cost collapses.

---

## 8. Rules for changing the adapter

1. **Keep the boundary.** New CUDA-Q API usage goes in `abi/lsx_cudaq_shim.cpp`
   behind the C contract; `src/` never includes a CUDA-Q header. A new field
   that carries text is a fixed buffer or a caller-owned pointer, never
   `std::string`.
2. **Keep confinement.** No build file outside `libs/lsxcudaq/` may name the
   SDK (`test_infrastructure_guard`).
3. **New gate** = three coordinated edits and a test: the `lsx_cudaq_gate` enum
   and a shim `switch` arm (`abi/lsx_cudaq_shim.h`, `abi/lsx_cudaq_shim.cpp`),
   the adapter's name → code translation (`src/cudaq_execution_backend.cpp`),
   and the circuit parser's accepted-name list
   (`libs/taskmosaic/src/quantum_json.cpp`). Today: `h x y z rx ry rz cx`.
4. **New profile** = JSON only: a row in
   `examples/cudaq_hybrid_router/backends_catalog.json` with its
   `execution_config.target`. No code.
5. **Wider register** = raise `LSX_CUDAQ_STATE_MAX` (currently 34) — the shim
   rejects a wider circuit instead of truncating a state label.
6. **Logging** goes through `lsxcommon::log` only. The shim logs nothing at all,
   which is also why `test_logging_guard` stays green.
7. **A SKIP must carry the reason.** `GpuTargetAvailable()` returns the shim's
   own error text, and every GPU case passes it to `SKIP(...)`.

---

## 9. Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `Import cudaq before invoking a compiled kernel library.` | You are linking the **pip wheel**, not the SDK | Install `install_cuda_quantum_cu13.x86_64` (§2) and point `CUDAQ_DIR` at its `lib/cmake/cudaq` |
| `undefined reference to …std::__1::basic_string_view…` or `…FatQuakeModule…` | A project TU (libstdc++) is linking `libcudaq` (libc++) directly | Move the call behind `abi/lsx_cudaq_shim.{h,cpp}`; `src/` must not include CUDA-Q headers |
| `Could not load the requested plugin. undefined symbol: getQuantumPlatform` | The shim was loaded `RTLD_LOCAL` | The loader must use `RTLD_GLOBAL`, and the shim is linked `-rdynamic` |
| `Could not load the requested plugin.` with no further detail | Wrong `CUDAQ_TARGET` plugin, or the prefix's `lib/` is not on the loader path | Check `readelf -d liblsx_cudaq_shim.so \| grep NEEDED`; rebuild with `-DCUDAQ_TARGET=nvidia` (or `qpp-cpu`); keep the shim's rpath at the SDK prefix |
| `Target 'nvidia' requires an NVIDIA GPU, but none was detected on this host` | No device visible to the process | `nvidia-smi`; check `CUDA_VISIBLE_DEVICES`; the GPU cases then SKIP by design |
| `find_package(CUDAQ)` fails | `CUDAQ_DIR` points at the prefix root, or at the pip wheel | Point it at the directory that holds `CUDAQConfig.cmake` |
| Configure: "CUDA-Q's own clang++ is required for the ABI shim" | The package has no `lib/llvm/bin/clang++` | Use the prebuilt SDK, or set `-DCUDAQ_SHIM_COMPILER=<clang++ with a matching libc++>` |
| The tree fails to configure with error `arrow_SOURCE_DIR`/`thirdparty/versions.txt` | CMake < 4.0 with Arrow 26.0.1 | This tree's toolchain is CMake 4.x (§4) |
| Gate SKIPs although the SDK is installed | Configured without `-DLOGESTIX_ENABLE_CUDAQ=ON`, or the shim path is wrong | Check `LSX_QUANTUM_SHIM` / the baked path; a SKIP message names the tried paths |

---

## 10. What is open

- **Compile-bound execution.** The measured cost is CUDA-Q's per-`Execute`
  kernel build + JIT. A pre-compiled/cached kernel (`nvq++` AOT, or a kernel
  cache keyed by the circuit) is the throughput step; correctness does not
  depend on it.
- **One target per link.** `CUDAQ_TARGET` pins one plugin at link time. Any
  other target works because CUDA-Q `dlopen`s its plugin from the prefix, but
  that is an implicit dependency, not a declared one.
- **MPI/multi-GPU** is untested here (single card); the SDK supports it through
  `MPI_PATH` + `distributed_interfaces/activate_custom_mpi.sh`.
- **Reinstall hygiene.** The installer edits `~/.bashrc`. Prefer an explicit
  `source set_env.sh` in a session or CI job.

---

## 11. References

- Design: [`superpowers/specs/2026-12-10-taskmosaic-quantum-router-dag-design.md`](superpowers/specs/2026-12-10-taskmosaic-quantum-router-dag-design.md)
- Plan: [`superpowers/plans/2026-12-10-taskmosaic-quantum-router-dag.md`](superpowers/plans/2026-12-10-taskmosaic-quantum-router-dag.md)
- Verification record: [`open-tasks/2026-12-12-cudaq-rtx3090-verification-closed.md`](open-tasks/2026-12-12-cudaq-rtx3090-verification-closed.md)
- Provenance, digest and license: [`../DEPENDENCIES.md`](../DEPENDENCIES.md) § CUDA-Q
- Example catalog and demo: [`../examples/cudaq_hybrid_router/`](../examples/cudaq_hybrid_router/)
- NVIDIA: <https://nvidia.github.io/cuda-quantum/> · releases: <https://nvidia.github.io/cuda-quantum/latest/releases.html>
