---
name: building-the-project
description: Use when configuring, building or locating binaries in logestix — CMake presets (linux-debug/release-znver4/windows-debug), the AOCC host-compiler build, the Windows VS 2026 toolchain paths, toolchain minimums, and where the executables land. Triggers - build, preset, AOCC, windows toolchain, cmake not found.
---

# Building the project

## Overview

Every supported configuration is a CMake preset; the ADR-style CMake machinery
is already wired (`CMakePresets.json`). This skill is the build **manual**: which
preset answers which question, how to build with an alternative host compiler,
where the Windows toolchain lives, and where binaries land. Failure diagnosis
(flags leaking into NVCC, CMake 4.x policies, dependency patches) is the
`cuda-cmake-build-gotchas` skill.

## Presets

Configure presets: `linux-debug`, `linux-release`, `linux-release-znver4`
(Zen 4 + LTO), `linux-release-znver4-aocc` (AOCC host compiler),
`linux-release-sm86` (GA102), `jetson-orin-release` (GA10B), `windows-debug`,
`windows-release`. Every configure preset has a matching **test** preset; the
base test preset filters the `fast` label, and a `-fast` / `-convert` /
`-inference` / `-perf` suffix selects one label category (e.g.
`linux-debug-convert`, `linux-release-znver4-perf`). See `test-lifecycle`.

| need | preset |
|---|---|
| quick host-only iteration / fast tests | `linux-debug` |
| perf reference numbers | `linux-release-znver4` (or the AOCC tree) |
| Windows build | `windows-debug` / `windows-release` |

## Linux

```bash
git submodule update --init --recursive
cmake --preset linux-debug && cmake --build --preset linux-debug
ctest --preset linux-debug                     # fast only

# release, tuned for AMD EPYC 9V74 (Zen 4), with LTO:
cmake --preset linux-release-znver4 && cmake --build --preset linux-release-znver4
ctest --preset linux-release-znver4
```

`LSX_ARCH_ZNVER4=ON` + `LSX_LTO=ON` are baked into the znver4 preset. The
generic `linux-debug`/`linux-release` presets stay `-march`-free.

## Linux release — AOCC

Alternative host compiler (currently AOCC 6.0.0 / clang 21.1.8) used as NVCC's
`-ccbin`. The `linux-release-znver4-aocc` preset reads the install root from
`AOCC_ROOT`:

```bash
export AOCC_ROOT=/path/to/aocc-compiler-6.0.0   # your AOCC install root
cmake --preset linux-release-znver4-aocc
cmake --build --preset linux-release-znver4-aocc
ctest --preset linux-release-znver4-aocc        # fast label only
```

Without `AOCC_ROOT` the preset falls back to `$penv{AOCC_ROOT}/bin/clang++`,
i.e. `/bin/clang++` — which may be absent or a different system clang, not the
AOCC toolchain this preset names. Export `AOCC_ROOT`; for a system clang on
`PATH`, use the manual configure below with `-DCMAKE_CXX_COMPILER=clang++` etc.
The preset
already carries the two load-bearing flags described under the next heading
(`CMAKE_BUILD_WITH_INSTALL_RPATH` + `$ORIGIN`-relative `CMAKE_INSTALL_RPATH`,
and `CMAKE_CXX_FLAGS_RELEASE=-DNDEBUG`).

The equivalent manual configure (any clang, e.g. one on `PATH`):

```bash
AOCC=$AOCC_ROOT/bin   # or the directory of your clang
cmake -S . -B build/linux-release-znver4-aocc -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DLSX_ARCH_ZNVER4=ON -DLSX_LTO=ON \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_C_COMPILER=$AOCC/clang -DCMAKE_CXX_COMPILER=$AOCC/clang++ \
  -DCMAKE_CUDA_HOST_COMPILER=$AOCC/clang++
cmake --build build/linux-release-znver4-aocc -j 160
ctest --test-dir build/linux-release-znver4-aocc
```

### AOCC: two flags the tree needs on CMake 4.2 + Arrow 27.0.0

Configuring this tree with the command above **fails at the Generate step** on
CMake 4.2:

```
The install of the arrow_shared target requires changing an RPATH from the build
tree, but this is not supported with the Ninja generator unless on an ELF-based
or XCOFF-based platform.
```

This is not caused by any project change — it reproduces on a pristine
`tests/CMakeLists.txt`. Two additions make the tree generate, build and run:

```bash
AR=$PWD/build/linux-release-znver4-aocc/_deps/arrow-build/release
cmake ... -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH="$AR" \
          -DCMAKE_CXX_FLAGS_RELEASE="-DNDEBUG"
```

Both are load-bearing, and dropping either fails differently:

- **`BUILD_WITH_INSTALL_RPATH=ON` alone is a trap.** It fixes the Generate step but
  the binaries then cannot load `libarrow.so.2700` / `libarrow_cuda.so.2700`
  (`error while loading shared libraries`) — the build-tree RPATH that used to point
  at `_deps/arrow-build/release` is gone. Hence the explicit `CMAKE_INSTALL_RPATH`
  pointing at that same directory. Verify with
  `ldd <binary> | grep -c "not found"` → must be `0`; a green build and a green
  ctest are not proof, because the failure is a loader error at exec time.
- **`CMAKE_CXX_FLAGS_RELEASE` is empty in this tree's cache**, not the CMake default
  `-O3 -DNDEBUG`. Left empty, `test_perf_baseline` compiles without `NDEBUG` and its
  own Release guard makes every perf test `SKIP` with *"perf baseline requires a
  Release build (NDEBUG)"* — which reads like "no weights in the vault" and is not.
  Pass `-DNDEBUG` only (not `-O3 -DNDEBUG`): `-O3` and `-flto=thin` are appended
  separately by the `lsx_tune` path, and overwriting the whole variable fights it.
  Note AOCC clang 17/21 warns `Unsupported lto mode -flto=thin, falling back to
  -flto=full`; that is expected.

Also: **pin `CMAKE_C_COMPILER` too** (the preset does). Leaving it unset only
appears to work when the tree is configured incrementally: a fresh configure
sends every C source of a dependency (uriparser, zstd, Arrow) to `/usr/bin/cc`
while that sub-build inherits clang-only host flags, and it dies with
`cc: error: unrecognized command-line option '-Qunused-arguments'` — no release
tree can be configured from scratch without it. Use AOCC's own `clang`:

```
-DCMAKE_C_COMPILER=$AOCC_ROOT/bin/clang
```

What must stay true is that the path is **valid**: a bad path poisons the cache
with `CMAKE_C_COMPILER:UNINITIALIZED` and CMake then loses the ELF platform
detection the Arrow RPATH check depends on, which surfaces as the same confusing
RPATH error one step later. The preset's `$penv{AOCC_ROOT}` expands to the empty
string when `AOCC_ROOT` is unset, leaving `/bin/clang++` — exactly this trap;
export `AOCC_ROOT` (or configure manually with a `PATH` clang) before using it.

This tree (`build/linux-release-znver4-aocc`) is the perf reference. AOCC/Clang
specifics (`-flto=thin` fallback, the abseil format-checker patch) are in
`cuda-cmake-build-gotchas`.

## Windows — VS 2026 toolchain

`cmake`/`ctest`/`ninja` are **not in PATH**; Visual Studio 2026 provides them,
and CUDA Toolkit 13.4 sits separately. The `build\` cache is pre-configured with
the `windows-debug` preset (WIN32 generator).

- CMake 4.3: `"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"`
- CTest: `"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"`
- Ninja: `"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"`
- MSVC `cl.exe` (Hostx64): `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.51.36231\bin\Hostx64\x64\cl.exe"`
- NVCC 13.4 (V13.4.92): `"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe"` (already in PATH; CMake finds it via `find_package(CUDAToolkit)`)

PowerShell without touching PATH:

```powershell
$cmake = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
& $cmake --build build --config Debug --target <target>
$cmake --preset windows-debug && $cmake --build --preset windows-debug
```

When VS updates, re-check the MSVC directory number with
`Get-ChildItem "$vs\VC\Tools\MSVC"`. `arrow.dll` / `arrow_cuda.dll` are copied to
the executable directory by a `POST_BUILD` step on Win32.

## Configuring from scratch on Windows (PowerShell)

Two traps, both hit while re-pointing an existing `build\` tree at a new CUDA
Toolkit:

1. **Quote every `-D`.** An unquoted `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` is
   mangled by PowerShell and reaches CMake as `3`, which 4.3 rejects with
   "Invalid CMAKE_POLICY_VERSION_MINIMUM value" against every nested
   `cmake_minimum_required`. Use `"–DCMAKE_POLICY_VERSION_MINIMUM=3.5"`.
2. **Do not hand-edit `CMakeCache.txt`.** Removing a toolkit-path entry leaves
   its `//Path to a …` header orphaned, and CMake then fails with a parse
   error. Pin the toolkit properly instead and re-configure:
   ```powershell
   & $cmake -S . -B build -G "Visual Studio 18 2026" `
       "-DBUILD_TESTING=ON" "-DCMAKE_POLICY_VERSION_MINIMUM=3.5" `
       "-DCUDAToolkit_ROOT=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.4"
   ```
   A cache written while an older Toolkit was installed keeps its old
   `CUDAToolkit_*` paths (they are valid cache entries, so a new
   `CUDAToolkit_ROOT` does not re-derive them). The symptom is silent and
   nasty: headers from the old Toolkit against the new runtime, caught by
   `test_cuda_toolkit_guard` as `CUDART_VERSION=13030 runtime=13040`. If the
   cache is already inconsistent, deleting `build/` is cheaper than repairing
   it — it is gitignored, and the full re-configure takes ~4 min.

Do not pass `-A x64`: the VS generator picks the platform itself, and setting
it makes CMake fail with a bare "Error: generator platform: x64".

## Toolchain minimums

Tested versions; newer also work: CMake 3.25+ (tree used 4.2.3), GCC 15.2
(Ubuntu 26.04). The CUDA **runtime floor is 12.6** (`kMinCudaRuntime = 12060`):
JetPack 6.2.1 on Orin is the low end, and the x86 workstation is validated on
CUDA 13.5 (nvcc 13.5.37, CCCL 3.5.0). There is deliberately **no major pin**:
the driver's major must equal the runtime's major, a minor skew is allowed, and
`test_cuda_toolkit_guard` WARNs on skew but fails only on a major mismatch.
CCCL is band-guarded to `[2.5.0, 3.6.0)`.

Supported device targets are Blackwell `120`/`121` (plus the `f`/`a` suffixes)
and Ampere **GA10x** `86` (RTX 3090) / `87` (Jetson Orin); `80`, `89` and `90`
are refused. GA10x has no FP4/FP8 tensor cores, so its densest profile is
`int8-w8a16`. The accepted set and suffix rule live in `cmake/LsxArch.cmake`.
Windows uses CUDA 13.4 (V13.4.92) and VS 2026 as described above.

**After a toolkit upgrade, wipe the build directory.** CUDA's headers carry
package mtimes, so the new ones can be older than the objects already built and
no build rule invalidates them; the root `CMakeLists.txt` now records the
toolkit in `${CMAKE_BINARY_DIR}/lsx_cuda_toolkit_stamp.txt` and refuses a
re-configure whose stamp disagrees (`rm -rf build/<preset>` is the fix), and
`test_cuda_toolkit_guard` — label `fast`, so it actually runs — catches a tree
that was already mixed.

## Output

`CMAKE_RUNTIME_OUTPUT_DIRECTORY` is set to `${CMAKE_BINARY_DIR}/bin` **only on
Win32** (before `add_subdirectory`), so:

- Linux: `build/<preset>/apps/<app>/<app>` (e.g.
  `build/linux-debug/apps/lsxbenchmark/lsxbenchmark`).
- Windows: `build/windows-debug/bin/Debug/<app>.exe`.

`arrow.dll` / `arrow_cuda.dll` are copied next to the executables by a
`POST_BUILD` step on Win32.

## Common mistakes

- Assuming Linux binaries are in `build/linux-debug/bin/` — they are under
  `build/<preset>/apps/<app>/`; only Win32 redirects to `bin/`.
- Building the perf tree in Debug and comparing numbers.
- Configuring AOCC without `-DCMAKE_CUDA_HOST_COMPILER` — NVCC then uses a
  different host compiler than the `.cpp` objects.
- Expecting `cmake` on PATH under Windows (it is not).
- Treating this skill as the place to debug a CMake error — that is
  `cuda-cmake-build-gotchas`.
