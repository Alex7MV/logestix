# CUDA-Q 0.17.0 in third_party — Design

Date: 2026-12-10

## Intent

Make NVIDIA CUDA-Q 0.17.0 available as a pinned source dependency under
`third_party/`, following the repository's existing submodule convention.

## Goals

- Add `third_party/cuda-quantum` as a git submodule of
  `https://github.com/NVIDIA/cuda-quantum.git`.
- Pin the submodule to upstream tag `0.17.0` (the tag has no `v` prefix).
- Record the dependency and its license in the existing dependency/notice
  documentation.
- Add a fast infrastructure guard that checks the exact submodule pin and
  prevents accidental CMake build-graph integration.

## Non-goals

- Building CUDA-Q or adding it to the default CMake graph.
- Downloading or committing the multi-gigabyte binary release installers.
- Integrating CUDA-Q APIs into any logestix library or application.

## Constraints

- Keep the repository's existing `third_party/<dependency>` submodule layout.
- Preserve cross-platform source availability (x86_64 and Jetson/aarch64).
- Do not commit build products, downloaded installers, or secrets.

## Approaches

1. **Source submodule (selected).** Pin the upstream repository at `0.17.0`.
   It is consistent with the existing dependencies and works on every supported
   host architecture. It does not make CUDA-Q part of the build by itself.
2. **Binary release asset.** The x86_64 CUDA 13 installer is
   `install_cuda_quantum_cu13.x86_64`, but binary assets are platform-specific
   and too large to vendor in git. If needed later, they should be downloaded
   into a build/cache directory with a pinned SHA-256.

## Design

Add the submodule and check out tag `0.17.0`, producing a gitlink at the tagged
commit. Add a `[guard][infra]` test case to `test_infrastructure_guard` that
checks the `.gitmodules` entry, the gitlink and checked-out tag against
`1750574c92c613ff76c52fdbaa9289d864a3d640` / `0.17.0`, and proves that no
CMake file references the dependency. Update `.gitmodules`, the dependency
tables in `README.md` and `AGENTS.md`, and `THIRD_PARTY_NOTICES` from the
upstream license files. CMake integration is deliberately deferred until a
consumer and target platform are defined.