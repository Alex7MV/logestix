# Dependencies

This file records the provenance of every third-party dependency used by
logestix: pinned version, source repository, integration mode, and whether
the upstream source is modified locally. The corresponding license texts
and copyright notices are collected in [`THIRD_PARTY_NOTICES`](./THIRD_PARTY_NOTICES).

Reproduce the exact submodule pins with:

```bash
git submodule status
git ls-tree HEAD third_party/
```

---

## CUDA-Q

| | |
|---|---|
| **Version** | 0.17.0 |
| **Source** | https://github.com/NVIDIA/cuda-quantum.git |
| **Tag** | `0.17.0` (no `v` prefix) |
| **Integration** | Git submodule `third_party/cuda-quantum`, source-only by default. The optional `lsxcudaq` adapter under `libs/lsxcudaq/` is built with `LOGESTIX_ENABLE_CUDAQ=ON` + `CUDAQ_DIR` |
| **Runtime** | The official prebuilt binary SDK, release asset `install_cuda_quantum_cu13.x86_64` (1 638 826 026 bytes, sha256 `9b4c9c76…b9654`), installed without root via `bash <asset> --accept -- --installpath <prefix>`; no LLVM/MLIR source build |
| **Pinned commit** | `1750574c92c613ff76c52fdbaa9289d864a3d640` |
| **License** | Apache-2.0; bundled components keep their own licenses under the submodule's `LICENSES/` directory |
| **Local modifications** | **None** (the binary SDK installs outside the tree; the submodule is never patched) |
| **Guard** | `test_infrastructure_guard` verifies the `.gitmodules` path/URL, exact gitlink and checked-out tag, and confines SDK markers to `libs/lsxcudaq/` |

The submodule is not built in the default configuration. The only optional
consumer is `lsxcudaq` under `libs/lsxcudaq/`, built when the operator sets
`LOGESTIX_ENABLE_CUDAQ=ON` and supplies `CUDAQ_DIR`. The source checkout stays
unmodified; its `LICENSE`, `NOTICE` and `LICENSES/` files remain in place.
Binary installers are not vendored in this repository — the operator installs
one into a prefix outside it.

**Two standard libraries, one boundary.** NVIDIA ships the CUDA-Q runtime built
against **libc++** (`std::__1`), while this repository builds with libstdc++:
`libcudaq` cannot be linked into a project TU. `libs/lsxcudaq/` therefore has two
halves. `abi/lsx_cudaq_shim.cpp` is the only CUDA-Q-facing TU; it is compiled by
the compiler the package itself ships (`<prefix>/lib/llvm/bin/clang++`,
`-stdlib=libc++`) and exports a plain C contract — no `std::` type, no exception
and no allocation from either side crosses it. `src/` is ordinary project C++
that `dlopen`s that shared object with `RTLD_GLOBAL` (the NVQIR plugin resolves
its QIR entry points from the loading image) and answers the
`IQuantumExecutionBackend` SPI. A host without the runtime, the shared object or
a usable `nvidia` target SKIPs the GPU cases with the shim's own message; it
never reports a silent pass.

**Working with CUDA-Q** — install (no root), build, the parity gate, measured
timings and troubleshooting: **[`docs/CUDAQ_INTEGRATION.md`](docs/CUDAQ_INTEGRATION.md)**.

---

## libzmq

| | |
|---|---|
| **Version** | 4.3.5 (`ZMQ_VERSION_MAJOR.Minor.Patch = 4.3.5`) |
| **Source** | https://github.com/zeromq/libzmq.git |
| **Integration** | Git submodule `third_party/libzmq`, built statically via `add_subdirectory(third_party/libzmq)` |
| **Pinned commit** | `622fc6dde99ee172ebaa9c8628d85a7a1995a21d` |
| **License** | Mozilla Public License 2.0 (MPL-2.0) |
| **Local modifications** | **None** |

### No modifications

logestix does **not** modify libzmq. The submodule is consumed as an
unmodified upstream source tree; no patches, file rewrites, or source
edits are applied to it. Only build-time CMake cache options are set
before `add_subdirectory`, and they do not alter the source:

- `BUILD_SHARED=OFF`
- `BUILD_STATIC=ON`
- `BUILD_TESTS=OFF`
- `WITH_PERF_TOOL=OFF`
- `WITH_LIBSODIUM=OFF`
- `ENABLE_DRAFTS=OFF`

Because the pinned source is unmodified, the Corresponding Source for the
MPL-2.0-covered files is exactly the upstream libzmq v4.3.5 tree at the
commit above, available from the repository link above or the matching
`third_party/libzmq` submodule checkout.

### Source disclosure (MPL-2.0)

MPL-2.0 is a file-level copyleft license: proprietary code may be linked
against libzmq, but the MPL-covered source must remain available and may
be relicensed only under MPL-2.0. Whenever logestix binaries are
distributed, ship or offer the libzmq Corresponding Source:

1. Since the pinned tree is unmodified, the Corresponding Source is the
   upstream v4.3.5 tarball or the `third_party/libzmq` submodule at
   commit `622fc6dde99ee172ebaa9c8628d85a7a1995a21d`.
2. Reproduce the MPL-2.0 text and the notices from
   [`THIRD_PARTY_NOTICES`](./THIRD_PARTY_NOTICES) section 4 alongside the
   binary (already automated: `THIRD_PARTY_NOTICES` is copied next to
   every executable and into `install/bin`).
3. Ship the Corresponding Source archive itself (automated in release
   builds: CMake packages the pinned submodule into
   `libzmq-<version>-source.tar.gz` and copies it next to every executable
   and into `install/bin`; debug builds skip it).
4. Keep the copyright/attribution headers of libzmq and its bundled
   `external/` components intact; do not relicense libzmq code under the
   logestix commercial EULA.

Fetch the exact source for a release with:

```bash
git submodule update --init third_party/libzmq
git -C third_party/libzmq archive --format=tar.gz -o libzmq-4.3.5.tar.gz \
   622fc6dde99ee172ebaa9c8628d85a7a1995a21d
```

### Bundled libzmq components

libzmq vendors a few small components with separate permissive licenses
(texts are reproduced in `THIRD_PARTY_NOTICES`):

- `external/unity` — MIT
- `external/wepoll` — BSD-2-Clause
- `external/sha1` — BSD-3-Clause (WIDE Project)

---

## Dependency inventory

| Dependency | Version | Source | Integration | Local modifications |
|---|---|---|---|---|
| Apache Arrow | 27.0.0 | https://github.com/apache/arrow.git (`apache-arrow-27.0.0`) | FetchContent (shared) | yes — `result.h` (NVCC: pre-27 `ARROW_ASSIGN_OR_RAISE` fallback) |
| NVIDIA CCCL (Thrust/libcu++/cudax/CUB) | from CUDA Toolkit (band 3.2.x–3.5.x) | bundled with the CUDA Toolkit (`<include>/cccl`) — not redistributed | build-only dependency, band-guarded at configure time | no |
| FlatBuffers | v26.12.11 | https://github.com/google/flatbuffers.git | submodule `third_party/flatbuffers` (`2dd7856f…`) | no |
| libzmq | 4.3.5 | https://github.com/zeromq/libzmq.git | submodule `third_party/libzmq` (`622fc6dd…`) | no |
| simdjson | v5.5.0 | https://github.com/simdjson/simdjson.git | submodule `third_party/simdjson` (`a4d43ea3…`) | no |
| NVIDIA CUDA-Q | 0.17.0 | https://github.com/NVIDIA/cuda-quantum.git (`0.17.0`) | submodule `third_party/cuda-quantum` (`1750574c…`), source-only by default; optional `lsxcudaq` adapter | no |
| spdlog | 1.17.0 | https://github.com/gabime/spdlog.git | FetchContent | yes — bundled `fmt/format.h` patched for NVCC 13.x |
| abseil-cpp | 20260817.0 | https://github.com/abseil/abseil-cpp.git | FetchContent | yes — `crc32_x86_arm_combined_simd.h`, `str_format/checker.h` |
| Catch2 | v3.16.1 | https://github.com/catchorg/Catch2.git | FetchContent (test-only) | no |
| cpp-httplib | v0.72.0 | https://github.com/yhirose/cpp-httplib.git (`57330276…`) | FetchContent (host-only HTTP, header-only) | yes — `HTTPLIB_REQUIRE_OPENSSL`/`ZLIB`/`BROTLI` OFF |
| Boost | 1.92.0 (bundled by Arrow 27; not fetched in this configuration — the patch below only fires if Arrow resolves Boost) | https://github.com/boostorg/boost.git | FetchContent (transitive) | yes — `multiprecision/.../literals.hpp` |
| xsimd | 14.3.0 (bundled by Arrow) | https://github.com/xtensor-stack/xsimd.git | FetchContent (transitive) | no |
| Unicode Character Database | 16.0.0 | https://www.unicode.org/Public/16.0.0/ucd | generated `libs/lsxcommon/src/unicode_tables.inc` | derived data (see `tools/generate_unicode_tables.ps1`) |

### Notes on modified dependencies

All local modifications above are limited to the permissive licenses of
those components (Apache-2.0, MIT, BSD, FTL) and are limited to build/toolchain
compatibility. They do not affect libzmq, which remains unmodified as
required for MPL-2.0 compliance.
