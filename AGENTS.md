# logestix — AGENTS.md

Multi-app monorepo: fabric, forge, taskmosaic, lsxcli. C++20 / C23.
CMake 3.25+ (CMakePresets). Target architecture: NVIDIA Blackwell
(CC 12.0 / 12.1), 5th-gen Tensor Cores and TMA. Max warps per SM on Blackwell:
48 (factor into occupancy calculations).

**Architectures: Blackwell first, Ampere GA10x supported.** Two Ampere **GA10x**
parts are real build targets, not legacy: `86` (GA102, RTX 3090) and `87` (GA10B,
Jetson Orin). The `linux-release-sm86` and `jetson-orin-release` presets pin them,
and `test_infrastructure_guard` proves `LSX_CUDA_ARCH=86;87` configures and emits
both real SASS images. Blackwell-only code paths (`tcgen05`, TMA, FP4/FP8 tensor
cores) stay behind their own `prop.major == 12` probes, so an `86;87` build is the
same tree, not a degraded one. Two consequences to plan for rather than discover:
GA10x has **no FP4 and no FP8 tensor core**, so the densest profile those parts
execute is `int8-w8a16` (a `nvfp4` artifact is refused there by the codec gate, as
designed); and `86`/`87` carry no `f`/`a` suffix — the family- and
architecture-specific targets are Blackwell-only.

**Refused architectures:** Hopper (90), Ada (89) and Ampere's **datacenter**
sibling (80, A100), plus everything older. There is no backward compatibility
below GA10x. The accepted set, its suffix rule and its machine-checked proof live
in `cmake/LsxArch.cmake` + `tests/test_infrastructure_guard.cpp`; when this file
and that module disagree, the module wins.

**Toolkit/driver: CUDA 12.6 floor, two validated families.** The library floor is
**CUDA 12.6** (`kMinCudaRuntime = 12060`) — JetPack 6.2.1 on Orin, and below it the
tree does not build. There is deliberately **no upper bound and no major pin**: the
same tree is validated on two families, and pinning the major is what once made the
toolkit guard fail on JetPack.

| | this board (Jetson Orin NX, aarch64) | the x86 workstation |
|---|---|---|
| toolkit | CUDA **12.6** (nvcc V12.6.68, `/usr/local/cuda-12.6`) | CUDA **13.5** (nvcc V13.5.37) |
| driver | **540.4.0**, open kernel module aarch64 | **620.73.04**, driver API 13050 |
| pair | matched (12.6 runtime on a 12.6 driver) | matched since **2026-12-02** |

Both pairs are matched, so **neither host is in minor-version-compatibility mode
today**. Where it does apply, the rule is the driver's major must equal the
runtime's major (`DriverCompatibility` in `test_cuda_toolkit_guard.cu`); a minor
skew is allowed and a major mismatch is not. That is why the 13.5-on-13.4 era
(2026-11-05 → 2026-12-02, `615.71.09`) worked, and why old notes say "13.5 headers
on a 13.4 driver". The two APIs that closed with that update are
`cuTensorMapSetAllocationClass` (TMA large class) and `cuFabricCpyBatchAsync`, and
the 13.5 measurement behind "matched" is 498/498 `CUresult CUDAAPI` declarations
exported by that `libcuda.so` — **those three facts are 13.5-only**; a 12.6 board
never had the gap. `test_cuda_toolkit_guard` WARNs if a future update skews the
pair and fails only on a major mismatch.

**The driver-gated list is now partly open — measured 2026-12-05, and one item
closed as a negative.** With 620.73.04 / UMD 13.5 the driver checks are gone, so
two capabilities were re-examined on merit
(`docs/model-reports/2026-12-05-cuda-13.5-driver-unlock.md`):

- **Batched 1-D copies** (`cudaMemcpyBatchAsync`) are available, byte-identical and
  **not adopted for speed**: 6 × 1 MiB pageable H2D is 0.53–0.56 ms batched vs
  0.32–0.35 ms sequential on the RTX 5090. `lsxcommon/batch_copy.h` is the only call
  site, it refuses the documented UB (dependent copies, `Any`, `DuringApiCall` under
  capture, a NULL stream), and the expert-slot staging path stays sequential. Note
  what the 13.5 driver actually reopened here: the **declaration** is much older
  (measured present in 13.1–13.5, and the driver-API typedef
  `PFN_cuMemcpyBatchAsync_v12080` dates the family to 12.8); what the 13.2-era
  driver lacked was the **implementation**, and the facade's compile floor is
  therefore `CUDART_VERSION >= 13010`, not 13050.
- **`cub::DeviceBatchedTopK`** is present in CCCL 3.5.0 and **cannot express this
  tree's contract**: the deterministic + `prefer_smaller_index` + `sorted` environment
  is `static_assert`-rejected and the only implemented mode changed the selected
  **set** at a tie (`{0,2}` where the frozen contract is `{0,1}`). `sm_86`/`sm_87`
  take the legacy arm by contract (CC < 9.0); on CCCL 3.5.0 so does `sm_120`.
  **One gate, two layers:** `#if CUDART_VERSION >= 13050` for compilability,
  `TopKBackendEligible()` (`lsxcommon/topk_backend.h`) for dispatch — never a third
  notion of "capable". When a CCCL implements the mode, move
  `kFirstCcclWithDeterministicBatchedTopK` and add a table row in
  `test_topk_backend.cpp`; the parity harness and the canonicalization are already
  in place.
- Second measured corollary, so nobody re-derives it: the **runtime**
  `cudaMemcpyBatchAsync` is **8 parameters with no `failIdx`** in every toolkit from
  13.1 to 13.5 — `failIdx` lives in the driver API and was **removed** there at 13.0
  (`PFN_cuMemcpyBatchAsync_v13000`), the opposite of what the docs corpus said — and
  a NULL stream is always rejected (even for `count == 0`, so that is not an
  availability probe). The two 13.5 surfaces do **not** arrive together:
  `device_batched_topk.cuh` is absent in 13.1/13.2/13.3 and present in 13.5.

**CCCL band: `[2.5.0, 3.6.0)`.** `LSX_CCCL_BAND_MIN/MAX` in the root
`CMakeLists.txt`, mirrored in `tests/test_cuda_toolkit_rules.h`, and a guard case
fails the moment the two halves diverge. The floor is 2.5.0 because that is what
JetPack 6.2.1's CUDA 12.6 bundles (measured here: `THRUST_VERSION 200500`,
`CUB_VERSION 200500`, shipped as standalone `<include>/thrust` + `<include>/cub`
rather than the 13.x `<include>/cccl` layout); the ceiling is the first
unvalidated minor, so a toolkit past it needs a deliberate re-validation before the
band widens.

**NCCL is not a dependency, and is not present on this board.** Nothing in the tree
includes `nccl.h` or links `libnccl` — same story as cuBLAS, and there is no
collective to run on a single-GPU box. Measured 2026-12-04 on the Orin: **no
`libnccl*`, no `nccl.h`, no package** (a `grep -i nccl` hit there is
`libvncclient`, which is a VNC client, not a collective library). The x86
workstation carries `libnccl2` / `libnccl-dev` 2.32.6 in
`/usr/lib/x86_64-linux-gnu` (`libnccl.so.2.32.6`, `libnccl_static.a`, plus the
device-API `libnccl_device.bc` / `.ltoir`) — installed, still not linked. An
upgrade is a package to keep in step with the toolkit, never code work.

Two facts for whoever wires a collective later, both confirmed on the x86 box
(2026-11-11): the package exports **no** `nccl-config.cmake` / `nccl.pc`, so it
becomes a `find_library` attached to `lsx_dep_includes` (the `INTERFACE` library at
`CMakeLists.txt:642`); and `nccl.h` pulls in `cuda_runtime.h` / `cuda_fp16.h` /
`cuda_bf16.h` / `cuda_fp8.h`, so any TU including it needs the CUDA include path.
A 1-rank `ncclAllReduce` built by nvcc 13.5 for `sm_120` (GCC 15 and AOCC clang 17,
`nccl.h` clean under `-Wall -Wextra -Wpedantic -Werror`) ran correctly on the 13.4
driver, so minor-version compatibility covers NCCL too. Older copies inside Python
environments (vllm 2.28.9, `~/.local` 2.29.7) are x86 conveniences and are not on
`ldconfig` or `LD_LIBRARY_PATH` there; on this board nothing is on the path at all,
so do not "fix" a future mismatch by putting one of those on it.

## Where things are

| question | answer |
|---|---|
| how do I build it / where are the binaries | skill **`building-the-project`** |
| build broke, or I am wiring CMake | skill **`cuda-cmake-build-gotchas`** |
| which file holds model X's converter / kernels / loader | skill **`logestix-repo-map`** |
| what a model IS: geometry, format tag, vault dir, gates, perf, debt | `docs/MODELS.md` (generated) |
| which model passes which parity gate | `docs/SELFCHECK_MATRIX.md` |
| why is throughput what it is | `tests/perf/perf_baselines.json` + the model's report |
| what is open / known broken | `docs/OPEN_TASKS.md` (resolved work: `docs/open-tasks/`) |
| why a green suite is a sample, not a proof | `docs/OPEN_ENDEDNESS.md` |
| how do I run a model | skill **`running-a-model`** |
| how do I add one | skill **`ingesting-a-model`** |
| how do I make it faster | skill **`perf-tuning-a-model`** |
| labels, presets, test router | skill **`test-lifecycle`** |
| FSI / CODE / DET / DEC checkpoint gates | skills **`fsi-selfcheck`**, **`code-selfcheck`**, **`det-selfcheck`**; DECSelfCheck (decision rows) is documented in **`test-lifecycle`** § "Parity gate wiring" |
| MCP / JSON-RPC 2.0 payload gate | skill **`mcp-selfcheck`** |
| TOOL tool-use contract gate | skill **`tool-selfcheck`** |
| host C++ style, logging, git | skill **`coding-conventions`** |
| containers/strings in host C++ | skill **`absl-in-cuda-cpp`** |
| NVFP4 / Blackwell kernel rules | skill **`nvfp4-blackwell-conventions`** |
| an ingested model's report | `docs/model-reports/YYYY-MM-DD-<name>.md` — canonical shape in `docs/model-reports/README.md`, guarded by `test_model_report_guard` |

A number in prose rots; the registries do not. When this file and a
machine-checked registry disagree, the registry wins.

## The model registry

`models/<org>/<model>.json` is the single source of truth for one ingested model:
nested by the store's org, with a `profiles` object naming each codec profile's
artifact (`sha256`, bytes), its codecs and its measured SelfCheck/FSI/CODE/DET/MCP/TOOL
results. `status: built` requires an artifact digest; `not-built` may carry no
metrics at all, so a verdict can never outlive the tree it described.
Everything derived from it is generated at configure time into
`${CMAKE_BINARY_DIR}/generated/` and must never be hand-edited:

| generated | replaces |
|---|---|
| `model_manifest.h` | the guard registries (`kModels`/`kTargets`/`kLifecycle`/`kDebt`) |
| `model_targets.cmake` | every model target's `add_test` + label/timeout/skip/lock/env |
| `model_registry.inc` | the `LsxModelFactory` registration list and its aliases |

`test_manifest_sync` (label `fast`) proves the compiled table equals the
manifests, the committed `docs/MODELS.md` is current (`--check`) and no
`tests/test_*.{cpp,cu}` file is unclaimed (`--strict`). Adding a model means
adding a manifest row, a converter and its kernels — no hand-written registry
and no hand-written `add_test`/ctest properties (the build-wiring line still
lives in `tests/CMakeLists.txt`).

Regenerate the catalogue after editing a manifest:

```bash
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
```

## The lifecycle gate (+ the direction to grow)

Every model must satisfy: SelfCheck ("Paris", >= 3 bit-exact cycles), FSI, CODE,
DET, MCP (`docs/SELFCHECK_MATRIX.md`), a native tool round-trip, and a seeded
perf row at the canonical 2048-token protocol. **Decision-scorer rows use
DECSelfCheck (`dec`) instead of the generative gate set** (determinism,
injection resistance, threshold arbitration, routing/permutation invariance;
`docs/SELFCHECK_MATRIX.md` § "Decision models"). **TOOLSelfCheck** is the unified
successor of the single `get_weather` round-trip: it checks schema
disambiguation, exact argument types and tool-result loop closure, and is a
required lifecycle stage for every generative row (`stages.tool`, skill
**`tool-selfcheck`**). A gate that SKIPs is **not** a pass; a gate whose golden
was never captured is declared debt in the manifest, and
`test_model_suite_guard` fails an undeclared gap.

**MCP is a lifecycle gate, with the same standing as SelfCheck/FSI/CODE/DET.**
`mcp::RunMcpSelfCheck` (`--mcp-selfcheck`, `LSX_MCP_GOLDEN_DIR`) asks for the
three JSON-RPC 2.0 payloads an agent harness emits and compares JSON DOCUMENTS,
not bytes — its golden is protocol-defined, so key order is free and only the
fields are gated. Every generative row declares the stage and has a target;
`mcp` is in `kRequired` (operator directive, 2026-11-28 — it was a pilot only
during the roll-out). A row whose framed prompt could not be captured declares
`golden_debt.mcp`, the same treatment the other parity gates get, so a gap is
never silent. Skill **`mcp-selfcheck`**.

`tool` is a required lifecycle stage for every generative model, with the same
standing as SelfCheck/FSI/CODE/DET/MCP. `tool::RunToolSelfCheck`
(`--tool-selfcheck`, `LSX_TOOL_GOLDEN_DIR`) asks for the three tool-use
behaviours an agent harness needs: schema disambiguation, exact argument types,
and a closed tool-result loop. The golden is contract-defined and captured
tokenizer-only, like MCP's. The legacy single-`get_weather` hook
(`tests/test_tool_roundtrip.h` and the `tool_roundtrip` manifest field) is
removed; every generative row declares `stages.tool` and has a target, and a
row whose golden cannot be captured declares `golden_debt.tool`, the same
treatment the other parity gates get. 47 goldens are committed; 15 rows carry
`golden_debt.tool` (13 empty source placeholders and two DeepSeek tokenizers
without a tool chat template). Skill **`tool-selfcheck`**.

Shared kernel layers exist so families do not copy each other: `lsx_nvfp4`
(the only NVFP4 path), `lsx_gemv` (**the only GEMM path** — cuBLAS is not linked),
`lsxcommon::attn` / `dense` / `moe`, `lsx_device_math.h`, `lsx_reduce.cuh`,
`lsx_kernels_common.cuh` (one grid-stride cast per direction),
`lsx_kernels_attnres.cuh` (AttnRes depth mixer, alice/kimi-k3),
`lsx_kernels_misc.cuh` (small shared kernels), `lsx_moe_load.{h,cpp}` /
`lsx_moe_inference_pipeline.{h,cu}` (templated qwen/ornith MoE contour),
`lsxcommon::tools` (shared tool-format JSON helpers), `config_json.h`,
`selfcheck_common.h`. `tools/dedup_scan.py` measures the duplication residue.
`test_model_independence_guard` enforces unique frozen geometry per model and
forbids cross-family borrowing; `test_model_suite_guard` enforces that each
family's suite is complete and self-contained.

## Invariants that are easy to break

- **Logging** goes through spdlog / `lsxcommon::log` only. No `std::cout`,
  no `printf` in `libs/` or `apps/` (`test_logging_guard`, two-way allowlist).
- **`absl::StrFormat` is printf-style** — `%s`/`%d`, never `{}`
  (`test_absl_format_guard`).
- **Host-only C++ prefers `absl::`** (flat/btree containers, `StrCat`).
  Headers reachable from `.cu`/`.cuh` must NOT include `<absl/container/*>`
  (NVCC fails in raw_hash_map with C2794/C2938); there it stays `std::`
  (`test_absl_container_guard`).
- **Arrow reads are mmap-only** and writes atomic (`test_arrow_usage_guard`).
- **No CLI speed flags.** The engine always runs a per-GPU auto policy; the only
  numeric run flag is `--bit-exact` (`FastMathMode::kOff`). A family that pins
  `kOff` does it because the NVFP4 tensor-core path overflows on its
  activations, and says so in its manifest/report.
- **One GPU workload at a time.** Every target whose label implies device work
  (`convert|load|model|kernels|selfcheck|fsi|code|det|mcp|perf|inference`) declares
  `RESOURCE_LOCK "gpu"`, and `test_ctest_labels_guard` fails a target that does
  not; the single host-only exception carries a reason in that guard. `fast`
  targets stay unlocked so the 140-target fast sweep still parallelises.
  **CTest's lock is per ctest process**, so every test that declares
  `RESOURCE_LOCK "gpu"` also requests a process-lifetime OS file lock
  (`tests/support/gpu_test_lock.cpp`, `LSX_GPU_TEST_LOCK=1`): `flock` on Linux,
  `LockFileEx` on Windows, released by the kernel on crash. Two concurrent
  `ctest` invocations therefore wait instead of sharing the card, and
  `test_ctest_build_rules` audits the configured graph so a group/`foreach`
  registration cannot lose the lock. `test_gpu_test_lock` proves the second
  process is excluded. The lock only covers test processes that requested it —
  an ad-hoc conversion or inference run is still a GPU workload, so check
  `nvidia-smi --query-compute-apps` before starting a GPU-labelled run.
- **Dependency include paths live only in `lsx_dep_includes`.** Never spell
  `${CMAKE_BINARY_DIR}/_deps/...` in a target (`test_infrastructure_guard`).
- **Device codegen comes from `LSX_CUDA_ARCH`** via
  `lsx_cuda_gencode_flags()`; every device target sets `CUDA_ARCHITECTURES OFF`.
  Never hand `LSX_CUDA_ARCH` to `CUDA_ARCHITECTURES`: CMake 4.x drops the family
  suffix and silently substitutes `compute_75`.
- **Test registration:** use `cmake/LsxTestHelpers.cmake`
  (`lsx_add_test`/`lsx_add_cuda_test`); every target carries one label
  (`fast|convert|inference|perf`) and every skip-capable target sets
  `SKIP_RETURN_CODE 4` (`test_ctest_labels_guard`).
- **Scope the tests to what you changed.** A model-local change (ingesting,
  porting, fixing one family) is verified with `ctest --preset linux-debug` (the
  parallel `fast` guards, ~3 min) plus that model's own targets:
  `ctest --test-dir build/<preset> -L "^model-<sanitised id>$" -j 1`. The label **sweeps**
  are for infrastructure work (shared kernel layer, schema, router, manifest
  generator): `linux-debug-inference` is 350 targets over 43 models and must run
  `-j1` because every device target holds `RESOURCE_LOCK "gpu"`, so a model
  ingestion that runs it spends hours on targets its diff cannot reach. Real-weight
  gates belong on the Release/AOCC tree (15 s vs minutes in Debug). If you scope
  the verification, name what you did not run — and check `docs/OPEN_TASKS.md`
  before filing a pre-existing red you happened to see.
- **NVIDIA documentation is not vendored** — load current docs from the
  `nvidia-cuda-docs` MCP before editing NVFP4/CUDA kernels
  (`docs/NVIDIA_DOCS.md`); if it is unavailable, stop and ask.

## Dependencies

| Dependency | Version | Source | Type |
|---|---|---|---|
| Apache Arrow | 27.0.0 | FetchContent (BUNDLED) | Shared (`arrow.dll`) |
| spdlog | 1.17.0 | FetchContent | Header-only |
| FlatBuffers | v25.12.19 | submodule | Static |
| libzmq | v4.3.5 | submodule | Static |
| simdjson | v5.3.0 | submodule | Static (`.lib`) |
| NVIDIA CUDA-Q | 0.17.0 | submodule | Source-only; optional `lsxcudaq` adapter (not built by default) |
| NVIDIA CCCL | toolkit bundle, band 3.2.x–3.5.x | `<include>/cccl` | Header-only |
| abseil-cpp | 20260817.0 | FetchContent (LTS) | Header-only + static |
| Catch2 | v3.16.1 | FetchContent (test only) | Header-only |
| cpp-httplib | v0.69.0 | FetchContent (host HTTP) | Header-only |

Pins are enforced by `tests/test_core.cpp` → `TEST_CASE("pinned dependency
versions")` (no guard for flatbuffers/libzmq). CCCL is deliberately not pinned:
it is band-guarded at configure time and in `test_core.cpp`, so a toolkit bump
outside the validated window fails configure. The source-only CUDA-Q submodule
pin is guarded by `tests/test_infrastructure_guard.cpp`; SDK CMake markers are
allowed only in `libs/lsxcudaq/`, and only when `LOGESTIX_ENABLE_CUDAQ=ON`. The
bump procedure (pin + guard + tables + re-check the after-fetch patches) is skill
`cuda-cmake-build-gotchas`.

## Skill map — the model lifecycle, phase by phase

| phase | skill | what it decides |
|---|---|---|
| 0. intake / triage | **`ingesting-a-model`** § Stage 0 | new family or sibling? geometry, tokenizer verdict, ballast, does it fit |
| 1. ingestion | **`ingesting-a-model`** stages 1–8 | manifest → converter → NVFP4 → tokenizer bridge → 4b tool calling → kernels → sandbox → tests (stage 7, the token-translation passport, is retired) |
| 2. build | **`building-the-project`**, `cuda-cmake-build-gotchas` | presets, toolchain, where binaries land, why the build breaks |
| 3. correctness gates | **`test-lifecycle`**, `fsi-selfcheck`, `code-selfcheck`, `det-selfcheck`, `mcp-selfcheck`, `tool-selfcheck` | labels, targets, the parity/determinism/tool goldens; DECSelfCheck for decision rows is in `test-lifecycle` |
| 4. throughput | **`perf-tuning-a-model`** | attribute wall time, budget tests, baselines |
| 5. launch + serve | **`running-a-model`** §2a/§2b | the ordered fast-launch runbook and the acceptance checklist |
| 6. locating code / rules | **`logestix-repo-map`**, `nvfp4-blackwell-conventions`, `absl-in-cuda-cpp`, `coding-conventions` | which file owns what; kernel and host-C++ rules |
| 7. report artifact | **`ingesting-a-model`** § Stage 9 | the publishable report in `docs/model-reports/` + its evidence |
| host resources / GPU | **`running-a-model`** §8 | one GPU workload at a time, inference exemption |

## Autonomous Mode

- The AI agent is the sole creator and editor of code files (`.cu`, `.cpp`, `.h`,
  `CMakeLists.txt`). The operator drives through prompts and instruction files.
- If manual code changes appear outside AI sessions, audit the full diff and
  reconcile with the operator before proceeding.
- **No parallel/subagents**: Task subagents (explore/general/parallel agents) are
  forbidden — they make many mistakes. All research, audits and edits happen in
  the main session directly.

## Git

English commit messages; prefixes `build:`/`feat:`/`fix:`/`refactor:`/`test:`/
`docs:`. Commit only on explicit request; never amend, force-push or commit
secrets. Full rules: skill `coding-conventions`.
