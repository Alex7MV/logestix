# CUDA-Q 0.17.0 third_party Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This repository forbids implementation subagents in AGENTS.md.

**Goal:** Add NVIDIA CUDA-Q 0.17.0 as a pinned, source-only git submodule under `third_party/cuda-quantum` and record its provenance and license.

**Architecture:** Follow the existing `third_party/<dependency>` submodule convention. The submodule is not added to the CMake graph; Git's `.gitmodules` entry and gitlink are the integration and version pin.

**Tech Stack:** Git submodules, upstream tag `0.17.0`, Markdown dependency/license documentation.

**Spec:** `docs/superpowers/specs/2026-12-10-cuda-quantum-third-party-design.md`

## Global Constraints

- Submodule path is exactly `third_party/cuda-quantum`.
- Upstream repository is exactly `https://github.com/NVIDIA/cuda-quantum.git`.
- Upstream tag is exactly `0.17.0` (no `v` prefix), resolving to commit `1750574c92c613ff76c52fdbaa9289d864a3d640`.
- Keep the upstream tree unmodified and source-only; do not download binary installers.
- Do not add CUDA-Q to `CMakeLists.txt`, `lsx_dep_includes`, applications, libraries,
  or link it into tests. The only test-build change permitted is the source-pin
  guard in `tests/test_infrastructure_guard.cpp` and its `tests/CMakeLists.txt`
  registration.
- Do not commit unless the operator explicitly requests a commit.

## Review Focus

- A `v0.17.0` tag does not exist; using it would leave the submodule on the wrong revision. Verify the exact tag and commit.
- A cloned submodule can be on the right branch but wrong revision; verify the checked-out HEAD against the gitlink and tag.
- A wrong path/URL in `.gitmodules` breaks fresh clones; verify both values and the staged gitlink.
- Adding the directory does not imply CMake integration; verify the root/library/application build files contain no CUDA-Q references.
- Source redistribution needs provenance and notices; verify the dependency tables and `THIRD_PARTY_NOTICES` all name version 0.17.0 and the upstream Apache-2.0 license.

---

### Task 1: Pin CUDA-Q 0.17.0 as a source submodule

**Files:**
- Modify: `.gitmodules`
- Create: `third_party/cuda-quantum` (gitlink at the tagged commit)

**Interfaces:**
- Consumes: upstream repository and tag from Global Constraints.
- Produces: a `third_party/cuda-quantum` checkout at `1750574c92c613ff76c52fdbaa9289d864a3d640` for Task 2's documentation.

- [ ] **Step 1: Verify the pin is absent and the exact upstream tag exists**

Run:
```bash
test ! -e third_party/cuda-quantum
! git config -f .gitmodules --get submodule.third_party/cuda-quantum.url
git ls-remote --tags https://github.com/NVIDIA/cuda-quantum.git refs/tags/0.17.0
```
Expected: the first two commands succeed (the dependency is not present yet); the last prints `1750574c92c613ff76c52fdbaa9289d864a3d640	refs/tags/0.17.0`.

- [ ] **Step 2: Add the submodule and check out the release tag**

Run:
```bash
TMPDIR=/mnt/fast_storage/tmp git submodule add https://github.com/NVIDIA/cuda-quantum.git third_party/cuda-quantum
git -C third_party/cuda-quantum checkout --detach 0.17.0
git add .gitmodules third_party/cuda-quantum
```

- [ ] **Step 3: Verify the tag, checkout, gitlink, and submodule metadata**

Run:
```bash
test "$(git -C third_party/cuda-quantum rev-parse HEAD)" = "1750574c92c613ff76c52fdbaa9289d864a3d640"
test "$(git ls-files -s third_party/cuda-quantum | awk '$1 == 160000 {print $2}')" = "1750574c92c613ff76c52fdbaa9289d864a3d640"
git config -f .gitmodules --get submodule.third_party/cuda-quantum.path
git config -f .gitmodules --get submodule.third_party/cuda-quantum.url
git submodule status -- third_party/cuda-quantum
```
Expected: both `test` commands exit 0; path prints `third_party/cuda-quantum`; URL prints `https://github.com/NVIDIA/cuda-quantum.git`; status starts with `1750574c92c613ff76c52fdbaa9289d864a3d640 third_party/cuda-quantum` and does not start with `-` (uninitialized) or `+` (wrong revision).

### Task 2: Add the fast CUDA-Q pin guard

**Files:**
- Modify: `tests/test_infrastructure_guard.cpp`
- Modify: `tests/CMakeLists.txt` (Git discovery and `LSX_GIT_COMMAND` define)

**Interfaces:**
- Consumes: Task 1's `.gitmodules` entry, gitlink and checked-out tag.
- Produces: `[guard][infra]` coverage that fails if the submodule URL/path, gitlink commit, or checked-out tag changes, or if CUDA-Q enters the CMake graph.

- [ ] **Step 1: Write the failing guard tests**

Add a `CudaQuantumPinProblems(gitmodules, gitlink, tag)` helper declaration plus
Catch2 coverage for these behaviors:

```cpp
TEST_CASE("infra guard: CUDA-Q pin scanner", "[guard][infra]") {
    CHECK(CudaQuantumPinProblems("", "", "").size() == 5);
    CHECK(CudaQuantumPinProblems(valid_modules, valid_gitlink, "0.16.0").size() == 1);
    CHECK(CudaQuantumPinProblems(valid_modules, wrong_gitlink, "0.17.0").size() == 1);
    CHECK(CudaQuantumPinProblems(valid_modules, valid_gitlink, "0.17.0").empty());
}
TEST_CASE("infra guard: CUDA-Q submodule is pinned to 0.17.0", "[guard][infra]") {
    // Read the real .gitmodules and ask git for the staged gitlink and the
    // checked-out tag, then require CudaQuantumPinProblems(...) to be empty.
}
TEST_CASE("infra guard: CUDA-Q stays out of the CMake graph", "[guard][infra]") {
    // Scan CmakeFiles(root) for third_party/cuda-quantum, cudaq:: or CUDAQ_.
}
```

Run the configure/build for `test_infrastructure_guard` and confirm the new
cases fail before implementing the helper.

- [ ] **Step 2: Implement the minimal guard**

Implement `CudaQuantumPinProblems` so it requires:

- `.gitmodules` to contain `[submodule "third_party/cuda-quantum"]`,
  `path = third_party/cuda-quantum`, and
  `url = https://github.com/NVIDIA/cuda-quantum.git`;
- the `git ls-files -s -- third_party/cuda-quantum` line to be exactly
  `160000 1750574c92c613ff76c52fdbaa9289d864a3d640 0<TAB>third_party/cuda-quantum`;
- `git -C third_party/cuda-quantum describe --tags --exact-match HEAD` to be
  exactly `0.17.0`.

Use `LSX_GIT_COMMAND`, injected from CMake's `GIT_EXECUTABLE`, for both Git
calls and quote paths for spaces. Do not link or include any CUDA-Q code.

- [ ] **Step 3: Verify GREEN and the CMake boundary**

Run:

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_infrastructure_guard -j 160
./build/linux-debug/tests/test_infrastructure_guard "*CUDA-Q*"
! git grep -n -i 'third_party/cuda-quantum\|cudaq::\|CUDAQ_' -- CMakeLists.txt cmake libs apps tests/CMakeLists.txt ':(exclude)tests/test_infrastructure_guard.cpp'
```

Expected: configure succeeds, the guard target builds, the two CUDA-Q cases
pass, and the CMake scan finds no integration. The test source itself is
excluded from the grep because it is the guard.

### Task 3: Record provenance and licensing without build integration

**Files:**
- Modify: `README.md` (dependency table)
- Modify: `AGENTS.md` (dependency table)
- Modify: `DEPENDENCIES.md` (inventory plus a CUDA-Q provenance section)
- Modify: `THIRD_PARTY_NOTICES` (component index and Apache-2.0 component entry)
- Modify: `CHANGELOG.md` (Unreleased/Added entry)

**Interfaces:**
- Consumes: the exact path, version, commit, upstream URL, and unmodified upstream `LICENSE`/`NOTICE` from Task 1.
- Produces: documentation that identifies CUDA-Q as `0.17.0`, source-only, not built by logestix, Apache-2.0, and locally unmodified.

- [ ] **Step 1: Add the dependency rows and provenance**

Add a `NVIDIA CUDA-Q | 0.17.0 | submodule (third_party/cuda-quantum) | source-only (not built)` row to both dependency tables. In `DEPENDENCIES.md`, add inventory commit `1750574c…` and a section stating the full pinned commit, source URL, tag, integration mode, Apache-2.0 license, and `Local modifications: None`.

- [ ] **Step 2: Add the third-party notice**

In `THIRD_PARTY_NOTICES`, add a component-index row for NVIDIA CUDA-Q 0.17.0 and an Apache-2.0 section containing the upstream copyright `Copyright (c) 2023 - 2026 NVIDIA Corporation & Affiliates`, a reference to the canonical Apache-2.0 text, and the fact that the unmodified submodule retains its own `LICENSE`, `NOTICE`, and `LICENSES/` files for bundled components.

- [ ] **Step 3: Verify documentation and prove CMake was not touched**

Run:
```bash
grep -q 'NVIDIA CUDA-Q | 0.17.0' README.md AGENTS.md
grep -q 'third_party/cuda-quantum' DEPENDENCIES.md THIRD_PARTY_NOTICES
grep -q '1750574c92c613ff76c52fdbaa9289d864a3d640' DEPENDENCIES.md
grep -q 'Copyright (c) 2023 - 2026 NVIDIA Corporation & Affiliates' THIRD_PARTY_NOTICES
! git grep -n -i 'third_party/cuda-quantum\|cudaq::\|CUDAQ_' -- CMakeLists.txt cmake libs apps tests/CMakeLists.txt ':(exclude)tests/test_infrastructure_guard.cpp'
git diff --check
git status --short
```
Expected: every `grep`/`! git grep`/`git diff --check` command exits 0; status shows `.gitmodules`, the gitlink, the guard test files and the four documentation files (plus the design/plan documents if still untracked).