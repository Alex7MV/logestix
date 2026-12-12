---
name: absl-in-cuda-cpp
description: Use when choosing containers or strings in logestix host C++, adding includes to headers reachable from .cu/.cuh, hitting abseil compile errors under NVCC (C2794/C2938 in raw_hash_map, or AOCC 6's __builtin_is_cpp_trivially_relocatable), or writing absl::StrFormat calls. Covers the std:: to absl priority table, the NVCC container incompatibility and its reachability rule, the printf-vs-fmt format contract, and the CMake wiring.
---

# Abseil in a CUDA C++ project

## Overview

Two independent rules plus build wiring. Both rules exist because NVCC — not
the host compiler — compiles the same tree:

1. **Host C++ prefers `absl::` containers/strings.**
2. **Device TUs (`\*.cu`/`\*.cuh`) must never see an abseil container.**

## 1. Container and string policy (host-only C++)

| Priority | `std::` | → `absl::` | Header |
|---|---|---|---|
| MUST | `std::unordered_map` | `absl::flat_hash_map` | `<absl/container/flat_hash_map.h>` |
| MUST | `std::unordered_set` | `absl::flat_hash_set` | `<absl/container/flat_hash_set.h>` |
| MUST | `std::map` | `absl::btree_map` | `<absl/container/btree_map.h>` |
| MUST | `std::set` | `absl::btree_set` | `<absl/container/btree_set.h>` |
| MAY | `std::ostringstream` (simple joins) | `absl::StrCat` / `absl::StrAppend` | `<absl/strings/str_cat.h>` |

Stays `std::` (do not "fix" these):

- `std::string_view`, `std::optional`, `std::variant`, `std::function`,
  `std::unique_ptr` — for C++17+ abseil itself recommends the `std::` versions;
  the absl ones are polyfills.
- Streaming JSON/report builders with loop `setw`/`setfill` — a legitimate
  stream use (reference: `ConvertQwenModel`'s `model.index.json` builder in
  `qwen_dense_convert.cpp`).
- Custom hasher functors (`ExpertKeyHash`, `GlmExpertKeyHash`) — they are
  passed as the `Hasher` template argument directly.

## 2. The NVCC incompatibility (critical)

Abseil containers (`flat_*`, `btree_*`, everything under
`absl/container/internal/*`) do **not** compile under NVCC: `raw_hash_map`
breaks inside a `.cu` with MSVC-in-NVCC `C2794`/`C2938`.

**Rule:** never let `#include <absl/container/*>` become transitively
reachable from a `.cu`/`.cuh` translation unit. A header is "safe for device"
iff its whole include closure is free of absl container headers.

- Device TUs keep `std::` containers and streams.
- `absl/strings` is fine for device TUs: linking `absl::strings` into the CUDA
  OBJECT libraries (`lsxcommon_cu` / `lsxcommon_glm_cu` / `lsxcommon_qwen_moe_cu`
  / the kimi TC lib) grants include paths **without** pulling container headers
  into `.cu`.
- Machine-checked by `tests/test_absl_container_guard.cpp` (host-only static
  scan of the transitive include graph over `libs/`/`apps/`/`tests/`, label
  `fast`). Direct `<absl/container/...>` includers are `.cpp` units plus three
  headers (2026-09-30): `include/lsxcommon/lsx_orchestrator.h`,
  `include/lsxcommon/model_integrity.h` and taskmosaic's `src/lsx_framer.h` —
  all host-only, with **zero** `.cu`/`.cuh` units reaching any of them.

Verification recipe (the same closure `test_absl_container_guard.cpp` runs; the
standalone form below is for spot checks. Resolves includes by basename, so it
over-approximates — 0 hits is sound):

```bash
python3 - <<'PY'
import re, pathlib, collections
roots = [pathlib.Path(r) for r in ('libs','apps','tests')]
files = [p for r in roots if r.exists() for p in r.rglob('*')
         if p.suffix in ('.h','.hpp','.cuh','.cu','.cpp')]
inc_re = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.M)
def deps(p):
    return [q for q in files for m in inc_re.findall(p.read_text(errors='ignore'))
            if q.name == pathlib.Path(m).name]
def closure(p):
    seen, st = set(), [p]
    while st:
        f = st.pop()
        if f in seen: continue
        seen.add(f); st += deps(f)
    return seen
absloop = {p for p in files if re.search(r'#\s*include\s*<absl/container',
                                         p.read_text(errors='ignore'))}
for p in files:
    if p.suffix in ('.cu','.cuh') and (closure(p) & absloop):
        print('VIOLATION', p)
PY
```
`rg 'include "[^"]+"' libs/lsxcommon/src/*.cu` is the quick eyeball version of
the same check. Automated as `test_absl_container_guard.cpp` (next to
`test_absl_format_guard.cpp`).

## 3. Format strings: printf-style, never `{}`

`absl::StrFormat` / `StrAppendFormat` / `StreamFormat` / `Format` take
**printf** conversions. A `{}` prints literally as `{}` — silently wrong.

- Conversions: string → `%s` (a `path` → `.string()`), signed int (incl.
  `int64_t`) → `%d`, unsigned (incl. `size_t`) → `%u`, float/double →
  `%f`/`%.Nf`. Specs: `{:03d}`→`%03d`, `{:<N}`→`%-Ns`, `{:>N}`→`%Ns`,
  `{:.Nf}`→`%.Nf`.
- The abseil **compile-time** checker does not save you: GCC leaves
  `ABSL_INTERNAL_ENABLE_FORMAT_CHECKER` undefined (no
  `__attribute__((enable_if))`), and the root CMakeLists patches the checker to
  `#if 0 &&` for Clang/AOCC (see §4) because its `ValidFormatImpl` understands
  only `%` conversions. Enforcement is therefore the runtime/static guard
  `tests/test_absl_format_guard.cpp` (scans `libs/` and `apps/`).

## 4. CMake wiring (root `CMakeLists.txt`)

- FetchContent, pinned LTS tag **`20260817.0`** (Abseil LTS, August 2026,
  commit `2065f4d`); `ABSL_BUILD_TESTING` /
  `_TEST_HELPERS` / `_EXAMPLES` off; **`ABSL_PROPAGATE_CXX_STD ON`** (CACHE BOOL
  FORCE) so every abseil target inherits the project's C++20.
  `CMAKE_CXX_STANDARD`/`CMAKE_CXX_FLAGS` are forced to CACHE because abseil's
  nested probe `try_compile` needs `/std:c++20` to define
  `ABSL_INTERNAL_AT_LEAST_CXX20` in the under-project.
- **CRC patch** (idempotent, applied every configure because the pinned tag
  re-fetches): the project-wide MSVC `/arch:AVX512` defines `__AVX__`, which
  activates abseil's GCC/Clang-only VPCLMULQDQ inline-asm path in
  `absl/crc/internal/crc32_x86_arm_combined_simd.h`, and MSVC cannot parse that
  `__asm__`. The patch appends `&& 0` to the MSVC/`_M_AMD64` SIMD branch so CRC
  falls back to the generic intrinsics.
- **Format-checker patch** (idempotent): rewrites
  `#if ABSL_HAVE_ATTRIBUTE(enable_if) && !defined(__INTELLISENSE__)` to
  `#if 0 && ...` in `absl/strings/internal/str_format/checker.h`, matching GCC
  behaviour for Clang/AOCC. **Do not remove it** — an AOCC build treats a stray
  `{}` as a hard compile error without it.
- **NVCC trivially-relocatable patch** (idempotent): appends
  `&& !defined(__NVCC__)` to the
  `ABSL_HAVE_BUILTIN(__builtin_is_cpp_trivially_relocatable)` branch in
  `absl/meta/type_traits.h`. AOCC 6 / clang 21 advertises that builtin to the
  host preprocessor, but NVCC's device front end rejects it. Abseil already
  excludes `__NVCC__` from the older `__is_trivially_relocatable` arm; the new
  arm needs the same exclusion. Host AOCC keeps the builtin, device TUs take
  the `std::is_trivially_copyable` fallback, and `test_infrastructure_guard`
  reads the configured header so the patch cannot silently disappear.
- Links: `absl::flat_hash_map` + `absl::span` + `absl::strings` are PUBLIC on
  `lsxcommon`; `absl::flat_hash_map` + `absl::btree` are PUBLIC on `lsxnetwork`
  (the `btree` target provides `btree_map.h`/`btree_set.h`); each CUDA OBJECT
  library links `absl::strings`.

## Migration recipe

1. Replace the container and its header: `unordered_map`→`flat_hash_map`,
   `unordered_set`→`flat_hash_set`, `map`→`btree_map`, `set`→`btree_set`.
2. Keep the element type and any custom hasher argument as-is.
3. Replace simple `ostringstream` joins with `absl::StrCat`/`StrAppend`; leave
   `setw`/`setfill` builders alone.
4. If the file is (or feeds) a device TU, stop — containers stay `std::`; move
   the absl-using code into a host `.cpp` behind a header that has no absl
   includes.

## Common mistakes

- Adding `#include <absl/container/flat_hash_map.h>` to a header that a `.cu`
  transitively includes → NVCC `C2794`/`C2938` in `raw_hash_map`.
- "Fixing" `std::string_view`/`std::optional`/`std::unique_ptr` into absl
  polyfills.
- Writing `absl::StrFormat("x=%s", path)` with a `path` — needs `.string()`.
- Using `{}` placeholders in `absl::StrFormat` and shipping a literal `{}`.
- Removing the CMake format-checker patch because "the build worked once".
