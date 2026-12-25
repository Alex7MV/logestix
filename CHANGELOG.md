# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **CUDA-Q 0.17.0 is available as a source-only submodule.**
  `third_party/cuda-quantum` is pinned to tag `0.17.0`, commit
  `1750574c92c613ff76c52fdbaa9289d864a3d640`; it is not built by default.
  `test_infrastructure_guard` checks the `.gitmodules` path/URL, exact gitlink
  and checked-out tag, and confines SDK CMake markers to the optional
  `libs/lsxcudaq/` adapter (`LOGESTIX_ENABLE_CUDAQ=ON` + `CUDAQ_DIR`).

- **A deterministic quantum/classical router and invariant guard.**
  `lsxtaskmosaic` now parses circuit requests, backend catalogs and routing
  policies as strict JSON, filters and ranks candidates with integer
  micro-unit scoring, executes through a backend SPI, falls back on
  `kUnavailable`, retries schema-permitted invariant failures and never
  returns an unverified distribution. `examples/cudaq_hybrid_router/` ships
  four profiles, the 26/42/18-qubit routes and a replay demo; the optional
  `CudaQExecutionBackend` is present but its real Bell/GHZ parity run is
  unverified on this host (no CUDA-Q runtime), so `test_lsxcudaq_backend`
  SKIPs by default rather than pretending to pass.

- **A recorded `logits_hash` is now a gate, not a document.** It was read by the
  runtime and set by no ctest target, so a change that re-baselined every model's
  logits would have left every gate green and every hash stale. Each generated
  selfcheck target now pins the placement (`LSX_CPU_MOE=off`, the **device-only
  reference**) and passes the hash as `LSX_SELFCHECK_EXPECT_HASH`; a `built`
  profile whose selfcheck says `pass` must carry that hash or declare that
  profile's selfcheck as `result: debt` with a reason (per profile — the
  model-level `golden_debt` is keyed by stage and would excuse a sibling). A
  malformed expected hash is rejected as a manifest defect rather than parsed by
  `std::strtoull` into an unreadable mismatch.

  A model with the host-expert backend gets a second hash, `logits_hash_hybrid`,
  and a second target on the same binary, pinned to `LSX_CPU_MOE=all-cpu`. The
  placement is pinned rather than left automatic because the automatic policy is
  residency-dependent: measured on Nemotron Ultra it silently produced the all-GPU
  hash while the log still said "hybrid backend on". Measured, 3 bit-identical
  cycles each, top-1 `Paris`: 708B `4c91393c68d0b3e8` / `a05fe8078c6e6603`, Ultra
  `bd82916c6550a2df` / `83bb4ef566445aa4`.

- **The artifact store has a reverse check.** `gen_model_manifest.py --check-store`
  (with `--store-self-test` proving both directions) fails an artifact directory no
  manifest row describes and ignores one without a readable `artifact.fb`, which is
  the residue of an aborted conversion rather than a profile. It found three:
  `Qwen/Qwen3.5-9B/int8-w8a16`, `microsoft/phi-4/int8-w8a16`,
  `nvidia/Cosmos3-Edge/int8-w8a16` — converted, and until now unregistered,
  ungated and unlisted. All three now have manifest rows declaring their selfcheck
  as per-profile debt.

- `tools/check_selfcheck_matrix.py` reports where the matrix's hand-written probe
  annotation (`framed`) contradicts the registry, and states the 17 rows whose
  provenance nobody wrote down. It reports; it does not rewrite — the truthful fix
  is re-measuring which probe produced each hash.

- `GigaChat4-708B-A41B`'s matrix row said `framed`; its recorded hash reproduces
  through the raw-BPE probe, so the label was wrong about the probe that produced
  it and now says `raw BPE`.

### Changed

- Bumped simdjson v5.3.0 -> v5.5.0 (submodule `third_party/simdjson`, commit
  `a4d43ea3…`), FlatBuffers v25.12.19 -> v26.12.11 (submodule
  `third_party/flatbuffers`, commit `2dd7856f…`) and cpp-httplib v0.69.0 ->
  v0.72.0 (FetchContent pin `v0.72.0`, commit `57330276…`). The version guard now
  asserts all three; FlatBuffers is newly covered by both header macros and the
  linked library's `FLATBUFFERS_VERSION()` string, so a stale gitlink cannot pass
  unnoticed. License texts are unchanged. TDD: the new expectations failed first
  on the old pins, then passed after the bump.

- Bumped Apache Arrow 26.0.1 -> 27.0.0 (FetchContent pin
  `apache-arrow-27.0.0`; bundled xsimd moves to 14.3.0, Boost stays
  1.92.0). Arrow 27's `ARROW_ASSIGN_OR_RAISE` uses a GNU statement
  expression that segfaults NVCC 13.5's cicc in `.cu` TUs, so the
  patch-after-fetch keeps the pre-27 fallback under `__CUDACC__`. The
  version guard now asserts 27.0.0 for both the headers and the loaded
  shared library.

- **Host CPU (AVX-512) routed-expert backend, stage 1 (decode).** A neutral
  `lsxcommon::cpu::moe` layer computes a MoE expert's FFN where its bytes already
  live — memory-mapped NVFP4 in the page cache — instead of streaming them to a
  32 GB card first. Placement is automatic from device residency (resident experts
  stay on the GPU, everything else runs on the host; nothing is staged on a miss),
  and the two halves run concurrently and merge in one rendezvous. The host path
  does not pin the store: 361-837 GB of locked memory would starve the page cache
  it reads from.

  Measured on real weights at the canonical 2048-token protocol: **GigaChat4-708B
  3.71 -> 6.41 t/s (1.73x)**, TTFT 11.1 s -> 8.3 s, host side at 108 GB/s of
  expert reads. Nemotron-3-Ultra-550B is **2 % slower** (1.74 vs 1.78 t/s) and is
  reported as such: its top-22 narrow latent-width experts dilute the seam's
  per-layer fixed cost where the 708B's 8 wide experts do not. DeepSeek-V4-Pro's
  adapter is not written; its attribution is, and it shows the copy is 59.8 % of
  that model's wall at 8.4 GB/s while the drive does 27.4 GB/s concurrently.

  Numerics are a declared class, not a claim of bit-identity:
  `docs/numeric-contract.md` §1.2 defines `hybrid-cpu-expert` as **R1** —
  deterministic, bit-identical across thread-pool sizes, rel-L2 <= 5e-3 against
  the GPU reference (measured 4.70e-03) with **mandatory** top-1/top-5 parity.
  Report: `docs/model-reports/2026-12-01-host-cpu-moe-backend.md`.

### Changed

- Bumped cpp-httplib v0.66.0 -> v0.69.0 (FetchContent pin `v0.69.0`, commit
  `22a57ff`; the `test_core.cpp` `CPPHTTPLIB_VERSION` guard now asserts
  0.69.0). Nothing in the tree uses TLS, Mbed TLS or WebSocket, so the 0.69.0
  Mbed TLS threading requirement cannot reach it — that support is opt-in
  (`HTTPLIB_USE_*_IF_AVAILABLE`, all OFF here) and the bridge is plaintext
  HTTP + SSE. What the tree does use is `Server`/`Client`,
  `set_chunked_content_provider`, `bind_to_any_port` and `listen_after_bind`,
  none of whose signatures changed. Relevant to us are the client-side fixes:
  stray bytes on a kept-alive connection are no longer read as the next
  response, a stale `Content-Length` is no longer sent with a reframed body,
  redirects are followed only to `http`/`https` or a `/` reference (an
  attacker-chosen `host:port` used to slip through), and `stop()` now cancels
  an in-flight connect/handshake instead of waiting out the 300 s timeout.

### Fixed

- `test_deepseek_moe_pro_loader` no longer flakes under a parallel fast sweep.
  Its A3.3 case compares device-global free VRAM, and `RESOURCE_LOCK "gpu"`
  only excludes tests that also declare the lock: an unlocked `fast` test that
  allocates indirectly through `lsxcommon` was moving the delta. The target now
  declares `RUN_SERIAL TRUE`, so CTest keeps the probe's sample window clear of
  every other test in the invocation. Verified with the previously red
  `ctest -L fast -j 24` (twice red before, green after).

- cpp-httplib was linking `libzstd.a` into every binary that includes it, while
  the pin block claimed "no extra system deps leak in". `HTTPLIB_USE_ZSTD_IF_
  AVAILABLE` defaults to ON upstream and probes the system, so a host with
  zstd's CMake package got zstd deflate support — and `CPPHTTPLIB_ZSTD_SUPPORT`
  defined in the consumer TUs — that nothing here asked for and no test
  depends on. It was invisible to `ldd` because the archive is static. Named
  off alongside OpenSSL/Zlib/Brotli, which is what the comment always said.
  Pre-dates this release (v0.66.0 pulled it in the same way); found while
  checking the pin block during the bump.

## [1.1.0] - 2026-11-30

The runtime stops being one codec on one card. Two hardware families are now
supported (Blackwell consumer and Ampere GA10x), a `bf16` codec profile joins
`nvfp4` so a card without FP4 tensor cores runs a native tree instead of
refusing one, and the artifact layer learns to pick a profile by what the device
can actually execute. 71 commits, 239 files, 48 registered models -> **50**.

### Added

**Ampere GA10x, the second supported family**

- `LSX_CUDA_ARCH` accepts `sm_86`/`sm_87` and emits both SASS targets, and the
  arch-`a` tensor-core objects are emitted only when a 12x arch is targeted —
  so a 3090 or Orin tree does not carry objects for a die it cannot use.
- Presets `linux-release-sm86` (RTX 3090) and `jetson-orin-release` (JetPack
  6.2.1, aarch64, toolchain in `cmake/toolchains/jetson-orin.cmake`).
- The CCCL band widens to `[2.5.0, 3.5.x)`: the floor is JetPack's CUDA 12.6,
  which ships CCCL 2.5.0, so a single monotone interval covers both supported
  toolkit families instead of a second band and a second predicate.
- `test_cuda_toolkit_guard` becomes toolchain- and arch-agnostic: it reports a
  toolkit/driver minor-version skew (13.5 headers on a 13.4 driver) rather than
  failing on it, and fails only on a major mismatch.
- The governor models unified memory, so an Orin's shared LPDDR is not counted
  as if it were a separate VRAM pool.

**The `bf16` codec profile**

- `--codec-profile bf16` for the phi, qwen and dory dense converters and their
  loaders: weights stay the high-precision planes they arrived as, which is the
  most-compressed encoding sm_86/87 executes natively.
- Defect `A3.13` closed: a `bf16` artifact used to gate cleanly and then load
  with empty projections, because the loader only knew the NVFP4 path. That was
  a loader defect, not a hardware limit, and `RunWeightGemm` now dispatches to
  either encoding from one call site.

**Profile selection and artifact truth**

- An artifact profile is selected by the target's capability mask, and
  `--explain-artifact` states why one profile was chosen over its siblings
  (honouring an explicitly named profile instead of re-ranking it).
- The codec map lives only in `artifact.fb`, and `--verify` enforces it. An
  expert plane now declares its own codec, so the verifier stops assuming NVFP4
  and a mixed tree (NVFP4 + MXFP8 experts) verifies for what it is.
- Eight MoE converters stop writing `mtp/` ballast and **count** what they drop,
  so their artifacts pass the scan and the deferred tensors stay auditable.

**Two new model rows**

- `nvidia/Cosmos3-Edge` — the text (Reasoner) tower of an omni-modal diffusers
  pipeline, ingested as a dense family with the generation pathway, vision
  encoder and VAE stripped and counted (961 ballast tensors). `bf16` is the
  profile every gate was measured on; `nvfp4` is a second artifact built for
  Blackwell.
- `JetBrains/Mellum2-12B-A2.5B-Thinking` — 12.1 B total / ~2.5 B active
  routed-expert MoE (64 experts, top-8) with hybrid sliding/full attention and
  two rope tables. Green on all five gates, 140.7 t/s on one RTX 5090 with
  every expert device-resident.

**`nvfp4` on Blackwell for Cosmos3-Edge**

- A second codec profile for a checkpoint that already had one, which is the
  first test of "one checkpoint, N native trees" on a real model: 2.50 GiB
  against the `bf16` tree's 3.66 GiB, 4-bit linears with one residual plane and
  the edges kept FP16.
- The residual plane is a measured placement, with the depth experiment recorded
  rather than guessed: a second residual (`.res2`) cuts the per-projection
  reconstruction error another 10x and moves the model-level logits cosine
  against `bf16` by 2e-5, which located the floor at the FP16 representation of
  the dequantized weight instead of the plane count. Depth 2 was rejected on
  that measurement; the machinery stays and is tested.

### Changed

- Bumped simdjson v5.2.0 -> v5.3.0 (submodule `third_party/simdjson`, commit
  `34f8a72e…`; the `test_core.cpp` version guard now asserts 5.3.0). Upstream
  adds an On-Demand `visit()` API, compile-time trailing commas and
  `document::validate()`, and fixes a stage-1 defect where a truncated last
  `json_sequence` record reached stage 2. No source changes were needed here:
  the tree uses `simdjson::dom` and `simdjson::ondemand` only, both unaffected,
  and `SIMDJSON_ENABLE_DEPRECATED_API OFF` still configures. License texts
  unchanged.
- The synthetic-geometry escape hatch is a **test** property, set through the
  test environment, not a shell knob a production binary honours.
- Host-only libraries and C99 spellings stay out of the nvcc path, and the
  device-free muse kernel test compiles as host C++.

### Fixed

- The three global-`cudaMemGetInfo` probes now hold the GPU resource lock: the
  generator stripped it when those targets were relabelled `fast`, so a parallel
  sweep measured VRAM while another target held the card (`I2`/`G9`). A guard
  fails any future unlocked probe.
- The power sampler asks NVML whether power is *readable*, not whether the
  library loaded — on a board that exposes no power sample the previous check
  passed and then reported zeros as if they were measurements.
- The Cosmos3-Edge KV cache is sized from the artifact's topology rather than
  the frozen passport, so a synthetic fixture allocates for its own geometry and
  a smaller passport cannot write past the end.
- The inkling expert split is derived from the bytes rather than the index, and
  `--explain-artifact` no longer re-ranks an explicitly named profile.

### Notes

- Debt, not silence, where the source cannot support a gate: Cosmos3-Edge's
  FSI/CODE/DET goldens are declared in its manifest with a measured reason (that
  4B checkpoint degenerates into a repeating run inside ~40 tokens on all nine
  prompts), and its MCP gate is measured red for the same cause. The `nvfp4`
  profile of that model is `built` with a measured `selfcheck: fail` — the probe
  decides on a 0.18-nat tie that the 4-bit body's 0.19-std logit noise flips.
  A `built` status never implies a pass, in the registry or here.

## [1.0.2] - 2026-11-28

A converted tree is no longer "whatever a converter happened to leave in a
directory": it is a declared, verifiable artifact, admitted through a hardware
codec gate, living in a store whose layout mirrors the checkpoint's. MCP joins
SelfCheck / FSI / CODE / DET as a required lifecycle gate, and
`gemma-4-12B-it` is the 48th registered model.

**Breaking.** The registry layout, the artifact location and the environment
contract all changed, and every pre-existing converted tree was deleted, so
trees must be re-converted. The breaking items are marked below; the practical
summary is that `LSX_SOURCE_ROOT` and `LSX_ARTIFACT_ROOT` are now **required**
and both stores are org-nested.

### Added

**Storage and the artifact contract**

- `libs/lsxstorage` — a new layer **below** `lsxcommon` (links FlatBuffers +
  spdlog only). The load gate lives in `ModelBase::BeginLoad` and must read
  `artifact.fb`, so the artifact reader cannot depend on the model layer.
  Owns the two roots, `resolve.h`, the artifact reader/writer/verifier, and an
  in-tree SHA-256 (FIPS 180-4, pinned against the standard vectors including the
  1M-`a` streaming case) rather than a new OpenSSL dependency for one hash.
- `artifact.fb` (`libs/lsxstorage/schema/artifact.fbs`) — the single source of
  truth for what an artifact **contains**: codec mask, planes, per-layer codec
  map, tokenizer copy and provenance. `model.index.json` keeps geometry only.
  The reader copies into plain structs, so no consumer — and no `.cu` TU
  reaching `ModelBase` — ever includes FlatBuffers. Five refusal cases
  (`kMissing`, `kUnreadable`, `kMalformed`, `kBadVersion`) instead of a silent
  misread. `flatc` is now built and the header generated at build time, so a
  schema edit cannot leave a stale header behind.
- `VerifyArtifact` — rules D1-D5, each one a defect that would otherwise ship
  silently: a weight plane spelled `U8` is rejected naming `NVFP4`; `.scale` /
  `.scales` / `.global_scale` are companions and add no bit; `role=meta` adds no
  bit; a meta plane holding weight-like tensors is rejected; the mask is a
  **union, never a sum**. Plus: every declared plane exists, every file is
  declared or a sanctioned sidecar, a directory the load path cannot reach is a
  defect, `layer_codec` matches `layer_count`, and `deep` mode re-digests every
  plane. This is the only place a codec is inferred, and it exists to police the
  declaration; the runtime never infers.
- Emitter with self-verify and atomic publish (`tmp` + rename): it recomputes
  `used_codecs` from content rather than trusting the declaration, then
  re-reads and re-verifies what it wrote, because with every legacy tree deleted
  there is no reference artifact left to catch a converter bug. `PreflightDisk`
  refuses a conversion that cannot fit **before** writing a tree that would then
  be refused for a reason that reads like a codec bug.
- `--codec-profile` and the codec-profile table: `nvfp4` (NVFP4 weights,
  BF16/F32 rest -> sm_120/121), `bf16` (-> every target), `int8-w8a16`
  (declared, refused before any work — no quantizer yet). Validation happens
  before a byte is read; an unknown, unimplemented or root-less profile exits 2
  naming the remedy. `ScanArtifactTree` derives the planes **from the bytes** and
  the profile cross-checks them — two independent inputs, so agreement is
  evidence rather than a restatement.
- `ModelInitConfig::synthetic` — an explicit exemption for unit fixtures that
  build their own Arrow trees. Deliberately not an environment variable: the
  gate must not be bypassable by anything a shipped binary can set. Declared
  last, because the struct is brace-initialised positionally in several TUs.
- Per-layer seam for the codec-mixing families (`artifact()`,
  `LayerUsesCodec()`), cleared by `Unload`/`AbortLoad` so a stale map cannot
  outlive the weights it describes.

**Lifecycle gates**

- `MCPSelfCheck` (`--mcp-selfcheck`, `LSX_MCP_GOLDEN_DIR`,
  `libs/lsxcommon/include/lsxcommon/mcp_selfcheck.h`) — the fourth parity gate,
  on the operator's three validation prompts. It departs from its siblings in
  one deliberate way: FSI/CODE/DET are *model*-defined, so text equality is
  parity, while an MCP payload is *protocol*-defined — JSON-RPC 2.0 fixes the
  fields and says nothing about key order, so comparing bytes would measure
  whether the model guessed the template's layout. The gate extracts the first
  balanced object carrying the case anchor, minifies it, sorts keys and compares
  **documents**; `exact` records byte-identity and gates nothing. Measured, not
  assumed: `phi-4` (inside a JSON fence) and `qwen3.5-9b` (bare) both pass
  3/3; a golden with every `expected` re-keyed in reverse still passes with
  `exact=false`; `-32601` substituted for `-32602` fails with
  `diff='error.code: -32601 != -32602'`.
- MCP is a **required** stage, not a pilot: `OPTIONAL_STAGES = ("perf",)`,
  `mcp` in `test_model_suite_guard`'s `kRequired`, 48
  `lsx_add_parity_gate(... KIND mcp)` lines (45 new), 39 goldens captured by
  `tools/mcp_capture_all.py`. The remaining 9 rows are empty source-store
  placeholders and declare `golden_debt.mcp` — the same treatment the other
  gates get there, so a gap is never silent.
- `tools/mcp_capture.py`, `tools/mcp_capture_all.py`, `docs/MCP_PROMPTS.md`,
  `docs/MCP_SELFCHECK_FINDINGS.md`, the design spec, the rollout archive
  (`docs/open-tasks/2026-11-28-mcp-gate-rollout-closed.md`) and the
  `mcp-selfcheck` skill.

**Guards** — each with a non-vacuity case and each watched red first

- `test_path_shape_guard` — nothing in `libs/`, `apps/`, `tests/` or `tools/`
  builds a pre-split `logestix/<subdir>` path, `lsx_model_models_dir()` is
  called only from the resolver and the store layer, and no Python tool names a
  store root at all.
- `test_index_layout` — `layout` is present, the retired per-model tag must not
  come back, and golden readers are exempted by **class** rather than by file
  name (a file-name list is how the fourth gate tripped it on landing day).
- `test_index_fields` — a registry of the fields whose absence is a hard load
  failure, guarded in three narrow directions and failing **closed**. It
  immediately caught two required keys a manual audit had missed, which is the
  argument for a registry over a scan (four successive scans produced four
  different dead-key lists).
- `test_storage_roots`, `test_storage_artifact`,
  `test_storage_artifact_writer`, `test_storage_verify`,
  `test_load_codec_gate`, `test_hardware_target`, `test_bootstrap_artifacts`
  (the contract on real bytes: deep re-digest, self-sufficiency, admission on
  `sm_86`/`sm_87`/cpu versus `sm_120`/`sm_121`), `test_model_identity`,
  `test_forge_codec_profile`, `tools/test_lsx_paths.py`.

**Models**

- `gemma-4-12B-it` — 48 layers / 3840 hidden / 16 Q / 8 sliding + 1 global KV /
  15360 MLP, its own passport and `kType` over the shared dense body. Real
  weights: SelfCheck `**Paris**` x3 bit-exact `31d7a1672d89ccdc`, CODE 3/3,
  DET 3/3, MCP 3/3 byte-exact, FSI 2/3 (see *Known issues*). Throughput
  59.85 t/s auto / 48.77 t/s bit-exact at 2048 tokens, TTFT ~283 ms, 12.0 GB
  resident.
- `convert_residual_plane` as a **per-model manifest field**. One converter now
  serves both dense Gemma-4 sizes and the second NVFP4 plane's cost is
  proportional to the model: +5.7 GB at 12B (12.0 GB total, fits a 32 GB card)
  versus ~33.7 GiB at 31B, which does not. The value travels manifest ->
  generator -> `ModelRow` -> `ModelIdentityFor` -> `GemmaDenseConvertOptions`,
  and the converter **records what it wrote** in `model.index.json`
  (`"residual": "attn+mlp" | "none"`), so an index cannot claim a plane the tree
  does not hold.
- Placeholder-directory recognition (`ListPlaceholderDirs`): an evicted
  checkpoint's empty directory now says "the checkpoint is not downloaded"
  instead of advising the operator to check a spelling that is correct. Store:
  48 directories over 23 orgs — 39 checkpoints + 9 placeholders.

**Docs**

- `docs/model-reports/2026-11-28-Gemma-4-12B-IT.md`, the codec-contract design
  and its 25-task plan, the MCP design spec, and the reference to the fourth
  gate in the repo map.

### Changed

- **Breaking:** the model registry mirrors the store —
  `models/<org>/<model>.json` with `vault { org, dir, env }`,
  `preferred_profile`, and `profiles { <name>: { status, artifact, codecs,
  codec_mask, target, gates } }`. 48 rows over 22 orgs. Two machine-checked
  rules keep it evidence rather than decoration: `built` **requires** a 64-hex
  digest, a positive byte count, codecs, a hardware target and a dated verdict
  per gate; `not-built` may carry **nothing but notes**, so a verdict can never
  outlive the tree it described. The other 45 rows are `not-built` by fact.
- **Breaking:** `ModelRoot()` resolves the **artifact**
  (`<artifact root>/<org>/<dir>/<profile>`, env override still winning), not the
  checkpoint. This is what makes the registry true: the whole real-weight row
  for a model now runs with **no per-model environment variable set**, which was
  previously impossible.
- **Breaking:** the artifact path mirrors the checkpoint's, so moving between
  them means changing only the root —
  `<source root>/<org>/<model>` versus
  `<artifact root>/<org>/<model>/<profile>`. The profile directory is the
  artifact; the `logestix/<subdir>` segment is gone from 538 sites in 226 files.
- `ModelBase::BeginLoad` runs four stages instead of loading the tokenizer
  directly: `RESOLVE -> DECLARE -> GATE -> REBIND`. The ordering is the
  contract — resolution precedes the tokenizer because the tokenizer lives
  inside the artifact, and the rebind is last so a refused model cannot leave a
  mutated config for a retry on another target to resolve wrongly. A refusal
  names the missing codecs, the target **and** the profiles of that model this
  device *can* run.
- Codec classification is **shape-first**: a dense NVFP4 file carries the dtype
  it was quantized *from* (BF16), so trusting `dtype` mislabelled every
  quantized plane — the first real conversion declared `mask=2` while holding 40
  NVFP4 planes. `VerifyArtifact` and `ScanArtifactTree` now read the schema
  shape and fall back to `dtype` only for a 4-column pinned schema.
- Sibling identity moved to the layer that owns it:
  `ModelBase::IdentityAllows` compares the caller's `cfg_.model_type` against
  `artifact.fb` once for all families, instead of ten hand-written tag
  comparisons. Proven non-vacuous on the pair that needs it — `hy-memory` and
  `hy-simulmt` share a tower, and the retired tag was the only thing separating
  them, so the parent's loader would have answered as the sibling.
- One dense Gemma-4 body, one passport per checkpoint:
  `gemma_dense_constants.h` keeps only the shared types, and
  `gemma_dense_12b_constants.h` / `gemma_dense_31b_constants.h` hold the
  numbers. Arithmetic constants are **data from the tree that was loaded**
  (`embed_scale = bf16(sqrt(hidden))` — 62.0 at 3840, 73.5 at 5376;
  `attention_scale = 1.0`), because a shared literal is how one sibling ends up
  scaling every embedding by 1.19. A missing geometry field is a parse failure,
  not a default.
- Tests, perf rows, app defaults and Python tools resolve model paths **through
  the registry** (`SourceDirFor`, `ConvertedDirFor`, `tools/lsx_paths.py`),
  never from a store literal. Five helpers that returned the converted tree
  while being called `VaultRoot()` were renamed `ConvertedRoot()`; in this
  schema `vault` is the read-only source store.
- `FindConvertedTrees` detects a tree by `artifact.fb`, not by directory name —
  the last place in the tree that did.

### Fixed

- **38 sites built `<root>/<Model>` and dropped the org**, naming a directory
  that never existed: every one of them reported "the weights are not on disk"
  while the weights sat one level down. With it, 46 perf rows joining
  `perf.vault_subdir`, 15 Python tools that froze the root in a `default=`, 11
  passports and 29 parity fixtures carrying dead roots
  (`/mnt/llm_models/models/…`, `/mnt/fast_storage/huggingface/…`), two of which
  had not existed since 2026-10.
- `Resolve` accepts `<org>/<model>[/<profile>]`. An explicit profile is a
  **choice** — `Qwen/Qwen3.5-9B/bf16` reports "no profile 'bf16'" and never
  falls back to the nvfp4 sibling — and the org is part of the name, so
  `WrongOrg/Qwen3.5-9B` is refused instead of resolving to Qwen's tree by
  matching the leaf, which is the whole reason the store is nested.
- Artifact self-sufficiency: sidecars were looked for inside the artifact, where
  no converter writes them, so the copy step never ran on any real tree.
  Resolved from the source checkpoint first, with
  `ArtifactSpec::chat_template_text` for checkpoints such as `phi-4` that carry
  the template inline in `tokenizer_config.json` — recording `""` for a
  checkpoint that does have a template is a provenance loss, not honesty.
  `chat_template_sha256`, written since day one and compared by **nobody**, is
  now verified: a recorded template that is absent, or whose bytes moved, is a
  refusal.
- `VarloopTopologyMatches` returned `true` on synthetic geometry **before**
  checking the varloop flag, so a fixed-pass tree was accepted by the varloop
  row. The escape now sits after the capability check and before the numeric
  ones: a fixture may be 8 layers wide and declare 2 passes, never a different
  *kind* of checkpoint.
- Five loaders still read a retired `format` tag out of `top.error_msg`,
  re-wrapping a real layout refusal as "unsupported index format" and clearing
  every other topology error before anything could read it.
- `test_qwen_dense_kv_cache` had been **dead, not merely fragile** — it read
  `/mnt/llm_models/models/Qwen3.5-9B`, gone since 2026-10, so it SKIPped forever
  and read as "weights absent". It runs and passes now.
- `test_model_runtime` recovered its root by calling `parent_path()` twice,
  which after a path rewrite returned `temp_directory_path()` itself, so its
  cleanup tried to `remove_all("/tmp")`.
- `test_ctest_labels_guard`: a `)` inside a comment ended a helper's parsed
  body, so a correctly labelled target read as unlabelled; and the skip-code
  check understood only the literal `set_tests_properties(...)` spelling, not
  the helper's own `SKIP` keyword. It also now links the abseil symbols
  `StrJoin` needs — under clang (the AOCC Release tree) it had never run at all,
  because only GCC's inlining hid the missing reference.
- `mcp_capture_all.py` called `str.endswith` on `Path` objects, so its "real
  checkpoint versus empty placeholder" test could never run.
- `deepseek_moe_repack` spliced the new layout value with
  `regex_replace("\" + "2")` — group 12, which is empty — silently deleting the
  field; `kimi-k3` now tells K3 from K3.1-Pro by the index's own `indexer` flag
  instead of a format tag.
- `Resolve()` shared one `std::error_code` across three nested directory
  iterators, so a failure reading one model directory aborted the search for
  every other model.
- CODE logged its raw answer unescaped, truncating the one-line verdict for
  every line-oriented reader — the same bug DET had already documented.
- Gemma: the `gemma4_unified` ballast is claimed as stored-and-counted instead
  of unclassified, and the NVFP4 triple names its codec instead of the retired
  `U8` spelling (verifier rule D1 rejected the whole tree at publish).
- The reported version was a hand-written literal: `version()` printed
  `logestix v0.1.0` from `common.cpp`, while `version.h.in` was being generated
  from `project(VERSION ...)` and was included by **nobody** — so every binary
  announced 0.1.0 at tags v1.0.0 and v1.0.1. It now reports the generated
  `LSXCOMMON_VERSION_STRING` through `lsxcommon::version_string()`, the project
  declares `1.0.2`, and a test checks both halves — the header against
  `project(VERSION ...)`, and that no source file spells a version literal
  again — because each half looked plausible on its own.

### Removed

- `LegacyDir()`, `kModelRootBase` and the `lsx_model_models_dir()` forwarder.
  A root the binary invents is a path the operator never chose, and with the
  org-nested store it does not even fail loudly — it points at
  `<root>/<org>/<model>` for a root holding nothing, so every model reads as
  "weights absent" when the real problem is that no store was configured.
  `LSX_MODEL_ROOT` is still honoured as the pre-split spelling of the source
  root, second in precedence, and is **not** a default either.
- 18 per-model `format` tags (11 of them dead) and 21 dead `kFormatTag`
  constants, replaced by one integer `layout` generation with no fallback:
  a missing or different `layout` is refused with both numbers named.
- `perf.vault_subdir` / `LSX_PERF_VAULT_SUBDIR` — a second spelling of
  `vault.dir`, byte-identical in 45 of 47 manifests. The generator now refuses a
  row that re-declares it.
- The legacy-tree fallback in `lsxforge --verify`: it refuses a path without
  `artifact.fb` instead of falling back, because there is no legacy tree any
  more.

### Known issues

- **`gemma-4-12B-it` FSI-02 is red, and it is the source's coin flip, not the
  kernel's.** At the fork the source checkpoint itself prefers `1` (21.61) over
  `Rate` (21.05) — a 0.556-logit margin — so an ~8-bit body can move it.
  Measured rather than assumed: host relL2 0.0926 -> 0.0049 with the residual
  plane, verdict unchanged. Recorded as `R22`; closing it needs an operator
  decision (re-capture at a stable protocol, or >8 bits, ~25 GiB).
- 9 rows declare `golden_debt.mcp` pending checkpoint restoration.
- `baidu/ERNIE-5.5-Flash-Base-BF16` is a complete download with no registry row
  (23 org directories on disk, 22 in the registry) — recorded as `W`.
- `int8-w8a16` is declared and refused, not implemented; nothing produces a
  `bf16` profile yet (`--codec-profile bf16` is refused at the end of a full
  conversion), and profile selection is by `preferred_profile` rather than by
  "best compatible profile for this GPU".
- Pre-existing and unrelated to this release: `test_deepseek_moe_loader`,
  `test_deepseek_moe_pro_loader` and `test_gpu_perf` go red only inside a
  parallel sweep (the documented `I2` VRAM probes; each passes at `-j1`), and
  `tools/check_open_tasks.py` reports `G5` and `V` as both live and retired.

## [1.0.1] - 2026-11-27

39 registered models became **47**, eight of them new, and the duplication audit
that had been running since v1.0.0 closed. 121 commits.

### Added

- Eight model ingestions, each through the full lifecycle (converter, loader,
  kernels, passport, tool bridge, SelfCheck / FSI / CODE / DET, perf row):
  - `GigaChat4-708B-A41B` — 710.3 B params, 720 GB FP8 -> 379 GB NVFP4
    (361 GB experts, 14 GB dense, 4.6 GB MTP); 64 decoder layers: 3 dense FFN +
    61 MoE of 256 top-8 experts, 16 gated MLA layers carrying the DSA indexer,
    48 GatedDeltaNet layers. The family core takes an explicit ingest
    expectation (`Gc4IngestSpec` / `Gc4FrozenExpect` / indexer dims) instead of
    reading the 37B passport, so a sibling needs no edit to the first model, and
    experts flush layer by layer during conversion because 387 GB resident in one
    map is an OOM, not a slowdown. SelfCheck PASS x3 bit-exact ("Paris").
  - `GigaChat4-37B-A4B` — hybrid GatedDeltaNet + DSA MLA + MoE.
  - `Hy4-flash` — hybrid sparse/SWA MLA, LatentMoE, iHC.
  - `inkling` — the family base (dense + routed NVFP4, shared-sink experts) with
    its own frozen passport, naming token, native tool codec and real-tree
    numeric probe.
  - `inkling-2-mini` — the looped `inkling2_loop` member: per-pass KV and conv
    slots, loop controllers, mixed-codec experts held device-resident, and a
    3-pass generation pipeline at 34.1 t/s.
  - `tml-d24-varloop-research` — the `is_varloop` sibling: runtime pass count
    instead of a compile-time one, source-captured goldens, 33.98 t/s.
  - `muse-glimmer-30b` — gated attention, NoPE, centered norms, softcap head,
    ATEM conversation and tool bridge; FSI golden captured at
    `reasoning_strength=low`, which closed `R21`.
  - `DeepSeek-V4.1-Flash-1017` — a `v4.1-flash` sibling variant.
- The duplication audit's phases 3-7 closed across all 41 models registered
  when it ran, with bit-identical behaviour as the criterion and net −4.3k LOC:
  the AttnRes depth mixer shared by alice/kimi-k3, one grid-stride cast kernel
  per direction in `lsx_kernels_common.cuh`, tool-format JSON helpers in
  `lsxcommon::tools`, the qwen/ornith MoE loader and generation driver templated
  on the passport (`lsx_moe_load`, `lsx_moe_inference_pipeline`), and nemotron
  lightning/ultra kernels + expert cache shared. New instrument
  `tools/dedup_scan.py` (kernel dup groups 52 → 21, host groups 26 → 7). Reports:
  `docs/open-tasks/2026-11-20-kernel-primitives-closed.md`,
  `docs/open-tasks/2026-11-20-dedup-full-audit-closed.md`.
- ATEM answer-channel selection for the FSI, CODE and DET parity gates, plus
  per-prompt **resumable** FSI capture, so a gate that dies on prompt 3 does not
  re-run prompts 1 and 2.
- `docs/OPEN_TASKS.md` became a routing index over `docs/open-tasks/live/`
  instead of one growing document.
- A memory-leak audit: `A3.1`-`A3.6` fixed and `A3.7`-`A3.9` filed.

### Changed

- Bumped simdjson v5.0.6 -> v5.2.0 (submodule `third_party/simdjson`, commit
  `a0d5ad97…`; the `test_core.cpp` version guard now asserts 5.2.0). On-demand
  correctness fixes upstream (malformed-value escapes, incomplete-JSON key
  cuts, `at_pointer` result handling); license texts unchanged.
- Bumped cpp-httplib v0.63.0 -> v0.66.0 (FetchContent pin `v0.66.0`; the
  `test_core.cpp` `CPPHTTPLIB_VERSION` guard now asserts 0.66.0).
- The README stopped being a second model catalogue: the register of models is
  `docs/MODELS.md`, generated from the manifests.

### Fixed

- `GigaChat4`'s DSA indexer rotated by `2*pos` instead of `pos`, because the
  decoder handed it an already-advanced rope pointer. Invisible below
  `index_topk` (where the selection is the identity), wrong above it, and
  out-of-bounds past position 2048. The shipped 37B's hashes are unchanged.
- The GigaChat4 converter classified its VRAM profile without the depth
  argument, so on a deeper checkpoint 30 of 61 MoE layers read as MTP ballast.
- `Load()` sized the expert slot cache before the fixed-size KV, whose 4 GiB
  reserve is smaller than this member's 5 GiB MLA KV at the 4096 session.
- `GigaChat4`'s `GatedNorm` gated on the unscaled state.
- `Hy4-flash`'s iHC post term multiplied the pre-norm MoE sum.
- Inkling's routed `w13` is row-interleaved, and its residual / conv / down / wo
  paths are FP32.
- Mixed-codec expert trees are verified rather than assumed to be NVFP4, and the
  inkling router dots, top-k selection and loop `MessageGate` are parallelised
  across rank rows.
- Four leaks on error paths: `EnsureWorkspace` released nothing when a chain
  failed, `XingSession` did not own its teardown, `RunKimiGeneration` leaked its
  per-call scratch on non-happy exits, and loaders kept partial allocations when
  they failed.
- The reported varloop pass override now names the checkpoint's declared count
  instead of silently disagreeing with it.
- ASCII-only string literals in the muse passport and converter, which AOCC
  refused with an escape warning.

## [1.0.0] - 2026-11-16

**LogestiX Synthesis v1.0.0 — Open-Source Sovereign C++20/CUDA Inference
Engine.** The first tagged release: 1987 commits of history, 39 registered models.

### Added

- `LSX_MODEL_ROOT` environment override for the model vault root
  (`libs/lsxcommon/src/path_registry.cpp`).
- `THIRD_PARTY_NOTICES`, `DEPENDENCIES.md` and a first-party license guard test.
- This changelog.
- Between-target GPU cooldown for `test_perf_baseline`: `perf::CoolDownGpu`
  (`libs/lsxcommon/src/gpu_power.cpp`, NVML read + a plateau wait) runs before
  each perf target, so a heat-soaked card no longer reads ~4% low and
  false-DEGRADEs against the references (`docs/OPEN_TASKS.md` §W).
- `LOGESTIX_BUILD_APPS` / `LOGESTIX_BUILD_TOOLS` / `LOGESTIX_BUILD_TESTS`
  switches so logestix can be consumed as a dependency without building the
  sibling applications, tools or the engine test suite.

### Changed

- Consolidated the duplicated dense-decoder kernels: a new model-neutral
  `lsxcommon::dense` layer (`lsx_dense_inference.{h,cu}`) now owns RMSNorm,
  full-dim RoPE, causal GQA attention (with the split-KV path), fused split-QKV
  and fused SwiGLU; granite, granite-switch and phi keep their layer drivers
  and delegate through their existing `RunGranite*`/`RunGraniteSwitch*`/`RunPhi*`
  entry points. Net -729 lines in `libs/`, -206 in `tests/`, zero behaviour
  change (`tools/dedup_provenance.py` proves the kernels moved verbatim;
  `logits_hash` unchanged on all three models).
- Bumped Apache Arrow 26.0.0 -> 26.0.1 (FetchContent pin `apache-arrow-26.0.1`;
  the IPC reader now returns `Invalid` for a malformed map array instead of
  crashing — GH-54936. No new APIs in our IPC/io/CUDA surface, so no call site
  changed).
- Bumped simdjson v5.0.5 -> v5.0.6 (submodule `third_party/simdjson`; the
  `test_core.cpp` version guard now asserts 5.0.6).
- Bumped cpp-httplib v0.61.0 -> v0.63.0 (FetchContent pin; the `test_core.cpp`
  `CPPHTTPLIB_VERSION` guard now asserts 0.63.0).
- Bumped Apache Arrow 25.0.1 -> 26.0.0 (FetchContent pin `apache-arrow-26.0.0`;
  Arrow now bundles Boost 1.92.0 and xsimd 14.2.0).
- Bumped simdjson v4.6.11 -> v5.0.5 (submodule `third_party/simdjson`; the
  `test_core.cpp` version guard now asserts 5.0.5).
- Bumped cpp-httplib v0.58.0 -> v0.61.0 (FetchContent pin; the `test_core.cpp`
  `CPPHTTPLIB_VERSION` guard now asserts 0.61.0).
- Bumped Catch2 v3.16.0 -> v3.16.1 (FetchContent pin; the `test_core.cpp`
  `CATCH_VERSION_PATCH` guard now asserts 1).
- NVIDIA CCCL is no longer a submodule: it is taken from the CUDA toolkit
  bundle (`<include>/cccl`) and **band-guarded** (configure-time in the root
  `CMakeLists.txt` + `test_core.cpp`). This removes the `-I` shadowing that made
  every `.cu` — including the toolkit's own transitively-included `<nv/target>` —
  compile against our copy, which could silently invert on a toolkit bump. The
  brief 3.4.2 -> 3.5.0 submodule bump is superseded by this.
- Translated `AGENTS.md`, `.opencode/skills/*` and documentation to English.
- Removed vendored NVIDIA documentation dumps; they are now referenced from the
  `nvidia-cuda-docs` MCP (`docs/NVIDIA_DOCS.md`).
- Added `abseil-cpp` to the README dependency table.

### Removed

- Tracked CTest artifact `Testing/Temporary/CTestCostData.txt` (now gitignored).
- `third_party/cccl` submodule — CCCL now comes from the CUDA toolkit bundle
  (band-guarded at configure time).
