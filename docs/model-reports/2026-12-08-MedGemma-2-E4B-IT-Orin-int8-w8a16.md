# MedGemma 2 E4B IT — `int8-w8a16` on a Jetson Orin NX (2026-12-08)

Model: `google/medgemma-2-E4B-it` (`Gemma4ForConditionalGeneration`, `model_type:
gemma4`), 42 layers, 2560 hidden, Per-Layer Embeddings, KV sharing on the last 18
layers, tied embed/lm_head.
Profile: **`int8-w8a16`** — the only encoding a GA10x part executes.
Device: **Jetson Orin NX 16 GB** (sm_87, JetPack 6.2.1 / CUDA 12.6, 15 W,
aarch64).
Branch: `feat/medgemma-2-e4b-int8-orin`.

The NVFP4 row for the same checkpoint (RTX 5090, `docs/model-reports/2026-12-06-
MedGemma-2-E4B-IT.md`) is unchanged and was not re-measured. This report is the
second product of the same checkpoint, not a revision of the first.

---

## 1. What was produced

| | |
|---|---|
| artifact | `~/lsx_store/artifacts/google/medgemma-2-E4B-it/int8-w8a16` |
| tree | **7 517 314 491 B = 7.00 GiB** |
| `artifact.fb` | 6 184 B, sha256 `d77918784cc400e724f2ae3a28002f9b6ea371dfa5c472bfb37d471b21a43244` |
| planes | 45 files, `footer_ok=45`, deep audit 191 MiB, **problems=0** |
| mask | `declared_mask=10 actual_mask=10` |
| content | 42 decoder layers, 1 010 pinned records, 1 411 vision tensors and 54 dead KV-shared weights stripped |
| resident at load | ~7.0 GiB (the tree itself; nothing is dequantised at load) |

The size was predicted before the conversion from the checkpoint header alone:
7.518 G **text** parameters → 7.00 GiB of int8 codes plus one f32 per output row
(1 879 040 rows = 7.2 MiB of scales). The artifact matches that arithmetic to two
decimals, which makes it the one number in this report that was known in advance.

**Why mask 10 and not 11.** `DeclaredPlanes(int8-w8a16, kDense)` publishes
`f32|bf16|int8` because that table serves every dense family. This one stores its
norms and `layer_scalar` as BF16, and a `<name>.scale` companion establishes no
codec bit of its own (`IsCompanionName`), so the tree holds no F32 plane at all.
The emitter's cross-check is one-directional (scan ⊆ promised) and passes either
way, so the manifest records the **measured** mask and `--verify` reports
`declared=10 actual=10`.

---

## 2. Gates on the board

All read the historical un-suffixed goldens; every gate logs that:

```
golden: .../fixtures/<kind>/medgemma-2-e4b-it.json (profile 'int8-w8a16',
        no profile-specific file: using the historical golden)
```

| gate | result | evidence |
|---|---|---|
| SelfCheck | **PASS** | `The capital of France is **Paris**.`, top-1 818, 3 cycles bit-exact, `logits_hash=34e0ac94296b2fdb` |
| tool round-trip | **PASS** | `get_weather{"city":"Paris"}` |
| FSI | **3/3** | FSI-01/02/03 |
| CODE | **3/3** | |
| MCP | **3/3** | `exact=true` on all three JSON-RPC 2.0 payloads |
| DET | **2/3** | DET-02 `expected='CATASTROPHIC' extracted='CRITICAL'`, `deterministic=true` |
| perf | **3.91 t/s** (perf), **3.91 t/s** (r3) | ttft 1429 / 1405 ms, 2048 tokens |

The selfcheck target now pins `LSX_SELFCHECK_EXPECT_HASH=34e0ac94296b2fdb`, and
that was verified by running the target **through ctest**, not by reading the
generator.

**DET-02 is source parity, not a defect.** The prompt names `CATASTROPHIC` in its
Expected Template while constraining the answer to a word beginning and ending
with `C` — `CRITICAL` satisfies that constraint too. The SOURCE prefers `CRITICAL`
by +0.750 logits at the fork, the engine reproduces the source, and the NVFP4 row
of the same checkpoint records the identical cell. The golden is not rewritten;
the cell is recorded as debt with its reason, and this run reproduces it
independently on a different profile and a different device.

**The int8 hash is not the nvfp4 hash, and must not be.** `34e0ac94296b2fdb`
against `64ba77f179be0934`: another profile, another accumulator, another device.
Neither value is a regression of the other, and each profile keeps its own verdict.

**Perf comparison, stated carefully.** 3.91 t/s comes from the 18-word "history of
computing" essay at 2048 tokens; the other three `orin` rows (cosmos-edge,
qwen3.5-9b, granite-switch-4.1-8b) use the short "The capital of France is"
prompt, so the numbers are **not** directly comparable. Against the
bandwidth-scaled expectation — qwen3.5-9b is 2.86 t/s for an 11.0 GB tree —
7.00 GiB predicts ~4.5 t/s, and 3.91 is within that envelope. Power is not
reported: this board's NVML exposes no sample (`power_samples: 0` means not
measured, not zero watts).

Both rows were written by the harness, and the sweep's second perf run re-seeded
`r3` from 3.90 to 3.91: `JudgePerf` returns `kUpdate` on ANY improvement
(`actual > baseline`), so the reference moves upward monotonically whenever the
target is re-run on a good card. That is the tree's own rule, not an edit — worth
naming because two different numbers for one row would otherwise look like a
hand-tuned baseline.

---

## 3. What the second encoding exposed

Four green stores — convert, load, kernels, model — were all green while the
profile could not run, and the reason is one class of defect repeated at six
sites: **the code answered "is the NVFP4 handle there" where the question was "are
the weights resident".** None of them fails to compile, and none is visible on an
nvfp4 artifact.

| site | asked | consequence |
|---|---|---|
| `LoadGlobal` | required `global_nvfp4.arrow` | an int8 tree has no such file: profile unloadable while appearing complete |
| layer completeness | "is the NVFP4 triple there" | an int8 layer marked incomplete with its weights on the device |
| `RunGemmaDenseGeneration` entry | `pw.embed.d_packed` | a fully loaded tree refused at startup: `embed/head/final-norm missing` |
| `compute_ple` | `ple.*.d_packed` | the packed PLE table — the tensor this profile exists for — unreachable |
| `post_per_layer_input_norm` lookup | `complete(ple_gate)` | the norm never uploaded; the decode refused the first layer |
| `VramTensorInfo.rows` | left 0 | the estimate under-billed 1 879 040 × 4 = 7.2 MiB of scales |

Two of those (the last one and the norm lookup) were found by **auditing the class
after the fact**, not by a failing run — which is the argument for reading a defect
class to its end instead of fixing the next symptom.

**One real defect hit both profiles.** `project()` named its parameters
`rows`/`cols` (the NVFP4 pair's spelling) and handed them to `WeightGemmShape` as
`{seq, cols, rows}` — transposed. `RunWeightGemm` rejected the shape, so the
**nvfp4** path would have failed identically. It is invisible to the kernel tests
because those call `RunWeightGemm` directly with a correct shape; only the
end-to-end model stage exercises the layer composition.

**The load defect.** `LoadGemmaDensePinnedWeights` never called
`ReleaseFilePages`, which the three int8 profiles already shipping on this
hardware (granite-switch, qwen, phi) all do. On a Jetson the device pool and the
page cache are one physical memory, so a loader that mmaps a 7.00 GiB artifact and
then cudaMallocs its weights asks for the tree **twice**. The failure does not
look like a size problem:

```
arena alloc failed: out of memory requesting 90561536 B with 7577350144 B free
```

A 90.5 MiB request refused against 7.06 GiB "free" is a statement about which pool
the allocator can reach. Four standalone probes ruled out the obvious causes
first — CMA exhaustion (`CmaFree` 13.9 MiB of 256 MiB, yet 8 MiB…1 GiB and 4 GiB
single allocations all succeed), request size, allocation order (the converter's
exact sequence, cold and warm, with and without a 5.25 GiB host buffer), and
mmap-then-allocate (the 3.28 GiB `global.arrow` mapping plus a 3 360 MiB arena).
Every isolated reproduction succeeded, which pointed at accumulated state. Fixed by
releasing the globals' pages once the tables are uploaded, and per layer by
scoping the Arrow views so the mapping dies before the pages are dropped.

**Why four green synthetic stages missed it:** the fixture tree is 281 KB. Asking
for the artifact twice is free at that size and fatal at 7.00 GiB against a
15.29 GiB pool.

**The conversion's memory behaviour, before and after the streaming fix.**
Originally: six attempts failed with `int8 quantisation failed for
embed_tokens_per_layer.weight`, the seventh succeeded, same binary and same input.
A successful run measured **9.69 GiB peak RSS** — over the design's own 9.5 GiB
ceiling, which is what made the outcome a coin flip.

The source is now streamed instead of materialised: `Int8SourceRowBytes` /
`Int8BlockRows` / `QuantizeRowBlockToPlane` split the quantiser so a caller that
owns the file plumbing never holds the tensor, `ReadTensorRowRangeChecked` reads one
row window with the whole-tensor reader's own validation, and the converter defers
its read, streams the int8 branches (the PLE table goes in 32 blocks of 8 320 rows,
255 MiB window each), and drops the source shard's cached pages once per layer.

Measured after: **9.54 and 9.67 GiB on two consecutive successful runs**; all 45
Arrow planes byte-identical to the previous tree, and the logits unchanged
(`34e0ac94296b2fdb`). `artifact.fb` differs only by build timestamp.

Stated plainly, because the numbers are not a clean win: the peak barely moved.
Removing the 5.25 GiB source copy removed a real CAUSE OF INSTABILITY, but not the
dominant term, which is the OUTPUT — the codes for both gather tables must be held
before an Arrow batch can be written. That is a different fix (a block-wise writer
or a chunked column) and it is NOT done. Two successes after six failures is a
plausible improvement, not a demonstrated one.

---

## 4. Support is dual, and the rank decides

Both profiles are `built`, each on its own device, each with its own gates:

* `nvfp4` — `nvidia:sm_120`, mask 34, selfcheck `64ba77f179be0934`, FSI/CODE/MCP
  pass, DET 2/3;
* `int8-w8a16` — `nvidia:sm_87`, mask 10, selfcheck `34e0ac94296b2fdb`, FSI/CODE/
  MCP pass, DET 2/3.

`CodecProfilePreference()` is `{"nvfp4", "int8-w8a16", "mxfp8", "bf16"}`, so a
5090 selects **nvfp4** where both artifacts exist, and the sm_87 codec gate
refuses nvfp4 by capability (no FP4 tensor core) before the rank is consulted.
`preferred_profile: int8-w8a16` in the manifest is a **pin selector** for this
board's selfcheck hash, not a statement about which profiles are supported — the
`qwen3.5-9b` shape.

`bf16` is refused for this pipeline by name: the smallest member's text weights are
14.00 GiB against a 10.55 GiB allocatable pool, so a bf16 tree would be published
and could never be gated.

---

## 5. Verification actually run

| what | result |
|---|---|
| `test_gemma_dense_e4b_convert` | 324 assertions (synthetic) |
| `test_gemma_dense_e4b_loader` | 383 / 7 cases |
| `test_gemma_dense_e4b_kernels` | 1 296 / 8 cases |
| `test_gemma_dense_e4b_model` | 146 / 6 cases, 1 skipped (reads the real checkpoint config) |
| `test_int8_quant_blocked` | 539 (blocked output bit-identical to one-shot) |
| `test_storage_select_profile` | nvfp4 leads on sm_120, int8-w8a16 on sm_87 |
| `ctest -L "^model-medgemma-2-e4b-it$" -j 1` | **10/10 targets ran, 9 passed, 1 failed (DET)**, 1292 s |

The label sweep is the whole row, and every one of the ten declared targets
executed — none skipped. That matters more than the 9/10: a gate that SKIPs
reports green in a summary while having loaded no weight, and the only red here is
the one the manifest declares (`gates.det`).

**Not run, and why:** the `linux-debug` (Debug) tree does not exist on this board —
a Debug build of 774 targets on 4 cores is hours, and the ingestion protocol puts
real-weight gates on the Release/AOCC tree. The `fast` guard sweep was therefore
run on `build/jetson-orin-release`, not the Debug preset. The label **sweeps** for
other models (`linux-debug-inference`, the 350-target device sweep) were not run:
they cannot reach this diff and would hold the GPU for hours.

**Cost driver, recorded because it shaped the session:** an unfinished `ninja`
build — killed, timed out, or simply failing to compile — truncates
`build/<preset>/.ninja_deps`, and every later invocation then discards its progress
proof and rebuilds all 236 targets (~20 min). Overlapping ninja processes in one
build directory do the same. Six full rebuilds happened before that was diagnosed;
none was caused by the board being slow.

---

## 6. State

Delivered: dual-profile support, a real artifact, all five parity gates plus the
tool round-trip measured on the board, harness-seeded perf rows, and the registry
entry written from those measurements.

Open, in priority order:

1. **The conversion's peak is still ~9.6 GiB** — the source copy is gone, the
   OUTPUT vectors are not. A block-wise writer for the codes column is the next
   step; the flakiness it causes is reduced (2/2 runs) but not demonstrated gone.
2. **DET-02** stays red as source parity; it is the same cell the nvfp4 row
   records.
3. **No release note yet** for the two device-side diagnostics added here
   (`RunWeightGemm` shape mismatch, `int8_quant_convert` allocation-stage) — both
   are cheap and both would have saved a rebuild cycle.
