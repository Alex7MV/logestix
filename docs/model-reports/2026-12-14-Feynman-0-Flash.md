# Feynman-0-Flash — NVFP4 ingestion report (2026‑12‑14)

Model: `benchflow/Feynman-0-Flash` (`architectures: Glm5NextForConditionalGeneration`,
`model_type: glm5_next`), 45 layers (34 KDA linear-attention + 11 DSA sparse MLA)
plus MTP layer 45 (stored-not-applied), 4096 hidden, 288 routed experts top-8,
tagged `glm-5.3-flash` / `feynman-0-flash` siblings. Converted on 2026‑12‑14 to the
vendor-neutral NVFP4 profile on an RTX 5090 (32 GB, sm_120, CUDA 13.5).

---

## Publish-ready post

### Notes from a LogestiX NVFP4 port of Feynman-0-Flash on a single RTX 5090

**What was converted.** The 613 GB BF16 checkpoint — BenchFlow's agentic-RL
fine-tune of GLM-5.3-Flash, shipped as 62 shards plus a redundant 14.6 GB rank-32
LoRA `adapter/` — was ingested into a **171 GB** NVFP4 text artifact (183.07 GB on
disk): 45 decoder layers (KDA q/k/v/o and DSA MLA projections, the 288-expert
top-8 MoE with shared expert, the three dense MLP layers, mHC hyper-connection
arrays, routers, DSA indexers, the vocabulary table and final norm), the
tokenizer and the chat template. **347 multimodal tensors** (`model.visual.*`:
24 vision blocks + merger + patch embed + downsample + post-LayerNorm) were
identified, counted in `model.index.json` as `skipped_visual_tensors: 347` and
stripped; the MTP layer 45 carries 13.84 GiB of BF16 weights which are stored on
disk and never pinned by the loader.

**Lineage: the root IS the fused model.** The release ships both the full bf16
weights and the LoRA adapter. Stage-0 measurement (18 tensors across every
class: KDA projections and gating, DSA MLA, routed experts, shared expert,
dense MLP, router, norms) shows the root equals `bf16(dequant(base_fp8) + B·A)`
with relL2 ≈ 1e‑5 and 99.999 % bit-exact BF16 values. The root shards are
therefore converted directly and `adapter/` is never read (it is outside the
safetensors index). The `config.json` text tower is field-for-field identical to
`zai-org/GLM-5.3-Flash` (only the absent `quantization_config` differs, because
this source is BF16), so the family's converter, loader, kernel set and
generation body apply unchanged; the model has its own frozen passport
(`lsxcommon::glm_moe_feynman::frozen`) and registry id (`feynman-0-flash`), and
the converted tree's `model.index.json` records the card name `Feynman-0-Flash`
so path auto-detection resolves it to its own factory key. Loading a sibling's
tree is refused at `Load()` (both directions pinned by test).

**What the checkpoint forced into the engine** (each is a way to get
plausible-but-wrong tokens):

- **BF16 routed experts.** The FP8-format converter required a `weight_scale_inv`
  tile beside every routed expert, shared-expert and DSA/dense projection. This
  checkpoint is uniformly BF16, so the converter's expert pass was extended to
  quantize BF16 sources through the same GPU NVFP4 codec used for the dense KDA
  projections (no scale tiles, no requant). Pinned by a synthetic BF16-expert
  conversion test.
- **Sibling identity is the card name, not the geometry.** GLM-5.3-Flash and
  Feynman-0-Flash share geometry, tokenizer and artifact layout byte-for-byte; the
  index `model` field (previously hardcoded to `"GLM-5.3-Flash"`) is now the
  converted checkpoint's own card name, and both models refuse a tree converted
  for the other.
- **Generation prompt and tool format.** `chat_template.jinja` was diffed
  against the parent's: the template text differs (visible_text branch, `~` vs
  `+`, rewritten tool-result sort block) but renders **byte-identical text and
  ids** through transformers 5.15.1 on single-turn, multi-turn, tool-call +
  response and out-of-order tool-response probes. The native GLM-Flash codec
  (a `<|system|>` tools block and `<tool_call>NAME<arg_key>K</arg_key>…`) is
  therefore the correct one; the tokenizer files are md5-identical to the
  parent's (`tokenizer_kind 8`).
- **Semantics unchanged from the parent** (config-verified): mHC four-stream
  Sinkhorn (20 iters), no RoPE (`mla_use_nope`), DSA indexer top-2048 sparse
  MLA, KDA bounded sigmoid decay gate (`gate_lower_bound = -5`), clamped SwiGLU
  (limit 10), sigmoid noaux_tc router with `routed_scaling_factor = 2.5`,
  `norm_topk_prob`, eos trio `[154820, 154827, 154829]`, MTP never applied.

**Artifact-level defects found in the checkpoint, with suggestions to the
authors** — one:

1. **The root and the adapter both ship the model, and nothing in the root says
   which one a loader should honour.** A naive consumer that applies `adapter/`
   on top of the root double-applies the LoRA delta (the root is *already* the
   fused model — measured relL2 of root minus `base+LoRA` is 1e‑5 against 0.25 %
   for root minus base). *Observed failure mode:* outputs silently drift from
   the reference with a plausible-looking adapter pipeline. *Suggestion:* state
   in the model card that root is fused (the README does, but `config.json` does
   not) or ship the root without the adapter.

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑14,
7 591 196 920 B pinned + a ~20 GiB pinned expert store, 1548 slots):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — bit-exact over 3 cycles, `logits_hash 489da843260a38aa`, top-1 `785`, text continues "…This is a straightforward answer: Paris." |
| tool-call round-trip | **PASS** — native `get_weather {"city":"Paris"}` rendered and parsed on real weights; streaming == tokens, cooperative cancel green |
| MCP payload parity (JSON-RPC 2.0) | **3/3**, byte-exact (`exact=true`) on all three payloads including `-32602` |
| FSI parity | **3/3** |
| CODE parity | **3/3** |
| DET parity (3 runs each) | **3/3**, deterministic |
| artifact verify | **PASS** — 12 479/12 479 files, `declared_mask == actual_mask = 35` (f32/bf16/nvfp4), deep 254 MiB payload audit, 0 problems |
| decode throughput | **28.81 t/s** exact host-CPU placement (28.794 repeat) / **16.19 t/s** device `perf` / **15.42 t/s** `r3` at the canonical 2048-token protocol (TTFT 730.6/1050.34/1084.14 ms, 207.39/198.67/195.83 W avg) |

The device path matches the parent's measured 12.79 t/s (identical geometry,
same expert-streaming bound), as expected for a fine-tune of the same tower.
The host-CPU placement is the throughput lever, and on this family it is
**bit-exact**, not a tolerance-class shortcut.

**Decode throughput pass (2026-12-19, branch
`perf/feynman-flash-decode-throughput`).** The 13.15 t/s baseline was
expert-streaming bound (2.28 GB/step of routed-expert H2D at the 56.6 GB/s Gen5
ceiling). The work moved the routed FFN to the 80-thread host pool over the
neutral hybrid seam, added a fill-once device cache of the most-routed repeat
misses (1 547 slots, ~28–33 % of placements stay on the GPU), made the seam join
stream-ordered, pinned one worker per physical core from sysfs topology, and
rewrote the dense MLA score/softmax and HC Sinkhorn kernels bit-exactly (MLA
462 -> 33 us, HC finalize 12.4 -> 4.9 us). Host arithmetic is the device's:
`RowDotShuffle` reproduces `GemvDotRow` at the device KP split, the host SwiGLU
indexes a 65 536-entry table computed once by the device `expf`, and the ordered
join reproduces the batched weighted sum. Result: `relL2 = 0` on the 2-token
device-vs-`all-cpu` and device-vs-auto probes, the `all-cpu` SelfCheck hash
equals the device hash `489da843260a38aa`, and all 11 model targets pass.

The faster tolerance-class `RowDotFast` was measured at 40.5 t/s at 2048 tokens
and **rejected**: its all-cpu final-logits rel-L2 is 0.166 and FSI fails under
automatic placement. The production row is the exact 28.81 t/s (28.794 on the
repeat, 0.06 % apart).

**One harness defect found and fixed on the way (shared CODE gate).** The first
CODE run read 2/3: CODE-TEST-01 had the model emit the correct minified JSON
immediately after its reasoning close, then echo the prompt and degenerate into
a loop that emitted a second, hallucinated `</think>` with a mutated key
(`fragments` instead of `leaf`). The shared prompt-echo cut resolved "after the
last reasoning close" before cutting the echo, so it kept the hallucinated tail.
The cut now truncates at an echo occurrence that follows a reasoning close
*before* selecting the answer, and the CODE harness — which carried a private
stale copy of the cut — uses the shared implementation. All 132 committed CODE
goldens re-extract unchanged; the new case is pinned in `test_code_selfcheck`.

**What was not measured and why.** Goldens are **template-derived**: the
`glm5_next` architecture has no model class in transformers 5.15.1, so the
source cannot execute locally; the framed prompt ids come from the checkpoint's
own tokenizer and chat template (identical to the parent's goldens because the
tokenizer files are byte-identical and the template renders the same frames), and
`expected` is each prompt set's canonical answer. No long-context run (the
checkpoint declares 1 048 576 positions; 2048 is the canonical perf protocol).
No `bf16` profile — the 32 GB card cannot hold a ~613 GB bf16 tree resident, and
`int8-w8a16` exists for GA10x parts without FP4 tensor cores. The sibling
`glm-5.3-flash` was not re-converted or re-gated here.

---

## Evidence

### Stage 0 design and plan

`docs/superpowers/plans/2026-12-14-feynman-0-flash-ingestion.md` — the triage
table (geometry, tokenizer verdict, ballast count, feasibility), the three
pre-existing defects found in Stage 0 (BF16 routed-expert converter gap;
hardcoded index card name; `A3.8` fixture router-bias record), and the stage list
this report closes.

### Registry and targets

- `models/benchflow/Feynman-0-Flash.json` — the only hand-written row. Every
  target, label, timeout, GPU lock, `SKIP_RETURN_CODE` and environment below it
  is generated into `${CMAKE_BUILD_DIR}/generated/`.
- `python3 tools/gen_model_manifest.py --print-model-targets feynman-0-flash`
  → 11 targets across convert/load/model/kernels/selfcheck/fsi/code/det/mcp/perf.
- `python3 tools/gen_model_manifest.py --strict` → clean.
- `docs/MODELS.md` regenerated (it is the per-model catalogue).

### Convert

```
LSX_SOURCE_ROOT=… LSX_ARTIFACT_ROOT=… lsxforge --glmflash \
    --input feynman-0-flash --codec-profile nvfp4
```

Preflight: `source=598.5 GiB estimate=372.7 GiB free=2452.2 GiB` →
`artifact.fb written: profile=nvfp4 mask=35 planes=12479 (scan: 12479 files,
12479 from the write ledger)`. Tree 183 074 694 462 B.

`--verify` on the published profile:

```
artifact verify: declared_mask=35 actual_mask=35 deep=0 problems=0
arrow verify: files=12479 footer_ok=12479 deep=20 deep_MiB=254 problems=0
```

Provider digest: `sha256(artifact.fb) = 12913ba896b02577ed5a89bfbd708fad042d08e900e9de4389ad772b27dd6ae4`.

Build-side finding recorded here: `lsxstorage` (the SHA-256 write-ledger hash
over every artifact byte) did not link `lsx_tune`, so it compiled at `-O0` in the
Release preset and capped artifact writes at ~45 MB/s (measured: a three-minute
conversion window wrote 4.6 GB). Linking `lsx_tune` (`-O3`) takes the same hash
to ~258 MB/s in isolation; the conversion then ran in ~19.5 min end to end.

### Gates (real weights, Release/AOCC tree)

Serial runs on `build/linux-release-znver4-aocc`, `-j 1`, one GPU workload at a
time:

| target | verdict |
|---|---|
| `test_glm_moe_feynman_convert` | pass — passport vs parent pin, real `config.json` agreement (SKIP when the source is absent), normalizer, BF16-expert conversion, card identity, A3.8 router-bias byte count |
| `test_glm_moe_flash_loader` | pass (inherited; A3.8 fixed in the shared fixture) |
| `test_glm_moe_feynman_model` | pass — factory, synthetic convert→load lifecycle, both-directions card refusal, byte-exact tool frames on the Feynman class |
| `test_glm_flash_tool_framing` | pass (inherited; shared native codec) |
| `test_glm_moe_flash_kernels` | pass (inherited) |
| `test_glm_moe_feynman_selfcheck` | **pass** — Paris ×3, `489da843260a38aa`, top-1 785, tool round-trip, streaming/abort (549.5 s) |
| `test_glm_moe_feynman_selfcheck_hybrid` | **pass** — `LSX_CPU_MOE=all-cpu`, Paris ×3, the **same** `489da843260a38aa`, `bit_exact=true` (531.8 s) |
| `test_glm_moe_feynman_mcp_selfcheck` | **3/3**, `exact=true` (260.7 s) |
| `test_glm_moe_feynman_code_selfcheck` | **3/3** after the echo-cut fix (261.7 s) |
| `test_glm_moe_feynman_fsi_selfcheck` | **3/3** (261.1 s) |
| `test_glm_moe_feynman_det_selfcheck` | **3/3** deterministic (377.5 s) |
| `test_perf_baseline_feynman_0_flash` | **pass** — `perf` 16.19 t/s, `r3` 15.42 t/s (615.6 s) |
| `test_perf_baseline_feynman_0_flash_cpu_moe` | **pass** — exact host placement 28.81 t/s; repeat 28.794 t/s (0.06 % apart) |

Debug-scoped run: `ctest --test-dir build/linux-debug -L "^model-feynman-0-flash$" -j 1`
→ convert / load / tool framing / model / kernels pass; the five real-weight
gates SKIP in Debug (no artifact loaded there) and the perf target SKIPs as a
Debug build, both by design.

### Open items

- `docs/open-tasks/live/models/feynman-0-flash.md` — `F1` goldens are
  template-derived (source arch unregistered in transformers 5.15.1), and `F2`
  records the shared CODE prompt-echo-cut defect found here and fixed test-first.
- `A3.8` in `docs/open-tasks/live/engine-defects.md` is closed by this work (the
  inherited GLM-5.3-Flash fixture's malformed router-bias record).
- The `lsxstorage` `lsx_tune` linkage is recorded in `libs/lsxstorage/CMakeLists.txt`.
