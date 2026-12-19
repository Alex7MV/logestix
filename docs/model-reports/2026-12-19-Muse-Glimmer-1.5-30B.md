# Muse-Glimmer-1.5-30B — NVFP4 ingestion report (2026‑12‑19)

| | |
|---|---|
| Model | `meta-models/Muse-Glimmer-1.5-30B` (`model_type = "muse-glimmer-1.5-30b"`, architecture `MuseGlimmerForConditionalGeneration`, text tower `muse_glimmer_text`; sibling of `muse-glimmer-30b`) |
| Converted layout | NVFP4 dense projections (E2M1 nibbles + per-16 E4M3 block scales + per-tensor F32 global scale for all eight linear projections of every layer); embed, untied lm_head and the norms stay FP16 |
| Source | 59 553 253 376 B BF16, 12 shards, 1436 tensors (627 text + 809 vision ballast); `config.json` `text_config.max_position_embeddings = 1048576` |
| Converted tree | 19 576 208 636 B (18.2 GiB), 55 files, 1459 pinned records, `artifact.fb` sha256 `241287cc174b208f6476f4e119f412aa2f65096182ba18e69dc46c19f9200c40` |
| Hardware | 1 × RTX 5090 (32 GB, sm_120), 768 GB host RAM, CUDA 13.5 / driver 620.73.04, `linux-release-znver4-aocc` |
| Runtime | dense decoder: 52 layers, hidden 6656, 32 Q / 2 KV × 128 gated GQA, [sliding ×3, full-NoPE] × 13, centered pre/post norms, weightless embed norm, softcapped FP16 head; 19.5 GB resident, KV allocated per request |
| Date | 2026-12-19 |
| Reference | `transformers 5.15.1` `models/muse_glimmer` (text tower, eager attention, CPU oracle for goldens) |

**Verdict at a glance:** Muse-Glimmer 1.5-30B is the re-trained sibling of the
30B release: identical text-tower geometry, identical 1436 tensor names/shapes/
dtypes, byte-identical `tokenizer.json`, one new geometry fact (1M declared
context) and a revised ATEM chat/tool template. Converted to a 19 GB NVFP4
artifact on one RTX 5090 and verified on the real weights: SelfCheck Paris ×3
bit-exact (`01c0c0637c8444b4`), native ATEM tool round-trip, FSI 3/3, CODE 3/3,
DET 3/3 deterministic, MCP 3/3 byte-exact, 52.0 t/s (perf) / 52.35 t/s (r3) at
the canonical 2048-token protocol. Two defects were found and recorded: the
earlier download of all 12 source shards was corrupted (716 embedded JSON error
payloads — re-downloaded and sha256-verified before gating), and the 1.5
template replaced `reasoning_strength` with a numeric `reasoning_effort` map.

---

## Publish-ready post

### Notes from a LogestiX NVFP4 port of Muse Glimmer 1.5 on a single RTX 5090

We integrated Muse Glimmer 1.5 30B into a C++/CUDA inference engine (no PyTorch
at runtime) and converted the BF16 release into an NVFP4 artifact for a consumer
RTX 5090. Thank you for the reference modeling code and for keeping the tensor
layout identical to 1.0 — the stage-0 diff against the 30B release is small
enough to state completely, and the deltas below are the ones that silently
change answers if a port inherits 1.0 behaviour.

**What changed from 1.0.** Every one of the 1436 tensor names, shapes and dtypes
is identical; the tokenizer is byte-identical (200,000-entry byte-level BPE plus
2048 special tokens: BOS 200000, EOS {200001, 200008}, pad 200018). The text
tower geometry is unchanged (hidden 6656, 52 layers, intermediate 19968, 32 Q /
2 KV × 128, sliding window 2048, [sliding, sliding, sliding, full-NoPE] × 13,
RoPE θ = 500000 on the sliding layers only, gated attention with weightless
per-head QK RMSNorm and Q × 3.87, centered ×(1+w) pre/post norms, weightless
embedding norm, softcapped logits 20·tanh(raw·0.196116/20), untied head). Only
four things differ:

1. **`max_position_embeddings` is 1048576** (1.0: 131072). The runtime profile
   records the 1M context honestly (≈ 72 GiB KV + workspace at 1M); short
   requests allocate only what they need.
2. **`pad_token_id` is now 200018 directly in `text_config`** (1.0 carried null
   and only `generation_config.json` supplied it). Same effective id.
3. **The chat template is a new ATEM revision.** The system turn is always
   emitted and joins its parts with blank lines: base identity line, `Knowledge
   cutoff: 2026-02-28.`, optional `Current date`, optional first
   system/developer instructions (still normalising "Reasoning effort" to
   "Reasoning strength"), optional tool definitions, `Reasoning strength:
   <n>.`, then the recipient explanation and `# Valid recipients:` list
   (`self`, `commentary`, tool names, `user`). The reasoning switch is now
   **`reasoning_effort` ∈ {low=8, medium=32, high=256, xhigh=512}**, default
   `xhigh`. Tool schemas are rendered one line per function with
   `"additionalProperties": false` injected when absent and empty parameter
   schemas expanded to the full empty object; a plain function tool emits one
   empty namespace metadata line. Caller-supplied text is escaped (`<|` →
   `< |`, `<image>` → `< image>`, `<video>` → `< video>`), and tool names /
   attribute values use header and HTML-attribute escaping. Assistant turns
   gain a `commentary` channel: an optional body precedes tool calls as its own
   message, then one message per tool call; tool results resolve their name
   from `tool_call_id`. We reproduced the checkpoint's render byte-for-byte
   against the HF template on the default system turn, a tools turn and a full
   tool-call/tool-result turn, and scan token ids for the channel markers since
   they are special tokens dropped by decode.
4. `vision_config` adds `use_ij_pos_encoding` and `video_compression_ratio`;
   the vision tower and adapter (809 tensors, ~3.8 GB) remain ballast: counted
   in the manifest, never applied by this text-only runtime.

**Checkpoint-level notes for the authors.** (1) `generation_config.json` still
carries `"max_length": 131072` while `config.json` declares 1M positions —
consumers that read `max_length` will silently cap at 1/8 of the context; we
suggest aligning the value or documenting that it is advisory. (2) During our
first download from a regional mirror, each of the 12 BF16 shards contained
dozens of embedded 145-byte JSON error payloads
(`{"Code":10990101007,"Message":"…","RequestId":"…","Success":false}`)
overwriting weight bytes; every shard failed its published sha256. We
re-downloaded the shards, verified all 12 digests against the repository
manifest, and only then converted — the first conversion from the corrupted
bytes produced all-NaN logits (a trivially detectable failure). Worth noting in
the card that shard digests are the intended gate. (3) The 1.5 reasoning loop
re-emits the answer channel many times within a 512-token budget; consumers
should read the FIRST complete `assistant to=user` channel, not the tail.

**Conversion and quantization.** All eight linear projections per layer
(attention q/k/v/o/gate and MLP gate/up/down) are quantized to NVFP4 via the
shared GPU quantizer; embed, untied lm_head and all norms stay FP16. The
converter now also records each NVFP4 plane's codec name (`NVFP4` / `F8_E4M3`)
so the artifact scanner's codec rule passes, stamps the input card name
(`Muse-Glimmer-1.5-30B`) into the model index, and validates the 1M context
against the sibling passport. Loading the 30B tree as 1.5 (or vice versa) is
refused by both the context gate and the card-name identity gate. Conversion
took ~2.5 minutes; the artifact verifies clean with declared mask = actual mask
= 34 (`bf16` | `nvfp4`), full deep audit over all 55 files / 18.6 GiB, 0
problems.

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑19,
19 536 704 512 B resident):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — 3 bit-exact cycles, `logits_hash 01c0c0637c8444b4`, top-1 `13796` ("Paris"), raw probe, `max_gen 2`, `kOff` |
| tool-call round-trip | **PASS** — native ATEM `get_weather {"city":"Paris"}` rendered and parsed on real weights; streaming == tokens, cooperative cancel green |
| MCP payload parity (JSON-RPC 2.0) | **3/3**, exact document match on all three payloads including `-32602` |
| FSI parity | **3/3** vs source-captured golden (CPU text tower, `reasoning_effort: low`, no date line) |
| CODE parity | **3/3** vs source-captured golden |
| DET parity (3 runs per case) | **3/3**, deterministic |
| artifact verify | **PASS** — 55/55 files, declared mask == actual mask = 34, deep 18 642 MiB payload audit, 0 problems |
| decode throughput @2048 | **51.99 t/s** (`perf`, TTFT 1299.68 ms, 487.07 W avg) / **52.35 t/s** (`r3` bit-exact, TTFT 1300.51 ms, 507.47 W avg) |

**What was not measured and why.** Vision/video inputs were not executed — this
runtime is text-only and the vision tower is stripped and counted (809
tensors). No long-context run was measured despite the 1M declared context; all
gates and the canonical 2048-token perf protocol ran at short context. The
separately published DFlash-2 speculative drafter and the NVFP4/INT4 vendor
product variants were not ingested (the drafter is not in this checkpoint's
index). Only the `nvfp4` codec profile was built; no `bf16` or `int8-w8a16`
tree. We did not run the sibling `muse-glimmer-30b` gates again after the
converter shared-code fixes (its own manifests/goldens were untouched and its
unit suites were re-run green).

## Evidence

- **Stage-0 triage / design:** `docs/superpowers/specs/2026-12-19-muse-glimmer-1.5-30b-ingest-design.md`,
  plan `docs/superpowers/plans/2026-12-19-muse-glimmer-1.5-30b-ingest.md`.
  Stage-0 evidence: 1436 tensors identical names/shapes/dtypes; `tokenizer.json`
  `cmp` clean; `config.json` diff = max_position_embeddings 1048576, pad id
  200018, two vision fields; `chat_template.jinja` new ATEM revision.
- **Registry / manifest:** `models/meta-models/Muse-Glimmer-1.5-30B.json` —
  family `muse`, variant `15`, class `MuseGlimmer15_30BModel`, passport
  `libs/lsxcommon/include/lsxcommon/muse_dense_15_constants.h`, namespace
  `lsxcommon::muse_dense_15::frozen`, forge `--muse`, vault
  `meta-models/Muse-Glimmer-1.5-30B`, profile `nvfp4` built
  (mask 34, 55 planes, tree_bytes 19 576 208 636).
- **Code:** `muse_dense_15_constants.h` (sibling passport, `kMaxPositionEmbeddings = 1048576`);
  shared base `MuseDenseModelBase` + `MuseGlimmer15_30BModel`
  (`muse_dense_model.{h,cpp}`: context + card-name identity gates); converter
  (`muse_dense_convert.cpp`: `MuseCardNameFor` stamps the card name,
  `max_position_embeddings` round-trips through the index, D1 codec names
  `NVFP4`/`F8_E4M3`); v15 ATEM codec `RenderMuseConversationV15` /
  `MusePromptInputIdsV15` / `ParseMuseToolCallsV15` (`muse_tool_format.{h,cpp}`).
  Naming token `15` added to `SchemeRegex()`.
- **Tests (TDD):** `tests/test_muse_dense_15_constants.cpp`,
  `tests/test_muse_dense_15_model.cpp`, `tests/test_muse_dense_15_tool_framing.cpp`
  (byte-exact against HF renders `tests/data/muse/v15_render_{no_tools,tools,full}.txt`),
  plus new cases in `tests/test_muse_dense_convert.cpp` (card name, 1M context,
  D1 dtypes). Shared gates: `test_muse_dense_15_selfcheck`,
  `test_muse_dense_15_{fsi,code,det,mcp}_selfcheck`, perf case
  `perf baseline: muse-glimmer-1.5-30b`.
- **Convert:** `lsxforge --muse --input <vault>/Muse-Glimmer-1.5-30B --codec-profile nvfp4`
  (Release/AOCC tree), ~2.5 min → `<artifact root>/meta-models/Muse-Glimmer-1.5-30B/nvfp4/`
  (`artifact.fb`, `model.index.json`, `pinned/global.arrow`, 52 `pinned/layer_N.arrow`,
  tokenizer arrows). Log: 52 layers, 809 vision tensors counted, 1459 pinned
  records, VRAM min 18 GiB / optimal 72 GiB at ctx 1048576.
  `lsxforge --verify`: declared_mask=34 actual_mask=34, arrow verify 55/55 files,
  `LSX_ARROW_AUDIT_FULL=1` deep 55 files / 18 642 MiB, problems=0.
- **Source-integrity finding (recorded):** the pre-existing download of all 12
  shards in `/mnt/fast_storage/lsx_model/meta-models/Muse-Glimmer-1.5-30B`
  failed their sha256 digests; 716 embedded 145-byte JSON error payloads
  (`Code 10990101007`) were present across shards. The first conversion of the
  corrupted bytes produced NaN logits. Shards were re-downloaded externally and
  all 12 now match the manifest sha256 (0 embedded payloads); the artifact was
  rebuilt from the verified shards and every gate re-run.
- **Goldens:** `tests/fixtures/{fsi,code,det,mcp}/muse-glimmer-1.5-30b.json`.
  MCP: tokenizer-only capture (`tools/mcp_capture.py`, 277/257/252 ids).
  FSI/CODE/DET: captured from the EXECUTED source text tower on CPU
  (`tools/{fsi,code,det}_capture.py`, transformers 5.15.1 / torch 2.13.0+cu130),
  framed with the checkpoint's 1.5 template at `reasoning_effort: low`,
  `current_date: None`, `ignore_eos=true`, 512-token budget; `answer_channel
  assistant to=user`. Expected answers: FSI-01
  `PV=CF*((1-exp(-r*n))/(1-exp(-r)))` (engine canonicalizes to
  `PV=CF*(1-exp(-r*n))/(1-exp(-r))`), FSI-02
  `Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`,
  FSI-03 `Drawdown>Threshold`; CODE-01/02/03 exact; DET-01/02/03
  `PARADOX_ANTINOMY` / `CATASTROPHIC` / `BIT_ZERO`.
- **Gate runs (Release/AOCC, one GPU workload at a time):**
  `test_muse_dense_15_selfcheck`: Paris ×3 `01c0c0637c8444b4` top-1 13796 "Paris",
  tool round-trip `get_weather {"city":"Paris"}`, cooperative cancel PASS;
  `test_muse_dense_15_fsi_selfcheck`: 3/3 (~11 s/case);
  `test_muse_dense_15_code_selfcheck`: 3/3;
  `test_muse_dense_15_det_selfcheck`: 3/3 deterministic;
  `test_muse_dense_15_mcp_selfcheck`: 3/3 exact.
  Fast guards (`ctest --preset linux-debug -j 24`): all `fast` targets green
  (manifest_sync, suite_guard, independence, labels, naming, report guard).
- **Perf rows:** `tests/perf/perf_baselines.json` — `muse-glimmer-1.5-30b`,
  `rtx 5090`/linux: `perf` 51.99 t/s (ttft 1299.68 ms, avg 487.07 W) and `r3`
  52.35 t/s (ttft 1300.51 ms, avg 507.47 W), max_gen 2048, seeded 2026-12-19
  through `test_perf_baseline`.
- **Open items:** none open for this row; the source-shard corruption finding
  is archived in `docs/open-tasks/2026-12-19-muse-glimmer-1.5-30b-source-shards-closed.md`
  (indexed in `docs/open-tasks/README.md`).
