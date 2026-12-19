# Muse-Glimmer-1.5-30B ingestion — design (sibling variant)

Date: 2026-12-19 · Branch `feat/ingest-muse-glimmer-1.5-30b` (worktree
`/mnt/fast_storage/tmp/logestix-muse-glimmer-1.5-30b`) · Protocol
`ingesting-a-model` (Stage 0 triage → stages 1–9), TDD per stage.

## Intent

Adapt `meta-models/Muse-Glimmer-1.5-30B` for the RTX 5090, **nvfp4 profile
only**, into logestix end to end: converter identity, model row, the updated
ATEM chat/tool codec, all lifecycle gates (SelfCheck / FSI / CODE / DET / MCP /
perf) and the stage-9 report. Temp files live under `/mnt/fast_storage/tmp`;
CUDA documentation was read from the local mirror
`/home/alexmv2025/projects/cuda/docs`.

## Stage 0 — triage (the gate before any code)

**Classification: SIBLING VARIANT of `muse-glimmer-30b`.** Not a new family:
the text tower geometry, tensor names, shapes, dtypes and tokenizer are the
parent's.

| file / fact | 30B | 1.5-30B | verdict |
|---|---|---|---|
| `config.json` text geometry | hidden 6656, 52 layers, intermediate 19968, vocab 202048, 32 Q / 2 KV × 128, `[sliding×3, full-NoPE]×13`, window 2048, RoPE 500000 sliding only | **identical** | same frozen text passport numbers |
| safetensors | 1436 tensors, 59,553,253,376 bytes | 1436 tensors, 59,553,253,376 bytes, **every name/shape/dtype identical** | reuse converter/loader/kernels |
| weights | — | **different payload** (re-trained / QAD) | sibling row + own artifact |
| `text_config.max_position_embeddings` | 131072 | **1048576** | passport field; context length |
| `text_config.pad_token_id` | `null` (generation_config 200018) | **200018** | same effective pad id |
| `vision_config` | — | adds `use_ij_pos_encoding`, `video_compression_ratio` | ballast only, never applied |
| `tokenizer.json` | byte-identical to 1.5 | **byte-identical** (`cmp` clean) | reuse kind-3 bridge; 200000 BOS, eos {200001,200008}, pad 200018 |
| `tokenizer_config.json` | model_max_length 131072 | 1048576; `allow_non_json.strip=false` | no bridge change |
| `generation_config.json` | max_length 131072 | **still max_length 131072** (stale vs config's 1M) | recorded trap; not used by the runtime |
| `chat_template.jinja` | old ATEM template | **new ATEM template** (see below) | **new stage-4b codec path** |

**Tokenizer verdict:** byte-level BPE, kind 3, byte-identical tokenizer.json →
no new tokenizer bridge work. Special ids: bos 200000, eos {200001
`<|end_of_text|>`, 200008 `<|eot|>`}, pad 200018; untied embeddings.

**Ballast to strip (counted, never applied):** vision tower + adapter +
projection = 809 tensors (~3.8 GB), same names as the parent. No MTP/drafter
tensors in this checkpoint index (the assistant drafter is a separate repo).

**Feasibility on this box (RTX 5090 32 GiB, 160 threads, 768 GiB RAM):**
source BF16 59.5 GB; converted NVFP4 ≈ 19 GB (same as parent: 8 projections
per layer NVFP4, embed/lm_head/norms FP16); KV at 1M declared context is
~54.5 GiB (the VRAM profile records it honestly; runtime KV is allocated per
request). Resident weights fit with ~12 GB headroom.

**Semantics to verify / deltas:**
- Text tower semantics are the parent's four pinned facts (gated GQA,
  NoPE full layers, centered norms, softcapped logits with output multiplier,
  weightless embed norm, weightless QK norm + Q·3.87). The new vision-only
  config fields (`use_ij_pos_encoding`, `video_compression_ratio`) do not
  touch the text tower.
- **New ATEM template** (1.5): system turn is always emitted and built from
  parts joined by `\n\n`: base "You are an open source large language model
  trained by Meta Superintelligence Labs", `Knowledge cutoff: 2026-02-28.`,
  optional `Current date: …`, optional first system/developer instructions
  (with `Reasoning effort`→`Reasoning strength` normalisation), optional tool
  defs (`render_tool_defs`, new fn_line with `additionalProperties: false`,
  deferred/namespace support, two examples, constraints), `Reasoning
  strength: <mapped>.` (`low`=8, `medium`=32, `high`=256, `xhigh`=512,
  default `xhigh`), and the new `Use the appropriate recipient...` +
  `# Valid recipients:` block (self, commentary, sorted tool names, user).
  Content is escaped (`<|`→`< |`, `<image>`→`< image>`, `<video>`→`< video>`);
  tool names/attrs use header/attr escaping. `reasoning_content` emits
  `assistant to=self … <|eom|>`, a body before tool calls emits
  `assistant to=commentary … <|eom|>`, tool calls are one message each
  (`<|eom|>` between), tool results resolve the name via `name` or
  `tool_call_id` and end with `end_token` (`<|eom|>` when consecutive same
  role). Generation prompt is `<|start|>assistant`.
- Recorded artifact-level defect: `generation_config.json.max_length` remains
  131072 while `config.json.text_config.max_position_embeddings` is 1048576;
  note in the report. `pad_token_id` is now present in config (previously only
  in generation_config).

## Design

Precedents followed: Feynman-0-Flash (same geometry, own passport + class,
parent's converter/kernels), DeepSeek-V4.1-Flash-1017 (card-name index stamping
+ foreign-tree refusal). The user requested the **nvfp4 profile only**, so the
manifest declares a single `nvfp4` profile.

1. **Passport** `libs/lsxcommon/include/lsxcommon/muse_dense_15_constants.h`,
   namespace `lsxcommon::muse_dense_15::frozen`, `kModelType =
   "muse-glimmer-1.5-30b"`, geometry re-declared (model independence: one
   namespace per registered model), pinned field-by-field against the parent
   by tests. `kMaxPositionEmbeddings = 1048576`.
2. **Model class** `MuseGlimmer15_30BModel` in `muse_dense_model.h`; the
   existing implementation body becomes a shared non-final
   `MuseDenseModelBase` carrying `type_`, its own frozen geometry table +
   compiler template version, and the parent class + sibling are two thin
   `final` classes. `Load` refuses a tree whose index `model` (card name,
   normalized by the caller) does not match this class's `kType` (synthetic
   bypass kept for fixture tests only where the card matches).
3. **Converter**: no second entry point. `ConvertMuseDenseModel` stamps the
   input directory's card name into `model.index.json` (`Muse-Glimmer-30B` or
   `Muse-Glimmer-1.5-30B`; `gpu::detect_model_type` lower-cases it to the
   factory key), parses `max_position_embeddings` and validates the frozen
   geometry against the passport matching the card. `lsxforge --muse
   --codec-profile nvfp4` writes the store artifact at
   `<LSX_ARTIFACT_ROOT>/meta-models/Muse-Glimmer-1.5-30B/nvfp4/`.
4. **Stage 4b codec**: add `RenderMuseConversationV15`,
   `MusePromptInputIdsV15`, `MuseRenderPolicyV15` and a v15 parser branch in
   `muse_tool_format.{h,cpp}` (commentary is not a tool channel). The parent's
   v1 codec is untouched; both are pinned against HF `apply_chat_template`
   renders captured from their own checkpoint tokenizer.
5. **Manifest** `models/meta-models/Muse-Glimmer-1.5-30B.json`: family `muse`,
   variant `15`, own class/passport/namespace, vault `meta-models /
   Muse-Glimmer-1.5-30B`, forge `--muse`, shared convert/load/model/kernels
   targets + own selfcheck/FSI/CODE/DET/MCP/perf targets. `profiles.nvfp4`
   starts `not-built`, becomes `built` with artifact digest + measured gates.
6. **Real-weight goldens**: MCP captured tokenizer-only with the checkpoint
   tokenizer/template; FSI/CODE/DET captured from the executed source text
   tower on CPU (`tools/muse_golden_oracle.py`), framed at
   `reasoning_effort: low` unless measured otherwise; goldens live in
   `tests/fixtures/{fsi,code,det,mcp}/muse-glimmer-1.5-30b.json`.
7. **Perf**: add `kMuse15` row + `TEST_CASE("perf baseline:
   muse-glimmer-1.5-30b")`, seeded by running the Release/AOCC target at the
   canonical 2048-token protocol (same essay prompt as the parent).
8. **Stage 9 report**: canonical shape under
   `docs/model-reports/2026-12-19-Muse-Glimmer-1.5-30B.md`, README index row,
   `docs/MODELS.md` + `docs/SELFCHECK_MATRIX.md` regenerated.

## TDD plan (red first, then green, same commit per stage)

| # | change | failing test first |
|---|---|---|
| 1 | 1.5 passport + naming token `15` | `test_muse_dense_constants` sibling case + naming guard accepts `muse_dense_15_constants` |
| 2 | card-name index stamping + max-position parse + sibling frozen gate | `test_muse_dense_convert` sibling card case + real 1.5 config parse |
| 3 | shared base + `MuseGlimmer15_30BModel` + identity refusal | `test_muse_dense_model` sibling factory/Load/wrong-tree cases |
| 4b | v15 ATEM renderer/parser + byte-exact HF renders | `test_muse_dense_tool_framing` v15 render/parse cases against captured goldens |
| wiring | manifest row + gate binaries + perf TEST_CASE | `test_manifest_sync`, `test_model_suite_guard`, `test_ctest_labels_guard`, naming guard, perf logic |
| B | convert real checkpoint | operator step (GPU), verify artifact + `--plan` preflight |
| C | real-weight gates | selfcheck, tool round-trip, FSI, CODE, DET, MCP, perf |
| D | docs + report | `test_model_report_guard`, `--check --strict` |

## Verification scope

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug
ctest --preset linux-debug -j 24                         # fast guards
ctest --test-dir build/linux-debug -L "^model-muse-glimmer-1_5-30b$" -j 1
```

Real-weight gates run on the Release/AOCC tree (`linux-release-znver4-aocc`),
one GPU workload at a time; label sweeps are not part of a model ingestion.
