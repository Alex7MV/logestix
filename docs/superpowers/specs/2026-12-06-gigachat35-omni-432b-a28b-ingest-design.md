# GigaChat3.5-Omni-432B-A28B — text-tower ingestion design (2026-12-06)

Operator directive: adapt `ai-sage/GigaChat3.5-Omni-432B-A28B` for the RTX 5090,
**nvfp4 profile only**, TDD, in its own branch, and prove every lifecycle stage on
real weights. Checkpoints live in `/mnt/fast_storage/lsx_model`, artifacts in
`/mnt/fast_storage/lsx_artifact`, scratch in `/mnt/fast_storage/tmp`.

Scope decision (operator, 2026-12-06): **the text tower is ingested; the
vision/audio towers and their projectors are counted as ballast and never
copied.** The engine's `IModel` has no image/audio input surface, and
`Cosmos3-Edge` set the precedent ("text tower; ballast counted"). This is also
Model Ingestion Protocol Stage 0.4.

## 1. Stage 0 triage — the numbers this design rests on

**Classification.** Sibling variant, not a new family. `text_config` of the Omni
checkpoint equals `ai-sage/GigaChat3.5-432B-A28B-Reasoning/config.json` field for
field except two:

| field | Omni | Reasoning (already ingested) |
|---|---|---|
| `max_position_embeddings` | 131072 | 262144 |
| `rope_scaling.factor` | **4.0** | 8.0 |

Everything else is identical: hidden 7168, 40 layers + 3 MTP (40–42), MLA at
`{3,7,…,39}` (q_lora 1536, kv_lora 512, qk 128+64, v 128, 64 heads), GatedDeltaNet
elsewhere (32/64 heads × 128, conv 4), 256 routed experts top-8, shared expert 1,
`moe_intermediate 2048`, dense `18432`, `first_k_dense_replace 3`,
ZeroCenteredGatedNorm (offset 1.0, gate rank 16), gated attention, SwiGLU limit 10,
routed scaling 2.5, `norm_topk_prob`, vocab 128256, BOS 1 / EOS 2 / PAD 2,
FP8 E4M3 with 128×128 `weight_scale_inv` tiles.

**Tensor inventory.** 59387 tensors: `language_model.model.*` 58218, plus
`lm_head`, vision tower 340, audio tower 820, projectors 8. After stripping the
`language_model.` prefix, the text set is the Reasoning set minus six MTP
tensors (`layers.{40,41,42}.{embed_tokens,shared_head.head}.weight`); every other
name matches byte for byte.

**Tokenizer.** Kind 3 (byte-level BPE, o200k 7-alternative case-run splitter),
128000 vocab + 127744 merges + 18 specials. Same ids and same added-token set as
the Reasoning checkpoint, with one behavioural difference that matters to Stage
4b: **`<think>` (128014) and `</think>` (128015) are `special: true` here**; in the
Reasoning checkpoint they are `special: false`. Special markers are dropped by
`arrow_tokenizer_decode`, so the Omni's tool/reasoning parser must scan token ids
for them, not decoded text.

**Chat template.** 1032 lines vs the Reasoning 934; the diff is (a) a Jinja
dialect change in tool-schema rendering (`ns.pairs`/`split('\n')` instead of
`dict.from_keys`/`splitlines()`) and (b) additive multimodal macros
(`render_content_parts`, `<|file|>…<placeholder><|/file|>`). The **text** tool
format is unchanged: chatml-v5 with `|GCML|`, so `gigachat_tool_format.{h,cpp}`
remains the codec.

**Ballast to strip and count.** `vision_tower.*` (336 + 4 embeddings),
`audio_tower.*` (816 + 4 pre_encode), `vision_projector.*` (8),
`audio_projector.*` (2) — 1170 tensors, ~4.9 GB BF16. Written into
`model.index.json` as counts (`ballast_tensors`, `ballast_bytes`, per-tower
counts), never copied into the artifact.

**Feasibility on this host.** Source 407 GB / 28 shards. Artifact forecast from
the Reasoning conversion: 241 GB (9.7 GB pinned dense + 219 GB routed experts in
9472 ExpertSchema files + 13 GB MTP stored-not-applied). Disk free 1.8 TB; host
RAM 750 GB; the routed set streams from host RAM through the neutral
`ExpertStore`, so the 32 GB card holds the dense graph (~10 GB) plus an expert
slot cache. Precedent throughput 11.32 t/s at the canonical 2048-token protocol.

**Semantics to verify before trusting an answer** (Stage 0.6): YaRN factor 4.0
(not 8.0), attention scale derived from the YaRN value, ZeroCenteredGatedNorm
`1+w` gate-from-normalized-row, GDN sigmoid gate scale 2.0, MLA absorption,
swiglu limit 10, routed scale 2.5, MTP never applied. All of them already live
in `GcPipelineDims` as variant data — nothing in the pipeline is hardcoded to the
3.5 passport (`GcPipeline::Impl` builds the YaRN tables from `dims.yarn`, whose
defaults are the sibling's values).

## 2. Approaches considered

1. **New family** (own converter, loader, kernels, expert cache): rejected — the
   text tower *is* GigaChat3.5, so this duplicates ~100k lines and violates the
   protocol's "reuse the parent's loader/kernels" rule for a sibling variant.
2. **Sibling row + own passport + own model TU over the shared family layer**
   (the `GigaChat4-708B-A41B` precedent: its converter is a 60-line spec wrapper
   and its model TU is standalone). **Chosen.**
3. **Reuse the Reasoning artifact.** Impossible: it is a different checkpoint,
   its text tensors carry a different prefix, and the converted tree was written
   into `/tmp` and is gone (open task §G4) — hence the artifact goes into the
   artifact store this time.

Multimodal variants (keep towers in the artifact, or implement the encoders) were
offered to the operator; the operator chose strip-and-count.

## 3. What gets built, stage by stage

**Stage 0 record** — the table above lands in
`docs/open-tasks/live/models/gigachat3.5-omni-432b-a28b.md`.

**Stage 1 — converter.** New `gigachat_moe_omni_convert.{h,cpp}`:
`ConvertGigaChatOmniModel(input, output)` = a thin spec wrapper over the existing
`ConvertGigaChatModel` core with two new spec knobs on `GigaChatIngestSpec`:
`name_prefix` (`"language_model."`, stripped before classification) and
`ballast_roots` (the four tower prefixes, counted then dropped). `ParseGigaChatConfig`
learns to descend into `text_config` when the root object has no
`hidden_size` (the Omni form), keeping the flat form working. The index gains
`ballast_tensors` / `ballast_bytes` / `source_tensors`. `lsxforge --gigachat_omni`
+ `Pipeline::kGigachatOmni` + codec-profile name `gigachat-omni`.

**Stage 2 — quantization.** Unchanged neutral contour: dense/attention/shared/
routed FP8→BF16→NVFP4 (E2M1 + per-16 E4M3 + global scale), norms/biases/embed/
lm_head/gates/A_log/dt_bias/conv1d/in_proj_ba pass through at source precision,
routed experts per-expert ExpertSchema, MTP stored-not-applied. The six absent
MTP tensors must not be an error (they are recorded as absent, not missing).

**Stage 3 — registration.** `GigaChat35OmniModel` (`ModelBase`, `kType
"gigachat3.5-432b-a28b-omni"`) in its own TU with the full shared lifecycle
contract (residency lock around decode, `GenerationStream` one `Emit`/token,
abort honoured, `TeardownContext`, governor lease, `output_text` +
`weight_resident_bytes`), reusing `gigachat::LoadGigaChatIndex` /
`LoadGigaChatWeights` / `GcExpertCache` / `GcPipeline`. Passport
`gigachat_moe_omni_constants.h`, namespace `lsxcommon::gigachat_omni::frozen`,
with `kYarnFactor 4.0` and `kMaxPosition 131072` — its own header, so the
independence guard's "unique passport per model" holds and no other model's
header is included.

**Stage 4 — tokenizer.** The converter calls `BuildAndVerifyTokenizer` (kind 3,
BOS 1 / EOS 2 / PAD 2) and writes `"tokenizer": "arrow-bpe"`; the 30-case
parity golden is re-captured from the **Omni** `tokenizer.json` (it is not
byte-identical to the sibling's).

**Stage 4b — tool bridge.** Reuse `gigachat_tool_format.{h,cpp}` (verified
chatml-v5 GCML). New work is only the `<think>`/`</think>` handling: they are
`special:true` in this checkpoint, so the reasoning-strip path must scan ids.
Pinned by a host-only test on a synthetic tokenizer that marks them special.

**Stages 5–6 — kernels.** None new. The pipeline consumes `dims.yarn` and every
other variant knob as data; the Omni model sets `d.yarn.factor = 4.0`,
`d.norm_w_offset = 1.0`, `d.gdn_sigmoid_gate_scale = 2.0`. The only new test is
the geometry wiring: `BuildPipelineDims` on a synthetic index must produce
factor 4.0 tables, and the first-position rope values must equal a host
recomputation of the YaRN formula at 4.0 (not 8.0).

**Stage 7** — retired.

**Stage 8 — gates.** SelfCheck Paris ×3 bit-exact (`logits_hash` is a new
measurement, not the sibling's `2743ee1c…`); FSI/CODE/DET parity (template-derived
goldens, same honest provenance as the sibling's, captured from the Omni
template); MCP (protocol-defined, tokenizer-only capture); perf row through the
harness at the canonical 2048-token protocol.

**Stage 9 — report.** `docs/model-reports/2026-12-06-GigaChat3.5-Omni-432B-A28B.md`.

## 4. Tests, written red first

| test | first red assertion |
|---|---|
| `test_gigachat_moe_omni_convert` (convert) | synthetic prefixed checkpoint: `classify_gigachat_omni_tensor("language_model.model.layers.3.self_attn.q_a_proj.weight")` is `QaProj`; a `vision_tower.*` name is `Ballast`; index `ballast_tensors > 0`; absent MTP head tensors do not fail |
| `test_gigachat_moe_omni_loader` (load) | index/geometry gate accepts the Omni index, rejects a wrong yarn factor row |
| `test_gigachat_moe_omni_model` (model) | registry resolves `gigachat3.5-432b-a28b-omni`; `BuildPipelineDims` on the synthetic tree gives yarn factor 4.0; provenance mismatch is refused |
| `test_gigachat_moe_omni_math` (kernels, fast) | YaRN table at factor 4.0 differs from 8.0 at position 4096 and matches the host formula |
| `test_gigachat_tool_framing_omni` (model, fast) | special `<think>` ids are scanned and stripped; a GCML call round-trips |
| `test_gigachat_moe_omni_selfcheck` (selfcheck) | Paris, 3 bit-exact cycles, SKIP_RETURN_CODE 4 without weights |
| `test_gigachat_moe_omni_{fsi,code,det,mcp}_selfcheck` (parity) | `lsx_add_parity_gate` rows, goldens in `tests/fixtures/{fsi,code,det,mcp}/` |
| `test_perf_baseline_gigachat4_omni` (perf) | `TEST_CASE("perf baseline: gigachat3.5-432b-a28b-omni")` + manifest perf stage |

Plus the guards: `SchemeRegex()` gains the `omni` variant token,
`test_model_independence_guard`'s namespace/passport allowlist gains
`gigachat_moe_omni_constants.h` (it projects from the manifest where possible),
and `models/ai-sage/GigaChat3.5-Omni-432B-A28B.json` is the only hand-written
registry.

## 5. Risks and traps (each has a test above)

- **YaRN 4.0 vs 8.0** is silent if the model forgets `d.yarn` — the default is
  the sibling's 8.0. Pinned by the dims test.
- **`<think>` is special** in this checkpoint; a copied Reasoning parser would
  look for text that `decode` never returns.
- **Prefix stripping**: a classifier that does not strip `language_model.` sees
  every tensor as Unknown and must fail loudly (not skip).
- **Ballast**: 1170 tensors must be counted, never written; the converter errors
  on an unclassified *language* tensor.
- **Conversion target**: write into
  `$LSX_ARTIFACT_ROOT/ai-sage/GigaChat3.5-Omni-432B-A28B/nvfp4` (the §G4 lesson:
  a `/tmp` tree passes today and SKIPs tomorrow).
- **One GPU workload at a time** — check `nvidia-smi --query-compute-apps` first.

## 6. Verification

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug
ctest --preset linux-debug -j 24                                  # fast guards
ctest --test-dir build/linux-debug -L "^model-gigachat3_5-432b-a28b-omni$" -j 1
python3 tools/gen_model_manifest.py --strict
```

Real weights on the release/AOCC tree: convert with
`lsxforge --gigachat_omni --input gigachat3.5-432b-a28b-omni --codec-profile nvfp4`,
then the model's selfcheck and the four parity gates, then the perf target.
Report whatever is not run, by name.
