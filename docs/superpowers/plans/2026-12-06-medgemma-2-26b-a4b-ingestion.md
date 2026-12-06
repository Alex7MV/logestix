# medgemma-2-26B-A4B-it — ingestion plan (2026-12-06)

Branch: `feat/medgemma-2-26b-a4b-ingest`
Model: `/mnt/fast_storage/lsx_model/google/medgemma-2-26B-A4B-it`
(49.8 GiB BF16, two shards) → artifact
`/mnt/fast_storage/lsx_artifact/google/medgemma-2-26B-A4B-it/nvfp4`
Target: RTX 5090 (32 GiB, sm_120), profile **nvfp4 only**.

## Stage 0 — triage (measured, not assumed)

### 0.1 Classification: sibling variant with its own passport

`architectures: ["Gemma4ForConditionalGeneration"]`, `model_type: gemma4` — the
same conditional-generation wrapper as gemma-4-26B-A4B-it and medgemma-2-E4B-it.
The text tower is **numerically identical in geometry** to gemma-4-26B-A4B-it:
a `diff` of the two `config.json` files reports only `transformers_version`,
the vision tower's output length (280 → 1120) and the explicit `per_layer_config`
block that spells out what the 26B leaves implicit. So this is a **variant of the
gemma MoE family**, served by ONE converter, ONE loader and ONE kernel set.

Per the model-independence invariant it still needs its **own passport header and
namespace** (`gemma_moe_med2_constants.h`, `lsxcommon::gemma_med2::frozen`) —
two rows may not share a namespace — and its own `models/google/*.json` row.
`tools/store_drift.json` already declares exactly that.

### 0.2 Geometry (config.json text_config)

| field | value |
|---|---|
| hidden_size | 2816 |
| num_hidden_layers | 30 |
| num_attention_heads | 16 |
| num_key_value_heads (sliding) | 8 |
| num_global_key_value_heads | 2 |
| head_dim / global_head_dim | 256 / 512 |
| intermediate_size (dense MLP) | 2112 |
| moe_intermediate_size | 704 |
| num_experts / top_k_experts | 128 / 8 |
| vocab_size | 262144 |
| sliding_window | 1024 |
| layer_types | 5 full (`5,11,17,23,29`), 25 sliding — `per_layer_config` names the same five |
| rope_parameters | sliding θ=1e4 default; full θ=1e6 **proportional**, partial_rotary_factor 0.25 |
| rms_norm_eps | 1e-6 |
| final_logit_softcapping | 30.0 |
| tie_word_embeddings | true |
| attention_k_eq_v | true (full layers ship **no** `v_proj`) |
| max_position_embeddings | 262144 |

Semantics that change the answer if dropped: per-head QK RMSNorm with **no**
score scale (scaling = 1.0, config declares none), embedding scaled by
`bf16(sqrt(2816))`, GeGLU with `gelu_pytorch_tanh`, four RMSNorms + a per-layer
scalar, router scale + per-expert scale renormalisation over top-8, soft-capped
tied head.

### 0.3 Tokenizer

GemmaTokenizer, raw-text BPE (`tokenizer.json` vocab/merges + U+2581 space
normalisation, byte fallback) → `tokenizer_kind 11`, the same bridge as the MoE
sibling. bos 2, pad 0, eos `[1, 106, 50]` (config top level `[1, 106]` +
generation_config's 50), `added_tokens_decoder` empty (specials come from
`tokenizer_config.json` strings).

`chat_template.jinja` is **byte-identical to gemma-4-26B-A4B-it's** — i.e. it
DOES append the empty `\<|channel>thought\n<channel|>` when thinking is off.
Unlike medgemma-2-E4B-it, this checkpoint uses the **family framing**
(`gemma::kFraming`), so `selfcheck_frame_prompt = true` and no new descriptor.
**Measured, not diffed only:** the tokenizer-only MCP capture
(`tests/fixtures/mcp/medgemma-2-26b-a4b-it.json`) ends every framed prompt with
`105 4368 107 100 45518 107 101` (`<|turn> model \n <|channel> thought \n
<channel|>`), and all three `input_ids` arrays are **identical** to the
gemma-4-26B-A4B-it golden's — same tokenizer, same frame. The E4B golden ends at
`105 4368 107`.

### 0.4 Ballast (counted, never applied)

1013 tensors: 655 decoder (5 full layers × 21 + 25 sliding × 22 — exactly the
generator's expectation), 2 globals, and **356 vision tensors**:
`model.vision_tower.encoder.*` (351), `patch_embedder.*` (2), `std_bias`,
`std_scale`, `model.embed_vision.embedding_projection`. All four name prefixes
are already classified `Visual` by `classify_gemma_tensor`; nothing is
unclassified. No audio tower, no MTP head.

### 0.5 Feasibility on this card

Routed experts: 30 × 128 × (2·704·2816 + 2816·704) × 0.5 B nibbles ≈ 11.4 GiB,
+ scale planes; dense pinned (attn + MLP + norms) ≈ 0.8 GiB; optional residual
plane on attn+mlp ≈ +0.9 GiB. Artifact ≈ 13–14 GiB → resident on 32 GiB with a
~15 GiB expert cache. Host: 750 GiB, expert store pinned chunked.

### 0.6 Gate

Registry rows to extend: a new `models/google/medgemma-2-26B-A4B-it.json`, a new
passport row in `test_model_independence_guard.cpp`'s owner table, the naming
guard's variant vocabulary (`med2`), the suite guard's tool verdict (native
Gemma call format, shared with the family), plus docs/MODELS.md.

## Known prerequisites in the shared code (found in Stage 0)

- **`M1` (OPEN_TASKS/infra-migrations): the gemma MoE converter cannot publish.**
  It writes `.packed`/`.scales` with `dtype = "U8"`; verifier rule D1 refuses an
  unnamed codec, so `--codec-profile nvfp4` fails after the whole tree is
  quantised. Our row needs a publishable artifact → fix the record dtypes to
  `NVFP4` / `F8_E4M3` (the dense gemma converter's shape), pinned by a test that
  runs `ScanArtifactTree` over the converted tree.
- **`A3.15`: `test_gemma_moe_model` is red on the untouched tree** (synthetic
  fixture at hidden 64 against the frozen 2816 passport). The `model` stage we
  claim is that target, so it must be green: set
  `LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1` on the target through the manifest
  (runtime env, not a compile define), the documented fixture escape hatch.
- The converter's `model.index.json` hardcodes `"model": "gemma-4-26B-A4B-it"`;
  that is provenance, so it must name the row being converted. The residual
  plane is likewise a per-model conversion choice (`convert_residual_plane`),
  as on the dense family.
- The MoE converter silently drops an unclassified tensor (the dense converter
  refuses). Tighten it for both: stage 0 says a leftover tensor is an error.
- **`A3.7` (gemma NVFP4 embed gather OOB) is a FIXTURE defect, root-caused.**
  `gemmatest::MakeBf16` built every tensor from raw pseudo-random 16-bit
  patterns: finite, but scaled like `1.1e35`, `-1.8e31`, `2.8e27`. An RMSNorm
  weight of that magnitude drives `x^2` past FLT_MAX two layers later, the
  logits become NaN, `argmax` returns its `-1` sentinel, and `-1` then indexes
  the embedding plane one row *before* its base — the exact "32 bytes before the
  nearest allocation" `compute-sanitizer` reported. So the fix is twofold and
  both halves are tested here: (a) bound the fixture (`MakeBf16` is now a
  smooth `|v| <= 0.75` pattern, pinned by a case that scans every value); (b)
  refuse an out-of-vocabulary id at the decode boundary, because a real
  tokenizer can never produce one but a caller-supplied prompt can, and an
  out-of-range sample must not become a device read.

## Stages (TDD; each landed with its test in the same commit)

1. **Passport + class + registration.** Red: `tests/test_gemma_moe_med2_model.cpp`
   (passport numbers vs `config.json` through `manifest_query::SourceDirFor` with
   SKIP, static invariants, `ValidateGeometry` accepts the true topology and
   rejects a mutated one, factory returns the class for `kType`). Green:
   `gemma_moe_med2_constants.h`, `gemma_moe_med2_model.{h,cpp}`, variant token
   `med2` in `SchemeRegex()`, owner row in the independence guard.
2. **Converter publishability + identity.** Red: `tests/test_gemma_moe_med2_convert.cpp`
   (named codec dtypes, `ScanArtifactTree` clean, index `model`/`residual` fields,
   residual plane present on attn+mlp and absent with the knob off, a stray tensor
   refused). Green: `GemmaConvertOptions`, D1 dtypes, unclassified refusal.
3. **Manifest row + generated registrations** (`models/google/medgemma-2-26B-A4B-it.json`),
   `tools/store_drift.json` entry removed, docs regenerated.
4. **Real conversion** into the artifact store (`--gemma4 --codec-profile nvfp4`),
   then `--verify` (declared mask vs bytes) and the profile digest into the row.
5. **Real-weight gates**: SelfCheck Paris ×3, streaming/abort, FSI/CODE/DET/MCP
   parity + goldens captured from the source through the checkpoint's own frame,
   native tool round-trip.
6. **Perf baseline** at the canonical 2048-token protocol (auto + bit-exact),
   seeded through the harness.
7. **Docs**: `docs/MODELS.md`, `docs/SELFCHECK_MATRIX.md`, `docs/OPEN_TASKS.md`
   (row + live file; `M1`/`A3.15` closed as part of this work), stage-9 report.

## Verification

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug -j 32
ctest --preset linux-debug -j 24                              # fast guards
ctest --test-dir build/linux-debug -L "^model-medgemma-2-26b-a4b-it$" -j 1
```
Perf/gates with real weights on the Release/AOCC tree. Sweeps are NOT part of a
model-local change; what was not run is named in the report.
