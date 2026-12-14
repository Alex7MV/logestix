# Feynman-0-Flash — ingestion plan (2026-12-14)

Branch: `feat/ingest-feynman-0-flash`
Model: `/mnt/fast_storage/lsx_model/benchflow/Feynman-0-Flash`
(613 GB BF16, 62 shards + `adapter/` 14.6 GB LoRA) → artifact
`/mnt/fast_storage/lsx_artifact/benchflow/Feynman-0-Flash/nvfp4`
Target: RTX 5090 (32 GiB, sm_120), profile **nvfp4 only**.

## Stage 0 — triage (measured, not assumed)

### 0.1 Classification: sibling variant of GLM-5.3-Flash with its own passport

`architectures: ["Glm5NextForConditionalGeneration"]`, `model_type: glm5_next`.
`config.json`'s `text_config` and `vision_config` are **field-for-field equal**
to `zai-org/GLM-5.3-Flash`'s (the only top-level delta is that Feynman ships no
`quantization_config`, because its source is BF16, not FP8). So this is a
**variant of the GLM-5.3-Flash (`glm5_next`) family**: one converter, one
loader, one kernel set, one generation body.

The checkpoint is BenchFlow's agentic-RL fine-tune of GLM-5.3-Flash. The root
shards are the **already-merged** model: sampled tensors equal
`bf16(dequant(GLM-5.3-Flash FP8) + LoRA_B @ LoRA_A)` with relL2 ≈ 1e-5 and
99.999 % bit-exact BF16 values (latent, o_proj, q_a_proj, experts, shared
experts, dense MLP, indexer/router/norms — 18 sampled tensors). The root is
therefore converted directly; `adapter/` is redundant ballast outside the
`safetensors` index and is never read.

Per the model-independence invariant it still needs its **own passport header
and namespace** (`glm_moe_feynman_constants.h`, `lsxcommon::glm_moe_feynman`)
and its own `models/benchflow/Feynman-0-Flash.json` row. Sibling class
`Glm5NextFeynmanModel` lives in the shared `glm_moe_flash_model.h` beside
`Glm5NextFlashModel` (the DeepSeek-V4.1-1017 / MedGemma-2-26B precedent), over a
shared `Glm5NextBackboneModel` body.

### 0.2 Geometry (config.json text_config — identical to GLM-5.3-Flash)

| field | value |
|---|---|
| hidden_size | 4096 |
| num_hidden_layers | 45 (+ MTP layer 45, stored-not-applied) |
| num_attention_heads | 64 |
| qk_head_dim / qk_nope / qk_rope | 256 / 256 / 0 (`mla_use_nope=true`) |
| q_lora_rank / kv_lora_rank | 1536 / 512 |
| linear_attn_config | 64 heads, head_dim 128, conv kernel 4, gate_lower_bound -5 |
| layer_types | 34 `linear_attention` (KDA) + 11 `deepseek_sparse_attention` (DSA) |
| kda_layers | 0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44 |
| full_attn_layers | 3,7,11,15,19,23,27,31,35,39,43 |
| first_k_dense_replace / mlp_layer_types | 3 dense MLP (0..2), 43 sparse |
| intermediate / moe_intermediate / shared | 12288 / 2048 / 1 shared expert |
| n_routed_experts / num_experts_per_tok | 288 / 8 |
| scoring / topk / routed_scaling / norm_topk_prob | sigmoid / noaux_tc / 2.5 / true |
| indexer | 32 heads, head_dim 128, topk 2048, kpool 4 |
| hc_mult / hc_eps / hc_sinkhorn_iters | 4 / 1e-6 / 20 |
| vocab_size / eos / pad | 154880 / [154820,154827,154829] / 154820 |
| rms_norm_eps / swiglu_limit | 1e-5 / 10.0 |
| max_position_embeddings | 1048576 |
| tie_word_embeddings | false |

### 0.3 Tokenizer and chat template

`tokenizer.json` (md5 `752f6cd2e6a4a2ea824d1b513530e0b0`) and
`tokenizer_config.json` (md5 `6dfdfba11013066bd7e525e2d0f37375`) are
**byte-identical** to GLM-5.3-Flash's. Byte-level BPE, `tokenizer_kind 8`
(pretokenizer kind 6: digit groups of ≤ 3 + contraction), no auto-BOS, eos trio
from `config.json`, pad 154820.

`chat_template.jinja` differs textually from GLM-5.3-Flash's (visible_text
`elif content is not none` vs `else`, `~` vs `+`, rewritten tool-result sort
block) but renders **byte-identical text and ids** through transformers 5.15.1
on the four probes measured in Stage 0: single user turn, multi-turn with
system/assistant, one tool call + tool response, and two out-of-order tool
responses. The engine's native GLM-Flash renderer is therefore the correct
codec; the tool-target verdict points at the shared host target plus a
Feynman-specific exact-string case in its model test.

### 0.4 Ballast (counted / stripped, never applied)

- **347 vision tensors** (`model.visual.*`: 24 blocks + merger + patch_embed +
  downsample + post_layernorm): classified `Visual`, stripped and counted in
  `model.index.json` as `skipped_visual_tensors`.
- **MTP layer 45**: stored-not-applied (`mtp_layer`, ~13.84 GiB BF16). Converted
  like the sibling (stored on disk), never pinned by `FlashExpertLayerRange`.
- **`adapter/` (LoRA rank 32, 14.6 GB)**: outside the root index; never read
  (already merged — §0.1). Not a model tensor.

### 0.5 Feasibility on this card

Source 613 GB BF16. NVFP4 estimate: routed experts 304.41 B params × ~0.5625 B/param
≈ 171 GB, attention + shared + dense + globals ≈ 10–15 GB → **≈ 185–190 GB**
artifact. Disk: 2.5 TB free on `/mnt/fast_storage`. Device: dense pinned ~7–9 GiB
(same as GLM-5.3-Flash), expert LRU cache sized from free VRAM (background
~1555 slots on the 5090). Host: 750 GiB RAM, expert slabs pinned ~164 GiB.
Conversion is bounded per-expert-layer (~14.5 GB host staging per layer).

### 0.6 Semantics (all identical to GLM-5.3-Flash, config-verified)

Attention score scale is implicit in MLA (`1/sqrt(256)` on qk_nope), KDA bounded
sigmoid decay gate (`gate_lower_bound = -5`), DSA indexer top-2048 sparse MLA,
mHC 4-stream Sinkhorn 20 iters, clamped SwiGLU 10, sigmoid noaux_tc router with
`routed_scaling_factor = 2.5` and `norm_topk_prob`, no RoPE (`mla_use_nope`),
MTP never applied.

### Stage 0 gate

- Registry rows: new `models/benchflow/Feynman-0-Flash.json` (family `glm`,
  variant `feynman`); `glm_moe_feynman_constants.h` passport; naming guard
  variant token `feynman`; independence-guard owner row + suite-guard tool
  verdict; selfcheck/parity/perf targets.
- Geometry: §0.2 table (unchanged from GLM-5.3-Flash).
- Tokenizer verdict: `tokenizer_kind 8`, native GLM-Flash framing/tool codec.
- Stripped: 347 visual tensors + MTP layer 45 stored-not-applied; `adapter/`
  ignored (merged in root).
- Feasibility: ~185–190 GB artifact, 2.5 TB free, 32 GiB card, 750 GiB RAM.

## Prerequisites found in Stage 0 (pre-existing defects in the shared family code)

1. **The converter cannot read a BF16 routed-expert checkpoint.** The expert pass
   unconditionally requires `.weight_scale_inv` scale tiles (FP8-only), while
   Feynman's routed/shared/DSA/dense tensors are BF16. Fix: when a routed-expert
   weight is `BF16` with no scale tile, quantize it straight from BF16 with the
   same GPU codec path the dense pass already uses for BF16 (`KdaQ..O`).
2. **The converter hardcodes the index `model` field to `"GLM-5.3-Flash"`.** A
   converted Feynman tree would autodetect as `glm-5.3-flash`. Fix: write the
   card name (input directory leaf, explicit argument for fixtures), add the
   card-name field to the loader index parse and make `Load()` refuse a tree
   whose card name is a different `kType` (the DeepSeek-V4.1 sibling check).
3. **`A3.8` (open): the family synthetic fixture writes only 4 bytes for
   `mlp.gate.e_score_correction_bias` (shape `{2}`)** — the safetensors writer
   drops the malformed descriptor, so `test_glm_moe_flash_loader` and
   `test_glm_moe_flash_model` fail with `layer_003 missing router bias` on a
   clean tree. Fix in the fixture (write `kSynthE` floats); the shared loader /
   model targets we inherit must be green.

## Stages (TDD; each lands with its test)

1. **Passport + shared backbone + sibling class.** Red:
   `tests/test_glm_moe_feynman_convert.cpp` (passport values, real config check),
   `tests/test_glm_moe_feynman_model.cpp` (factory, passport vs parent pin,
   synthetic convert→load, card-name refusal, tool framing exact strings).
   Green: `glm_moe_feynman_constants.h`; `Glm5NextBackboneModel` +
   `Glm5NextFeynmanModel` in `glm_moe_flash_model.{h,cpp}`; naming-guard variant
   token; independence-guard owner row.
2. **Converter BF16 experts + card identity.** Red: converter tests for a BF16
   routed-expert fixture and index `model` field. Green:
   `glm_moe_flash_convert.{h,cpp}` + fixture (A3.8 fix + card name + BF16 expert
   option) + loader index parse / card check.
3. **Manifest row + generated registrations.** `models/benchflow/Feynman-0-Flash.json`,
   `tests/CMakeLists.txt` target wiring, CMake selfcheck/parity gates,
   `test_model_suite_guard.cpp` tool verdict, `test_perf_baseline.cpp` entry,
   `tools/gen_model_manifest.py --strict`, `docs/MODELS.md` regenerated.
4. **Goldens (template-derived, source arch unregistered in transformers 5.15.1).**
   `tests/fixtures/{fsi,code,det,mcp}/feynman-0-flash.json` captured with the
   tools using Feynman's own tokenizer + chat template (`--template-only` /
   `--template-golden` / `mcp_capture.py`); capture provenance records the
   deviation.
5. **Real conversion** into `/mnt/fast_storage/lsx_artifact/benchflow/Feynman-0-Flash/nvfp4`
   via `lsxforge --glmflash --input feynman-0-flash --codec-profile nvfp4`;
   `--verify`; manifest profile `built` with sha256/bytes/gates.
6. **Real-weight lifecycle gates** on the Release/AOCC tree: SelfCheck Paris ×3,
   streaming/abort + tool round-trip, FSI/CODE/DET/MCP parity, perf baseline at
   the canonical 2048-token protocol (harness-seeded `perf` + `r3`).
7. **Docs + stage-9 report**: `docs/SELFCHECK_MATRIX.md`, `docs/MODELS.md`,
   `docs/OPEN_TASKS.md` live file if any item stays open,
   `docs/model-reports/2026-12-14-Feynman-0-Flash.md`.

## Verification

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug -j 120
ctest --preset linux-debug -j 24                              # fast guards
ctest --test-dir build/linux-debug -L "^model-feynman-0-flash$" -j 1
# Real-weight gates / perf: Release/AOCC tree
```
What was not run is named in the stage-9 report.
