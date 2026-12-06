# GigaChat3.5-Omni-432B-A28B — open items

### Stage 0 triage (2026-12-06)

Source: `/mnt/fast_storage/lsx_model/ai-sage/GigaChat3.5-Omni-432B-A28B` (407 GiB,
28 shards, FP8 E4M3 block-128). Artifact:
`/mnt/fast_storage/lsx_artifact/ai-sage/GigaChat3.5-Omni-432B-A28B/nvfp4`.

**Classification: sibling variant of `gigachat3.5-432b-a28b-reasoning`, not a new
family.** `text_config` matches that checkpoint field for field except two:
`max_position_embeddings` 131072 (Reasoning 262144) and
`rope_scaling.factor` **4.0** (Reasoning 8.0).

**Geometry** (frozen in `libs/lsxcommon/src/gigachat_moe_omni_constants.h`):
hidden 7168, 40 layers + 3 MTP (40–42, stored never applied), MLA at
{3,7,11,15,19,23,27,31,35,39} with q_lora 1536 / kv_lora 512 / qk 128+64 / v 128 /
64 heads, GatedDeltaNet elsewhere (32 key / 64 value heads × 128, conv 4),
256 routed experts top-8 + 1 shared, `moe_intermediate` 2048, dense 18432,
`first_k_dense_replace` 3, routed scale 2.5, SwiGLU limit 10, rms eps 1e-6,
ZeroCenteredGatedNorm (offset 1+w, gate rank 16), gated attention, vocab 128256,
BOS 1 / EOS 2 / PAD 2.

**Tensor inventory**: 59 387 tensors — 58 218 under `language_model.`, plus
`lm_head`, and 1 170 ballast tensors across four towers (`vision_tower` 340,
`audio_tower` 820, `vision_projector` 8, `audio_projector` 2; ~4.9 GB BF16).
After stripping the prefix the text set equals the Reasoning set minus six MTP
heads (`layers.{40,41,42}.{embed_tokens,shared_head.head}.weight`).

**Tokenizer**: byte-level BPE (o200k 7-alternative case-run splitter),
`tokenizer_kind` 3, 128000 vocab + 127744 merges + 18 specials, BOS 1 / EOS 2 /
PAD 2. Same ids as the sibling, but `<think>` (128014) and `</think>` (128015) are
`special: true` here (the sibling leaves them non-special) — the parser must scan
ids for them, never decoded text.

**Chat template**: 1032 lines vs the sibling's 934. The diff is (a) a Jinja dialect
change in tool-schema rendering and (b) additive multimodal macros
(`<|file|>…<placeholder><|/file|>`). The **text** tool grammar is the same
chatml-v5 / GCML codec, so `gigachat_tool_format.{h,cpp}` is reused unchanged.

**Ballast decision** (operator, 2026-12-06): the text tower is ingested; the
vision/audio towers and both projectors are counted in `model.index.json` and never
copied. The engine's `IModel` has no image/audio input surface; the `Cosmos3-Edge`
precedent is the same call.

**Feasibility**: preflight estimate 253.4 GiB against 1839.6 GiB free; host RAM
750 GB; the routed expert set streams from host RAM through the neutral
`ExpertStore`, so the 32 GB card holds the dense graph plus an expert slot cache.

### Conversion (2026-12-06)

Command (Release/AOCC, artifact store, never `/tmp` — the §G4 lesson from the
sibling):

```bash
LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model \
LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact \
build/linux-release-znver4-aocc/apps/lsxforge/lsxforge \
  --gigachat_omni --input gigachat3.5-432b-a28b-omni --codec-profile nvfp4
```

Recorded results below as the stages complete.
