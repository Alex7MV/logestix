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

**Result (2026-12-06)**: 60 min 11 s, peak RSS ~230 GiB, tree **229 GB**
(245 083 978 590 bytes), `artifact.fb` sha256
`e3648f89f76828a128259393261672e55887a8f596a6392f80f0d1f2bc6f7106` (mask 35,
9 555 planes). Index: 40 layers, 9 472 experts, 1 009 pinned tensors, 138 MTP
tensors stored-never-applied, `yarn_factor` 4.0, `tokenizer` arrow-bpe,
`source_tensors` 59 387, `ballast_tensors` **1 168**.

**Ballast count corrected against the design's estimate.** The design predicted
1 170; the checkpoint ships 1 168 because `vision_projector` holds layers 0/1/3 —
**6** tensors, not 8 (there is no tensor at index 2). Measured per root:
`[vision_tower 340, audio_tower 820, vision_projector 6, audio_projector 2]`.
The arithmetic closes: 59 387 − 1 168 ballast − 138 MTP = 58 081, which is exactly
`language_model.*` (58 218) + `lm_head` (1) − 138 MTP.

### Gates on the real weights (2026-12-06, RTX 5090, `linux-release-znver4-aocc`)

| gate | result | evidence |
|---|---|---|
| SelfCheck | **PASS** ×3 bit-exact | `top1_tok 19904` = `Paris`, `logits_hash e8fa6d8fe13eab1e` (151.7 s) |
| FSI | **2/3** | FSI-02 (see below); FSI-01/03 pass |
| CODE | **3/3** | 140.5 s |
| DET | **3/3** | 317.3 s |
| MCP | **3/3** | 156.4 s (tokenizer-only golden) |
| tool round-trip (real weights) | **PASS** | `get_weather {"city":"Paris"}` through the chatml-v5 GCML codec |

`logits_hash e8fa6d8fe13eab1e` is NOT the Reasoning sibling's
`2743ee1c26f859d5`, and that is the expected shape: the same text tower at a 4x
YaRN factor decodes to different logits at the recorded probe. It is stable
across the three cycles.

**FSI-02 is a form miss, not a quantization miss.** The prompt asks for "a single
line of standard arithmetic operators … using the provided variable names" and
the template golden is the symbolic string
`Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`. The
converted model answered with the **numerically equivalent** expression with the
values substituted
(`Balance_Alpha=((100000000*1.083541-0.0005)*83.152402-0.0005)*0.011104-0.0005`).
The structure and the operator nesting are right; only the requested *form* was
not followed, so the golden was left red rather than rewritten, and the same case
is green on the Reasoning sibling only because that checkpoint happened to emit
the symbolic form.

### Not measured, and why

- **Image, audio and video input.** The engine's `IModel` has no image/audio input
  surface, so the vision and audio towers are counted as ballast and never
  converted (operator decision, 2026-12-06; `Cosmos3-Edge` precedent). This is a
  capability gap in the engine, not a defect of the checkpoint.
- **Source parity for FSI/CODE/DET.** The vendor reference is a multi-GPU FP8 stack
  and an 864 GB BF16 body exceeds this host's 750 GB RAM, so the goldens are
  template-derived with `add_special_tokens=False` (the template spells `<s>`
  literally). Provenance is recorded in each golden's `source` field.
- **The 131072-token context** in `config.json`: the decode session is capped at
  4096 tokens (prompt + generated), as on the sibling — the MLA KV for the full
  window does not fit 32 GB alongside the dense graph.

### Open work

- **O1.** FSI-02 form miss (above) — a golden that pins "symbolic, not numeric"
  is the honest fix, and it belongs in `tools/fsi_prompts.json`'s Output
  Specification for both GigaChat rows rather than in a rewritten golden.
- **O2.** **The automatic expert placement picks the slower side on this card.**
  Canonical 2 048-token rows on the 5090: device placement (`LSX_CPU_MOE=off`)
  **9.61 t/s** (`perf`) / `9.45` (`r3`), TTFT 4.55/4.61 s, 180/182 W; host-CPU
  placement **5.69 t/s**, TTFT 9.26 s, 106 W — the host backend is **1.69x
  slower**. The automatic policy turns the host path on for any AVX-512 host
  (`exec_dispatch.cpp`: `cpu_avx512_expert_gemv = HostAvx512Once()`) without
  consulting the model's working set, which is a win on the 708B member
  (3.71 → 6.41 t/s) and a loss here. Both placements are therefore pinned as
  their own perf rows rather than graded on `auto`. A residency-aware default
  (choose the host path only when the device holds a small fraction of the
  expert set) is the real fix and is not attempted here.
- **O3.** Throughput is bounded by routed-expert H2D, the same ceiling the
  Reasoning sibling documents (`docs/GIGACHAT_SPEED_AUDIT.md`): the model fits only
  as a streamed expert set. 9.61 t/s against the sibling's measured 11.32 is the
  same class; the sibling's number was taken with the same device placement.
