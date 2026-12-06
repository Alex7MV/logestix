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
| SelfCheck | **PASS** ×3 bit-exact | `top1_tok 19904` = `Paris`, `logits_hash 88558c52b20bf065` (device placement, 127 s) |
| FSI | **1/3** | FSI-01 and FSI-02 (both below); FSI-03 passes |
| CODE | **3/3** | 140.5 s |
| DET | **3/3** | 317.3 s |
| MCP | **3/3** | 156.4 s (tokenizer-only golden) |
| tool round-trip (real weights) | **PASS** | `get_weather {"city":"Paris"}` through the chatml-v5 GCML codec |

`logits_hash 88558c52b20bf065` is NOT the Reasoning sibling's
`2743ee1c26f859d5`, and that is the expected shape: the same text tower at a 4x
YaRN factor decodes to different logits at the recorded probe. It is stable
across the three cycles.

**It is also placement-pinned, and the first capture was in the wrong placement.**
The initial number (`e8fa6d8fe13eab1e`) came from a run with the AUTOMATIC expert
placement, which on this card puts routed experts on the host with 80 threads; the
lifecycle target pins `LSX_CPU_MOE=off`, so that target went red against a
golden captured somewhere else. Both numbers are stable — device `88558c…` 9/9
cycles over three processes, host `e8fa…` 3/3 — so this was never
nondeterminism: the host FFN (AVX-512) and the device FFN (NVFP4 tensor cores)
simply do not produce bit-identical logits. The recorded value is the device one,
which is the matrix convention and the placement the target runs; the host number
is recorded here as a measurement only.

**FSI-01 is the annuity-due class, and it is a real arithmetic deviation.** The
prompt asks for the present value of an annuity-**due** under continuous
compounding and prints the template
`PV=CF*((1-exp(-r*n))/(1-exp(-r)))`, which *is* the due form
(`sum_{k=0}^{n-1} e^{-rk}`). The model answered
`PV=CF*((1-exp(-r*n))/(1-exp(-r)))*exp(r)` — it read the template as the
*immediate* form and converted it to due, which is only correct if the input were
immediate. The factor is exactly `e^r`, so the answer is **8.709 % high** at
r = 0.0835 (13 812 930 → 15 015 832 at CF = 2 500 000, n = 7). It is not an
extractor artefact — the raw generation is one line — and it is not this
checkpoint's invention: the identical factor is recorded on `MiniMax-M3` (`R4`)
and on both Nemotron rows (`R19`, and the Lightning `nvfp4` row). That makes it a
prompt-class ambiguity plus a model habit, and the golden stays as it is.

**FSI-02 is a form miss, not a quantization miss.** The prompt asks for "a single
line of standard arithmetic operators … using the provided variable names" and
the template golden is the symbolic string
`Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`. The
converted model answered with the **numerically equivalent** expression with the
values substituted
(`Balance_Alpha=((100000000*1.083541-0.0005)*83.152402-0.0005)*0.011104-0.0005`).
The structure and the operator nesting are right; only the requested *form* was
not followed, so the golden was left red rather than rewritten.
`DeepSeek-V4-Pro-0813` is red on the same case for the same reason (`R3`).

**The tally was 2/3 for a while and that was a miscount.** The first record named
only FSI-02; two independent clean runs (3 cycles each, 2026-12-06 13:36 and
15:47) both give FSI-01 red and FSI-03 green. No `excluded_cases` entry was added:
the Ultra row uses that after proving the deviation reproduces on a runnable
source, and this checkpoint has none here.

**The FSI verdict is placement-independent, which was checked rather than
assumed.** The parity targets declare no placement pin, so on this card they run
the automatic/host path — the same mismatch that produced the SelfCheck golden
problem. Measured explicitly: `LSX_CPU_MOE=off` (device) on the same binary gives
the *same* three results and the **same extracted strings**, 1/3, in 105 s instead
of 188 s. This is expected once the mechanism is named: an FSI case compares
extracted *text*, so the small numeric difference between the two expert paths
cannot move it, while the SelfCheck gate hashes 128 256 logits and cannot survive
that difference. The two gates therefore differ in placement sensitivity by
construction, and the unpinned parity targets are not currently misreporting — but
a text gate near a tie would still be placement-sensitive, which is the latent
risk to watch if a future parity row starts flipping.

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

- **O1.** Two FSI reds (above), neither of which is this checkpoint's defect to
  fix locally. **FSI-02** wants an Output Specification that pins "symbolic, not
  numeric" — a change in `tools/fsi_prompts.json` that moves every row's golden,
  so it needs its own sweep. **FSI-01** is the annuity-due prompt-class ambiguity
  (`R4`, `R19`): the template is the due form and the prompt also says "due",
  which is why four independent models append the extra period. Disambiguating it
  is the same shared-file change with the same blast radius. Until then both stay
  red here rather than being excluded.
- **O2.** **The automatic expert placement picks the slower side on this card.**
  Canonical 2 048-token rows on the 5090: device placement (`LSX_CPU_MOE=off`)
  **9.61 t/s** (`perf`) / `9.46` (`r3`), TTFT 4.55/4.61 s, 180/182 W; host-CPU
  placement **4.79 t/s**, TTFT 10.62 s, 101 W at the shipped 64-thread pool — the
  host backend is **2.0x slower**. (That row was seeded at **5.69 t/s** when the
  pool was still sized from the core count, 80 threads, i.e. the cap costs this
  row ~16 %. That is `O5`/`§G11`, not part of this finding: the ordering — device
  wins — holds at both thread counts.) The automatic policy turns the host path on
  for any AVX-512 host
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
- **O4. No host-placement SelfCheck target, so the default path is not gated.**
  `stages.selfcheck` declares only `test_gigachat_moe_omni_selfcheck`, which pins
  `LSX_CPU_MOE=off`; the 708B row is the precedent for the other half
  (`_selfcheck_hybrid` with `LSX_CPU_MOE=all-cpu` and a `logits_hash_hybrid`).
  It matters here more than the target count suggests: the automatic placement on
  this card *chooses the host backend*, so the path a default `auto` run takes is
  the path with no parity gate of its own. The cheap fix is a second selfcheck
  target once `O2`'s residency-aware default makes the device path the automatic
  one; until then the host hash is recorded above as prose (`e8fa6d8fe13eab1e`,
  3/3 cycles) and is stable, not noisy.
- **O5. The host thread budget's bandwidth input is a constant, not a probe.**
  `cpu_thread_pool.h` derives the pool from
  `min(physical_cores, 64, host_stream_gbs / (210.0 / 64))`, where 210 GB/s is the
  number a `layer_10` sequential probe read at 64 threads
  (`gigachat4-708b-a41b.md`). Two things follow: on any host with a slower memory
  subsystem the pool shrinks correctly without code changes, but on a *faster* one
  the cap is the binding term, and the knee measured on sequential probe reads is
  not necessarily the knee for these gathered expert reads. A real
  host-bandwidth probe (multi-thread, at startup) is the honest input; the constant
  is what ships until it exists. The research plan and the numbers live in
  `docs/open-tasks/live/instruments-and-guards.md` **§G11**, which is the tracker
  for this question across every hybrid row.

  It is O5 here because this row is where the cost was measured: the same host
  placement, canonical 2 048-token protocol, went **5.69 t/s on the 80-thread
  pool** (the pre-cap reference) to **4.82 t/s on the shipped 64-thread pool** —
  84.7 %, outside the harness tolerance. The perf row was re-seeded at 4.82 so the
  reference describes the shipped binary rather than a configuration this tree no
  longer builds; §G11 keeps both numbers, and the sweep it plans is what decides
  whether the cap stays.
