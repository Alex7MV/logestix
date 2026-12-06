# MedGemma 2 26B A4B IT — NVFP4 ingestion report (2026‑12‑06)

Model: `google/medgemma-2-26B-A4B-it` (`architectures: Gemma4ForConditionalGeneration`,
`model_type: gemma4`), 30 layers, 2816 hidden, 128 routed experts top‑8, a
1024‑token sliding window, five full‑attention layers at 5/11/17/23/29, tied
embed/lm_head. Converted on 2026‑12‑06 to the vendor‑neutral NVFP4 profile on an
RTX 5090 (32 GB, sm_120, CUDA 13.5).

---

## Publish‑ready post

**What was converted.** The 48.1 GiB BF16 checkpoint was ingested into a
**15.2 GB** NVFP4 text artifact: 30 decoder layers (Q/K/V/O projections, the
2112‑wide GeGLU dense MLP, 128 routed experts at 704 width, the router triple,
four RMSNorms plus a per‑layer scalar), the tied embedding / output table, the
tokenizer and the chat template. **356 multimodal tensors** — a 27‑layer vision
transformer (`model.vision_tower.encoder.*`, 351), its patch embedder, its
standardisation pair and an `embed_vision` projection adapter — were identified,
counted in `model.index.json` as `skipped_visual_tensors: 356` and stripped; this
engine is text‑only.

**The checkpoint's lineage matters more than its name.** It is the medical
sibling of `gemma-4-26B-A4B-it`: a field‑by‑field diff of the two `config.json`
files reports only the transformers version, the vision tower's soft‑token budget
(280 → 1120) and an explicit `per_layer_config` block that the 26B leaves
implicit. Every text‑tower number is identical, so the family's converter,
loader, expert store, kernels and tool codec apply unchanged and only the frozen
passport differs. That is the useful finding for anyone checking a "medgemma"
checkpoint: **do not infer the text tower from the medical name** — one member of
this line (`medgemma-2-E4B-it`) is a 42‑layer / 2560‑wide dense model with
Per‑Layer Embeddings and KV sharing, and it would fail every geometry gate here.

**What the checkpoint forced into the engine** (each is a way to get
plausible‑but‑wrong tokens):

- **The generation prompt is the family one, and that is a measurement, not an
  assumption.** Its `chat_template.jinja` is byte‑identical to the 26B's, so
  `add_generation_prompt` DOES append the empty `<|channel>thought\n<channel|>`
  when thinking is off. Verified three ways: the tokenizer‑only MCP capture's
  framed ids end in `105 4368 107 100 45518 107 101`; all three of its
  `input_ids` arrays are identical to the gemma‑4‑26B golden's; and greedy
  continuation of "The capital of France is" on bf16 weights with that frame
  gives `The capital of France is **Paris**.` The sibling medical row needs the
  channel‑free frame and would answer `The capital of France.\nFrance.\nIdentify`
  under this one.
- **`attention_k_eq_v` is TRUE here.** The five full‑attention layers ship no
  `v_proj` at all — V is the raw `k_proj` output. The E4B's "every layer owns its
  own v_proj" rule must not fire, or those five layers attend with the wrong
  tensor.
- **Two RoPE encodings in one model.** The 25 sliding layers use full‑width
  rotary at θ=10⁴; the 5 full layers use *proportional* partial rotary (θ=10⁶, a
  quarter of the frequency pairs active) over a 512‑wide head.
- **No attention score scale.** Q and K are per‑head RMS‑normalised before the
  product, so an inherited `1/sqrt(head_dim)` is a numeric defect, not a
  rounding difference.
- **The embedding table is scaled by `bf16(sqrt(2816)) = 53.0`**, and the same
  table is the output projection (tied), followed by `tanh(l/30)*30`.
- **Router renormalisation is three‑stage**: `rms_plain(x) * router_scale *
  H^-0.5`, projection, softmax over all 128, top‑8, renormalise, then multiply by
  `per_expert_scale`.

**Artifact‑level defects found in the checkpoint, with suggestions to the
authors** — two, both of which a naive consumer would miss:

1. **`num_global_key_value_heads` is declared twice with different status.** The
   global field says `2`; `per_layer_config` repeats `num_key_value_heads: 2` and
   `head_dim: 512` for the five full layers. Two spellings of one fact is a trap
   the moment a consumer reads only one: taking `num_key_value_heads: 8` for all
   layers sizes the full layers' K/V at 8×256 instead of 2×512 — the same byte
   count, a different tensor. *Observed failure mode:* it loads, and the five
   full layers attend with a permuted cache. *Suggestion:* one field, or state
   explicitly that `per_layer_config` is authoritative for the listed layers.
2. **`eos_token_id` is declared at three nesting levels** — `text_config` (`1`),
   the top level (`[1, 106]`) and `generation_config.json` (`[1, 106, 50]`).
   *Observed failure mode:* reading only `config.json` runs past the end of a
   turn instead of stopping on `<end_of_turn>` (106) or the tool turn (50).
   *Suggestion:* one array, one place.

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑06,
2 289 566 328 B pinned + a 16 GiB pinned expert store):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — bit‑exact over 3 cycles, `logits_hash 603e69a5ecf42d05`, top‑1 `818`, text `The capital of France is **Paris**.` |
| tool‑call round‑trip | **PASS** — native `call:get_weather{city:Paris}` rendered and parsed to `{"city":"Paris"}` |
| MCP payload parity (JSON‑RPC 2.0) | **3/3**, byte‑exact to the protocol template, including a `-32602` error response |
| CODE parity | **3/3** |
| DET parity (3 runs each) | **3/3**, deterministic |
| FSI parity | **2/3** — FSI‑02 red, measured below |
| artifact verify | **PASS** — 3874/3874 files, `declared_mask == actual_mask = 34`, 254 MiB deep payload audit, 0 problems |
| decode throughput | **121.50 t/s** auto / **124.10 t/s** bit‑exact at the canonical 2048‑token protocol (TTFT 142 / 123 ms, 347 W avg / 371 W peak, 853 power samples) |

**The one open gate, stated honestly.** FSI‑02 asks for a three‑leg balance
equation *using the provided variable names*; the golden is
`Balance_Alpha=((((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C)`. The
engine writes the same expression **with the numbers substituted**. This is not a
tie being lost to rounding: teacher‑forced on the bf16 source at the 261‑token
prefix where the engine diverges, the source prefers `Rate` at **26.875** over
`1` at **22.5**, a **+4.375** logit margin for the symbolic form. Four
measurements then localise it:

- the converted records decode faithfully — base NVFP4 relL2 **0.095**,
  base+residual **0.0086**, on the attention projections and the dense MLP of
  both a sliding and a full layer, and the routed experts at **0.0949** with
  `w1`/`w3` unswapped (cross‑check 1.41, so the halves are not silently
  exchanged);
- the **4‑bit head is not the owner**: fed the source's own final hidden state,
  the artifact's 4‑bit table reproduces the source's answer (`Rate` 26.803 vs
  `1` 22.336) against 26.807 / 22.457 for the bf16 table — it costs ~0.12 logits;
- recovering the engine's final hidden state from its logit row (`262144`
  equations, `2816` unknowns; the recovery is exact, control cos `1.000000`)
  gives **cos 0.9475** against the source, i.e. the body has drifted while the
  head still resolves the same neighbourhood;
- so the residual belongs on the **routed experts** — 88 % of the weights, the
  only plane that carries no residual, and the plane that owns the decode's read
  volume.

A plane-substitution bisect (replace the SOURCE model's weights with the
artifact's decoded planes group by group, then re-read the fork margin) was
started to confirm which group owns the remaining gap and was **abandoned
unfinished**: dequantizing 30 × 128 experts on the host and re-running the
forward holds the card for ~30 GB and does not finish in a useful time, and the
required lifecycle stages (perf seeding) need the GPU exclusively. The inference
above rests on planes that were measured individually, not on that run.

Attaching a residual to the experts is an infrastructure change, not an
ingestion step: the neutral `ExpertStore` entry is `static_assert`ed ≤ 128 bytes
(`hy_moe_flash_load.h`) and gemma's entry measures 108, so three more planes
(~156 bytes) break that contract, and a second plane doubles the per‑token expert read
(11.4 GB → 22.8 GB), which is a measured throughput cost. Until that lands the
golden stays red, recorded as debt — a golden is source parity and is never
rewritten to make a gate pass.

**What was not measured and why.** No long‑context run (the checkpoint declares
262 144 positions; 2048 is the canonical perf protocol and the longest context
measured here). No batched or multi‑turn serving. No `bf16` or `int8-w8a16`
profile for this checkpoint — the card's 32 GB cannot hold a 48 GiB bf16 tree
resident, and `int8-w8a16` exists for GA10x parts without FP4 tensor cores. The
sibling `gemma-4-26b-a4b-it` was not re‑converted or re‑gated here, even though
this work removed its publishing blocker.

---

## Evidence

### Stage 0 design and plan

`docs/superpowers/plans/2026-12-06-medgemma-2-26b-a4b-ingestion.md` — the triage
table (geometry, tokenizer verdict, ballast count, feasibility), the four
pre-existing blockers found in Stage 0, and the stage list this report closes.

### Registry and targets

- `models/google/medgemma-2-26B-A4B-it.json` — the only hand-written row. Every
  target, label, timeout, GPU lock, `SKIP_RETURN_CODE` and environment below it
  is generated into `${CMAKE_BUILD_DIR}/generated/`.
- `python3 tools/gen_model_manifest.py --print-model-targets medgemma-2-26b-a4b-it`
  → 15 targets across convert/load/model/kernels/selfcheck/fsi/code/det/mcp/perf.
- `python3 tools/gen_model_manifest.py --strict` → clean.
- `docs/MODELS.md` regenerated (it is the per-model catalogue).

### Convert

```
LSX_SOURCE_ROOT=… LSX_ARTIFACT_ROOT=… lsxforge --gemma4 \
    --input medgemma-2-26b-a4b-it --codec-profile nvfp4
```

Preflight: `source=48.1 GiB estimate=29.9 GiB free=1541.4 GiB` →
`artifact.fb written: profile=nvfp4 mask=34 planes=3874 (scan: 3874 files, 3874
from the write ledger)`. Tree 15 191 937 348 B.

`--verify` on the published profile:

```
artifact verify: declared_mask=34 actual_mask=34 deep=0 problems=0
arrow verify: files=3874 footer_ok=3874 deep=63 deep_MiB=254 problems=0
```

Provider digest: `sha256(artifact.fb) = d09f7e7a6008ee4e2fd21e6615d92aef3390f3c1641ccb6f9a1faf26e9f0e342`.

### Gates (real weights, Release/AOCC tree)

```
ctest --preset linux-release-znver4-aocc -L "^model-medgemma-2-26b-a4b-it$" -j 1
```

| target | verdict |
|---|---|
| `test_gemma_moe_med2_convert` | pass — includes the artifact scan, the D1 codec spelling, the index provenance/ballast/residual fields, the unclassified-tensor refusal and the ballast-free VRAM profile |
| `test_gemma_moe_med2_model` | pass — passport vs the real `config.json`, the geometry gate refusing every sibling tree, factory registration, synthetic convert→load→decode determinism, streaming order, cooperative cancel, the fixture-bounds case, and the out-of-vocabulary refusal |
| `test_gemma_moe_loader` | pass (434 assertions) |
| `test_gemma_moe_norm` / `_rotary` / `_attn` / `_moe` | pass (shared kernel layer) |
| `test_gemma_prompt_framing` | pass (193 assertions) — includes the new case that pins THIS checkpoint to `gemma::kFraming` on its own tokenizer |
| `test_gemma_tool_framing` | pass |
| `test_gemma_moe_med2_selfcheck` | **pass** — Paris ×3, `603e69a5ecf42d05`, top‑1 818, tool round‑trip green |
| `test_gemma_moe_med2_mcp_selfcheck` | **3/3**, `exact=true` on all three |
| `test_gemma_moe_med2_code_selfcheck` | **3/3** |
| `test_gemma_moe_med2_det_selfcheck` | **3/3** deterministic |
| `test_gemma_moe_med2_fsi_selfcheck` | **2/3** — FSI‑02 red, cause measured in `M2` |
| `test_perf_baseline_medgemma_2_26b_a4b_it` | **pass** — seeds both modes on the real tree |

The full label run (`ctest -L "^model-medgemma-2-26b-a4b-it$" -j 1`) is
**14/15**, the single failure being `test_gemma_moe_med2_fsi_selfcheck` for the
reason above; every other target, including the two `fast` framing targets and
the perf row, passes.

Goldens were captured from the source checkpoint through
`tools/{fsi,code,det}_capture.py` with `--type medgemma-2-26b-a4b-it`, after
`tools/medgemma2_oracle.py` had been generalised to verify the *per-checkpoint*
generation frame (it refuses to capture when the checkpoint's own template no
longer renders the frame the engine serves). The MCP golden is protocol-defined
and captured tokenizer-only.

### Open items

- `docs/open-tasks/live/models/medgemma-2-26b-a4b-it.md` — `M2` (FSI‑02 red,
  with the four measurements above and the expert-residual next step) and `M3`
  (the family's `test_gemma_moe_model` is not claimed; `A3.15` belongs to the
  26B sibling).
- `M1` (in `docs/open-tasks/live/infra-migrations.md`) is **closed** by this
  work: the gemma MoE converter now names its codecs, so its artifacts publish.
  This row is the first gemma MoE tree that does.
- `A3.7` (gemma NVFP4 embed gather reads out of bounds) is root-caused as a
  fixture defect: the family fixture built every tensor from raw 16‑bit
  pseudo-random patterns scaled like `1.1e35`, so RMSNorm pushed `x²` past
  FLT_MAX, the logits became NaN, `argmax` returned its `-1` sentinel and the
  gather indexed one row before its base. Both halves are fixed and pinned here:
  the fixture is bounded (`|v| <= 0.75`, scanned by a test), and the decode now
  refuses an out-of-vocabulary id instead of dereferencing it.
