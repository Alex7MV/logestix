# Inkling-2-Mini — RTX 3090 `int8-w8a16` adaptation report (2027-01-02)

| | |
|---|---|
| Model | `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`, `inkling2_loop`) |
| Converted layout | `int8-w8a16` — per-output-row symmetric INT8 dense projections and routed experts with F32 row scales; BF16/F32 for embed/unembed, norms, router, loop controllers and side tensors; **no residual plane** |
| Source | One 18.2 GiB BF16 safetensors shard (`model-00001-of-00001.safetensors`, 19,526,019,168 bytes) plus an unindexed 0.59 GiB `mtp.safetensors` that the converter never reads |
| Converted tree | 27,134,262,477 bytes (25.27 GiB): 3,072 expert Arrow files + 27 pinned Arrow files (24 layer, 1 global, 2 tokenizer) = 3,099 planes; `artifact.fb` 408,664 bytes `827ba7d783c89dc6d7f235470e66f2f8a8698de78de00b55a494163a4cdc8bcd` |
| Hardware | 1 × RTX 3090 24 GB (`sm_86`), 12 CPU cores, 31 GiB host RAM, CUDA 13.5 |
| Runtime | 2,100-slot bounded device expert cache (15.61 GiB of the 22.83 GiB routed-expert tree) over a neutral mmap expert store; dense plane device-resident |
| Converter | 5 m 13 s wall, peak RSS 4.2 GiB (4,416,616 KiB), exit 0 |
| Date | 2027-01-02 |
| Reference | the checkpoint's `config.json`, `hf_quant_config.json`, `chat_template.jinja` and the source-derived parity fixtures from the 2026-11-21 ingestion; the existing native tool codec |

**Verdict at a glance:** the `int8-w8a16` profile converts, verifies, loads and
executes on the RTX 3090 at **31.06 t/s** (`perf`) and **31.02 t/s** (bit-exact
`r3`) at the canonical 2048-token protocol, with 2,100 resident expert slots and
TTFT 2.30 s. SelfCheck answers `Paris` in 3 bit-identical cycles
(`logits_hash=a88e7d8b82eb9d5e`, knowledge-probe perplexity 31.76); CODE, DET,
MCP, convert, load, model, kernels, tool framing and perf pass. It is **not
fully green**: FSI is 2/3 (FSI-TEST-02 emitted a different arithmetic form than
the source-captured golden) and TOOL is 2/3 (TOOL-TEST-01 added the schema-valid
optional `units` argument). Both are recorded as measured debt; no golden was
rewritten.

---

## Publish-ready post

### Notes from a LogestiX INT8 port of Inkling-2-Mini on a single RTX 3090

Inkling-2-Mini is a looped 24-layer mixture-of-experts text model: the middle 12
layers `[6,18)` run three passes per token (48 applications), with 128 routed
experts top-8, a learned relative-position bank instead of RoPE, AttnRes depth
mixing, and per-pass KV/conv state slots. The release ships dense weights in
BF16 and routed experts in a mixed source precision (NVFP4 for layers 0–19,
MXFP8 for layers 20–23) that only Blackwell FP4/FP8 tensor cores execute. GA10x
has neither, so this work adds the profile the RTX 3090 can execute.

The profile stores the dense attention/MoE-width projections and every routed
expert as symmetric INT8 codes with one F32 scale per output row; the routed
experts are decoded from their source codec and re-encoded at 8 bits. The token
embedding and output head, every norm, the router, the AttnRes and cross-pass
queries, the loop controllers and small side tensors stay in source precision.
There is no residual plane. Experts are read through a bounded device LRU cache
(2,100 slots of 2–3,072 experts, sized from free VRAM) over an mmap-backed host
store, so host memory stays bounded and no private pinned arena is allocated.

#### What worked well

- **The model executes on a consumer Ampere card at usable speed.** Conversion,
  load, model, kernels, SelfCheck, CODE, DET, MCP and perf pass on the 3090;
  31.06 t/s auto and 31.02 t/s strict bit-exact, TTFT 2.30 s, 237.6 W average /
  258.0 W peak (263.3 W peak in `r3`).
- **Knowledge is preserved.** The framed Paris probe reproduces the model's own
  opener/thinking stream and answers Paris at token 27 of the 32-token window,
  bit-identically over 3 cycles; the teacher-forced sentence probe has mean NLL
  3.458 (perplexity 31.76), matching the source's own value.
- **Three parity gates are green.** CODE 3/3, DET 3/3 deterministic across three
  runs per case, MCP 3/3 exact JSON documents.
- **Host memory is bounded.** The 24.5 GB int8 expert tree stays mmap-backed;
  the device cache holds 15.61 GiB, and conversion peaked at 4.2 GiB RSS.

#### Checkpoint semantics that were easy to get wrong

1. **The loop is the architecture.** Extra passes restart from pre-loop hidden
   and block-stack snapshots and receive cross-pass messages; every pass owns
   its own KV and short-convolution slots (48 cache slots).
2. **No RoPE.** Position enters through a learned per-head relative bias bank of
   16 profiles over 1024 distances with per-head L2 clipping.
3. **The routed experts ship in two codecs** (NVFP4 layers 0–19, MXFP8 layers
   20–23) visible only in `hf_quant_config.json` and the tensor dtypes.
4. **The fused expert slab is row-interleaved** (`[gate₀, up₀, gate₁, up₁, …]`)
   and must be de-interleaved for weights and scales; splitting it in halves
   keeps every byte and destroys the knowledge.
5. **`loop_config` lives inside `text_config`**, and the attention depth-mix
   queries are indexed by `layer-1` while the MLP queries are indexed by layer.
6. **`mtp.safetensors` is not in the index** and must be ignored; the 422
   vision-tower tensors are stripped and counted.

#### Two gates that stayed red

- **FSI-TEST-02.** Expected `Balance_Alpha=100000000`; the int8 profile emitted
  `Balance_Alpha=((100000000*Rate_A-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`.
  FSI-TEST-01 and FSI-TEST-03 pass.
- **TOOL-TEST-01.** Expected `get_weather_alerts({"city":"Paris"})`; the int8
  profile emitted the same call with the schema's optional
  `"units":"metric"` argument (`arguments: unexpected key 'units'`). TOOL-TEST-02
  and TOOL-TEST-03 pass.

Both are behaviour differences under INT8 weight precision, not crashes or
artifact corruption. The goldens are source-captured and were not rewritten.

#### What we would ask the checkpoint authors

- Document the expert codec split in `config.json`; only the quantization ledger
  and tensor dtypes reveal that 20 layers are FP4 and 4 are FP8.
- State that no RoPE is used and that the relative bias bank is the positional
  mechanism; generic decoder assumptions silently produce fluent wrong text.

#### What we did not measure

- **Long context beyond the engine's 8,192-token bound.** The checkpoint declares
  1,048,576 tokens; the engine allocates KV for up to 8,192 positions.
- **Vision and MTP.** The vision tower is stripped and counted; the 3-layer MTP
  head is not read or applied. The port is text-only.
- **A source-model forward oracle on this host.** FSI/CODE/DET goldens are the
  2026-11-21 source-captured fixtures, not a fresh source run; no BF16/DGX
  oracle was available here.
- **`sm_87` / Jetson Orin and `sm_120`.** The artifact is architecture-neutral
  within GA10x, but no Orin or Blackwell device was attached.
- **A residual or second precision plane.** Not attempted; the profile is a
  single INT8 plane plus high-precision edges.
- **Sampling quality.** All parity numbers are greedy.

---

## Evidence

### Stage 0 triage

See `docs/superpowers/specs/2027-01-02-inkling-2-mini-rtx3090-int8-design.md`
and plan `docs/superpowers/plans/2027-01-02-inkling-2-mini-rtx3090-int8.md`.
Re-verified geometry: hidden 2304, 24 layers, loop `[6,18)` × 3 passes (48
applications), 24 heads / 8 kv heads / head_dim 128, 128 experts top-8 ×
intermediate 1152, sliding window 1024 with full layers `{5,11,17,23}`, rel bank
16 × 1024, AttnRes block 6, gate rank 64; tiktoken BPE kind 2, eos 200006,
pad 199999, no BOS; 422 vision tensors + 0.59 GiB unindexed MTP stripped.

### Registry

`models/thinkingmachines/Inkling-2-Mini.json` gains `profiles.int8-w8a16`
(status `built`, target `nvidia:sm_86`, mask 11, codecs `bf16/f32/int8`) and
`preferred_profile: "int8-w8a16"`; the historical `nvfp4` profile stays
`not-built`. `docs/MODELS.md` and `docs/SELFCHECK_MATRIX.md` were regenerated
with `tools/gen_model_manifest.py --docs --matrix --strict`.

### Code

- `libs/lsxcommon/src/inkling_moe_loop_convert.cpp` (+ header): `CodecProfile`
  argument (`int8-w8a16` only besides nvfp4), host `int8q`-contract quantizer
  for the eight projection kinds, source NVFP4/MXFP8 expert decode +
  de-interleave + per-row INT8 encode, `profile` / `int8_tensor_count` index
  fields, int8 VRAM policy.
- `apps/lsxforge/src/codec_profiles.cpp`, `main.cpp`: `kInklingLoop` consumes
  profiles and implements nvfp4 + int8-w8a16, refuses bf16.
- `libs/lsxcommon/include/lsxcommon/inkling_moe_loop_load.h` /
  `src/inkling_moe_loop_load.cpp`: `InklingLoopExpertCodec` (per-layer
  NVFP4/MXFP8/int8), `expert_int8` projection from the artifact layer codec map
  (fast path from repo `layer_codec`), `gemv::DenseWeight` companions, strict
  missing-`.scale` and mixed-tree refusals, INT8 plane offsets (per-row F32
  scales), `Free()` teardown, bounded LRU device expert cache
  (`InklingLoopEnsureDeviceExpert`), `LoadInklingLoopTopology` optional
  supplied codec map.
- `libs/lsxcommon/src/inkling_moe_loop_inference_pipeline.cu`: dense projections
  through the neutral `RunWeightGemm` int8 arm; routed experts via
  `gemv::RunLxGemmVecInt8` + softcapped SwiGLU + `RunInklingExpertAccumulate`;
  int8 scratch sizing; bounded-cache staging.
- `libs/lsxcommon/src/inkling_moe_loop_model.cpp`: profile-aware expert store
  (no whole-tree pin for int8), persistent/expert-cache governor leases,
  `expert_cache_slots` reporting.
- `libs/lsxcommon/include/lsxcommon/layer_codec_map.h`: third I8 projection bit.

### Tests (synthetic TDD, all green)

- `tests/test_inkling_moe_loop_convert.cpp`: new int8 case — profile/index
  fields, pure-I8 codec mask, I8 dense + F32 scales against per-row error bound,
  BF16/F32 edges untouched, uniform I8 experts on both source codecs with
  de-interleave and bound checks. Full suite 31,466 assertions / 4 cases.
- `tests/test_inkling_moe_loop_loader.cpp`: new int8 cases — topology/profile,
  I8 dense + device bytes, I8 expert store views, byte-exact int8 device slab,
  missing-scale and mixed-tree refusals, bounded LRU cache eviction/reload,
  supplied-codec-map fast path. Full suite 2,062 assertions / 10 cases.
- `tests/test_inkling_moe_loop_pipeline.cu`: new int8 case — full trace,
  determinism, bounded 2-slot cache bit-identical to host staging, generation.
- `tests/test_inkling_moe_loop_model.cpp`: new int8 case — Load, Infer,
  determinism, streaming callback, pre-set abort.
- `apps/lsxforge/tests/test_forge_codec_profile.cpp`: inkling-loop profile case.
- `ctest -R "^(test_inkling_moe_loop_convert|test_inkling_moe_loop_loader|test_inkling_moe_loop_constants|test_inkling_moe_loop_model|test_inkling_moe_loop_pipeline|test_inkling_moe_loop_tool_framing|test_inkling_moe_loop_kernels)$"`
  in `build/linux-release-sm86`: **7/7 passed** (48 s).

### Conversion

```bash
export LSX_SOURCE_ROOT=~/lsx_store/models LSX_ARTIFACT_ROOT=~/lsx_store/artifacts
build/linux-release-sm86/apps/lsxforge/lsxforge --inkling_loop \
  --codec-profile int8-w8a16 \
  --input $LSX_SOURCE_ROOT/thinkingmachines/Inkling-2-Mini --output /tmp/ignored
```

- wall 5 m 13.35 s, user 296.01 s, peak RSS 4,416,616 KiB, exit 0.
- `artifact.fb written: profile=int8-w8a16 mask=11 planes=3099`.
- `lsxforge --verify`: `declared_mask=11 actual_mask=11 problems=0`;
  `arrow verify: files=3099 footer_ok=3099 deep=34 problems=0`.
- Artifact tree bytes: 27,134,262,477 (`experts/` 24,525,256,704 + `pinned/`
  2,582,410,054 + sidecars). `model.index.json`: `profile int8-w8a16`,
  `int8_tensor_count 152`, `total_experts 3072`.

### Gates on the RTX 3090

| gate | result | evidence |
|---|---|---|
| SelfCheck (framed Paris, 32-token window, ×3) | **pass** | Paris inside the stream, `logits_hash=a88e7d8b82eb9d5e`, 3 bit-identical cycles, knowledge probe mean NLL 3.458 → perplexity 31.76 |
| FSI | **fail 2/3** | FSI-TEST-01/03 pass; FSI-TEST-02 expected `Balance_Alpha=100000000`, extracted `Balance_Alpha=((100000000*Rate_A-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C` |
| CODE | **pass 3/3** | CODE-TEST-01/02/03 exact |
| DET | **pass 3/3** | DET-TEST-01/02/03, `deterministic=true` over 3 runs each |
| MCP | **pass 3/3** | all three exact JSON documents |
| TOOL | **fail 2/3** | TOOL-TEST-01 extracted `get_weather_alerts({"city":"Paris","units":"metric"})`, unexpected key `units`; TOOL-TEST-02/03 pass |
| perf (`test_perf_baseline_inkling_2_mini`) | **pass** | passed in 161.14 s, seeded two `rtx 3090` rows |

Golden resolution logged `golden: .../fixtures/<kind>/inkling-2-mini.json
(profile 'int8-w8a16', no profile-specific file: using the historical golden)`
for every gate — expected fallback, not profile-specific evidence.

Gate wall times (log timestamps): FSI 2 m 55 s, CODE 2 m 53 s, DET 4 m 50 s,
MCP 2 m 55 s, TOOL ~6 m 30 s, SelfCheck 18.6 s.

### Perf rows (harness-written by `test_perf_baseline_inkling_2_mini`)

| gpu_key | mode | tokens/s | max_gen | ttft_ms | avg W | peak W | expert slots |
|---|---|---|---|---|---|---|---|
| `rtx 3090` | `perf` | **31.06** | 2048 | 2298.85 | 237.57 | 257.98 | 2100 |
| `rtx 3090` | `r3` | **31.02** | 2048 | 2258.63 | 242.56 | 263.29 | 2100 |

Prompt: `The capital of France is`. The historical `rtx 5090` rows
(34.1 / 32.1 t/s, 2026-11-22) are untouched.

### Open items / debt

- FSI-TEST-02 and TOOL-TEST-01 red on the int8 profile (measured outputs above);
  goldens source-captured and unchanged. Recorded in `models/thinkingmachines/Inkling-2-Mini.json`
  and `docs/open-tasks/live/models/inkling-2-mini.md`.
- Vision tower stripped, MTP unapplied, context beyond 8,192 not exercised,
  no `sm_87`/`sm_120` measurement, no residual plane.
- The historical `nvfp4` profile remains `not-built` in this store; its
  2026-11-21 report is unchanged.
