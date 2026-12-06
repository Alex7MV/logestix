# medgemma-2-26b-a4b-it — Gemma-4 MoE medical variant

Source: `google/medgemma-2-26B-A4B-it` (48.1 GiB BF16, two safetensors shards,
`architectures: ["Gemma4ForConditionalGeneration"]`, `model_type: gemma4`).
Family `gemma`, variant `med2`, class `Gemma4_Med2_26BA4BModel`, row
`models/google/medgemma-2-26B-A4B-it.json`. The **same text tower** as
gemma-4-26B-A4B-it (30 layers / 2816 wide / 128 experts top-8 / window 1024 /
full layers 5,11,17,23,29), with its own passport namespace because one
namespace per registered model is the invariant.

Artifact: `<artifact root>/google/medgemma-2-26B-A4B-it/nvfp4`, 15.19 GB,
3874 planes, `mask=34` (bf16 + nvfp4), verified `declared_mask == actual_mask`.

## Verified (2026-12-06, RTX 5090, linux-release-znver4-aocc)

| stage | result |
|---|---|
| convert | **pass** — publishes (this is the first gemma MoE tree that publishes; `M1` below) |
| artifact verify | **pass** — 3874/3874 files, `problems=0`, deep 254 MiB |
| load (synthetic + real) | **pass** |
| model / kernels | **pass** |
| SelfCheck | **PASS** — Paris ×3 bit-exact, `logits_hash 603e69a5ecf42d05`, top-1 `818`, `The capital of France is **Paris**.` |
| tool round-trip | **PASS** — native `call:get_weather{city:Paris}` → `{"city":"Paris"}` |
| MCP (JSON-RPC 2.0) | **3/3 byte-exact** (incl. a `-32602` error payload) |
| CODE | **3/3** |
| DET | **3/3** deterministic |
| FSI | **2/3** — FSI-02 red, measured below |
| perf | **121.50 t/s** auto / **124.10 t/s** bit-exact (TTFT 142/123 ms, 347 W avg) — seeded through the harness |

## Open

### `M2` FSI-02 red: the engine answers numerically where the source answers symbolically

FSI-02 asks for the multi-leg balance equation *using the provided variable
names*; the golden answer (captured from the source) is
`Balance_Alpha=((((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C)`.
The engine emits `Balance_Alpha=((((100000000*1.083541)-0.0005)*83.152402-0.0005)*0.011104-0.0005`
— it substitutes the numbers for the variables.

Measured, in the order the parity procedure prescribes:

1. **The fork is not a tie in the source.** Teacher-forced on the source (bf16,
   transformers 5.15.1) at the 261-token prefix where the engine diverges, the
   source prefers `Rate` (`21796`) at **26.875** over `1` (`236770`) at
   **22.5** — a **+4.375** logit margin for the symbolic form.
2. **The converter is not the cause.** Host-side decode of the written records
   against the source tensors: base NVFP4 relL2 **0.095**, base+residual
   **0.0086** (the documented ~8-bit pair) on `q_proj`/`o_proj`/`gate_proj`
   (sliding and full layers), and the routed experts — split into
   w1=gate / w3=up / w2=down — at **0.0949** with the cross-check at 1.41
   (i.e. the halves are not swapped).
3. **The 4-bit head is not the cause.** With the SOURCE's own final hidden
   state, the artifact's 4-bit head reproduces the source's answer exactly
   (`Rate` 26.803 vs `1` 22.336, against 26.807 / 22.457 with the bf16 head):
   the head costs ~0.12 logits.
4. **The residual plane is live.** Resident pinned set 2.29 GB matches the
   with-residual arithmetic (a 4-bit-only tree of this geometry is ~1.85 GB),
   and the MLP chain and the attention GEMVs both issue the second
   `acc=true` pass.
5. **So the fork belongs to the BODY**: recovering the engine's final normed
   hidden state from its logit row by least squares (the recovery is exact —
   control cos 1.000000) gives **cos 0.9475** against the source, relL2 0.324.
   The remaining 4-bit plane is the **routed experts**, which carry no residual
   and are 88 % of the weights.

**Why it is not fixed here.** A residual plane on the routed experts is the only
remaining precision lever, and it does not fit the shape of the store: the
`ExpertStore` entry is `static_assert`ed ≤ 128 bytes (`hy_moe_flash_load.h`),
and gemma's `GemmaExpertEntry` measures 108 — three more planes (three packed
pointers, three scale pointers, three byte counts, three global scales) take it
to ~156 and break that contract, and it also doubles the
decode's expert read volume (11.4 GB → 22.8 GB per token). That is an
infrastructure change with a measured throughput cost, not an ingestion step.
The family has the same class recorded twice already: gemma-4-12b-it `R22`
(FSI-02, the source itself prefers `1` over `Rate` at the same fork by 0.556)
and gemma-4-31b-it `R` (FSI-01).

**Next step:** if this row's FSI must go green, the lever is an expert residual
plane — which first needs an `ExpertStore` entry-layout change (108 → ~156 bytes
is past the 128-byte cap) — then re-conversion and a fork probe. Until then the
golden stays red and is recorded as debt, not rewritten.

### `M3` the family's `test_gemma_moe_model` is not claimed by this row

`A3.15` keeps that target red on the untouched tree (its synthetic fixture is
validated against the frozen 2816 passport without the
`LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY` escape hatch). This row proves the shared
convert → load → decode body through `test_gemma_moe_med2_model`, which sets the
escape hatch through its manifest `env`. Fixing `A3.15` belongs to the
gemma-4-26b row.
