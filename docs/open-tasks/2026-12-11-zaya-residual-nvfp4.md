# zaya1.5-8b-diffusion — R29 closed: residual NVFP4 expert plane

**Resolved 2026-12-11.** The red FSI-02 was closed by adding one residual
NVFP4 plane per expert projection. The final artifact passes the full release
model label 11/11:

- artifact `d0dd16814d5b5bc0c4b5d2a8004232fc65046264102f226812d0b3fcb2b5794e`,
  1,323 planes, codec mask 35, tree 10,685,343,147 bytes;
- SelfCheck Paris x3 `b6a1dc1b738c5332` (top-1 107), FSI 3/3, CODE 3/3,
  DET 3/3, MCP 3/3, tool round-trip, cooperative cancel;
- the formerly red FSI-02 now answers
  `Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`;
- perf harness re-seeded after the intentional second expert GEMV:
  **22.32 t/s** (`r3` **20.77 t/s**) at the canonical 2048-token protocol;
- resident weights 10,141 MiB; VRAM profile min 10,634,549,568 /
  optimal 16,674,347,328 / max 16,674,347,328 bytes at context 131072;
- full fast sweep 227/227 and 11/11 model/registry guards.

The investigation and residual design that led here are preserved below and
in `docs/model-reports/2026-12-11-ZAYA1.5-8B-Diffusion.md`.

## Historical base-only investigation (superseded by the resolution above)

### R29. FSI-TEST-02 is unreachable for this checkpoint's NVFP4-expert artifact (2026-12-11)

The AR text backbone is ingested (`--zaya`, format tag
`logestix-zaya-nvfp4`, artifact `Zyphra/ZAYA1.5-8B-Diffusion/nvfp4`,
`artifact.fb` sha256
`507a7e376ccc1f019a6ed28cdaac0b0374bcba7a06aed44e1878e21f44571ef3`).
SelfCheck is Paris ×3 (`dc4c8656afc9019e`), CODE 3/3, DET 3/3,
MCP 3/3, FSI **2/3**. The open item is the one red case:

```
source (BF16):       Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C
engine (NVFP4):      Balance_Alpha=(((100000000*1.083541)-0.0005)*83.152402-0.0005)*0.011104-0.0005
```

This is measured codec attribution, not an engine defect. The source itself,
with its own routed-expert matrices replaced by the artifact's exact NVFP4
values (E2M1 nearest/ties-lower, E4M3FN RNE block scales, `gs=amax/6`,
bit-identical to the stored bytes), produces the engine answer token for
token. The engine also matches exact fp64 math on its own inputs to
0.12–0.15% at expert/attention granularity.

**First-token causal localization (2026-12-11).** The captured frame is 250
ids and matches `apply_chat_template(enable_thinking=False)` with
`add_special_tokens=False` exactly, so framing/tokenization is not the cause.
The first difference is generated token 15, immediately after
`Balance_Alpha=(((100000000*`:

```
                        Rate (id 21796)   1 (id 236770)   margin
source BF16                  24.75            21.75       +3.000
source + all exact NVFP4     21.50            23.375      -1.875
```

The source's answer stays on the instructed variable path (`Rate_A`); the
artifact's exact weights make the equivalent numeric continuation win. The
margin moves 4.875 logits, not a token-ID or extraction tie.

Layer sweeps at that same teacher-forced prefix:

- Quantizing **any one layer alone** (0 through 39) keeps `Rate` on top; the
  margin stays positive at **+1.375 to +4.50**.
- Quantizing layers **2..39** keeps `Rate` on top, margin **+1.125**.
- Quantizing layers **1..39** flips to `1`, margin **-1.75**.
- Quantizing all layers 0..39 gives margin **-1.875**, matching generation.

So this is not one damaged layer or a router tie: quantized experts across
layers 1–39 create an interacting drift, and layer 1 is the threshold trigger
in that context. Layer 0 is not required for the flip. The artifact is faithful
to its stored weights; the current NVFP4 encoding moves a borderline semantic
choice. That is a measured property of this artifact's codec, not evidence that
no alternative NVFP4 quantization could behave differently; a new codec is a
new artifact and needs its own measurement.

Closing the item requires a codec/schema decision — higher-precision experts,
a residual plane, or explicit operator acceptance of the profile/golden
incompatibility. A residual-NVFP4 simulation is now measured: adding a second
independently quantized NVFP4 plane for `residual = BF16 - dequant(base)`
reduced expert weight rel-L2 from 0.09494 to 0.00882, moved the decision margin
from -1.875 to +2.875, and made the source generate the BF16 golden string
exactly. That is a viable NVFP4-only fix path (estimated +4.53 GB of expert
planes here), but it is not yet an implemented/verified engine artifact. The
golden was not rewritten and the case is not declared `golden_debt`: the golden
exists, and the manifest records `profiles.nvfp4.gates.fsi.result = "fail"`
with the measurement.

Evidence and reproduction:
`docs/model-reports/2026-12-11-ZAYA1.5-8B-Diffusion.md`;
`/mnt/fast_storage/tmp/zaya-oracle/probe-results.json`;
`/mnt/fast_storage/tmp/zaya-fsi02-causality.log`;
`/mnt/fast_storage/tmp/zaya-fsi02/causality.json`;
`/mnt/fast_storage/tmp/zaya-fsi02-residual.log`;
`/mnt/fast_storage/tmp/zaya-fsi02/residual.json`.
