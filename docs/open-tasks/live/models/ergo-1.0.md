# Ergo (Amazon-FMR, 1.1T-A55B)

`model_type` `ergo-1.0` · family `ergo` · artifact profile `nvfp4` · register
2026-12-02.

## `R27` — first ingestion of a 1.1 T checkpoint; review found and fixed the
## shared-expert orientation bug that caused the "constant" output

**REVIEW UPDATE (2026-12-09, branch `review/ergo-1-0-adaptation`).** The premise
of the pre-fix measurements below is false: the checkpoint stores
`feed_forward.shared_up_proj` and `feed_forward.shared_down_proj` as **[in,
out]**, but the converter quantized both as [out, in]. Since both dimensions are
8192 in the released model, every shape check passed while the shared expert
computed `x @ W` instead of `x @ W.T`. The failure was amplified by the two
independent reference tools — `tools/ergo_full_forward.py` and
`tools/ergo_reference_layer.py` — making the *same* wrong orientation assumption,
so source and artifact agreed on punctuation and "the model itself is broken"
looked proved. It was not.

Fixed by transposing both planes (and the matching fixtures/tests) in the
converter, correcting the source tools, and accounting for one scratch-indexing
UB (`d_final = adv(half_sz[10])` on a 10-element array, now `[9]`). Evidence:

| check | result |
|---|---|
| TDD converter fixture with `H != shared_inter` | red on the old code (shape and values), green after the fix |
| `tools/ergo_artifact_audit.py`, all 64 layers | **764 bit-exact planes + 256 NVFP4 planes agree with the source**, worst rel L2 **0.09580** |
| `test_ergo_moe_selfcheck` | **PASS** (886.77 s) |
| direct smoke generation, `The capital of France is` | `I'll answer simply: Paris. This is a straight factual question.` |
| official perf baseline (`test_perf_baseline_ergo`) | **seeded**: **0.71 t/s** in `perf` and `r3` modes, 2048 tokens; TTFT 73.26 s / 71.92 s; power 95.10 / 96.23 W avg |
| post-fix FSI / CODE / DET / MCP | **3/3, 3/3, 3/3, 3/3** respectively; details below |

The initial post-fix parity run exposed an extraction-wiring gap, not bad
weights: FSI was 2/3 and DET 2/3 because their decoded streams included Ergo's
inline reasoning while the canonical answer followed it. The model marks the
boundary itself with the special token `<ctrl2>` (id 9 in `tokenizer.json`), and
the generic FSI/DET verifier already supports tailing generated ids after a
configured marker. Ergo's FSI/DET goldens now set
`answer_start_token_id = 9`, and FSI-01 carries a 2048-token budget because it
did not reach `<ctrl2>` at 512 or 1024. The corrected runs are **FSI 3/3
(3065.89 s), DET 3/3 (3146.79 s, all three deterministic), CODE 3/3
(1026.56 s), MCP 3/3 (1209.88 s)**. No expected answer,
canonicalization/comparison rule or adapter weight was changed to obtain them. FSI/CODE/DET remain prompt-template goldens,
not source captures.

**Lifecycle closeout (2026-12-10).** `test_perf_baseline_ergo` now passes through
the canonical harness and seeds **0.71 t/s in both `perf` and `r3` modes** at
2048 tokens, with TTFT 73.26 s / 71.92 s and NVML power evidence; the rows are
in `tests/perf/perf_baselines.json`. `models/Amazon-FMR/Ergo.json` now declares
the `nvfp4` profile `built` with artifact digest
`5216584afdae03632a383159e96e77a1b6aefb7ce24ee61d8ce74ab29c7321c0`
(2,152,272-byte `artifact.fb`, 629,057,105,697-byte tree, 16,322 planes) and
the measured gate set, and `docs/MODELS.md` was regenerated. The only
outstanding evidence limitation is source-side: FSI/CODE/DET are
template-defined because the 584 GiB source cannot execute on this host.

**Reading the rest of this file.** Every section below dated 2026-12-08 or
earlier is the **pre-fix forensic log**, not current status. Its measurements of
the constant output remain useful history, but its conclusions about Ergo's
quality — especially "the port is not the problem", "the model is a constant
function" and "the released SOURCE answers `,` too" — are superseded. Those
conclusions came from the same `[in, out]` shared-expert misreading in both the
converter and the independent source tools. The low-level observations in that
log must be re-measured on the corrected tree before they are used as evidence.

**Pre-fix blocker (2026-12-02): the port is verified to the layer and the model still
answers `,,,,,,`.** SelfCheck is red (`top1_tok 251336 = ','`,
`logits_hash bb13feab0625efc4`), FSI/CODE/DET carry prompt-template goldens
instead of a source capture (so they now RUN rather than skip, and fail on the
same output), and the perf row is not seeded, because the artifact produces a
prompt-INVARIANT output:

| measurement (real weights) | value |
|---|---|
| logits of "The capital of France is" vs "def main(): pass" | cos **0.9987**, same top-10 |
| distinct top-1 tokens across the 54 positions of ONE prompt (logit lens, layer 56) | **1** (layers 0-24: 28-46) |
| output, framed prompt / raw prompt / `--bit-exact` | `,` in all three |

What that is NOT, each ruled out by measurement rather than by argument: chat
framing (all variants identical), fast-math policy (`--bit-exact` identical),
4-bit fidelity (9.5% rel L2, the same envelope this repo's converter produces for
Qwen3.5-9B), the MXFP4→NVFP4 expert requantize (swapping the SOURCE planes back
in moves the layer-1 MoE output by 4.5e-3), the KV cache and causal masking
(43-token shared prefix → bit-identical rows through all 64 layers; hand-computed
attention over the cached K/V matches to 2.0e-4), the tokenizer (re-encoding the
decoded prompt reproduces the ids), and FP16 vs FP32 residual storage (the
informative per-element signal is ~150 FP16 ulps at depth; per-layer FP16 error
measures 5e-4).

A fourth candidate — that the engine stores six projection planes per layer at
4 bits while vLLM's own recipe keeps everything except the routed experts in
native precision — was measured and **refuted**: a reference layer rebuilt from
the SOURCE BF16 planes differs from the artifact-plane one by 3.4% at the layer
output (30x the engine's 1e-3), but that perturbation is a function of the input
activations, so it cannot yield a prompt-INDEPENDENT output (inter-prompt logit
variation is 0.13%, 26x below the noise); its projection on the collapse
direction is +0.24 at most, against +0.98 for the layer output itself.

What IS verified, so the search space is genuinely small: 8 layers spanning both
attention kinds and both MLP kinds reproduce `transformers`' own
`ErgoDecoderLayer` over **all 54 prompt positions** to 5e-4…1.6e-3
(`tools/ergo_reference_layer.py --prefill`); the artifact equals the source on
**764 bit-exact planes and all 256 NVFP4 planes** (`tools/ergo_artifact_audit.py`);
and every sampled routed expert is nearer to its own source slice than to either
neighbour, by a 24x margin (`tools/ergo_expert_audit.py`).

**Pre-fix measurement 2026-12-08, superseded — only the consistency check is
valid, not its exoneration of the port.** `tools/ergo_full_forward.py`
runs the whole 64-layer stack from prompt ids to logits with no engine
intermediate in the loop (the routed experts are streamed per layer: the router
needs only `gate_kernel`, so the layer's experts are known before a weight is
read). Against the engine, at position 0 of the framed prompt:

| | value |
|---|---|
| residual, all 64 layers | worst rel L2 **0.0020** (layer 63) |
| final logits | rel L2 **0.00079**, cos **0.99999964** |
| top-8 / top-1 | **identical, in order** (108, `\n`) |

The reference emits the SAME punctuation (`\n` 18.525 vs `,` 18.473). So every
earlier layer check — which fed the reference an input the engine produced and
therefore could not see a wrong trajectory — is now backed by a whole-stack
comparison that could. The engine takes the published implementation's exact
path to its exact logits. **That is what the pre-fix tools showed; both sides
had the shared-expert transpose wrong, so this agreement did not establish
correctness.**

**Measured 2026-12-08 — the residual stream has a runaway channel, and f16
storage destroys what is left of it.** The artifact's own weights contain a
single coordinate that the layers drive without bound:

| layer | `x[2094]` / mean abs of the row | share of the row's energy |
|---|---|---|
| 0 (the embedding) | 1.1x | 0.02% |
| 4 | 72x | 49% |
| 32 | 162x | 64% |
| 48 | 589x | **94%** |
| 64 (final) | 191x | 70% |

It is therefore NOT a trained feature of the embedding: it is created by the
layers and grows. It also carries no predictive signal — zeroing it leaves the
next-token accuracy at 3.8%, unchanged. What it does do is set the scale of the
whole row, and that is where our engine and the reference genuinely differ: the
engine keeps the residual in `__half` (vLLM's own `model.py` says the residual
stream stays in **fp32** and is rounded to the model dtype only at projection
inputs). Measured on the engine's own dump, the f16 rounding error on a
MEDIAN-magnitude channel is:

| layer | max abs in row | f16 ulp there | median channel | relative f16 error on it |
|---|---|---|---|---|
| 0 | 6.7 | 0.0048 | 0.57 | 0.7% |
| 16 | 53.9 | 0.037 | 0.65 | 2.8% |
| 32 | 147 | 0.118 | 0.68 | 8.7% |
| 48 | 340 | 0.250 | 0.36 | **34.5%** |

So in the deep half of the stack the informative channels keep a small fraction
of f16's 11 mantissa bits, where the reference keeps 24. This is a real deviation
from the reference and must be fixed. It is NOT the whole story: the f32
reference also emits punctuation, so the degeneracy has another cause as well —
but the engine's deep layers are currently noise-dominated on top of it.

**Measured 2026-12-08 — the multi-position gap is MoE expert-selection
instability, not a defect.** With an 8-position prefill, layers 0-20 match the
reference at every position (relL2 0.001). At layer 21 position 4 the gap jumps to
0.075 and then spreads. The cause is the router's top-8 boundary:

| layer 21, position 4 | 8th pick | 9th pick | gap | picks 7-9 |
|---|---|---|---|---|
| reference | 0.45638931 | 0.45435977 | **2.0e-3** | 66, **70**, 59 |
| engine | 0.45652324 | 0.45413920 | **2.4e-3** | **70**, 66, 59 |

The two experts are 0.2% apart, so the legitimate 1e-3 difference between the
engine (f16 projection inputs, tensor-core GEMM) and the reference (f32) flips
which one is selected. Once position 4 carries a different expert set, its K/V
enters every later attention, and the divergence propagates — which is exactly
the shape measured (one position at layer 21, several by layer 24). Thin gaps are
common, not rare: across positions 0-7 at layers 20-24 the relative 8th/9th margin
is 0.06%-9%.

Confirmed NOT the cause: raising the host-mapping cap from 1024 to 8192
(`LSX_ERGO_EXPERT_MAX_OPEN`) changes nothing (identical numbers), so the staging
store's LRU is not evicting under an in-flight copy.

Also measured and fixed-adjacent: the residual stream is now **f32**
(`d_act`/`d_act2` left the f16 arena). That is what vLLM states the contract is,
and the runaway-channel measurement above says f16 costs a median channel 34.5%
at layer 48. It did not move the top-1 (the model still answers `,`), so it is a
correctness fix, not the blocker's cure.

**Pre-fix 2026-12-08 — the artifact with transposed shared planes was a constant
function under the then-wrong source oracle too; this does not describe the
corrected model.** The residual stream of that broken artifact loses its
dependence on the token monotonically with depth. Share of the stream's energy
that is the position-independent (DC) component, over the engine's
53-position prefill:

| depth | embedding | L1 | L32 | L40 | L48 | L64 |
|---|---|---|---|---|---|---|
| DC share | 4.6% | 41.2% | 95.5% | **99.1%** | **99.6%** | 97.2% |

The sharper form of the same fact, position-matched on the engine's own map —
mean pairwise cosine between DISTINCT prompt tokens at each depth. At the
embedding they are orthogonal (0.007); by layer 48 they are the same vector:

| depth | 0 | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| mean pairwise cos | 0.007 | 0.361 | 0.458 | 0.408 | 0.465 | 0.426 | **0.952** | **0.996** | 0.966 |

Each token also loses its OWN input direction fast: cosine with its own embedding
is 0.22-0.41 after layer 1 and 0.02-0.10 after layer 5.

The gates are not what erases it, and the arithmetic says so twice.
sigmoid(scale) averages 0.372 over the 128 gates, so the residual coefficient
`sqrt(1-b^2)` averages 0.892 — each gate keeps ~89% of the identity, and the
product over 128 gates is 0.8919^128 = **4.4e-7**, which is where the input's
survival goes. The gate is also exactly norm-preserving (`b^2 + r^2 = 1`), so the
stream's MAGNITUDE cannot accumulate anything: measured rms is 1.00 at the
embedding and stays in 0.93..7.2 across all 64 layers. What changes is direction.

And it converges: the stream moves 121% and 139% of its own norm at layers 0 and
8, then 42% at layer 32, **11-13% by layers 40-56**. The model reaches a fixed
point and stays there, which is why depth adds nothing.

By layer 40 every position carries the same vector. The independent numpy
reference measures the SAME numbers on its own 8-position dump (56.8 vs 56.8% at
layer 0, 98.4 vs 98.4% at layer 32, 99.6 vs 99.6% at layer 48), so this is not an
engine defect. Consequences, measured on the model's own prompt:

| teacher forcing, 52 positions | value |
|---|---|
| top-1 accuracy | **1/52 = 1.9%** |
| median rank of the true token | **50 683 / 262 144** |
| distinct top-1 tokens | **4** (`\n`, `\n\n`, `.`, `,`) |
| true token in the top-10 | **0%** |

Attention is NOT the collapse: per-head entropy 1.4-1.9 nats against ln(53) =
3.97, position 0 (the sink) takes 5-30% of the mass, and no layer 0-4 attention
looks past its own position. The loss of information happens in the FFN path,
whose per-route output RMSNorm discards each route's magnitude and leaves the
expert's own `expert_output_norm.scale` vector as the dominant term.

Ruled out by measurement, each cheap and each negative:

| candidate | why it is not the cause |
|---|---|
| the residual gate's coefficient assignment (`--gate`) | layer 0 keeps 0.259 of the input under the published reading vs 0.658 with the coefficients swapped, but at layer 1 the published reading is BETTER (0.407 vs 0.305), and `plain`/`noresid` beat both to no end. No single sign-flip of the gate rescues the stream, and all 64 layers use the same formula |
| the head/embedding orientation | `output.weight` rows are at INITIALISATION scale (rms 0.0115 = 1/sqrt(8192)) while `tok_embeddings` rows are pre-normalised to exactly rms 1.0. Using the embedding as the head gives 0.0% top-1 / 9 distinct tokens, the sum the same, and an 87x rescale of `output.weight` is rank-invariant: 1.9% / 4 tokens |
| a missing `<bos>` | `tokenizer.json` has **no post-processor**, so nothing inserts the id-2 `<bos>`; the engine's and the tool's framing both start at `System` (4536) and agree token for token |
| the MXFP4 codec's block alignment | for both `up_proj` and `down_proj` every sampled 32-value block decodes with its maximum on the top half of the E2M1 grid (grid points 4, 5 or 6, none lower) and lands on the top point exactly as often as a minimal-exponent MXFP4 quantizer implies (25.0% / 24.6%, expectation ~1/4). A misaligned scale read — the failure this checks for — would spread the block maxima across the whole grid |
| conversion to NVFP4 | the collapse is prompt-INDEPENDENT, and conversion noise is prompt-dependent: it cannot create a constant output. The report's projection argument already showed this; the DC table above states it directly |

**Chat framing is now confirmed against the authoritative renderer, id for id.**
vLLM does not use a Jinja template for Ergo: `vllm/tokenizers/ergo.py` maps
`apply_chat_template` onto `vllm/renderers/ergo.py:encode_ergo_messages`, which
builds token ids directly. Its generation header is

```python
ids += enc("\nAssistant")
ids += [ctrl[INTERACTION_START], ctrl[REASONING_START]]   # <ctrl0>, <ctrl1>
```

and its default system prompt is character-for-character the one in
`chat_template.jinja`. This tree's 53-token prompt is the same sequence:
`System<ctrl0>` at 0-1, `<ctrl100>` at 39, `\n User <ctrl0>` at 40-42, body to 47,
`<ctrl100>` at 48, and `[108, 70701, 7, 8]` = `\n Assistant <ctrl0> <ctrl1>` at
50-53. So the framing is witnessed, not assumed.

One trap worth recording, measured directly: SentencePiece does NOT map the literal
text `<ctrl0>` to id 7 — `sp.encode("System<ctrl0>You…")` yields
`[4536, 251389, 31131, 251345, 251381, 3630]`, i.e. the marker split into ordinary
subword pieces. The framing only works because both implementations insert the
control ids explicitly (this tree via the tokenizer's added-token table, vLLM via
`ctrl[...]`). Anything that tokenizes a rendered template string without that table
would frame the prompt wrongly and silently.

**Pre-fix false positive, 2026-12-08: the "source" tool then had the same
shared-expert orientation bug, so it could not exonerate the conversion.**
`tools/ergo_full_forward.py --planes source` now
runs the whole 64-layer stack from the released safetensors — no artifact planes,
no NVFP4 anywhere in the attention or shared-expert weights (they are the shipped
BF16), routed experts decoded from the shipped MXFP4 — on the same 53 token ids:

| | top-1 | top-5 |
|---|---|---|
| SOURCE checkpoint | **`, ` (15.327)** | `, . \n\n  ( \n` |
| artifact (NVFP4) | `\n` (18.525) | `\n , . \n\n  (` |

The two agree in **cosine 0.9888** (relL2 0.374) and produce the **identical top-5
set**, differing only in order. So the quantization does move the order inside the
punctuation cluster — but it cannot be what confines the model to that cluster,
because the unquantized-attention source is confined to it just as tightly. If
anything the artifact is slightly *less* degenerate: its top-10 contains ` a`,
` to`, ` and`, ` in`, where the source's top-10 is almost pure punctuation.

That closes the conversion hypothesis with a measurement rather than an argument,
and it is the specific measurement the previous draft of this file asked for. What
it leaves is narrower than before:

1. this tree's *reading* of the published semantics — but vLLM's renderer and model
   code agree with it, and the framing is confirmed id for id;
2. the released weights being inconsistent with the published code (an upstream
   packaging question, not a porting one).

Neither is decidable on this host: every executable implementation here is mine, and
the second would need either the BF16 release (unfetchable on this network) or a
logit vector from Bedrock / a vLLM deployment for a known `input_ids`.

**The router is healthy, so the collapse is downstream of routing.** Worth
stating because the opposite would have been a tidy explanation. On real FFN inputs
at layers 1/5/21/40 the 256 sigmoid scores span 0.004-0.99 with a standard deviation
**2.1-2.7x the router bias's**, correlate with the bias at roughly zero
(-0.15..+0.04), and the top-8 the router actually picks shares **0/8** (once 1/8)
experts with the top-8 ranked by bias alone. So selection follows the token, not the
load-balancing correction. A `deepseek`-style router that had been damaged would
show the reverse: scores clustered far inside the bias's range and a selection equal
to the bias's own ranking.

**An anomaly in the release, which turns out to be harmless.** Every large matrix in
the checkpoint sits at *exactly* `1/sqrt(fan_in)`: across layers 0/1/2/8/20/32/44/
56/63 both `attention.wqkv` and `attention.wo` have std 0.011047-0.011051 against
`1/sqrt(8192)` = 0.0110485 (agreement to 0.02%), and the same holds for
`shared_up/down`, the dense `up`/`down` (fan_in 32768 -> std 0.0055242 vs 0.0055243)
and `gate_kernel`. Trained tensors drift; getting every plane, every layer, to 0.02%
of its own `1/sqrt(fan_in)` is a packaging normalization, not a training outcome.

It is semantically harmless everywhere it applies, because every consumer of those
planes passes through an RMSNorm that divides the scalar out: `wqkv` reaches
`q_norm`/`k_norm` before the scores and `post_attention_norm` after, `wo` and the
shared expert reach their own output norms, the dense PL and the embedding reach
`ffn_norm`/`attention_norm`, and `output.weight` is rank-invariant to a scalar
(tested: an 87x rescale leaves the top-8 unchanged). The one plane a scalar would
matter on is `gate_kernel` - sigmoid is not scale-invariant - and the router
measurement above says its scores are still discriminative, so it is not mangled.

**The mechanism, measured: a huge branch contributes nothing because it is
orthogonal to the stream.** The residual gate is norm-preserving *per channel*
(`b^2 + r^2 = 1`), so an orthogonal branch adds energy — yet the stream norm does
not grow. Recovered from the published formula on every layer's own dumps at the
last prompt position:

| layer | \|stream_in\| | \|normed branch\| | cos(branch, resid) | branch's projection onto the stream |
|---|---|---|---|---|
| 0 | 90.5 | 104.0 | +0.183 | **19.0** |
| 3 | 92.6 | 77.1 | **-0.347** | -26.7 |
| 5 | 94.4 | 77.9 | +0.548 | 42.7 |
| 7 | 81.6 | 85.0 | +0.030 | 2.5 |

The gate multiplies the **normed** branch (post-FFN RMSNorm), not the raw MLP
output — that raw output is 1639.97 at layer 0 and the norm brings it to 104.0,
which is the value that actually enters the mix. So the branch is comparable in
magnitude to the stream (104 vs 90), and the informative number is the alignment:
at layer 0 the cosine is 0.183, so only **19.0** of a 104-magnitude branch lands
along the stream — 82% of its energy points where the stream cannot use it, and
the gate is norm-preserving so it cannot dump that energy either. Layer 3 is the
sharper case: cosine **-0.347**, so the branch *cancels* 26.7 of the stream. That the numbers above are diagnostic rests on a general property of trained deep
residual stacks rather than a measurement made on this host: their layer outputs
tend to grow with depth and to align with the stream, which is what lets depth
accumulate information. Stated separately so the provenance is clear — the Ergo
numbers are measured, the "healthy" comparison is background knowledge, not a
baseline taken here. What IS measured here is the consequence: the branches are
mutually decorrelated and frequently opposed, so 64 layers add no new information,
and the composition sits close to a fixed point in *direction* even while
individual coordinates swing by factors of hundreds.

**A structural elimination: the FFN branches are scale-invariant, so no
quantization SCALE error can be the cause.** Both feed-forward branches end in an
RMSNorm — the routed experts in the per-route norm before the weighted sum, the
shared expert in its own — and an RMSNorm divides the row's magnitude out. Measured
on real engine data (layer 5, a finite routed route with max 25.16, and the layer's
shared expert), rescaling the row by 2, 0.5, 16 or 2^-10 changes the normalized
output by **exactly 0.0** in all four cases.

So the failure cannot be an MXFP4 or NVFP4 *scale* error — not the per-tensor
global scale, not the E8M0/E4M3 block exponents, not any power-of-two offset in
the decode. Those are all invisible downstream. What such an error cannot hide is
a *pattern* error (nibble order within a byte, block alignment), because that
changes directions rather than magnitudes — and those are checked separately
(block maxima land on the E2M1 grid's top half, and the per-32 grid max reaches the
top point in 25.0%/24.6% of blocks, as a minimal-exponent quantizer implies).

**The published semantics are no longer "unwitnessed" — they are witnessed twice
and we match both.** `transformers` 5.15.1 (installed here) ships
`models/ergo/{configuration,modeling}_ergo.py`, and vLLM ships
`vllm/models/ergo/nvidia/{model,attention,moe,norm}.py` plus `ops/{norm,moe}.py`.
Both implement exactly this tree's reading: the four norm roles, the gate
`out = sigmoid(w)*branch + sqrt(1-sigmoid(w)^2)*resid` (vLLM's large-scale
`residual_coefficient` is algebraically identical to HF's), the per-route output
norm applied BEFORE the top-k sum, the shared expert added before the post-FFN
norm, `relu2`, no RoPE on global layers, interleaved (GPT-J) RoPE on sliding
ones, the window counting the current token, `moe_routed_scaling_factor` as the
routed scale, and pre-quantised experts stored `[E, out, in]`. vLLM's weight
loader names the checkpoint's own modules (`attention_norm`, `post_attention_norm`,
`post_attention_residual`, `ffn_norm`, `post_ffn_residual`), so the tensor roles
are a witnessed mapping, not an inference.

That closes the hypothesis this file previously carried as live: the semantics
are not a guess. What remains is the one thing no local instrument can produce —
a logit vector for a known `input_ids` from a working deployment. Everything else
on the path is now measured.

**Live hypothesis: the published semantics may not be the trained ones.** Every
instrument in this tree implements the same reading of the architecture, so a
wrong reading makes them all agree and all be wrong together. Three facts point
here: (1) `transformers` has no rename table for Ergo and the released
checkpoints use non-HF names (`layers.N.attention.wqkv.weight`,
`post_attention_residual.scale`), so HF's integration **cannot load the
checkpoint it ships with** and was written against the config rather than
validated against these tensors — the four norm roles and the two residual-gate
roles are an inference, not a witnessed mapping; (2) the residual-gate formula is
likewise inferred; (3) neither vLLM nor SGLang has published its Ergo
implementation (vLLM's recipe points at the unreleased nightly image, and `ergo`
appears in neither source tree), so there is no independent witness anywhere.

**What closes it:** one reference forward from a working deployment — the logits
for a known `input_ids` from Bedrock or from the vLLM/SGLang image — compared
against the engine's `final_logits`. That is the same evidence the three debt
goldens need.

**What is measured.** The converter, the loader, the kernels, the tokenizer
bridge and the tool codec are verified against the real 584 GiB checkpoint on
this host (`test_ergo_moe_convert`, `test_ergo_tokenizer_parity`,
`test_ergo_tool_framing`), and the whole lifecycle runs on the converted
artifact. `docs/SELFCHECK_MATRIX.md` carries the row.

**Why FSI / CODE / DET are prompt-template goldens, not source goldens.** The
source is 1.1 T parameters stored as MXFP4 (584 GiB, 65 shards). A reference
implementation exists only in `huggingface/transformers` **main** — the
installed 5.15.1 predates `ergo` and the released repository ships no modeling
code — and one decoded token streams 17.9 GB of routed experts (8 of 256 experts
× 63 layers × 35.7 MB). There is therefore no local run of the source to capture
its own answer.

The three goldens exist under `tests/fixtures/{fsi,code,det}/ergo-1.0.json`.
The FSI 0/3 result recorded elsewhere in this file was measured on the broken
pre-transpose artifact and is not evidence about the corrected Ergo. The
post-fix runs are measured now: FSI 3/3, CODE 3/3, DET 3/3; MCP is 3/3 on its
protocol-defined tokenizer golden. The two former extraction failures were
repaired by recording Ergo's `<ctrl2>` boundary as
`answer_start_token_id = 9` and by giving FSI-01 enough budget (2048) to reach
it. They come from the tools'
documented stopgap for exactly this case
(`--template-only` / `--template-golden`): the expected value is the prompt set's
**canonical** template, not the output of any model, and the `source` field says
so (`prompt-template (source not runnable locally: 1.1 T-A55B MXFP4 ...)`). This
was a deliberate choice to make the gates run and be measured instead of skipped;
the manifest's `golden_debt` entries were removed in the same commit, because
`test_model_suite_guard` fails a debt row whose golden now exists.

The framing is the engine's own, and a **defect in the capture tooling had to be
fixed to get it**. CODE and DET use `enable_thinking=False` by default, which
renders the Ergo template's `Assistant<ctrl0><ctrl1><ctrl2>` — a prompt this
engine never sends. Both scripts now carry an `ergo-1.0` override with
`enable_thinking: None` so the generation prompt ends at `<ctrl1>` (reasoning
open), exactly as `RenderErgoConversation` emits it; FSI already had that
override. Verified on all three goldens: the last four ids are
`[108, 70701, 7, 8]` = `\n Assistant <ctrl0> <ctrl1>` with no `<ctrl2>`.

**MCP is a real gate and needs no forward pass**: its payload is protocol-defined
(JSON-RPC 2.0), so it is captured tokenizer-only, and
`test_ergo_tokenizer_parity` pins that the engine's framing reproduces the
golden's `input_ids` exactly — the gate cannot silently grade a prompt the served
model never sees.

**MXFP4 → NVFP4 is two paths, and the real checkpoint takes the second.** An
NVFP4 block scale is an E4M3 value per 16 elements times a per-tensor float; the
source is a pure power of two per 32. Where a tensor's exponents span ≤ 13 steps
the repack is exact (nibbles verbatim, exponents remapped, the shift folded into
`global_scale`). **Ergo's routed experts span 20 steps (E8M0 bytes 102…122)**: an
exact repack is arithmetically impossible, and a window shift would move whole
32-element blocks by a factor of two while still producing plausible weights.
Those tensors are decoded on the GPU with their true exponent and re-quantized to
per-16 E4M3 + a per-tensor global scale. Measured on a wide-spread fixture:
relative L2 **0.09** and a median magnitude ratio of **1.00** (a shift shows up
as 0.5 or 2.0) — `test_ergo_moe_convert`, "A wide E8M0 spread falls back to
requantize instead of shifting".

**Throughput is PCIe-bound by construction.** The routed set is 575 GB and fits
no single card, so decode stages experts every step: 8 slots × 63 layers ×
35.7 MB = 17.9 GB per token against a measured ~57 GB/s PCIe ceiling. The number
in the perf row is therefore a function of slot residency, not of arithmetic, and
the same class of model reports 1.04 t/s (Mistral-Large-4) to 5.1 t/s
(Kimi-K2.7-Code) on this card at much smaller expert sets.

**Numerical deviation, retired.** The reference keeps the residual stream in
FP32 and so does this engine now: `d_act`/`d_act2` left the f16 arena, with
`RunErgoResidualGateF32` and `RunErgoNormRowF32` doing the stream-side math and
rounding only at projection inputs. The two residual gates, both norms per
sublayer, the router and the per-expert output-norm scale stay high precision (a
4-bit router swaps the expert set; the gate is a nonlinear mix of the whole
stream), and the embed table and head stay bf16.

**RESOLVED 2026-12-08: a long prefill produced NaN at step 56.** The routed
experts' down projection was stored in an F16 buffer, and FP16's ceiling is
65504 while the true value on this input is 7.45e4. Root cause and the fix are
below; the same 538-token prompt now runs with zero NaN/inf and zero errors.

**The defect, as found.**
Reproducible with the 538-token prompt (`/mnt/fast_storage/tmp/ergo/longprompt.txt`),
deterministic, and it fails the run with `router eid l6 (invalid argument)`:

1. step 56, layer 5: the MoE branch produces 31 NaN channels out of 8192;
2. the post-FFN row norm then NaNs all 8192, because `rstd = 1/sqrt(mean(x^2))`
   and ONE NaN anywhere in the row makes the row mean NaN. (An `inf` behaves
   differently — it drives rstd to 0 and leaves the finite channels at 0 — so
   this is specifically a NaN entering the accumulator, not an overflow);
3. the router at layer 6 then returns eid = -1 for every slot (selection compares
   `score + bias` with `>`, which is never true against NaN), and the pipeline
   reports it as an invalid expert id.

The origin turned out to be the OUTPUT TYPE of the down projection: numpy gives
7.4522e4 for that expert on that input with zero inf, the engine's finite
channels agree with it to 5.4e-4, and the only 31 channels that differ are the
ones whose true magnitude exceeds 65504. Fixed by giving the batch expert GEMV
an F32 twin (`RunLsxNvfp4GemmSeq1GemmVExpertBatchF32`) and a matching F32-input
per-route norm (`RunErgoExpertNormF32`), with `d_exp_out` moved out of the F16
slice. Both are templated on the type, so the F16 instantiations keep the exact
arithmetic the numeric gates were taken on.

Excluded along the way:
* the data — recomputing layer 5 at position 56 in numpy from the artifact gives
  finite values everywhere (up, down, per-route norm, routed sum, shared, max
  130.9), so the weights and the artifact planes are fine;
* the artifact's layer-5 expert planes contain no non-finite global scale and no
  empty payload (all 256 checked);
* the host mapping LRU — `LSX_ERGO_EXPERT_MAX_OPEN` 16384 and then 20000 (above
  the 16128 total, so the store never evicts) both fail identically;
* the scratch arena — the 11 half buffers and the 6 f32 buffers do not overlap,
  and `half_bytes` sizes the f32 slice consistently;
* it is not contention: the run was repeated on an idle GPU.

**A real out-of-bounds bug was found and fixed while instrumenting this.**
`d_final = adv(half_sz[12])` read past the end of an 11-element array (indices
0..10). Harmless in effect, because nothing is allocated after `d_final` and the
f32 slice is placed from `half_bytes`, but it is UB on the stack and is now
`half_sz[10]`.

Also fixed: the per-layer dumps of `d_parts`/`d_routed` were placed BEFORE the
kernels that compute them, so the files held the PREVIOUS layer's contents. That
is what made the combine look like it disagreed with its own operands, and it is
why this note no longer claims the buffer was overwritten. `LSX_ERGO_DUMP_STEP`
now selects which prefill step the per-layer dumps describe, so a failure
part-way through a long prefill can be inspected where it happens.

**The 512-position sliding window is now VERIFIED.** The 538-token prompt
completes (it used to die at step 56 on the F16 overflow above), and
`tools/ergo_window_check.py` compares one whole sliding layer against the
engine's own `prefill_rows.f32` at every position, separating the positions
inside the window from the 26 that have `lo > 0`:

| layer (all sliding) | positions 0..511 (`lo = 0`) | positions 512..537 (`lo > 0`) |
|---|---|---|
| 0 | 4.6e-4 | 4.2e-4 |
| 1 | 4.8e-3 | 6.7e-4 |
| 2 | 3.2e-2 | 7.1e-4 |
| 5 | 5.3e-2 | 6.0e-4 |
| 6 | 6.2e-4 | 5.0e-4 |

So `kv_base = pos - start` and the `start * pos_stride` row shift are correct at
the first positions where they are non-trivial, which no shorter prompt could
test.

That the window-binding positions agree BETTER than the early ones is the MoE
expert-selection divergence showing its shape, not a defect: positions 512+ depend
only on their own 512-token window, so a flipped expert at layer 21 position 4
cannot reach them, while positions 0-511 sit downstream of that flip (layer 5's
5.3e-2 is the accumulated effect). It is the same chaotic amplification measured
earlier, seen from the other side.

**Running this model's gates: one process at a time, and check first.**
Recorded because it cost four false failures in one session. The model holds
~30 GiB of a 32 GiB card, so a SECOND concurrent ctest sweep (or a leftover
`lsxfabric`) leaves too little for `test_ergo_moe_loader`, `_model`, `_selfcheck`
and `_mcp_selfcheck` to allocate their expert cache — the loader reports
`expert cache needs at least one slot`, which reads like a code defect and is
not one. Check `nvidia-smi --query-compute-apps` is empty before starting, and
run the Ergo targets with `-j 1`. The ctest `RESOURCE_LOCK` cannot help here: it
is per-process, so two invocations both acquire it (AGENTS.md says the same).

**MCP gate: post-fix PASS, 3/3, 1209.88 s.** All three JSON-RPC payloads match
as JSON documents on the corrected artifact.

**Pre-fix measurement, kept for the record.** The 2026-12-08 run
completed in **2964 s (49 min)** on the artifact whose shared-expert projections
were transposed by the converter; it is therefore a measurement of the broken
tree, not of Ergo.
All three payloads (MCP-TEST-01/02/03) extracted the empty string:

| payload | expected | extracted |
|---|---|---|
| `tools/call` | `{"id":1,"jsonrpc":"2.0","method":"tools/call",...}` | `''` |
| `resources/read` | `{"id":2,"jsonrpc":"2.0","method":"resources/read",...}` | `''` |
| error response | `{"error":{"code":-32602,...}}` | `''` |

The raw text is 250+ tokens of `,` and newlines in every case. After the review
fix that output is understood as the transposed shared-expert planes, not as an
Ergo property; the post-fix 3/3 MCP run above is the current verdict.
MCP is not and was never `golden_debt` for Ergo: its payload is
protocol-defined, so a golden exists (tokenizer-only) and the gate runs for real.

**Throughput: the 32 GiB card cannot hold the working set, measured.** One expert
pack is 37.75 MB (33.6 MB payload + 4.2 MB scales). A decode token routes to 8
experts in each of the 63 MoE layers = **504 packs = 19.03 GB**, which is
6.3 s/token even at an optimistic 3 GB/s; measured wall time on the 538-token
run is 1.71 s/position against a model card claiming 400 t/s. The 286 device
slots exist because 19505 MiB of dense weights already fill most of the card,
so nearly every expert is a miss.
This is the reason the perf stage stayed unseeded until the canonical baseline
was measured directly on 2026-12-10. `test_perf_baseline_ergo` passed on the
Release/AOCC harness and seeded **0.71 t/s in both `perf` and `r3` modes** at
2048 tokens (TTFT 73.26 / 71.92 s, average power 95.10 / 96.23 W), so the
throughput limitation is now a recorded baseline rather than a missing gate.

**Open due-diligence items.** (1) The slot count is sized from free VRAM at load
(2 GiB reserve); a decode-step trace would say whether LRU misses or the dense
side dominates, which the perf row alone cannot. (2) `LSX_ERGO_DEBUG` prints a
per-step `act_absmax` trace; a nsys attribution pass is the next lever if the
number is worth improving.
