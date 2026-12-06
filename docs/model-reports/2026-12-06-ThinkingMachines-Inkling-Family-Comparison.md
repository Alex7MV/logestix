# Four Thinking Machines checkpoints on one card and one engine — a measured comparison

| | |
|---|---|
| Models | `thinkingmachines/Inkling` (base), `thinkingmachines/Inkling-2-Small`, `thinkingmachines/Inkling-2-Mini`, `thinkingmachines/TML-d24-varloop-research` |
| Engine | the same C++20/CUDA engine for all four (LogestiX Synthesis), one routed-expert store, one benchmark harness |
| Hardware | 1 × RTX 5090 (32 GB, sm_120), AMD EPYC with AVX-512 (80 physical / 160 logical cores), 768 GB installed RAM (the governor reports `ram=768940` MB, i.e. 750 GiB), one GPU workload at a time |
| Protocol | greedy, fixed length **2 048 tokens**, prompt `The capital of France is`, `perf` = per-GPU auto policy, `r3` = strict bit-exact (`FastMathMode::kOff`) |
| Gate set | SelfCheck ("Paris", 3 bit-exact cycles), FSI, CODE, DET, MCP, native tool round-trip |
| What this is not | not a vendor benchmark, not a controlled A/B on one binary revision, and not a claim about anyone else's engine |
| Scope | every figure below is a recorded measurement in this repository; nothing was re-converted or re-benchmarked to write it |

**Verdict at a glance.** This family is not one architecture with four sizes. It
is **two architectures and one capability**. `Inkling` (base) is the original
design: 952 B parameters, a plain residual stream, static convolutions, no
positional rotation anywhere. `Inkling-2-Small` and `Inkling-2-Mini` are
`inkling2`, which replaces the residual stream with depth mixing over block
prefixes and adds L2 clipping, learned attention sinks and an output gate.
`TML-d24-varloop-research` is Mini with the loop's pass count promoted from a
constant of the checkpoint to an inference-time choice over the range the weights
were trained at. The fourth is not a fifth architecture; it is one boolean and a
slab sized for its ceiling.

What separates them on a 32 GB card is **where the expert set lives**, and it is
worth 23×. `Inkling-2-Mini` fits all 3 072 of its routed experts — 14.71 GiB — into
one device slab beside a 3 GiB dense plane, and decodes at **34.10 tok/s**.
`Inkling-2-Small` streams 18 432 records of a 366 GB artifact per token and decodes
at **1.47 tok/s**; `Inkling` streams 16 384 records of a 500 GB artifact and
decodes at **1.68 tok/s**. Same engine, same card, same protocol.

That Mini and its variable-loop sibling land within 0.4 % of each other
(34.10 vs 33.98 tok/s) despite the sibling sizing its KV/conv slab for five
passes instead of three is the second useful result: a capability that costs
nothing when you do not use it.

Three caveats are stated up front because they bound everything below. The
converted trees for **all four members are gone** — every manifest says
`not-built`, the artifact store has no `thinkingmachines` directory — so no gate
here is re-runnable today and the verdicts are history that can be quoted and
cannot be reproduced. No member of this family has a **host-CPU routed-expert
path**: the family keeps its own device expert slab and falls back to pinned-host
*streaming*, not host computation, so there is no EPYC-AVX-512 throughput number
to set beside another family's `cpu-moe` rows. And one of the four throughput
rows was **corrected after it was first published** — Mini's, from 6.10 to
34.10 tok/s — because the first explanation of its decode rate was wrong; that
correction is reported here rather than smoothed over.

---

## Publish-ready post

### Four Thinking Machines checkpoints, measured on one RTX 5090

We run Thinking Machines' Inkling checkpoints in our own C++/CUDA inference
engine — no PyTorch at runtime — on a single RTX 5090 with 32 GB. This is a
comparison of the four releases we have ported: the original 952 B `Inkling`,
the 594 B `Inkling-2-Small`, the looped `Inkling-2-Mini`, and the research
release `TML-d24-varloop-research` that makes the loop's pass count a runtime
choice. All four were run through the same kernel layer and measured at the same
2 048-token greedy protocol.

It is a comparison of **recorded runs**, not a controlled experiment on one
binary revision: the rows were written on 2026-11-15 (Small), 2026-11-18 (base),
and 2026-11-21/22 (Mini and varloop, the same weekend), and the engine changed in
between. Where that matters we say so instead of presenting a delta as a
controlled one.

#### The four checkpoints, as measured

|  | Inkling (base) | Inkling-2-Small | Inkling-2-Mini | TML-d24-varloop-research |
|---|---|---|---|---|
| source `model_type` | `inkling_mm_model` | `inkling2` | `inkling2_loop` | `inkling2_loop` |
| total / active parameters | 952 B / 28 B | 594 B / 17 B | not recorded *(see below)* | not recorded *(see below)* |
| physical decoder layers | 66 | 48 | 24 | 24 |
| layer applications per token | 66 | 48 | **48** (24 layers, mid-twelve ×3) | **24–72** (passes 1–5, default 48) |
| hidden | 6 144 | 4 608 | 2 304 | 2 304 |
| query heads × head dim | 64 × 128 | 48 × 128 | 24 × 128 | 24 × 128 |
| kv heads (full / sliding) | 8 / 16 | 8 / 8 | 8 / 8 | 8 / 8 |
| grouped-query ratio | full 8:1, sliding 4:1 | 6:1 | 3:1 | 3:1 |
| full-attention layers | 11 — `{5,11,…,65}` | 8 — `{5,11,…,47}` | 4 — `{5,11,17,23}` | 4 — `{5,11,17,23}` |
| sliding layers / window | 55 / **512** | 40 / 1 024 | 20 / 1 024 | 20 / 1 024 |
| attention scale | **1/head_dim** (q,k per-head RMS-normed) | head_dim^−½ | head_dim^−½ | head_dim^−½ |
| positional mechanism | **none** — learned relative bank, `d_rel` 16 over 1 024 backward distances | same, **no RoPE** | same | same |
| L2 clip on q/k | **none** | 22.627417 (`16√2`) | 22.627417 | 22.627417 |
| learned attention sink | **none** | present, per head | present | present |
| output gate on attention | **none** | `sigmoid(gate_proj(x))` | same | same |
| residual topology | **plain residual** | **AttnRes depth mixing**, block 6 | AttnRes, block 6 (`4` blocks) | AttnRes, block 6 |
| depthwise causal convs | 4 per layer, **static**, `conv(x)+x`, no normalizer | 4 per layer, `(conv(x)+x)/√(k+1)`, **dynamic taps on full layers** | same, `/√(2k+1)` on full layers | same |
| log-scaling floor | 128 000 | **128 000** | **8 192** | **8 192** |
| experts / top-k / shared | 256 / **6** / **2 (shared-sink)** | 384 / 8 / 0 | 128 / 8 / 0 | 128 / 8 / 0 |
| expert intermediate | 3 072 | 2 304 | 1 152 | 1 152 |
| dense MLP layers | **2** (@ 24 576) | none | none | none |
| routed-expert records | 16 384 (256 × 64) | 18 432 (384 × 48) | 3 072 (128 × 24) | 3 072 (128 × 24) |
| expert codec | all NVFP4 (from pure BF16) | **NVFP4 < 40, MXFP8 ≥ 40** | **NVFP4 < 20, MXFP8 ≥ 20** | **NVFP4 < 20, MXFP8 ≥ 20** |
| expert softcaps | **none** (plain `silu(g)·u`) | gate 4.0 / up 25.0 | gate 4.0 / up 25.0 | gate 4.0 / up 25.0 |
| final logit softcap | **none** (muP ÷24 head instead) | 30.0 | 30.0 | 30.0 |
| loop | — | — | `[6,18)` × 3, rank-64 gates, 4 messages | `[6,18)`, **passes 1–5 chosen at load** |
| KV/conv slots | per layer | per layer | 48 (one per layer×pass) | **72** (sized for 5 passes) |
| tokenizer | tiktoken BPE, kind 2 | kind 2 | kind 2 (byte-identical to Small) | kind 2 (byte-identical to Mini) |
| BOS / EOS | none / 200006 | none / 200006 | none / 200006 | none / 200006 |

The parameter counts are missing for the two looped members on purpose. Their
source is mixed precision (quantized expert slabs beside BF16 planes), so dividing
the index's 19 525 870 752 bytes by two would be arithmetic on incommensurable
units, and neither report records a count. What is recorded, and what actually
matters, is that they are **24 physical layers applied as 48**.

#### What v1 → v2 → varloop actually changed

The family name hides two architectures. Reading `Inkling` (base) with `inkling2`
semantics — or the reverse — produces a model that answers fluently and wrongly,
which is why each member has its own frozen passport and the two are not
interchangeable.

**Base → inkling2 is six semantic replacements, not a resizing.**

1. **The residual stream becomes a depth mixer.** In base every layer keeps a
   local residual. In `inkling2` every layer's attention input and every MLP input
   is a softmax mixture over a stack of block prefixes, block size 6, with a
   *position-independent* query — and a boundary layer (`layer % 6 == 0`) appends
   its incoming hidden state to the stack **instead of** keeping a local residual,
   so a boundary layer's residual is the attention output alone. The eight
   full-attention layers ask for three mixtures (separate q/k/v inputs); everything
   else asks for one; the final norm has its own output query.
2. **Attention gains three mechanisms base does not have**: a learned per-head sink
   logit that competes in the softmax without contributing a value, an output gate
   `sigmoid(gate_proj(x))` applied before the output projection, and per-head L2
   clipping of q and k at `16√2`.
3. **The attention scale changes** from `1/head_dim` with per-head RMS-normed q/k
   (base) to `head_dim^−½` (v2). Copying base's convention into v2 mis-scales
   every head by 128.
4. **Convolutions acquire a normalizer and, on full layers, dynamic taps.** Base
   runs four static `conv(x)+x` per layer. v2 divides by `√(k+1)` — and by
   `√(2k+1)` on the full-attention layers, whose k/v taps become a per-token
   projection summed with a static table. Getting the order wrong (convolving the
   clipped k instead of clipping the convolved k) is silent.
5. **The MoE changes shape and gain structure.** Base: 256 experts, top-6, **plus
   two shared-sink experts** whose logits are renormalised jointly with the routed
   ones (softmax of log-sigmoid, × route scale 8 × `gate.global_scale`), plain
   `silu(g)·u`, two dense MLP layers at 24 576. v2: no shared expert, top-8,
   softcapped SwiGLU (`tanh(g/4)·4 · sigmoid(g) · tanh(u/25)·25`) accumulated in
   FP32, all-MoE.
6. **The head changes.** Base divides the final hidden by a muP
   `logits_mup_width_multiplier` of 24 before `lm_head` and applies **no** softcap;
   v2 applies a `30·tanh(x/30)` softcap. A port that keeps base's muP divide on a
   v2 checkpoint attenuates every logit by 24.

**Mini → varloop is one boolean and one slab.** The config diff between
`TML-d24-varloop-research` and `Inkling-2-Mini` was computed field by field on both
trees and is exactly:

```
DIFF text_config.loop_config.is_varloop   TML=True   Mini=False
DIFF dtype                                TML=None   Mini=bfloat16   (root key)
```

The 1 244-tensor index (total 19 525 870 752 bytes), `hf_quant_config.json`,
`tokenizer.json`, `tiktoken/tokenizer.model`, `tokenizer_config.json` and
`chat_template.jinja` are **byte-identical** to Mini's — sha256 verified on all
five. The weights are a different fine-tune, so the answers and the logits hash
are this model's own.

What `is_varloop` means was verified in the release's own code, not inferred from
the name. The release's own `inkling2_loop` module in `transformers` 5.24 **never
branches on it** —
`grep -r varloop` over the module finds it only in the config, never in the
forward path. The forward path reads `loop_config.num_passes` and appends
`num_passes − 1` deep copies of the looped layers' cache state. So `is_varloop` is
a **capability declaration**, and the capability is exactly what the model card
says: one set of weights, any pass count in the trained range (1–5, sampled
1:2:6:2:1, post-trained at 3). The engine's contribution is (a) a runtime
selection, (b) a KV/conv slab sized for the ceiling — 72 slots, so changing the
count never re-allocates and never moves a slot, and (c) enforcement of the trained
range at load, with a clamp and a warning rather than a silent extrapolation.

#### Precision is the checkpoint's, not ours

This is where the family costs real memory, and the decision was measured rather
than assumed.

**Base is pure BF16** — it carries no `hf_quant_config.json` — so the engine
quantizes everything dense and every routed expert to NVFP4 (E2M1 nibbles, per-16
E4M3 block scales, per-tensor global scale `amax/6`), keeping norms, biases, the
relative bank, the conv taps, the router and the embedding tables at high
precision. The requantization was validated against the release's own modelling
code driven on the real weights at **cosine 0.999+ on every layer 0–6**
(relL2 3e-3…4.8e-2, the bf16-vs-fp32 rounding floor), with a knowledge-sanity
perplexity of **3.84** (below log 100).

**Small, Mini and varloop keep the release's own mixed precision**, byte for byte:
routed experts of the lower layers in NVFP4 (per-16 E4M3 scales, per-expert global
scale `amax/2688`), the top layers in **MXFP8** (E4M3 weights with a `ue8m0`
exponent per 32), everything else BF16 except the depth-mixing queries and router
bias, which are FP32. The boundary is layer 40 for Small and layer 20 for the
looped pair.

For Small, requantizing those eight MXFP8 layers to 4 bits — the obvious way to
shrink a 366 GB tree — costs **16.0 / 16.5 / 16.9 % relative L2** on the MoE output
of layers 42 / 45 / 47, against 9.5 % on dense projections that were *already*
enough to push the model into a repetition loop. So those layers keep 8 bits and
are decoded by a dedicated FP8 GEMV, and the tree is 45 GB larger and twice as
expensive to read on eight of forty-eight layers. That is a measured trade, not a
default.

The arithmetic closes on the looped pair, which is why we trust the layout. An
expert there is 7.96 M elements (gate+up 2 304 × 2 304, down 2 304 × 1 152).
At 4.5 bits (4-bit payload + one E4M3 scale byte per 16) that is 4.48 MB; at
8.25 bits (8-bit payload + one `ue8m0` byte per 32) it is 8.21 MB. Twenty NVFP4
layers × 128 experts and four MXFP8 layers × 128 experts give **15.67 GB =
14.59 GiB**, against the recorded **14.71 GiB** device slab — 0.8 %, which is
per-plane padding. Derived from the passport's own block sizes
(`kQuantBlock 16`, `kMxfp8Block 32`), and it agrees.

#### What fits in 32 GB — and the residency lever that was worth 5.6×

|  | artifact | dense / resident | routed experts | per-token expert read |
|---|---|---|---|---|
| Inkling (base) | **500 GB** | ~14.3 GiB on the card | 16 384 records, **host-mapped, streamed** | 384 records (6 of 256 × 64 MoE layers), ~32 MB each at 4 bits → ≈12 GB (derived) |
| Inkling-2-Small | **366 GB** | 12.4 GiB min / 14.5 GiB preferred | 18 432 records, **host-mapped, streamed** | 384 records (8 of 384 × 48), ≈7 GB |
| Inkling-2-Mini | **17.7 GiB** | 3.0 GiB dense + **14.71 GiB device slab** (report: 18.3 GiB total; benchmark line `resident: 18 291 MiB`) | 3 072 records, **all on the card** | **0** (HBM reads) |
| TML-d24-varloop-research | **18 GiB** | 3.0 GiB dense + 14.71 GiB slab (same 18 291 MiB measured) | 3 072 records, **all on the card** | **0** |

The per-expert record sizes are derived — three matrices at the passport's block
sizes. The ≈7 GB per token for Small is its report's own figure; the ≈12 GB for
base is derived here (384 records × 32 MB) and is labelled as such in the table,
because base's report states only that "the per-token expert read dominates".

**The lever deserves its own paragraph, because our first explanation of it was
wrong and the correction is the most useful engineering result in this family.**
Mini's first honest measurement was **6.10 tok/s**. The first report explained
that by saying the whole 17.7 GiB artifact fits in 32 GiB, so the expert LRU must
be pinning all 3 072 records. That was falsified on inspection:
`ExpertStore::EnsureResident` manages **host** mmap residency — an LRU over open
mappings — not VRAM. The tell was in the benchmark output: `resident: 3195 MiB`,
i.e. the dense plane on the card and **all 14.7 GiB of routed experts on the
host**, re-copied on every one of the 384 expert fetches a token makes
(48 applications × top-8).

The fix was a family-owned device slab: one allocation for every routed expert of
every layer, 14.71 GiB, allotted per layer because the NVFP4 and MXFP8 layers have
different block sizes, built after the host store is pinned and freed with the
dense plane. A token's expert traffic becomes HBM reads. Measured on the same
instrument (`nsys cuda_gpu_kern_sum` over a 32-token profile, before and after),
two further kernels and the staging path were fixed alongside it; the two kernel
changes are bit-identical rewrites rather than new arithmetic:

| what | before | after | why it was the wall |
|---|---|---|---|
| `message_gate_down_kernel` | 416.2 µs | 7.1 µs | one block ran the rank-64 row loop and thread 0 summed 128 partials **per row**: 70 % of all kernel time, 96 launches per token |
| routed-expert staging | 2 304 pageable H2D copies/token | 0 | experts were streamed from a **file mmap** per application; the driver stages a pageable source through an internal buffer, so every copy blocked the host (5.11 s of GPU-idle gaps inside a 5.3 s span) |
| `inkling_router_kernel` | 120.1 µs | 28.8 µs | 256 threads put 16 experts per warp, then one thread did the whole K×E selection scan |

**6.10 → 34.10 tok/s (5.6×)**, `logits_hash 12e684ecd27e40d7` unchanged — verified,
not assumed, because none of the three changes a reduction order. The slab is a
*decision*, not a correctness requirement: when it does not fit, the cache stays
disabled and the pinned-host streaming path runs unchanged, which is why the same
binary serves a card that cannot hold it.

**A caveat on those rows, stated per row.** Mini's 34.1 / 32.1 tok/s was measured
on the `linux-release` preset (NDEBUG, generic `-O3`), not the
`linux-release-znver4-aocc` reference build used for the other three: that preset's
build directory no longer re-configures under the installed CMake 4.2.3, because
Arrow's own `CMakeLists` rejects it, and re-seeding would have meant repairing an
unrelated dependency. The harness baseline is a floor with a −3 % tolerance that
self-updates upward, so a later znver4 measurement can only raise it. Small and
base were measured on the AOCC tree; the two looped members on `linux-release`.

#### Speed, latency, energy

| model | row | tok/s | TTFT | avg / peak W | J/token | run energy @2 048 | wall @2 048 |
|---|---|---|---|---|---|---|---|
| Inkling-2-Mini | `perf` | **34.10** | 304 ms | 202.4 / 262.8 | **5.94** | 12.2 kJ | 60.1 s |
| Inkling-2-Mini | `r3` | 32.10 | 342 ms | 201.5 / 253.3 | 6.28 | 12.9 kJ | 63.8 s |
| TML-d24-varloop-research | `perf` | **33.98** | 320 ms | 207.5 / 263.2 | **6.11** | 12.5 kJ | 60.3 s |
| TML-d24-varloop-research | `r3` | 32.00 | 337 ms | 206.5 / 261.3 | 6.45 | 13.2 kJ | 64.0 s |
| Inkling (base) | `perf` | **1.68** | 15 221 ms | 132.4 / 144.2 | **78.79** | 161.4 kJ | 1 219 s |
| Inkling (base) | `r3` | 1.66 | 15 194 ms | 134.9 / 142.8 | 81.28 | 166.5 kJ | 1 235 s |
| Inkling-2-Small | `perf` | **1.47** | 14 485 ms | 95.3 / 120.9 | **64.82** | 132.7 kJ | 1 393 s |
| Inkling-2-Small | `r3` | 1.46 | 14 469 ms | 96.7 / 101.0 | 66.24 | 135.7 kJ | 1 403 s |

`J/token` is derived as `avg_power_w ÷ tokens_per_sec`; because tok/s is 2 048
divided by the whole run's wall time, that makes it total run energy per generated
token with prefill amortised. 161.4 kJ is the energy of **one** 2 048-token
completion from the base model: 1 219 seconds, twenty minutes, for a paragraph.

Three things follow from the table, and the third is the honest one.

**A 13× spread in energy per token, and the board never exceeds 263 W.** 5.94 →
64.82 → 78.79 J/token across Mini → Small → base, on the same 575 W card. The two
large members are not computing; they are waiting. Small peaks at **120.9 W** and
averages 95.3 W — roughly 480 W of unused headroom on a 575 W board, idle, because
every layer is waiting for the next expert slab to arrive from a 366 GB artifact
and is read first-touch, per token.

**The strict-math penalty separates compute-bound from copy-bound, and it does so
in the opposite direction from the GigaChat family.** Here `kOff` costs the two
residency-complete members **5.9 % / 5.8 %** (34.10 → 32.10, 33.98 → 32.00) and the
two streaming members **1.2 % / 0.7 %** (1.68 → 1.66, 1.47 → 1.46). When the wall
is a copy, a slower arithmetic path hides inside it; when the wall is the kernel,
it does not. A strict-mode number should never cross that line without saying which
side the model is on.

**The smaller model loses to the larger one, and both are near-unusable for
interactive work — the two facts have one cause.** Base is 952 B with 28 B active
and Small is 594 B with 17 B active, yet base decodes at 1.68 and Small at 1.47,
i.e. the smaller model is 13 % *slower*. Base reads 384 expert records of ~32 MB each at
four bits (`top-6` of 256 over 64 MoE layers, ≈12 GB per token, derived); Small
reads 384 records of ~17 MB at four bits and ~33 MB at eight bits (`top-8` of 384
over 48 layers, ≈7 GB per token, its report's own figure). The per-layer graph is
serial — attention, router, fetch, FFN — so there is no compute to hide the fetch
under, and the two models are within a factor of two of the same per-token read
volume. Between them, the expected ordering does not survive contact with the
memory hierarchy.

#### The pass count is a throughput dial, and it is not free

The varloop member exists to answer one question: what does the loop cost? Measured
on the real 18 GiB tree at a fixed 128-token decode, one GPU target at a time, on
the AOCC Release tree:

| passes | layer applications | decode rate | "Paris" inside the 32-token window | `logits_hash` (this 128-token sweep) |
|---|---|---|---|---|
| 1 | 24 | **100.8 tok/s** | **fails** | `ccc087283987df2d` |
| 3 (the checkpoint's declared default) | 48 | **48.2 tok/s** | passes | `b50b3e494ffc7a9f` |
| 5 | 72 | **33.5 tok/s** | passes | `f70488dc8822c290` |

Cost per layer application is ~24 ms at every count, so the rate scales with the
count while neither the KV/conv slab nor the expert window moves. The 1-pass
failure is the model card's caveat made concrete — training sampled 1:2:6:2:1 but
post-trained at 3 — and it is a property of the weights, not the engine: the same
engine is correct at 3 and 5.

**Those three hashes are the 128-token sweep's, not the SelfCheck hash.** The
row's recorded SelfCheck golden is `98a2c3c532c9b013`, from a 32-token window at 3
passes. `final_logits` is the *last* decode step, so a different generation length
is a different probe; quoting `b50b3e494ffc7a9f` as "the varloop selfcheck hash"
would be comparing two different measurements. Each pass count does have its own
bit-stable logits row, which is itself the proof that the count really changes the
computation: a count that only added bookkeeping would reproduce the 3-pass row
bit for bit.

The 72-slot slab costs nothing at the default count: varloop lands at 33.98 / 32.00
tok/s against Mini's 34.10 / 32.10, a 0.4 % difference on a prototype preset. At
2 048 tokens that is 288 MiB of KV/conv state for five passes against 192 MiB for
three — fitted beside the working set rather than traded for it.

#### Correctness across the four

All four answer `The capital of France is` → **Paris**, all four pass SelfCheck
with three bit-exact cycles, and all four pass CODE. The differences are in the
hashes, in the golden provenance, and in one measured red.

|  | SelfCheck | FSI | CODE | DET | MCP | tool round-trip |
|---|---|---|---|---|---|---|
| Inkling (base) | PASS ×3, framed, inline reasoning — **hash not recorded** | 3/3 (template) | 3/3 (template) | 3/3 | golden committed, gate not run | PASS (own codec) |
| Inkling-2-Small | PASS ×3, `323d30463a3d2b72`, framed | 3/3 (template) | 3/3 (template) | 3/3 (`deterministic=true`, 3 runs) | golden committed, gate not run | PASS, 49 framing assertions |
| Inkling-2-Mini | PASS ×3, `12e684ecd27e40d7`, framed | **3/3, source-captured** | **3/3, source-captured** | 3/3 | golden committed, gate not run | PASS, 56 framing assertions |
| TML-d24-varloop-research | PASS ×3, `98a2c3c532c9b013`, framed, 3 passes | **3/3, source-captured** | **3/3, source-captured** | **2/3** (DET-02) | golden committed, gate not run | PASS (shared codec, 56 assertions) |

**For two of the four members the goldens are source-derived, and that is new for
this family.** Base's and Small's FSI/CODE/DET goldens are **template-derived**: the
594 B source needs ~500 GB of aggregated VRAM and ships its own quantization stack,
and the 952 B source is not runnable either, so those goldens certify that the
converted model produces the canonical answers, not that it reproduces the source's
answers. The two looped members are 18 GiB sources that *do* fit the host, so their
goldens were captured by running the release's own `inkling2_loop` text tower on the
CPU (bf16, 64 threads, ~0.9 s/token) — the model's own answers, which the converted
engine reproduces.

**Mini's SelfCheck matches the source's own greedy stream token for token**, which
is the strongest statement available here: the prompt is the source's own 20 ids and
the continuation opens `200001 200008 371 150409 171960 25 196980 371 151451 149879
151194 149884`, exactly the release's first twelve tokens, with " Paris" landing at
token 27 of 32.

**The single red is ours.** `TML-d24-varloop-research` DET-02 records 2/3, and the
mechanism is measured on both sides: the checkpoint echoes the probe's own
identifier `DET-Validation-Core-02` at the head of its reasoning and then answers
`CATASTROPHIC` correctly; the shared extractor returns the first standalone
upper-case token, and the hyphen after `DET` is not a word character, so `DET` looks
like a complete token. The SOURCE answers `DET` too — the capture warns
`source answer differs from the prompt template: 'DET' != 'CATASTROPHIC'` — and
both are deterministic across three runs. So the gate records a limitation of its
extraction rule, not a divergence between the model and its reference. It is left
measured rather than repaired because that rule is shared by every model we run
and repairing it would require re-validating every committed DET golden.

**Cooperative cancellation is declared and wired in all four** — the decode loop
runs under the residency lock, emits one token per decoded step through the
callback, and polls the abort flag between steps; the shared lifecycle driver
exercises it. None of the four reports a per-model cancel verdict line, so we state
the declaration and the wiring rather than claim a measurement we do not have.

**The residual stream overflows FP16, and that is the checkpoint's own behaviour.**
On base it reaches ~1.3 × 10⁶ by layer 65 (~1.9 × 10⁵ at layer 8, position 0) — the
FP32 reference reproduces it — and FP16 overflowed at five points: the residual
stream itself, the residual-path short convs, the expert and shared **down** GEMV (a
shared expert reached ~9.6 × 10⁵), and the attention output projection. Each
overflow produced NaN that propagated into the K cache and killed decoding. The fix
carries the residual in FP32 end to end, and it is not a numerical precaution: it is
what the model does in bf16.

#### Porting lessons that generalise

1. **A family name is not a shared architecture.** `inkling` and `inkling2` differ in
   the residual topology, the attention scale, the clip/sink/gate triple, the
   convolution normalizer, the MoE gain structure and the head's scaling. The
   releases even ship as different `transformers` modules
   (`models.inkling` vs `models.inkling2`), and copying one into the other produces
   plausible, wrong logits. Own passport, own class, own converter — every time.
2. **The row-interleaved expert slab is a recurring defect, not a one-off.** The
   fused `w13_weight` stores gate and up rows alternating
   (`[gate₀, up₀, gate₁, up₁, …]`) and must be de-interleaved before the projections
   are split. Splitting in halves keeps every byte, every plane size and every
   per-expert `amax`, so byte-level verification, size checks and *any* reference
   that reads the artifact all agree — including the release's own modelling code
   fed the dequantized planes. What it destroys is knowledge: perplexity 12 881
   instead of 30.4, and `" the"` instead of `" Paris"`. It appeared independently on
   base and on Small. The only oracle that sees it is the release's own forward pass
   driven on real weights.
3. **Check the precision per tensor, never per name.** The expert codec changes
   mid-stack (NVFP4 → MXFP8 at layer 40, or at 20) and only
   `hf_quant_config.json` knows; `config.json`'s quantization block describes
   neither. `quantization_config.ignored_layers` is also not a reliable classifier —
   it omits the one indexer tensor that *is* quantized on a sibling family. The
   per-tensor scale sibling is the only trustworthy signal.
4. **`top-k` selection bias is not weight.** On every v2 member the router adds a
   learned per-expert bias to choose the top-8 and then renormalises the *unbiased*
   scores. Including the bias in the weighting changes the mixture seamlessly — no
   crash, no NaN, just a different model.
5. **A loop declared in one field will be missed.** `loop_config` lives only in
   `text_config` and appears nowhere else in the checkpoint; a decoder that reads
   `num_hidden_layers` alone runs 24 applications instead of 48 and answers
   confidently. Two cross-pass query tensors must also be merged into one
   `[12][4][2304]` in `[q, k, v, mlp]` order, and `attn_res.attn_queries.i` belongs
   to layer `i+1`, not `i`, because layer 0 has no attention mixture at all — two
   banks, both keyed by layer, both adjacent in the same file, with different
   origins.
6. **A capability flag is not a code path.** `is_varloop` never appears in the
   reference forward pass; `num_passes` does. Treating the flag as a second
   implementation would have produced a duplicate decoder. Reading what the
   reference actually branches on took one `grep` and avoided one.
7. **Residency is the only lever that mattered, and the first explanation of it was
   wrong.** "Fits in VRAM, therefore resident" is not an inference — the expert
   store's LRU bounds *host mappings*, and the benchmark line `resident: 3195 MiB`
   was the evidence hiding in plain sight. Measure the residency you actually have
   before tuning anything else.
8. **Re-read your own perf claim before publishing it.** The same row moved from
   6.10 to 34.10 tok/s once the residency was real, and the falsified explanation
   is preserved in the amended report rather than deleted. A number that moved by
   5.6× for a reason you can name is worth more than a number that never moved.
9. **A generate budget is a probe parameter.** `final_logits` is the last decode
   step, so Mini's `max_gen 32` and base's `max_gen 48` are not stylistic: they
   decide the recorded hash. Base also needs its answer window because it emits
   inline reasoning (`<|content_thinking|>` … `<|content_text|>`) before the
   answer, and CODE uses `answer_start_token_id=200004` to cut to the final text —
   without it, an extractor resolves a reasoning bullet instead of the answer.
10. **Expect the smaller model to lose.** 594 B with 17 B active decoded 13 %
    slower than 952 B with 28 B active, because both are streaming 384 expert
    records per token and the routed read, not the parameter count, is the wall.

#### What we did not measure

- **Anything re-runnable.** The converted trees for all four members are gone. Every
  manifest says `not-built`, the artifact store has no `thinkingmachines` directory,
  and the source checkpoints are still present (1.8 T, 367 G, 19 G, 19 G) — so a
  re-conversion is possible and a re-run of these gates today is not. The matrix
  cells are real measurements from real trees; they are not a reproducible suite
  today, and the MCP column reads `—` for all four precisely because the gate is
  wired and its golden is committed but no artifact exists to run it against.
- **A controlled A/B across the four.** The rows span 2026-11-15 → 2026-11-22, two
  different build presets (Small and base on `linux-release-znver4-aocc`, the looped
  pair on `linux-release`), and several engine revisions including the device-slab
  work. They are comparable in protocol, not in binary. The Mini-vs-varloop
  comparison is the only pair close enough in date and preset to read as a delta.
- **A host-CPU routed-expert path.** This family has none: the expert FFN runs on the
  device or the experts are streamed to it, and the pinned-host machinery is a
  *staging* fallback (`PinChunked` plus one `cudaMemcpyAsync` per expert) whose job
  is to make the no-slab path better than 6 tok/s, not to compute on the EPYC. So
  there is no `cpu-moe` row here and no AVX-512 throughput claim.
- **Context beyond 2 048 tokens.** The engine bound is 8 192 for the looped pair and
  4 096 for the others; the canonical protocol is 2 048. The log-scaling paths —
  floor 128 000 on base and Small, 8 192 on the looped pair — are exercised only by
  kernel-level reference tests at synthetic positions, never on real weights. Small's
  1 M-token declared window is not exercisable here.
- **Quality at pass counts 1 and 5.** The trained range is enforced and the three
  properties a "compiles and answers" implementation gets wrong are pinned, but the
  per-count numbers are throughput and determinism, not benchmark accuracy.
- **A distributional perplexity sweep.** The knowledge probes are single sentences
  (base 3.84, Small 30.4, Mini 31.8, varloop 29.98). They are sanity bounds, not
  quality measurements, and they are not comparable across checkpoints.
- **MTP and speculative decoding.** Base strips an 8-layer MTP head (160 tensors plus
  an `mtp.safetensors`); Small strips 5 layers (3.4 GB); the looped pair strips a
  0.59 GiB file its index does not list. Counted, never applied, and not implemented
  for this family.
- **Image input.** Base strips vision (8 tensors) and audio (2); the v2 members strip
  422 vision tensors each. Text-only, single-GPU, greedy, batch 1.

---

## Evidence

### Provenance of every number in the post

| claim | source of truth |
|---|---|
| geometry (layers, hidden, heads, kv heads, head dim, window, rel extent, `d_rel`, clip thresholds, log-scale floors, AttnRes block, loop bounds, gate rank, experts, top-k, intermediates, codecs, block sizes) | the four frozen passports `libs/lsxcommon/src/inkling_moe_base_constants.h`, `inkling_moe_constants.h`, `inkling_moe_loop_constants.h`, `inkling_moe_varloop_constants.h`, each `static_assert`-checked |
| what base does *not* have (no L2 clips, no sinks, no output gate, plain residual, static convs, no softcaps, muP ÷24) | the same base passport's header comment ("The differences that break a copied decoder"), cross-checked against `docs/model-reports/2026-11-18-Inkling.md` |
| total / active parameters 952 B / 28 B, 594 B / 17 B | `docs/model-reports/2026-11-18-Inkling.md` §"What was converted"; `docs/model-reports/2026-11-15-Inkling-2-Small.md` §"What was converted" |
| the looped pair has no recorded parameter count | its two reports and open-task files contain none; the source is mixed precision so bytes ÷2 is not a parameter count. The index's `total_size` 19 525 870 752 is quoted, not converted |
| 24 physical layers applied as 48 / 24–72; slot counts 48 and 72 | `kLayerApplications` and `kCacheLayers` in the loop passport (`static_assert … == 48`); `kLayerApplicationsDefault`, `kCacheLayersMax`, `kLoopPassesMin/Max/Default` in the varloop passport (`24 + 4*12 = 72`) |
| the Mini↔varloop config diff is one boolean | `docs/open-tasks/live/models/tml-d24-varloop-research.md` §0.1 (field-by-field diff on both trees, five files sha256-verified) |
| `is_varloop` never branches in the reference | the same §0.2 (`grep -r varloop` over `transformers` 5.24 `models/inkling2_loop`) |
| source bytes / shards / tensor counts | base: 108 shards (passport header), 1.8 T on disk (`du`), 952 B; Small: 367 GB, 24 shards + 3.4 GB MTP; looped pair: 19 525 870 752 bytes, 1 244-tensor index |
| artifact sizes 500 GB / 366 GB / 17.7 GiB / 18 GiB | the four reports' §"What was converted" and measured-number tables; the store was checked and contains **no** `thinkingmachines` artifacts, so these are the reports' recorded figures, not re-measured ones |
| dense/resident footprints 14.3 GiB; 12.4/14.5 GiB; 3.0/4.2 GiB dense + 14.71 GiB slab with 18.3 GiB stated total; 3.0/4.8 GiB + 14.71 GiB | the four reports. Two figures are quoted where the record carries two: the looped pair's report states 18.3 GiB resident, while the benchmark line reads `resident: 18 291 MiB` (17.86 GiB) — a 2 % spread inside the source, recorded rather than reconciled |
| routed-expert record counts 16 384 / 18 432 / 3 072 / 3 072 | each report and the passports (`kExperts × MoE layers`) |
| the 15.67 GB = 14.59 GiB slab arithmetic vs the 14.71 GiB measurement | **derived here** from the passport's element counts (`2×1152×2304 + 2304×1152 = 7.96 M`) and block sizes (`kQuantBlock 16` → 4.5 bits, `kMxfp8Block 32` → 8.25 bits), then compared with the recorded 14.71 GiB; the 0.8 % residue is per-plane padding |
| the MXFP8 requantization cost (16.0 / 16.5 / 16.9 % relL2 on layers 42/45/47, 9.5 % on dense) and the "+45 GB" consequence | `docs/model-reports/2026-11-15-Inkling-2-Small.md` §"What was converted", paragraph 3 |
| source-global scale `amax/2688` and `amax/6` | passports (`kOuterScaleDenominator 2688.0`); base's `amax/6` from its report §"Pure BF16 → standard NVFP4" |
| the base requantization cosines (0.999+ on layers 0–6, relL2 3e-3…4.8e-2) and perplexity 3.84 | `docs/model-reports/2026-11-18-Inkling.md` §"What was converted" and §"Gates" |
| the FP16 overflow points and the ~1.3e6 / ~1.9e5 / ~9.6e5 magnitudes | the same report §"The two defects that cost the model its knowledge", item 2 |
| row-interleave perplexities 12 881 vs 30.4, `" the"` vs `" Paris"`, 5.9e5 vs 109 | Small's report §"The defect that mattered, with its measurements" (the table); base's report item 1 records the same class |
| 6.10 → 34.10 tok/s and the `resident: 3195 MiB` tell | `docs/model-reports/2026-11-21-Inkling-2-Mini.md` §"Throughput" (the falsified claim is preserved in the amendment note at the top) |
| the three kernel/staging measurements (416.2 → 7.1 µs; 2 304 → 0 H2D; 120.1 → 28.8 µs) and 5.11 s of idle gaps | the same §"Throughput", the before/after table, measured with `nsys cuda_gpu_kern_sum` on a 32-token profile; the guards are `kernel_budgets.json` |
| throughput, TTFT, average and peak power, sample counts | `tests/perf/perf_baselines.json`, the eight entries listed verbatim below |
| J/token and run energy | derived: `avg_power_w ÷ tokens_per_sec`, × 2 048 for the run; wall is `2 048 ÷ tok/s` |
| the pass-count sweep (100.8 / 48.2 / 33.5 tok/s, 24 / 48 / 72 applications, the three hashes) | `docs/model-reports/2026-11-22-TML-d24-varloop-research.md` §"Pass-count behaviour" and the open-task file's sweep table, both at a 128-token decode |
| the SelfCheck hashes `323d30463a3d2b72` / `12e684ecd27e40d7` / `98a2c3c532c9b013`, and base's missing hash | `docs/SELFCHECK_MATRIX.md` §1 rows; Small's also in its report §"Gate results"; the looped pair's in their measured-number tables; base's row records PASS ×3 without a hash and no report supplies one |
| gate verdicts FSI/CODE/DET/MCP per row | `docs/SELFCHECK_MATRIX.md` §1 (four rows) plus §2 for the DET red |
| golden provenance (template vs source) | each `tests/fixtures/{fsi,code,det}/<model>.json` `source` field: base and Small say "prompt-template (source not runnable locally…)"; Mini and varloop name the checkpoint path — i.e. captured by running it |
| Mini's token-for-token match with the source's greedy ids | `docs/model-reports/2026-11-21-Inkling-2-Mini.md` §"Measured numbers", second row (the twelve ids are quoted there) |
| the source-vs-engine agreement for Small (relL2 3.7e-4 over 6 layers × 5 positions; per-layer 2–5e-4) | Small's report §"What the checkpoint forced into the engine", paragraph on validation |
| DET-02 mechanism and the capture warning `'DET' != 'CATASTROPHIC'` | `docs/open-tasks/live/models/tml-d24-varloop-research.md` §R21, and `docs/open-tasks/live/instruments-and-guards.md` §I3 (the class, with a second victim) |
| MCP column `—` for all four | `docs/SELFCHECK_MATRIX.md` §1 legend: `—` = golden committed, gate not run because there is no converted artifact; the four MCP goldens were confirmed present under `tests/fixtures/mcp/` |
| tool round-trip verdicts and assertion counts | `tests/test_model_suite_guard.cpp`'s tool-verdict table (native codec per member, and varloop pointing at the shared loop codec) plus each report's measured table (49 base/Small, 56 looped) |
| cooperative cancellation declared and wired | the four manifests' `cooperative_cancel: true`; the decode entry points' comments and abort handling in `inkling_moe_loop_model.cpp` / `inkling_moe_base_model.cpp`; `test_model_independence_guard`'s `kLifecycle` |
| ballast counts (8+2 vision/audio and 160 MTP on base; 422 vision + 5 MTP layers on Small; 422 + 0.59 GiB on the looped pair) | the four reports' §"What was not measured" and the open-task §0.4/§0.5 sections |
| `not-built` status of all four | the four manifests (`profiles.nvfp4.status`), `docs/MODELS.md` ("not built" on every member), and an empty artifact store for `thinkingmachines/` |
| source checkpoints still present (1.8 T / 367 G / 19 G / 19 G) | `du` on `/mnt/fast_storage/lsx_model/thinkingmachines/` on 2026-12-06 |
| the build-preset split (AOCC vs `linux-release`) | Mini's report §"Throughput", last paragraph before the harness-defect note |
| host hardware (`cpu=160`, `ram=768940` MB, `vram=32171` MiB) | the harness's governor line in a recorded run of this engine on this host |

### The perf rows verbatim

| model_type | mode | t/s | TTFT ms | avg W | peak W | samples | slots | date |
|---|---|---|---|---|---|---|---|---|
| inkling | perf | 1.68 | 15 221.45 | 132.37 | 144.20 | 60 859 | — | 2026-11-18 |
| inkling | r3 | 1.66 | 15 194.44 | 134.92 | 142.76 | 61 290 | — | 2026-11-18 |
| inkling-2-small | perf | 1.47 | 14 485.47 | 95.28 | 120.85 | 69 448 | — | 2026-11-15 |
| inkling-2-small | r3 | 1.46 | 14 469.25 | 96.71 | 101.01 | 69 880 | — | 2026-11-15 |
| inkling-2-mini | perf | 34.10 | 303.93 | 202.40 | 262.80 | 2 988 | — | 2026-11-22 |
| inkling-2-mini | r3 | 32.10 | 342.07 | 201.50 | 253.30 | 3 183 | — | 2026-11-22 |
| tml-d24-varloop-research | perf | 33.98 | 319.77 | 207.52 | 263.20 | 3 003 | — | 2026-11-22 |
| tml-d24-varloop-research | r3 | 32.02 | 337.08 | 206.48 | 261.27 | 3 186 | — | 2026-11-22 |

All rows: `max_gen 2048`, `gen_tokens 2048`, prompt `The capital of France is`,
`gpu_key rtx 5090`, `os linux`. The slots column is `—` for all eight: no member of
this family records `expert_cache_slots`, which is why the residency figures above
come from the reports and the benchmark output (`resident: 18 291 MiB`) and are
labelled as such. The sample counts differ by an order of magnitude between the
residency-complete pair (~3 000 over a 60 s run) and the streaming pair (~60 000–70 000
over a 20 min run), which is a direct echo of the wall-time difference.

### Gate verdicts verbatim

```
inkling                      SelfCheck PASS x3, framed, inline reasoning   (no hash recorded)
                             FSI 3/3 (template)   CODE 3/3 (template)   DET 3/3
                             MCP: golden committed, gate not run (no artifact on this host)
                             tool round-trip PASS (own codec)          knowledge ppl 3.84
inkling-2-small              SelfCheck PASS x3  323d30463a3d2b72  framed
                             FSI 3/3 (template, 1406 s through ctest)   CODE 3/3 (template)
                             DET 3/3 (deterministic=true, 3 runs each)
                             MCP: golden committed, gate not run
                             tool round-trip PASS, 49 framing assertions   knowledge ppl 30.4
inkling-2-mini               SelfCheck PASS x3  12e684ecd27e40d7  framed
                             FSI 3/3 SOURCE-CAPTURED   CODE 3/3 SOURCE-CAPTURED   DET 3/3
                             MCP: golden committed, gate not run
                             tool round-trip PASS, 56 assertions   knowledge ppl 31.8
tml-d24-varloop-research     SelfCheck PASS x3  98a2c3c532c9b013  framed, 3 passes, 32-token window
                             FSI 3/3 SOURCE-CAPTURED   CODE 3/3 SOURCE-CAPTURED
                             DET 2/3 (DET-02: extractor resolves the prompt echo on BOTH sides; R21)
                             MCP: golden committed, gate not run
                             tool round-trip PASS, shared loop codec, 56 assertions   knowledge ppl 29.98
```

All four declare `selfcheck_frame_prompt: true` and `selfcheck_bit_exact: true`
(i.e. the Paris probe is framed with the checkpoint's own chat template and runs
under `FastMathMode::kOff`), with `selfcheck_max_gen` 48 for base — which needs the
window because it reasons before answering — and 32 for the other three.

### Artifact and reproducibility state per member

| member | artifact today | manifest status | source checkpoint | gates re-runnable |
|---|---|---|---|---|
| Inkling (base) | **no** — store empty | `not-built` (no digest) | present, 1.8 T | no — verdicts are history |
| Inkling-2-Small | **no** | `not-built` | present, 367 G | no — verdicts are history |
| Inkling-2-Mini | **no** | `not-built` | present, 19 G | no — verdicts are history |
| TML-d24-varloop-research | **no** | `not-built` | present, 19 G | no — verdicts are history |

This is the most important table in this article, and it is the opposite of the
GigaChat comparison published alongside it, where two of four trees are on disk with
pinned digests. Here nothing is: every verdict below the publish-ready post is a
measurement from a tree that no longer exists. `not-built` is not a claim that the
model was never converted — it means the manifest cannot vouch for an artifact
digest today. A re-conversion is possible (the sources are all present and the
converters are ~16 s for the looped pair) but was deliberately not run for this
article.

### Open items carried into this comparison

- **`R21` (varloop) — DET-02 is an extractor limitation, identical on both sides.**
  The prompt embeds its own identifier (`DET-Validation-Core-02`), the model echoes
  it before answering, and the shared extractor takes the echo's first segment. Same
  class as Granite-Switch 4.1 30B's DET-02 (`R10`) and the FSI extractor defect fixed
  during the Mini ingestion. Left red because the rule is shared by 40 models.
- **The FSI/DET extractor class generally** (`I3` in
  `docs/open-tasks/live/instruments-and-guards.md`): `CutPromptEcho` cuts on 32
  verbatim bytes, `ExtractToken` takes the first standalone upper-case token, and
  `ExtractFsiFormula` selects one line. All three are shared; each needs its own
  before/after sweep over every committed golden.
- **Four MCP gates are wired, goldened and unrun.** Not debt — the goldens exist and
  the targets exist; what is missing is an artifact. Running
  `ctest -R "_mcp_selfcheck"` after a re-conversion moves all four columns to `3/3`
  with no code change.
- **Mini's throughput row sits on a prototype preset.** The `linux-release` build
  could not re-configure under the installed CMake 4.2.3 (Arrow's `CMakeLists`
  rejects it), so that row was not taken on the AOCC reference tree. The harness
  baseline self-updates upward, so the recorded 34.10 is a floor.
- **Base's SelfCheck hash was never written down.** Its matrix cell records PASS ×3
  with the framing and the inline-reasoning mode but no `logits_hash`, and no report
  supplies one. That is a gap in the record, not a passing grade for a hash we have.
- **Pass-count quality beyond throughput** is unmeasured: 1 and 5 passes are pinned
  for determinism and application count, not for benchmark accuracy.
- **A shared-harness defect this family found, now fixed:** the tree verifier assumed
  every expert plane is NVFP4 (two elements per packed byte) and rejected Small's
  MXFP8 planes as "165888 scales for 2654208 packed bytes, expected 331776". The
  sibling had been shipping in exactly that state because its deep-sample budget
  never reached an MXFP8 file. The check now takes the packing from the converted
  index's per-layer codec table. Both trees verify clean afterwards (3 099 files /
  50 deep and 18 483 files / 100 deep).

### Evidence links

- Model reports: `docs/model-reports/2026-11-18-Inkling.md`,
  `2026-11-15-Inkling-2-Small.md`, `2026-11-21-Inkling-2-Mini.md` (with the
  2026-11-22 amendment), `2026-11-22-TML-d24-varloop-research.md`
- Parity matrix: `docs/SELFCHECK_MATRIX.md` §1 (four rows), §2 (per-family notes)
- Perf rows: `tests/perf/perf_baselines.json`
- Manifests: `models/thinkingmachines/*.json`; catalogue `docs/MODELS.md`
- Open items: `docs/OPEN_TASKS.md` plus
  `docs/open-tasks/live/models/inkling-2-mini.md`,
  `tml-d24-varloop-research.md`, and `docs/open-tasks/2026-11-14-inkling-2-small-ingest.md`
  (the eleven-defect trail); instruments in
  `docs/open-tasks/live/instruments-and-guards.md` (`I3`, `R21`)
- Frozen passports: `libs/lsxcommon/src/inkling_moe_{base,loop,varloop}_constants.h`
  and `inkling_moe_constants.h`
- Ingestion designs: `docs/superpowers/specs/` (inkling-2-mini, tml-varloop) and the
  stage-0 trail files above
- Reference oracles: `tools/inkling_layer_ref.py`, `tools/inkling_full_forward.py`,
  `tools/inkling_transformers_real.py`, `tools/inkling_transformers_crosscheck.py`,
  `tools/inkling_loop_transformers.py`, `tools/inkling_loop_oracle.py`,
  `tools/inkling_base_probe.cpp`
