# GigaChat4-708B-A41B — open items

Branch `feat/model-GigaChat4-708B-A41B`. Design:
`docs/superpowers/specs/2026-11-27-gigachat4-708b-a41b-ingest-design.md`.
Report: `docs/model-reports/2026-11-27-GigaChat4-708B-A41B.md`.

### G5. GigaChat4-708B-A41B — ingested (2026-11-27), FSI-02 and DET-03 red on extraction

The 37B's big sibling: byte-identical modeling/configuration/tokenizer/chat
template, 64 decoder layers (3 dense FFN + 61 MoE of 256 top-8 experts), 16
gated MLA layers carrying the DSA indexer, 48 GatedDeltaNet layers, one MTP
layer stored and never applied. 710.3 B params / 720 GB FP8 source → **379 GB**
NVFP4 tree (361 GB experts, 14 GB dense, 4.6 GB MTP), of which the expert set
cannot live on the 32 GB card: 61 × top-8 = **488 expert touches per token =
~12 GB of H2D**, 389–392 slots resident out of 15 616.

**Measured real-weight gates (AОCC Release tree, one target at a time).**

| gate | result |
|---|---|
| SelfCheck | PASS — `Paris`, 3 bit-exact cycles, `logits_hash 4c91393c68d0b3e8` (reproduced across 3 processes; identical at 64 and 389 slots) |
| CODE | 3/3 |
| FSI | **2/3** — FSI-02 |
| DET | **2/3** — DET-03, `deterministic=true` over 3 repeats |
| tool round-trip | PASS (shared GCML codec; template + tokenizer byte-identical to the 37B) |
| perf | **3.71 t/s**, TTFT 11 120.85 ms, avg 152.89 W / peak 155.60 W at the canonical 2 048-token protocol; `r3` 3.68 t/s |

**Both reds are the `I3` extractor class, not the model.**
`docs/open-tasks/live/instruments-and-guards.md` §I3:

- FSI-02: the model's raw text carries the correct formula, wrapped across two
  lines (`… *Rate_B-` / `Slip_B) …`); `ExtractFsiFormula` selects one line, and
  the line it resolves is the preamble's `Balance_Alpha=100000000`. Deterministic
  over two full runs. FSI-01 showed the same wrapping once in four runs (a
  redundant-parenthesis variant passes; the wrapped one does not).
- DET-03: asks for `BIT_ZERO`; the model's last line *is* `BIT_ZERO`, but
  `ExtractToken` returns the first standalone uppercase token, which is the
  preamble's `DET` from `DET-Validation-Core-03`. `CutPromptEcho` searches for
  32 verbatim bytes of the prompt body, and this model paraphrases instead of
  echoing, so nothing is cut.

Both extractors are shared by every one of the 43 manifests; repairing them
needs its own before/after sweep and is deliberately not bundled into a model
ingestion. The goldens are template-derived (see below), so the reds are not
evidence about source parity either way.

**Owed / not measured.**

1. **Source-side agreement** rests on the per-layer probe that the 37B ingestion
   built (`tools/gigachat4_layer_probe.py` against `LSX_GC4_DUMP_LAYERS`), not
   on a full-model oracle: executing the source needs a dequant to ~1.4 TB BF16
   against 750 GB of RAM. Not re-run here — the 708B shares every semantic knob
   with the 37B, whose probe is recorded in
   `docs/open-tasks/live/models/gigachat4-37b-a4b.md` §G1.
2. The FSI/CODE/DET goldens are **template-derived** (`--template-only` /
   `--template-golden`), recorded as such in each file's `source`.
3. No long-document evaluation at the 1 M-token window the config declares: the
   session cap is 4 096 (5 GiB of MLA KV); DSA above 2 048 keys is covered by
   `test_gigachat_moe_attn` and `test_gigachat_moe_37b_indexer`, and by the
   2 048-token perf run.
4. MTP layer 64 and `dflash_draft/` stay stored-and-counted, never applied.
5. `test_ctest_labels_guard` does not **link** on the release/AOCC tree
   (`undefined reference to absl::raw_log_internal::internal_log_function`); it
   builds and passes in the debug tree. Pre-existing, unrelated to this diff,
   seen during this ingestion and not filed as new.

**Defects found and fixed while ingesting** (both affect the shipped 37B row):

- `24ea89b3` — the DSA indexer rotated by `2*pos`: the decoder passed an
  already-advanced rope pointer into a callee that selects row `pos` itself.
  Invisible below `index_topk` (the selection is the identity there), wrong and
  out-of-bounds above it.
- `53783bc2` — the converter's VRAM profile classified tensors with the
  one-argument classifier, so on a checkpoint deeper than 32 layers every MoE
  layer past 32 read as MTP ballast; and the converter held the whole expert set
  in one map, which is 387 GB here.

### G6. Host-CPU routed experts: measured 4.66 t/s, band was ≥ 6.0 — attribution

Design `docs/superpowers/specs/2026-11-30-host-cpu-moe-backend-design.md`
(§8 item 2 asks for ≥ 6.0 t/s from 3.71), branch `feat/host-cpu-moe-backend`.
Numeric class and its bound: `docs/numeric-contract.md` §1.2 (R1, rel-L2 ≤ 5e-3,
top-1/top-5 parity mandatory — measured 4.70e-03, both match).

**The row, at the canonical 2 048-token protocol, Release/AOCC, nothing else on
the GPU.** Separate row `mode: "cpu-moe"`; the canonical `perf`/`r3` rows are
untouched.

| row | t/s | TTFT | avg / peak power |
|---|---|---|---|
| `perf` (canonical, experts streamed over PCIe) | 3.71 | 11 120.85 ms | 152.89 / 155.60 W |
| `r3` (canonical, bit-exact) | 3.68 | 11 221.12 ms | 154.52 / 157.43 W |
| **`cpu-moe` (this work)** | **4.66** | 11 044.56 ms | 115.19 / 136.77 W |

1.256× the canonical row, 78 % of the design's band. The instruments, one line,
2048 tokens:

```
[cpu-moe] tokens=2048 hit=2.7% cpu=993153 gpu=27255 dropped=0
          cpu_gbps=70.90 barrier_ms=1079.12 wait_ms=348.48 submit_ms=42.82
          cpu_ms=347023.2 layers=127551
```

**Attribution of the 439.5 s (`2048 / 4.66`).**

| term | per token | share | how measured |
|---|---|---|---|
| host expert FFN (this layer) | 169.4 ms | **79.0 %** | `stats.cpu_ms`, cumulative over the run |
| everything else (attention, GDN, DSA indexer, 3 dense FFN layers, router, lm_head, logits readback) | 45.1 ms | 20.8 % | total − the two terms below |
| the join with the GPU half | 0.53 ms | 0.2 % | `barrier_ms` (of which `wait_ms` 0.17 ms) |

So the layer is the wall, and inside it: **24.60 TB of expert bytes over 347.0 s
= 70.9 GB/s effective**. The per-expert figure cross-checks exactly — 24.60 TB /
993 153 = 24.77 MB, the size of one `exp_<id>.arrow` on disk.

**Why 70.9 GB/s is not the machine.** A host-only probe
(`/tmp/opencode/probe_bw/bw_probe.c`) reads the real `layer_10` expert directory
(256 files, 6.34 GB) through `pread` in the three thread assignments the FFN
could use:

| threads | contiguous files | round-robin files |
|---|---|---|
| 8 | 85.2 GB/s | 85.7 GB/s |
| 16 | 141.5 | 147.4 |
| 32 | 192.1 | **197.3** |
| 64 | 185.9 | **210.1** |
| 128 | 189.4 | 186.8 |

The machine moves 210 GB/s over this store with 64 threads doing nothing but
reads. The FFN gets 70.9 — **34 % of achievable**, so the remaining cost is in
the kernel, not in DDR5 and not in the page cache (the store was warm: `warm:
advised 386.9 GB over 61 layers in 518 ms`, and `/proc/meminfo` showed 386 GB in
`buff/cache`, i.e. the whole 361 GB expert set was resident).

**What the band would have needed.** 6.0 t/s means ≤ 341.3 s total, so the host
FFN must fit in ≤ 250 s, i.e. **98.4 GB/s** effective — 41 % of the way from
70.9 to the machine's 210. That is the honest size of the gap: not a factor of
four, a factor of 1.4 on one term.

**The measured cause, and why it is not fixed here.** `DotAvx512`
(`libs/lsxcommon/src/cpu_moe_gemv.cpp`) replicates the device's 32-lane
reduction shape — that shape is what the numeric bound depends on, and the two
experiments that changed it measured 1.48e-02 and 2.78e-02 — but its
accumulation is scalar: each 32-element chunk is stored to a stack array
(`prod[]`), then 32 scalar adds re-index a 32-float accumulator at a *runtime*
lane index (`lane0[c & 31]`). One f32 add and roughly two loads per element, at
1.4 % of the core's vector peak. Vectorising the adds needs a different
association, which is a numeric change and therefore a re-measurement of the
4.70e-03 bound, not a mechanical rewrite. Filed as the next lever with its
number, deliberately not bundled into this change.

**Not regressed by this work.** SelfCheck on real weights is 2.19× faster
(764.69 s → 348.73 s of target wall time); the two protocols differ (SelfCheck
generates a handful of tokens per cycle, where the host's advantage is largest
because the GPU path pays a fixed per-token expert-copy cost that the host does
not). The canonical 2 048-token row is the binding number and it is 1.256×.
All nine stage verdicts are unchanged (`2/3` FSI and `2/3` DET remain the two
known `I3` extractor reds documented in §G5 above — no new red, no accidental
green).
