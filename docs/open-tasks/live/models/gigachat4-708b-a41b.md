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

**Both reds were the `I5` extractor class (formerly the first `I3` entry), not the model.**
`docs/open-tasks/live/instruments-and-guards.md` §I5. The extractor fix landed 2026-12-11; the historical 2/3 measurements stand until the real-weight gates are re-run.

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

### G6. Host-CPU routed experts: 6.41 t/s at the canonical protocol, band met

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
| **`cpu-moe` (this work)** | **6.41** | 8 297.94 ms | — |

**1.73× the canonical row**, so the design's band is met. TTFT also improves
(11.1 s → 8.3 s), because the prompt's experts are computed in place instead of
being copied over PCIe. The instruments, one line, 2048 tokens:

```
[cpu-moe] tokens=2048 hit=2.7% cpu=993153 gpu=27255 dropped=0
          cpu_gbps=108.35 barrier_ms=1095.83 wait_ms=301.30 submit_ms=42.52
          cpu_ms=227077.4 layers=127551
```

**Attribution of the 319.5 s (`2048 / 6.41`).**

| term | per token | share | how measured |
|---|---|---|---|
| host expert FFN (this layer) | 110.9 ms | **71.1 %** | `stats.cpu_ms`, cumulative over the run |
| everything else (attention, mamba-2, 3 dense FFN layers, router, lm_head, logits readback) | 45.1 ms | 28.9 % | total − the term above |
| the join with the GPU half | 0.54 ms | 0.2 % | `barrier_ms` (of which `wait_ms` 0.15 ms) |

Inside the layer: **24.60 TB of expert bytes over 227.1 s = 108.35 GB/s
effective**, cross-checking exactly against the 24.775 MB on-disk expert
(24.60 TB / 993 153 = 24.77 MB).

**What made the difference, and why it is not a numeric change.** The first
measured build ran at 70.9 GB/s and 4.66 t/s. A host-only probe over the real
`layer_10` expert directory showed this machine reads 210 GB/s at 64 threads, so
the layer was at 34 % of achievable — and the cause was the kernel's shape, not
the memory: inside one 32-element chunk the 16 even adds (then the 16 odd ones)
form a dependency chain through ONE accumulator selected by a RUNTIME index
(`lane0[c & 31]`). Consecutive chunks belong to different lanes, so 64
independent chains exist but the compiler cannot see them through an indexed
store.

Walking four chunks per step makes four lanes' accumulators reachable through
one base pointer at compile-time offsets — 8 chains instead of 2. **The order of
every single addition is untouched**, which is why this needed no re-measurement
of the numeric bound: it was verified BIT IDENTICAL to the previous kernel on all
2 048 rows of a real expert plane before adoption, and `test_cpu_moe_gemv` pins
the AVX-512 form bit-identical to the scalar form on synthetic data. Measured in
isolation (one thread, best of three, real up-plane): 5.174 ms → 2.900 ms per
plane, 2.84 → 5.06 G element/s. Grouping by 8 instead measured SLOWER (3.44
G element/s) — the larger group spills the product staging, so 4 is the
register-fitting point and not a tuning knob.

The layer is now at 52 % of what the machine does on this access pattern. The
remaining half is the per-element box: each 32-element chunk is still written to
a stack array and re-read by 32 scalar adds, because the device's reduction shape
is what the parity obligation fixes. Vectorising the ADDS would change the
association and therefore the bound, so it stays a named, unclaimed lever.

**Not regressed by this work.** SelfCheck on real weights is 2.19× faster
(764.69 s → 348.73 s of target wall time); that protocol generates a handful of
tokens per cycle, where the host's advantage is largest. All nine stage verdicts
are unchanged in that historical run (`2/3` FSI and `2/3` DET were the two known `I5` extractor reds
documented in §G5 above — no new red, no accidental green).

## `I5` extractor mechanism — FIXED 2026-12-11; gate re-run owed

The two extractor mechanisms in §G5 are fixed in the shared harness and pinned
on synthetic reproductions plus the full committed-raw corpus:

- DET no longer has to take the first uppercase token: a grounded trailing
  answer line (`BIT_ZERO`) and separator-free repeated answers are extracted;
  an ungrounded trailing fragment cannot replace the first answer.
- FSI joins a formula wrapped after an operator across lines, and prefers that
  continuation over the preamble's `Balance_Alpha=100000000` assignment.

`test_det_selfcheck`, `test_fsi_selfcheck`, `test_extractor_corpus` (392
assertions over 132 CODE / 132 DET / 131 FSI goldens) pass. The historical
2/3 FSI and 2/3 DET numbers for this model remain its last real-weight
measurements; a re-run is owed before the row can be called green.
