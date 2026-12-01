# Nemotron-3-Ultra-550B-A55B — open items

### R19. Nemotron-3-Ultra-550B-A55B — lifecycle complete, two Ultra-only defects found (2026-11-11)

Branch `feat/nemotron-ultra-550b-ingest`. A **separate lineage** from
`nemotron-3.5-lightning-30b-a3b` (operator decision): own frozen passport, converter,
index/loader, expert store, kernels, pipeline and tool codec under
`nemotron_moe_ultra_*` / `nemotron_ultra_*`. No 30B file was edited. Report:
`docs/model-reports/2026-11-11-NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.md`.

**Geometry reality vs the first read of `config.json`.** Three things a reader gets
wrong, all caught by the real-weight probe and not by the green synthetic suite:

- `num_hidden_layers` is **absent**; depth is `len(layers_block_type)` (=108),
  exactly as `NemotronHConfig` derives it.
- `n_group` (routing) is **1**; the 8 in the same file is `n_groups` (SSM state
  groups). The passport initially froze `kRouterGroups = 8` from the wrong field.
  The grouped-router implementation stays (it is tested at n_group 1, 4 and 8) but
  this checkpoint's group stage is the identity.
- `generation_config.json` holds the real stop set `[2, 11]`; `config.json` holds
  the scalar `2`.

**The two defects the synthetic suite could not see (both fixed, both Ultra-only).**

- **U1 — top-22 exceeds the batched expert GEMV's contract.** 
  `RunLsxNvfp4GemmSeq1GemmVExpertBatch` accepts at most **8** experts per launch;
  the 30B sibling routes to top-6, so copying its call returns
  `cudaErrorInvalidValue` on the first MoE layer. Launches are chunked by 8 now.
- **U2 — the latent bridge aliases its own input.** With `moe_latent_size = 2048`
  the routed up-projection writes `topk*I = 112 640` halfs into the buffer the GEMV
  is still reading the 2048-wide latent from, so chunk 0 clobbers its input. The
  30B cannot hit it (no latent bridge: its expert input is `normed`). Symptom:
  coherent-looking garbage (`'إن order'`), residual L2 growing 1.4 → 14 129 over
  108 layers, and the head faithfully reproducing that wrong state from the
  checkpoint's own BF16 weights. Fixed with a dedicated `s.latent16` buffer.

**Measured (RTX 5090, 32 GB, `linux-release-znver4-aocc`).**

- SelfCheck **PASS**: Paris ×3 bit-exact, `logits_hash bd82916c6550a2df`, top-1 6993.
- Tool round-trip: `get_weather {"city":"Paris"}`.
- Slice oracle (`tools/nemotron_ultra_oracle.py`, real layers 0–7 + real
  embed/norm_f/head): engine vs reference relL2 **3e-4 (L0), 2.4e-3 (L1, latent
  MoE), 7e-3 (L4), 3e-2 (L5)**. It must be a CONTIGUOUS prefix — with layers
  0,1,7 the attention block's input differs by five layers and the comparison is
  meaningless.
- CODE 3/3, DET 3/3 (byte-identical over three runs), tokenizer 22/22.
- Perf: **1.77 t/s** (r3 1.75), TTFT 13.4 s, 139 W at the canonical 2 048-token
  protocol. 661 of 55 296 expert slots; 12.5 GB of expert traffic per token.
- Conversion: 292 GB, 24 576 experts, 1 040 MTP tensors cut, **peak host residency
  512 expert records** (per-layer streaming; the whole pool would be 290 GB).

**Open, explicitly.**

- **O1 — FSI-01 is a real generation error, excluded in writing.** The model
  answers `PV=CF*((1-exp(-r*n))/(1-exp(-r)))*exp(r)`: it appends `exp(r)` to the
  expression that is *already* the annuity-due form, landing 8.7 % high at
  r = 0.0835. The 30B sibling appends the same factor (§R13), so it is a
  family-level habit, not a conversion artefact. The committed FSI golden keeps
  FSI-02/03 (both pass) and records FSI-01's exact output under
  `excluded_cases`; the matrix row therefore reads 2/3, not 3/3.
- **O2 — no full-model source reference.** The 1.1 TB BF16 tree cannot be
  assembled in 750 GB, so the parity goldens are template-derived (recorded in
  every fixture's `source`) and source fidelity rests on the slice oracle's 8
  layers. Extending the slice is the documented lever (each 8-layer step with 3
  MoE layers costs ~65 GB of host RAM).
- **O3 — conversion tooling.** `lsxforge --nemotron_ultra --layers a:b` converts a
  window and marks the tree partial; a partial tree is refused by the loader even
  under `LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1`. Resume works by re-running a later
  window (the index lists the union of layers on disk).
- **O4 — the Ultra converter validates descriptors but does not call
  `integrity::VerifyAllTensorReads`**, which reads all 51 023 tensors into heap
  vectors — a second full 1.1 TB pass. If another family ever needs the same, the
  helper wants a scoped form rather than being skipped ad hoc.

### N7. Host-CPU routed experts: correct and slower — 1.25x the target's wall time

Design `docs/superpowers/specs/2026-11-30-host-cpu-moe-backend-design.md`
(§8 item 3 asks for ≥ 2.3 t/s from 1.78). Numeric class:
`docs/numeric-contract.md` §1.2 (`hybrid-cpu-expert`, R1, rel-L2 ≤ 5e-3 with
mandatory top-1/top-5 parity).

**Correctness: PASS, measured on the real 291 GB tree.**

| property | measured |
|---|---|
| SelfCheck | `Paris`, top-1 6993, **3 bit-identical cycles** (`83bb4ef566445aa4`) |
| rel-L2 vs the all-GPU reference (`bd82916c6550a2df`) | **2.26e-03** (bound 5e-3) |
| top-1 / top-5 | **MATCH / MATCH** (idx 1046, margin 0.34) |
| resolution | `cpu+gpu+dropped` = layers × top-22 on every MoE layer; dropped 0 |

**Throughput: the band is NOT met, and the sign is the opposite of the 708B's.**

| run | SelfCheck target wall |
|---|---|
| `LSX_CPU_MOE` unset (experts stream into 667 device slots) | 262.40 s |
| `LSX_CPU_MOE=all-cpu` (experts computed host-side) | **328.40 s** |

1.25× SLOWER. This is the "result to report, not a failure to hide" case the
design's §8 anticipated, and the reason is in this model's geometry rather than
in the kernel: 24 576 experts at 11.8 MB, top-22, so one token selects 1 056 of
them — and each expert is a *narrow* 2048→5120→2048 MLP at the latent width.
The host run pays for all 1 056 serially inside the seam while the GPU path
streams the same bytes over PCIe with the copies overlapping compute. On the
708B the same layer won because its expert is 24.8 MB at 7168→2048→7168 — five
times the bytes per unit of arithmetic, so the host's bandwidth advantage
dominated instead of being diluted by per-expert overhead.

**What this does and does not say.** It says the host backend is not a win *for
this model on this box* (32 GB card, 768 GB RAM, the whole expert set resident
in the page cache). It does not say the layer is unsound: the same code is 1.73×
faster on the 708B, and the correctness result here is the one that makes it a
*layer* instead of one model's trick. The actionable lever, if this model is
ever a target, is the per-expert fixed cost in the seam (one rendezvous plus one
host->device publish per layer, amortised over 22 narrow experts here against 8
wide ones there) — not the GEMV.

The canonical 2 048-token row is being measured at its own protocol and lands in
`tests/perf/perf_baselines.json` as the separate `cpu-moe` row — a band that is
missed still has to be recorded at the protocol it was predicted at, and the
SelfCheck wall above is not that measurement.

### N8. Perf row: `cpu-moe` measured at the canonical 2 048 tokens — 1.74 t/s

Release/AOCC tree, GPU otherwise idle, `LSX_CPU_MOE` unset (automatic placement;
the resolver holds 667 of 55 296 experts, so the host computes nearly everything).

| row | t/s | TTFT |
|---|---|---|
| `perf` (canonical: experts stream into device slots) | 1.78 | 13 220 ms |
| `r3` (canonical, bit-exact) | 1.75 | 13 457 ms |
| **`cpu-moe`** | **1.74** | 13 764 ms |

**The band (≥ 2.3 t/s) is NOT met; the host placement is 0.98× the canonical
row**, which agrees with N7's SelfCheck-wall result (328.40 s vs 262.40 s) in
sign and not in magnitude — the two protocols weight the routed experts very
differently, and the canonical row is the binding one.

It is a separate row (`mode: "cpu-moe"`); the canonical `perf`/`r3` rows are
untouched. It exists precisely because a missed band still has to be recorded at
the protocol it was predicted at: N7's claim would otherwise rest on a SelfCheck
wall time, which measures a handful of tokens per cycle and is not comparable.

The row carries the `[cpu-moe]` instruments (one line per run, `hit`/`cpu`/`gpu`/
`dropped`/`cpu_gbps`/`barrier_ms`/`wait_ms`/`submit_ms`/`cpu_ms`/`layers`), the
same shape the 708B row carries, so a future attempt has the same evidence to
attribute rather than a bare number.

**Why this model loses where the 708B wins** — the geometry, not the kernel.
Ultra routes top-22 of 512 per layer over 48 MoE layers, so one token selects
1 056 experts of 11.8 MB each, and each is a narrow 2048→5120→2048 MLP at the
latent width. The 708B selects 488 experts of 24.8 MB at 7168→2048→7168: five
times the bytes per unit of host arithmetic. The seam's per-layer fixed cost (one
rendezvous, one publish) is amortised over 8 wide experts there and 22 narrow ones
here, so the host's bandwidth advantage is diluted instead of dominant.
