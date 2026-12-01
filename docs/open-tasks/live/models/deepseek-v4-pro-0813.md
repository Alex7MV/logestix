# DeepSeek-V4-Pro-0813 — open items

### R3. DeepSeek-V4-Pro-0813 — ingestion landed, parity/perf pending (2026-10-26)

The family is registered end to end (convert -> load -> model -> kernels ->
selfcheck -> fsi -> code -> det -> perf), and the frozen passport is
61 layers / 7168 hidden / 384x3072 experts / 129280 vocab with the
`128,128,4,128,4,...` compression grid. Two items remain open:

- **P1 — SelfCheck is green on real weights (2026-10-26).** The 892.7 GB
  source converted cleanly in place (838 GB tree: 27 GB pinned + 811 GB
  experts, `deferred.mtp = 7009`; `incomplete 0`). `test_..._pro_selfcheck`:
  Paris x3 with an identical `final_logits` hash, streaming order exact, and
  both abort contracts green; the real-weight tool round-trip returned
  `get_weather {"city":"Paris"}`. Getting there exposed two non-obvious
  defects: the HC residual exceeds the FP16 range at depth (the source runs
  BF16/FP8), so `hc_pre`/`hc_head` now publish an **FP32** combined vector
  (`d_single_f32`) before the scale-invariant RMSNorm; and `LayerWeights::Free`
  skipped the separately-allocated shared-expert blobs (~4 GiB) on the
  arena-backed path, so a second `Load()` in one process OOM'd — both fixed.
- **P2 — parity goldens are template-derived and the gates now run (2026-10-26).**
  `tools/{fsi,code,det}_capture.py --template-golden/--template-only` frame
  each prompt with Pro's own `encoding/encoding_dsv4.py` (chat mode) and record
  the prompt's authored Expected Template as `expected`; `source` says the TP-4
  FP8 runner cannot execute here, so these are **not** source-parity goldens
  (same status as DeepSeek-V4.1). Verdicts: **FSI 2/3**, **CODE 3/3**,
  **DET 3/3** (3 runs each, deterministic). FSI-02 is RED for a real
  instruction-following reason: the prompt asks for the symbolic form and the
  model inlines the numeric constants
  (`((100000000*1.083541-0.0005)*83.152402-...)`); FSI-01/03 pass. That is an
  open model-behavior defect, not a kernel defect, and it is not "fixed" by
  loosening the golden.
- **P3 — perf is seeded through the harness (2026-10-26).** Running
  `test_perf_baseline "perf baseline: deepseek-v4-pro-0813"` on
  `linux-release-znver4-aocc` (RTX 5090, 2048-token protocol, one process per
  mode) wrote both rows: **perf 0.77 t/s** (TTFT 8987 ms, 114 W avg) and
  **r3 0.79 t/s** (TTFT 9023 ms, 116 W avg), 28.0 GiB resident. The number is
  host-store bound, as expected: every token streams 61 x 6 experts (~13.5 GB)
  from the 811 GB mmap tree; the 5-slot device cache (177 MiB, all the free
  VRAM the 26.7 GiB resident set leaves) contributes almost nothing. A pinned
  arena is not an option (822 GiB vs 750 GB RAM). This is the honest ceiling
  for this card, not a tuneable regression.

Residency note for the next operator: do NOT turn on
`LSX_DEEPSEEK_PRO_PIN=1` on this box. The expert tree is 822 GiB against
750 GB of RAM; the loader caps an opt-in pool at 64 GiB for exactly that
reason, and the default (mmap + `LSX_DEEPSEEK_PRO_MAX_OPEN`, 4096) is the
bounded path.

### D5. Attribution of the ~1 s/token remainder — and why the CPU path CAN help

Design `docs/superpowers/specs/2026-11-30-host-cpu-moe-backend-design.md` §8
item 4 requires an *attribution* of this model's remainder into {copy, host
staging, NVMe, kernels} before an adapter is written; "the CPU path cannot help"
is an acceptable stage-1 answer, but it has to be measured, not assumed.

**Measured**: `nsys profile -t cuda`, Release/AOCC, canonical prompt, 32 tokens.

| term | measured | share of wall | how |
|---|---|---|---|
| H2D expert copy | **54.28 s** | **59.8 %** | `cuda_gpu_mem_time_sum`, split by stream |
| kernels | 3.34 s | 3.7 % | `cuda_gpu_kern_sum` |
| everything else on the host (mmap, NVMe waits, routing, head) | 33.22 s | 36.6 % | wall − the two above |

Wall was 90.84 s / 32 tokens = 2 839 ms/token. **The instrumented run is 2.19×
slower than the uninstrumented baseline** (0.77 t/s = 1 299 ms/token), so these
are RATIOS, not the production number: nsys serialises and adds per-API overhead.
What the ratios say is unambiguous, and it is the one thing that had to be
settled before writing code.

**The copy is the wall, and it is running at NVMe speed, not PCIe speed.**

```
stream=14  H2D  n=81252  54.28 s  503.21 GB   9.3 GB/s   <- the copy lane
stream=13  H2D  n=5016    0.99 s   28.68 GB  28.8 GB/s   <- the compute stream
```

503.21 GB / 32 tokens = **15.73 GB per token** at **9.3 GB/s**. Size buckets say
where it goes: the 40 626 copies larger than 10 MB (447.29 GB, 15.7 GB/token —
the routed experts) run at **8.4 GB/s**, while the 1–10 MB ones reach 38.8 GB/s.
8.4 GB/s is below the Gen5 PCIe ceiling by a factor of seven and below what a
pageable copy achieves (~19 GB/s), so the DMA engine is not the constraint.

**And it is not the drive either** — measured directly on this tree with
`O_DIRECT` (which bypasses the page cache), on DISJOINT file sets per level so a
run cannot be served by the drive's own cache:

| readers | rate |
|---|---|
| 1 thread | 5.30 GB/s |
| 8 threads | 27.36 GB/s |
| 32 threads | 27.64 GB/s |

The drive delivers **27.4 GB/s** when the reads are concurrent, and **5.3 GB/s**
when one stream pulls them in sequence. The copy path measures 8.4 GB/s, which
sits between those two — so what limits it is **serialisation**: each expert's
six copies are separate `cudaMemcpyAsync` calls issued one after another, and
each one's DMA pulls page-cache pages that may first have to come off the disk.
One stream, one read queue, ~5-8 GB/s.

**Consequence for the plan, stated plainly: the CPU path CAN help this model**,
and this measurement is why. The host FFN reads its experts across 80 threads
concurrently — the same pattern that reached 27 GB/s above, and the same pattern
that produced 108 GB/s on the 708B once its expert set was page-cache resident.
The device path is structurally unable to use that concurrency for a tree that
does not fit: it has one copy stream and a 32 GB card, so the 15.7 GB/token must
cross one at a time.

Two structural facts the adapter must respect, both established before writing it:

1. `DeepSeekV4ProModel::Infer` → `RunInferenceModel` performs
   `load_expert_index` (23 489 mmaps) and `free_expert_index` **inside every
   call** (`deepseek_moe_pro_inference_pipeline.cu:304` / `:937`), unlike
   GigaChat and Ultra which keep the store across calls. The placement resolver
   must therefore take the PER-INFER `ExpertDb` as its `void *user`, and the
   hybrid CONTEXT must be created outside the per-token loop — 80 threads and
   pinned handoff buffers per token would swamp everything the split saves.
2. The hash-router layers (0..2, `tid2eid`) produce ids from a token lookup, and
   `route_scores_host` already yields them in the same `h_topk` array the
   softmax layers use. So the hash router needs no special case in the adapter —
   which is only true because the seam refuses an out-of-range id instead of
   indexing it.

Status: attribution DONE; adapter deliberately NOT yet written. The next lever
for this model is removing the 15.7 GB/token copy, and the measured evidence now
says which lever that is.

### D6. The >RAM decision table (design §9, phase 4)

For a tree larger than RAM the design deferred the residency policy to a written
table rather than a blind warm. Filled in with what was measured, one row per tree
that has an artifact on this box:

| model | tree | RAM | fits? | warm (WILLNEED) does | host path verdict |
|---|---|---|---|---|---|
| GigaChat4-708B-A41B | 374 GB (361 experts) | 750 GB | **yes** | whole set resident; `advised 386.9 GB in 518 ms`, `/proc/meminfo` 386 GB `buff/cache` | **WINS**: 3.71 → 6.41 t/s (1.73×) |
| Nemotron-3-Ultra-550B | 292 GB (291 experts) | 750 GB | **yes** | whole set resident | **LOSES**: 1.78 → 1.74 t/s (0.98×) — top-22 narrow latent experts |
| DeepSeek-V4-Pro-0813 | 838 GB (837 experts) | 750 GB | **no** (837 > 750) | cannot pin or fully warm; a warm pass would evict what it just read | **SHOULD WIN, unmeasured**: the device path is serialisation-bound at 8.4 GB/s while the drive does 27.4 GB/s concurrent (D5). Adapter not written. |
| Mistral-Large-4-1T-A52B | — | 750 GB | unknown | — | **NOT MEASURED**: no converted artifact on this box (`/mnt/fast_storage/lsx_artifact/mistralai/` is absent), so there is no tree to warm or time. Stated as absent rather than guessed. |

**The rule the table encodes.** "Fits in RAM" is necessary but not sufficient:
the 708B wins and Ultra loses with both sets resident, so the deciding variable is
bytes of expert per unit of host arithmetic (24.8 MB at 7168 width vs 11.8 MB at
2048 width). "Does not fit" is not disqualifying either — it is where the host
path has its *largest* structural advantage, because the device side cannot
overlap more than one copy stream. What the table therefore says is: warm when the
tree fits (cheap, and it is what makes 108 GB/s reachable), and when it does not
fit, the reason to prefer the host is concurrency, not residency.

**No neutral `WarmExpertTree` was added.** The plan sketched one; the one caller
that needs warming (`gigachat_moe_expert_cache.cpp`, guarded by the hybrid-on
test) already has `WarmGcExpertStore`, which bounds by budget and never pins. A
neutral wrapper with no second caller would be surface nobody reads —
the same rot the index audit condemned. If a second family needs it, the
extraction is mechanical and has a reference implementation.
