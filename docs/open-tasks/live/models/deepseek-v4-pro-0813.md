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
8.4 GB/s is *below* the Gen5 PCIe ceiling by a factor of seven and below what a
pageable copy achieves (~19 GB/s), so the DMA engine is not the constraint — the
SOURCE is. This tree is **837.4 GiB against 750 GB of RAM**, so most expert pages
are not in the page cache and each copy waits on an NVMe read.

**Consequence for the plan, stated plainly: the CPU path CAN help this model**,
which is the opposite of what the plan allowed for. The host would read the same
un-cached pages, but it would compute in place instead of (a) waiting for the DMA
of 15.7 GB, and (b) paying the copy again. Even at this tree's NVMe-bound ~1 GB/s
sequential read, the host needs to move 15.7 GB/token only ONCE, and the 708B's
measured 108 GB/s shows what the kernel does with a page-cache hit.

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
