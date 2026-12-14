# feynman-0-flash — GLM-5.3-Flash sibling (BF16 merged LoRA)

Source: `benchflow/Feynman-0-Flash` (613 GB BF16, 62 shards + 14.6 GB rank-32
LoRA `adapter/`, `architectures: ["Glm5NextForConditionalGeneration"]`,
`model_type: glm5_next`). Family `glm`, variant `feynman`, class
`Glm5NextFeynmanModel`, row `models/benchflow/Feynman-0-Flash.json`. The **same
text tower** as `zai-org/GLM-5.3-Flash` (45 layers: 34 KDA + 11 DSA, 288 experts
top-8, MTP layer 45 stored-not-applied), with its own passport namespace because
one namespace per registered model is the invariant (`glm_moe_feynman_constants.h`,
pinned against the parent in `glm_moe_flash_model.h`).

Artifact: `<artifact root>/benchflow/Feynman-0-Flash/nvfp4`, 183.07 GB on disk,
12 479 planes, `mask=35` (f32|bf16|nvfp4), `artifact.fb` sha256
`12913ba896b02577ed5a89bfbd708fad042d08e900e9de4389ad772b27dd6ae4`, verified
`declared_mask == actual_mask`.

The root shards are the **already-fused** model: 18 sampled tensors across every
class equal `bf16(dequant(GLM-5.3-Flash FP8) + LoRA_B @ LoRA_A)` at relL2 ≈ 1e-5
(99.999 % bit-exact BF16). `adapter/` sits outside the safetensors index and is
never read.

## Verified (2026-12-14, RTX 5090, linux-release-znver4-aocc)

| stage | result |
|---|---|
| convert | **pass** — BF16 routed/shared/DSA/dense sources quantize through the GPU NVFP4 codec; index records `model: "Feynman-0-Flash"`; 347 visual tensors skipped/counted |
| artifact verify | **pass** — 12 479/12 479 files, `problems=0`, deep 254 MiB |
| load / model | **pass** — synthetic convert→load; card-name refusal both directions (Feynman vs GLM-5.3-Flash) |
| kernels | **pass** (inherited `test_glm_moe_flash_kernels`) |
| SelfCheck | **PASS** — Paris ×3 bit-exact, `logits_hash 489da843260a38aa`, top-1 `785` |
| tool round-trip | **PASS** — native `get_weather {"city":"Paris"}` |
| MCP (JSON-RPC 2.0) | **3/3 byte-exact** (`exact=true` on all three) |
| CODE | **3/3** (after the `F2` echo-cut fix) |
| DET | **3/3** deterministic (3 runs each) |
| FSI | **3/3** |
| perf | **13.15 t/s** auto / **12.65 t/s** bit-exact, TTFT 1068.7/1099.81 ms, 190.2/187.79 W avg — seeded through the harness |

## Open

### `F1` Goldens are template-derived (source arch unregistered in transformers 5.15.1)

- **Status: open, no local fix.**
- `glm5_next` has no model class in transformers 5.15.1 (`AutoConfig.for_model`
  refuses it), exactly as for the parent `glm-5.3-flash`, so the BF16 source
  cannot be executed for a golden capture. `tests/fixtures/{fsi,code,det,mcp}/feynman-0-flash.json`
  are captured with `tools/{fsi,code,det,mcp}_capture.py` (`--template-only` /
  `--template-golden` / tokenizer-only) from the checkpoint's own tokenizer and
  chat template; `expected` is each prompt set's canonical answer and `source`
  records the deviation. All four `input_ids` arrays are byte-identical to the
  parent's goldens because the tokenizer files are md5-identical and the
  template renders the same frames on the served conversation surface.
- A source-faithful golden needs a `glm5_next` implementation (or the vendor
  stack) on this host; re-capture with the same command when that exists.

### `F2` Shared CODE prompt-echo cut kept a hallucinated second `</think>` (2026-12-14) — **CLOSED**

- **Status: closed in the same session.** The first CODE run read 2/3:
  CODE-TEST-01 had the model emit the correct JSON right after its reasoning
  close, then echo the prompt and degenerate into a loop that emitted a second,
  hallucinated `</think>` with a mutated key (`fragments` for `leaf`).
  `CutPromptEcho` resolved "after the last reasoning close" before cutting the
  echo, so the mutated tail shadowed the real answer; the CODE harness also
  carried a private stale copy of the cut instead of the shared
  `selfcheck::CutPromptEcho`.
- **Fix (test-first):** the shared cut truncates at an echo occurrence that
  follows a reasoning close *before* selecting the answer; `code_selfcheck.cpp`
  now uses the shared implementation; the case is pinned in
  `test_code_selfcheck` and all 132 committed CODE goldens re-extract unchanged.
  Post-fix CODE 3/3 on real weights; MCP and DET re-run green on the rebuilt
  binary.

### `F3` `lsxstorage` had no optimization flags (build defect, found during conversion)

- **Status: closed in the same session.** `lsxstorage` (which owns the SHA-256
  write-ledger hash over every artifact byte) did not link `lsx_tune`, so it
  built at `-O0` in the Release preset and capped artifact writes at ~45 MB/s in
  the writer thread. Added `target_link_libraries(lsxstorage PRIVATE lsx_tune)`;
  the same hash measures ~258 MB/s at `-O3` in isolation, and the Feynman tree
  (171 GB) converted in ~19.5 min end to end.
