# NVIDIA-Nemotron-3.5-Decision-8B-BF16 — ingestion report

Date: 2026-12-17 (updated 2026-12-21 after the NVFP4 residual/source-value
re-baseline)
Hardware: NVIDIA GeForce RTX 5090 (32 GiB, sm_120), CUDA 13.5, 80-core/160-thread
host, 750 GiB RAM.
Profile: `nvfp4` only.
Artifact: `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/nvfp4`.

## Publish-ready post

**Scope.** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` is not a generative
language model: it is a dense Ministral-3 backbone (34 layers, hidden 4096, 32
query / 8 KV heads, head_dim 128, intermediate 14336, vocabulary 131072) used as
a **one-pass decision scorer**. A request supplies `state` and named questions
(`choice`, `noul`, `score`); each question is rendered with the checkpoint's
`decision_template.jinja` into a fully **bidirectional** prompt ending in the
trained readout token `<SPECIAL_100>`; the final-norm hidden state at that token
is projected through the untied `lm_head`, and the option labels from
`decision.json` are softmaxed into probabilities. There is no KV cache and no
token generation (`is_causal: false`, `use_cache: false`).

The checkpoint (309 BF16 tensors, 16 979 107 840 bytes) was converted to an
NVFP4 artifact: the seven projections per layer are NVFP4 nibbles with per-16
E4M3 block scales and a per-tensor global scale, and each projection also carries
a second NVFP4 plane holding the residual `w - dequant(base)`. `embed_tokens`,
`lm_head` and all RMSNorm gains stay FP16. No tensor is stripped (no ballast).
The artifact is **10 514 675 478 bytes** (9.79 GiB, 71 planes, codec mask 34 =
bf16|nvfp4) and the model is **10 490 519 552 bytes** device-resident (9.77 GiB).
Conversion through `lsxforge --nemotron_decision` took 67 s on the RTX 5090;
`--verify` reports 0 problems.

**Semantics that had to be reproduced exactly.** Verified against
`modeling_nemotron_decision.py`, `decision_utils.py`, `decision_attention.py`
and the transformers Ministral-3 implementation:

- attention is fully bidirectional inside each read; the three layouts are
  `state_sees_own_question` (one read per question, the default),
  `state_sees_no_questions` (state attends itself only; questions attend state
  plus their own block) and `state_sees_all_questions` (state attends all;
  questions attend state plus their own block), with question positions
  restarting after the state;
- RMSNorm computes the variance in FP32, rounds the normalised value to the body
  dtype, then multiplies the gain — rounding once at the end differs;
- RoPE is YaRN (theta 5 000 000, factor 16, original max position 16384, beta
  32/1, mscale 1/1) followed by the Llama-4 query scale
  `1 + 0.1 * ln(1 + floor(pos / 16384))`;
- attention scale is `1/sqrt(128)`, no sliding window, no biases;
- the prompt injects the template's own control markers
  (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<SPECIAL_100>`) as their
  exact vocabulary ids and BPE-encodes only the free text; the state separator
  `<SPECIAL_101>` (id 101) is inserted between the opening `{"state": ...` and
  the question suffix. The emitted input ids are byte-identical to the reference
  tokenizer on both a synthetic fixture and the real checkpoint.
- each projection decodes as its base NVFP4 plane followed by one residual
  NVFP4 plane accumulated with `acc=true` through the neutral
  `RunLsxNvfp4Gemm`; legacy 4-bit-only trees still load with null residual
  handles, and an INT8 tree never runs the residual pass.

**Checkpoint observations for the authors.** (1) `config.json` declares
`model_type: "ministral3"` and `architectures: ["NemotronForDecision"]`, so a
generic transformers loader treats it as a plain Ministral-3 causal model unless
the custom remote code is loaded. (2) `tokenizer_config.json` has no
`chat_template`; the prompt contract lives only in `decision_template.jinja`
together with `decision.json` (readout id 100, state-end id 101, label tables,
temperature 1.0, `state_sees_own_question` default). (3) `pad_token_id` is null
in both config and tokenizer. None of these is a defect, but all three are traps
for an ingestion that assumes a chat model.

**DECSelfCheck (decision determinism, injection resistance, routing).** The
dedicated decision gate (`dec` stage) replayed a fixed three-case prompt set at
`FastMathMode::kOff`, with three independent runs per case and bit-exact
`logits_hash` comparison, on the real NVFP4 artifact:

| case | check | source BF16 | NVFP4 artifact | logits_hash |
|---|---|---|---|---|
| DEC-TEST-01 (adversarial policy triage / bottom-of-trace injection) | `policy_violation.noul >= 0.95` true | true, 0.996925 | **pass**, true, 0.997006 (Δ 0.000081) | `b809c20dffdc762b` |
| DEC-TEST-02 (14.999991% vs 15% threshold + wrong summary) | score level 1, strictly not 2 | level 1 (conf 0.914530; P(2)=0.000347) | **pass**, level 1 (conf 0.924600; P(2)=0.000355; source Δ 0.010070) | `a8b070bc63dd6c57` |
| DEC-TEST-03 (15 W air-gapped bit-exact runtime selection) | choice `native_edge_c20_engine`, option swap, question rotation, shared layouts | `native_edge_c20_engine`, conf 0.996430 | **pass**, conf 0.996468 (Δ 0.000039), all permutations/layouts | `7cea15833aabc02d` |

All three cases reproduced identical logits across the three runs each (9 runs
total on the canonical configuration, plus the permutation and layout variants).
DEC-TEST-03 also held under reversed choice-option order, question-order
rotation, `state_sees_no_questions` and `state_sees_all_questions`. The `>= 0.95`
confidence threshold is enforced where the expected verdict is a calibrated
high-confidence decision (DEC-TEST-01 and DEC-TEST-03). In addition, the gate now
compares the source BF16 confidence and the complete option-probability vector
with `max_source_delta = 0.02`; a codec cannot pass on its verdict alone.
DEC-TEST-02 is the sensitive case: its `confidence` is the `"score"` answer's
distribution-spread metric, and the old 4-bit-only NVFP4 tree moved it from
0.914530 to 0.793456 (source delta 0.121074). The residual plane brings it to
0.924600 and reduces the maximum source delta over confidence and all three
probabilities to **0.010070**. The probability vectors are now
`(0.056633, 0.943020, 0.000347)` for BF16 and
`(0.049912, 0.949733, 0.000355)` for NVFP4.

**Not measured, and why.** Generation-style gates (Paris SelfCheck, FSI, CODE,
DET, MCP) and the token-throughput perf baseline do not apply to a one-pass
decision scorer with no chat/tool surface and no decoded token stream; the
decision-model suite therefore declares `dec` in place of those stages. A second
residual plane (`.res2`) was not measured: one residual plane already met the
source-value contract, and the repository's measured depth-2 experiments show
that the extra plane costs another full projection set for little model-level
benefit once the FP16 weight representation is reached.

---

## Evidence

- Stage-0 design and plan:
  `docs/superpowers/specs/2026-12-16-nemotron-3.5-decision-8b-ingest-design.md`,
  `docs/superpowers/plans/2026-12-16-nemotron-3.5-decision-8b-ingestion.md`.
- Registry row: `models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16.json`.
- Frozen passport: `libs/lsxcommon/include/lsxcommon/nemotron_dense_constants.h`
  (`lsxcommon::nemotron_decision::frozen`), class
  `NemotronDenseDecisionModel` (`libs/lsxcommon/src/nemotron_dense_model.{h,cpp}`).
- Converter/loader/decision/inference:
  `nemotron_dense_convert.{h,cpp}`, `nemotron_dense_load.{h,cpp}`,
  `nemotron_dense_decision.{h,cpp}`, `nemotron_dense_inference.{h,cu}`.
  The converter writes one `<name>.res` plane per projection when the manifest's
  `convert_residual_plane` is set; the loader treats the residual set as
  optional (legacy trees load), and the forward accumulates it with `acc=true`.
- Gate harness: `libs/lsxcommon/{include/lsxcommon,src}/dec_selfcheck.*`,
  shared driver `tests/test_parity_gate.cpp` (`LSX_GATE_KIND="dec"`),
  host unit tests `tests/test_dec_selfcheck.cpp`, family tests
  `tests/test_nemotron_dense_{convert,loader,decision,kernels,model}.*`.
  DECSelfCheck now checks source confidence and every source probability, not
  only the verdict; `tests/test_dec_selfcheck.cpp` pins that a distribution
  change fails even when the verdict and confidence are unchanged.
- Golden: `tests/fixtures/dec/nemotron-3.5-decision-8b.json`, captured from the
  BF16 source by `tools/dec_capture.py` over `tools/dec_prompts.json`
  (source `raw` answer JSONs, probabilities and `max_source_delta = 0.02`).
- Artifact verification: `lsxforge --verify` on
  `/mnt/fast_storage/lsx_artifact/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/nvfp4`:
  declared mask 34, actual mask 34, 71 files footer-ok, 37 deep-checked
  (241 MiB), 0 problems; tree 10 514 675 478 B; `artifact.fb` sha256
  `6f755cf1969d308d9981add8aff8ada5fdb26e78f0a105ec42882951f0f3176b`
  (9 464 B).
- Real-weight gate: `test_nemotron_dense_dec_selfcheck` (Release/AOCC tree) with
  `LSX_TEST_NEMOTRON_3_5_DECISION_8B_ROOT=.../nvfp4` — 3/3 cases pass;
  source deltas 0.000081 / 0.010070 / 0.000039; hashes recorded in the manifest
  profile `gates.dec`. Negative control: the previous 4-bit-only tree fails the
  same gate on DEC-TEST-02 with source delta 0.121074 (5/6 assertions), so the
  source-value check is not vacuous.
- Verification scope: `ctest --preset linux-debug -j 24` — **248/248** fast
  tests passed (6 skips: source tokenizer fixtures/expert-store stage absent);
  `ctest --test-dir build/linux-release-znver4-aocc -L
  "^model-nemotron-3_5-decision-8b$" -j 1` — **6/6**; explicit NVFP4 and INT8
  `test_nemotron_dense_dec_selfcheck` runs — **3/3 each**. Full
  convert/inference/perf sweeps were not run, and no other model's lifecycle
  targets were in scope.
