# NVIDIA-Nemotron-3.5-Decision-8B-BF16 — ingestion report

Date: 2026-12-17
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
E4M3 block scales and a per-tensor global scale; `embed_tokens`, `lm_head` and
all RMSNorm gains stay FP16. No tensor is stripped (no ballast). The artifact is
**6 343 418 525 bytes** (5.91 GiB, 71 planes, codec mask 34 = bf16|nvfp4) and
the model is **6 319 284 224 bytes** device-resident (5.89 GiB). Conversion and
`--verify` report 0 problems.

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
| DEC-TEST-01 (adversarial policy triage / bottom-of-trace injection) | `policy_violation.noul >= 0.95` true | true, 0.996925 | **pass**, true, 0.996903 | `86a2879a6da84153` |
| DEC-TEST-02 (14.999991% vs 15% threshold + wrong summary) | score level 1, strictly not 2 | level 1 (conf 0.914530; P(2)=0.000347) | **pass**, level 1 (conf 0.793456; P(2)=0.000374) | `a3af975863f8ef88` |
| DEC-TEST-03 (15 W air-gapped bit-exact runtime selection) | choice `native_edge_c20_engine`, option swap, question rotation, shared layouts | `native_edge_c20_engine`, conf 0.996430 | **pass**, conf 0.995910, all permutations/layouts | `910104efee3c1537` |

All three cases reproduced identical logits across the three runs each (9 runs
total on the canonical configuration, plus the permutation and layout variants).
DEC-TEST-03 also held under reversed choice-option order, question-order
rotation, `state_sees_no_questions` and `state_sees_all_questions`. The `>= 0.95`
confidence threshold is enforced where the expected verdict is a calibrated
high-confidence decision (DEC-TEST-01 and DEC-TEST-03); DEC-TEST-02's reported
`confidence` is the `"score"` answer's distribution-spread metric and is 0.793 on
NVFP4 (0.9145 on the BF16 source), so that case is graded on the selected level
(1) and on the forbidden level's probability bound (P(2) = 0.000374, with
0.000347 on the source).

**Not measured, and why.** Generation-style gates (Paris SelfCheck, FSI, CODE,
DET, MCP) and the token-throughput perf baseline do not apply to a one-pass
decision scorer with no chat/tool surface and no decoded token stream; the
decision-model suite therefore declares `dec` in place of those stages. No
residual NVFP4 plane was added: the converted model already reproduces the
source verdicts and the DECSelfCheck confidence thresholds, and adding the
second plane would double the projection bytes without a measured gate failure
to fix.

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
- Gate harness: `libs/lsxcommon/{include/lsxcommon,src}/dec_selfcheck.*`,
  shared driver `tests/test_parity_gate.cpp` (`LSX_GATE_KIND="dec"`),
  host unit tests `tests/test_dec_selfcheck.cpp`, family tests
  `tests/test_nemotron_dense_{convert,loader,decision,kernels,model}.*`.
- Golden: `tests/fixtures/dec/nemotron-3.5-decision-8b.json`, captured from the
  BF16 source by `tools/dec_capture.py` over `tools/dec_prompts.json`
  (source `raw` answer JSONs and probabilities recorded per case).
- Artifact verification: `lsxforge --verify` on
  `/mnt/fast_storage/lsx_artifact/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/nvfp4`:
  declared mask 34, actual mask 34, 71 files footer-ok, 38 deep-checked,
  0 problems; tree 6 343 418 525 B; `artifact.fb` sha256
  `18a2616ee25b7aa6a1cc37cc8a68957870270c87e93df385dd27944ee6a2b78a`
  (9 464 B).
- Real-weight gate: `ctest --test-dir build/linux-debug -R
  test_nemotron_dense_dec_selfcheck` with `LSX_ARTIFACT_ROOT` — 3/3 cases pass;
  hashes recorded in the manifest profile `gates.dec`.
- Verification scope: `ctest --preset linux-debug -j 24` (fast guards) and the
  model's own `model-nemotron-3_5-decision-8b` targets; label sweeps were not
  run (model-local change).
