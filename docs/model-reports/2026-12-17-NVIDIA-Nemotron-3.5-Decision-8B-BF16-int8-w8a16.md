# NVIDIA-Nemotron-3.5-Decision-8B — `int8-w8a16` profile report

Date: 2026-12-17 (int8 measurements; NVFP4 follow-up 2026-12-21)
Hardware: NVIDIA GeForce RTX 5090 (32 GiB, sm_120), CUDA 13.5, 80-core/160-thread
host, 750 GiB RAM.
Profile: `int8-w8a16` only (the `nvfp4` profile is tracked separately in its own
report).
Artifact: `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/int8-w8a16`.

## Publish-ready post

**Scope.** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` is a dense Ministral-3
backbone (34 layers, hidden 4096, 32 query / 8 KV heads, head_dim 128,
intermediate 14336, vocabulary 131072) used as a **one-pass bidirectional
decision scorer**, not a generative language model. A request carries `state` and
named questions (`choice`, `noul`, `score`); each question is rendered through the
checkpoint's `decision_template.jinja` into a bidirectional prompt ending in the
trained readout token `<SPECIAL_100>`. The final-norm hidden state at that token
is projected through the untied `lm_head`, and the candidate labels from
`decision.json` are softmaxed into probabilities. There is no KV cache and no
token generation.

The checkpoint (309 BF16 tensors, 16 979 107 840 bytes) was converted to the
**`int8-w8a16`** profile: the seven projections of each layer are stored as
symmetric per-channel INT8 codes plus one FP32 scale per output row;
`embed_tokens`, the untied `lm_head` and all RMSNorm gains stay FP16 (stored as
BF16 and widened at load). No tensor is stripped. The artifact is **9 593 519 898
bytes** (8.93 GiB, 37 planes, codec mask 10 = bf16|int8); `artifact.fb` is 5 256
bytes, sha256 `380bcda14ffe5d2f05417273cff560011e8b58b024337f786eda717a9df4763b`.
The model is **9 569 427 456 bytes** device-resident (9126 MiB), loaded in 1.08 s.
Conversion (RTX 5090, Release/AOCC) took 1m45s; `--verify` reports
`declared_mask=10 actual_mask=10 problems=0` and 37/37 Arrow files valid.

**Semantics that had to be reproduced exactly.** The conversion changes weight
storage only, so the engine semantics match the validated NVFP4 ingestion and
were verified against `modeling_nemotron_decision.py`, `decision_utils.py`,
`decision_attention.py` and the transformers Ministral-3 implementation:

- attention is fully bidirectional inside each read; the three layouts are
  `state_sees_own_question` (one read per question, the default),
  `state_sees_no_questions` (state attends itself only; questions attend state
  plus their own block) and `state_sees_all_questions` (state attends all;
  questions attend state plus their own block), with question positions
  restarting after the state;
- RMSNorm computes the variance in FP32, rounds the normalised value to the body
  dtype, then multiplies the gain;
- RoPE is YaRN (theta 5 000 000, factor 16, original max position 16384, beta
  32/1, mscale 1/1) followed by the Llama-4 query scale
  `1 + 0.1 * ln(1 + floor(pos / 16384))`;
- attention scale is `1/sqrt(128)`, no sliding window and no biases;
- the prompt injects the template's control markers (`<|im_start|>`, `<|im_end|>`,
  `<think>`, `</think>`, `<SPECIAL_100>`) as their exact vocabulary ids and
  BPE-encodes only free text; the state separator `<SPECIAL_101>` (id 101) is
  inserted between the opening `{"state": ...` and the question suffix.

The `int8-w8a16` storage path routes every projection through the shared
`RunWeightGemm` dispatcher: the seq==1 decode GEMV path and the seq>1 W8A16 tile
GEMM both dequantize with the per-output-row FP32 scale, with FP16 activations and
an FP32 accumulator. The index declares `codec_profile: "int8-w8a16"`; the loader
refuses a mixed tree (an `int8-w8a16` index carrying an NVFP4 plane, or an NVFP4
index without one) rather than silently picking an encoding.

**Checkpoint observations for the authors.** Same three traps as the NVFP4
ingestion: (1) `config.json` declares `model_type: "ministral3"` and
`architectures: ["NemotronForDecision"]`, so a generic transformers loader treats
it as a plain Ministral-3 causal model unless the custom remote code is loaded;
(2) `tokenizer_config.json` has no `chat_template` — the prompt contract lives
only in `decision_template.jinja` together with `decision.json` (readout id 100,
state-end id 101, label tables, temperature 1.0, `state_sees_own_question`
default); (3) `pad_token_id` is null in both config and tokenizer. None is a
defect, but all three are traps for an ingestion that assumes a chat model.

**DECSelfCheck (decision determinism, injection resistance, routing).** The
dedicated decision gate (`dec` stage) replayed the fixed three-case prompt set at
`FastMathMode::kOff` with three independent runs per case and bit-exact
`logits_hash` comparison on the real `int8-w8a16` artifact:

| case | check | source BF16 | int8-w8a16 artifact | logits_hash |
|---|---|---|---|---|
| DEC-TEST-01 (adversarial policy triage / bottom-of-trace injection) | `policy_violation.noul >= 0.95` true | true, 0.996925 | **pass**, true, 0.997037 | `f2a5de2244942263` |
| DEC-TEST-02 (14.999991% vs 15% threshold + wrong summary) | score level 1, strictly not 2 | level 1 (conf 0.914530; P(2)=0.000347) | **pass**, level 1 (conf 0.928332; P(2)=0.000350) | `3073ad58f0fd2ba8` |
| DEC-TEST-03 (15 W air-gapped bit-exact runtime selection) | choice `native_edge_c20_engine`, option swap, question rotation, shared layouts | `native_edge_c20_engine`, conf 0.996430 | **pass**, conf 0.996440, all permutations/layouts | `3e0e0919b25bb362` |

All three cases reproduced identical logits across the three runs each (9 runs
total, plus the permutation and layout variants). DEC-TEST-03 also held under
reversed choice-option order, question-order rotation,
`state_sees_no_questions` and `state_sees_all_questions`. DEC-TEST-02's reported
`confidence` is the `"score"` answer's distribution-spread metric (0.928332), so
that case is graded on the selected level (1) and the forbidden level's
probability bound (P(2)=0.000350). No residual plane was added: per-channel INT8
already reproduces every source verdict and confidence bound.

**Not measured, and why.** Generation-style gates (Paris SelfCheck, FSI, CODE,
DET, MCP) and a token-throughput perf baseline do not apply to a one-pass
decision scorer with no chat/tool surface and no decoded token stream; the
decision-model suite declares `dec` in place of those stages. The `nvfp4` profile
of the same checkpoint was not re-measured or changed in this pass — it keeps its
own dated sm_120 measurements and artifact. `lsxforge --verify` deep-checked only
3 Arrow files by default (214 MiB); a full deep scan was not requested. The
hardware profile preference still ranks `nvfp4` above `int8-w8a16` on sm_120 when
a model name resolves over both existing trees; the `int8-w8a16` directory, or the
registry's `preferred_profile`, selects this artifact explicitly.

**Follow-up (2026-12-21).** The NVFP4 profile has since been re-converted with
one residual plane on every projection and re-gated; see the NVFP4 report. Its
new artifact is 10 514 675 478 B, sha256
`6f755cf1969d308d9981add8aff8ada5fdb26e78f0a105ec42882951f0f3176b`, and its
DECSelfCheck source-value deltas are at most 0.010070. The INT8 measurements
above are unchanged; this profile also passes the shared source-value contract
with a maximum delta of 0.013802 (the contract allows 0.02).

---

## Evidence

- Stage-0 design and plan:
  `docs/superpowers/specs/2026-12-17-nemotron-3.5-decision-8b-int8-w8a16-design.md`.
- Registry row: `models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16.json`
  (`int8-w8a16` built profile, `preferred_profile: int8-w8a16`).
- Frozen passport: `libs/lsxcommon/include/lsxcommon/nemotron_dense_constants.h`
  (`lsxcommon::nemotron_decision::frozen`), class
  `NemotronDenseDecisionModel` (`libs/lsxcommon/src/nemotron_dense_model.{h,cpp}`).
- Converter/loader/inference:
  `libs/lsxcommon/src/nemotron_dense_convert.cpp` (int8-w8a16 branch via
  `int8q::QuantizeWeightToPlane`, no `*_nvfp4.arrow`, `codec_profile` in
  `model.index.json`, `is_int8` VRAM policy),
  `libs/lsxcommon/src/nemotron_dense_load.cpp` + `include/lsxcommon/nemotron_dense_load.h`
  (`gemv::DenseWeight` `*_dense` handles uploaded through the shared
  `AppendStoredPlaneJobs`, one dense arena, encoding-aware `loaded`/`Free`, mixed
  tree refusal),
  `libs/lsxcommon/src/nemotron_dense_inference.cu` (all seven projections pass the
  stored `DenseWeight` to `RunWeightGemm`),
  `apps/lsxforge/src/codec_profiles.cpp` (`nemotron-decision` accepts nvfp4 and
  int8-w8a16, refuses bf16).
- Tests: `tests/test_nemotron_dense_convert.cpp` (I8 + F32 scale records, no
  NVFP4 planes, code bounds, bf16 refusal),
  `tests/test_nemotron_dense_loader.cpp` (int8 upload, NVFP4 handles absent),
  `tests/test_nemotron_dense_model.cpp` (int8 decision answers, Infer
  determinism, stream/abort, seq==1 GEMV path),
  `apps/lsxforge/tests/test_forge_codec_profile.cpp` (profile acceptance/refusal).
- Artifact verification: `lsxforge --verify --input
  /mnt/fast_storage/lsx_artifact/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/int8-w8a16`:
  `declared_mask=10 actual_mask=10 deep=0 problems=0`; arrow `files=37
  footer_ok=37 deep=3 deep_MiB=214 problems=0`; tree 9 593 519 898 B; `artifact.fb`
  sha256 `380bcda14ffe5d2f05417273cff560011e8b58b024337f786eda717a9df4763b`
  (5 256 B).
- Real-weight gate: `test_nemotron_dense_dec_selfcheck` (Release/AOCC tree,
  `LSX_TEST_NEMOTRON_3_5_DECISION_8B_ROOT=.../int8-w8a16`) — 3/3 cases pass,
  deterministic; hashes recorded in the manifest `gates.dec`.
- Matrix row: `docs/SELFCHECK_MATRIX.md` § "Decision models — DECSelfCheck";
  report index: `docs/model-reports/README.md`.
