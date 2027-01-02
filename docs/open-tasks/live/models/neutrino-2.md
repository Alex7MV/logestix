# Neutrino-2 ingestion — stage 0 triage, plan and trail

**Status: COMPLETE (2027-01-02).** Branch `feat/neutrino-2-int8-w8a16`;
design `docs/superpowers/specs/2027-01-02-neutrino-2-rtx3090-int8-design.md`;
report `docs/model-reports/2027-01-02-Neutrino-2-RTX3090-int8-w8a16.md`.

## Stage 0 triage

Source checkpoint: `~/lsx_store/models/FermionResearch/Neutrino-2` (moved from
`~/lsx_model/FermionResearch/Neutrino-2` after an operator download typo).
Fermion Research's QAD release built on `thinkingmachines/Inkling-2-Mini`: the
mac container's plaintext JSON header carries the identical `inkling2_loop`
config, and the tokenizer is byte-identical to Inkling-2-Mini's.

- **Format**: custom FERM v5.1 (`FERMV510` server / `FV51MAC1` mac). Not
  safetensors; decoded offline by `tools/neutrino_ferm_extract.py` into a
  canonical BF16 safetensors tree in the vault (schema identical to the Inkling
  source: `model.llm.*`, fused row-interleaved `w13_weight`, `w2_weight`).
- **Geometry**: identical to Inkling-2-Mini (hidden 2304, 24 layers, loop
  `[6,18)` ×3, 128 experts top-8, intermediate 1152, full layers {5,11,17,23},
  vocab 201024 / unpadded 200058).
- **Tokenizer**: byte-identical `tokenizer.json` to Inkling-2-Mini (tiktoken
  kind 2); tiktoken/tokenizer_config copied from the base source.
- **Template**: Neutrino-2's own `chat_template.jinja` — default identity
  `You are Neutrino-2, a model by Fermion Research.`, developer role, default
  thinking effort `0.45`, `<|message_*|>` markers + `tool_declare` /
  `content_invoke_tool_json` tool wire.
- **Ballast**: none beyond the source (no vision tower in the BF16 tree, MTP
  draft head not present/applied).

## Trail

- 2027-01-02: checkpoint container reverse-engineered: FERM v5.1 dense attention
  (LUT4/LUT5 + per-128 fp16 scale + signs + 9×9 orthogonal block mix + WHT),
  routed-expert hyb codec (context LUT 16-bit windows over w-bit fields,
  LUT scale 1/36, per-row fp16 alpha, same rotation), embed/head tier codecs;
  validated against source teacher weights (dense cos 0.993, experts cos ~0.78
  consistent with ~1-bit expert compression).
- 2027-01-02: decoded canonical BF16 source written to the vault (24 layer
  shards + global shard), converted with
  `lsxforge --neutrino --codec-profile int8-w8a16`.
- 2027-01-02: lifecycle gates measured on the RTX 3090; see manifest row,
  `docs/SELFCHECK_MATRIX.md` and the report.

## Measured lifecycle results (2027-01-02, RTX 3090 sm_86 / CUDA 13.5)

- Source extraction: `tools/neutrino_ferm_extract.py` → canonical BF16 tree
  (global + 24 layer shards) in `~/lsx_store/models/FermionResearch/Neutrino-2`.
- Convert: `lsxforge --neutrino --codec-profile int8-w8a16`, 3 m 34.17 s wall,
  peak RSS 4,564,984 KiB, exit 0. Artifact
  `~/lsx_store/artifacts/FermionResearch/Neutrino-2/int8-w8a16`:
  27,134,265,440 B, 3099 planes, `artifact.fb` sha256
  `fa35a7671d02dc8b90942af2334aad4c0eee9df5708657343bb007118824ae00`.
  `lsxforge --verify`: declared_mask=11 actual_mask=11 problems=0; arrow
  verify: files=3099 footer_ok=3099 deep=34 deep_MiB=254 problems=0.
- Synthetic suites: Neutrino constants (10), tool framing (5), model (2),
  BF16-expert converter (1 case / 12,579 assertions); shared Inkling
  convert/loader/constants/tool framing/pipeline/kernels green.
- Real-weight gates: SelfCheck Paris ×3 bit-exact `87cdebf55ff7ab3e`
  (128-token framed window; streaming cancel pass); CODE 3/3, DET 3/3
  deterministic, MCP 3/3 exact, TOOL 3/3 deterministic; **FSI 2/3** —
  FSI-TEST-02 emitted
  `Balance_Alpha=100000000*Rate_A*(1-Slip_A)*Rate_B*(1-Slip_B)*Rate_C*(1-Slip_C)`
  instead of the template literal expected by the source-confirmed golden
  (official Fermion GPU runtime answers the literal template) — measured
  precision debt, golden unchanged.
- Golden provenance: FSI/CODE/DET framed ids from the checkpoint tokenizer +
  Neutrino template, expected answers confirmed by the official Fermion GPU
  runtime (`tools/neutrino_source_capture.py`) on the source weights; MCP/TOOL
  tokenizer-only protocol/contract captures.
- Perf (harness-seeded through `test_perf_baseline_neutrino_2`, 2048 tokens):
  `perf` 30.47 t/s (TTFT 3517.64 ms, 237.26/261.83 W), `r3` 30.72 t/s
  (TTFT 3246.23 ms, 242.00/262.74 W), 2,100 expert cache slots.
- Report: `docs/model-reports/2027-01-02-Neutrino-2-RTX3090-int8-w8a16.md`.
