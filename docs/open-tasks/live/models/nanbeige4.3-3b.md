# Nanbeige4.3-3B ingestion — stage 0 triage, plan and trail

**Status: COMPLETE (2027-01-02).** All lifecycle stages are green on the real
converted tree; the report is
`docs/model-reports/2027-01-02-Nanbeige4.3-3B-RTX3090-int8-w8a16.md`, the
matrix row is in `docs/SELFCHECK_MATRIX.md`, and the branch is
`feat/nanbeige4.3-3b-int8-w8a16`. Design:
`docs/superpowers/specs/2027-01-02-nanbeige4.3-3b-rtx3090-int8-design.md`;
plan: `docs/superpowers/plans/2027-01-02-nanbeige4.3-3b-rtx3090-int8.md`.

Source checkpoint: `~/lsx_store/models/Nanbeige/Nanbeige4.3-3B`
(`Nanbeige/Nanbeige4.3-3B`, two BF16 shards, 8.34 GB, 201 tensors).
Artifact: `~/lsx_store/artifacts/Nanbeige/Nanbeige4.3-3B/int8-w8a16`
(5,220,598,601 bytes, 25 planes, `artifact.fb` sha256
`2bfee0babe788ac95e50f9a51ac06bb6ce13608a9e79ea905c0dcf972f112348`).

## Stage 0

- **Classification:** new family `nanbeige`, dense looped decoder
  (`NanbeigeForCausalLM`, `model_type: nanbeige`). Own passport, converter,
  loader, loop pipeline, model class and ChatML/XML tool codec.
- **Geometry:** hidden 3072, 22 physical layers × 2 loops (`num_loops=2`,
  `skip_loop_final_norm=false`), 48 heads / 8 KV heads / head_dim 128
  (rectangular 6144 Q rows vs 3072 hidden), intermediate 10752, vocab 166144,
  theta 1.2e8, eps 1e-5, untied embed/lm_head, bos 166100 / eos 166101 /
  pad 0. 44 KV slots (22 × 2).
- **Tokenizer:** SentencePiece BPE (`tokenizer.model`, 166100 pieces, byte
  fallback) + added tokens 166100–166106 from `tokenizer_config.json`
  (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>` special; `<think>`,
  `</think>`, `<tool_call>`, `</tool_call>` non-special).
- **Chat/tool template:** ChatML with Chinese default system/tool prompts;
  XML tool calls (shared Qwen XML parser); closed thinking
  (`enable_thinking=false`) for served and gated frames.
- **Ballast:** none.
- **Feasibility:** source 8.34 GB BF16; int8 artifact 4.86 GiB; 5.19 GB
  resident on the RTX 3090; KV at 2048 tokens ≈0.37 GiB — fits 24 GiB with
  headroom.

## Trail

- TDD suites written first (red), then implemented: convert/load/model/kernels/
  tool-framing/constants. All green on RTX 3090.
- Real conversion: 26.1 s, peak RSS 6.95 GiB, `--verify` clean (mask 10,
  25/25 Arrow footers).
- Golden capture: FSI/CODE/DET from the source via CPU BF16 transformers 4.51.1
  (tokenizer/frame ids verified byte-identical to the engine's
  `BuildPromptInputIds`); MCP/TOOL tokenizer-only.
- Real-weight gates: SelfCheck Paris ×3 bit-exact
  (`logits_hash=21687d541e5e3cad`), FSI 3/3, CODE 3/3, DET 3/3, MCP 3/3 exact,
  TOOL 3/3 deterministic.
- Perf harness seeded: 77.37 t/s (`perf`) / 77.14 t/s (`r3`) at 2048 tokens,
  TTFT 88.5/86.4 ms, 400 W avg / 413 W peak.
- Known limitations (declared, not defects): 512K declared context not measured
  beyond the 2048-token protocol; only `int8-w8a16` built; only `sm_86` tested;
  greedy gates only.
