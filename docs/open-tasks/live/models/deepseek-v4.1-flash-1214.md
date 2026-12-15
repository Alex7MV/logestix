# DeepSeek-V4.1-Flash-1214 — open items

Sibling of [`deepseek-v4.1-flash`](deepseek-v4.1-flash.md) and
[`deepseek-v4.1-flash-1017`](deepseek-v4.1-flash-1017.md) (stage-0 triage
2026-12-15: byte-identical `config.json`, `inference/config.json`,
`tokenizer.json`, `tokenizer_config.json` and `inference/{model,kernel,convert}.py`;
identical tensor names/shapes/dtypes across all 48 shard headers; payload bytes
re-trained; `encoding/encoding.py` adds `_Prompt`/`tokenize_prompt` control
boundaries and assistant-only grounding markers, `chat_template.jinja` is a
reference template). One converter, one loader, one kernel set and one generation
body serve all three; this row owns a re-declared passport
(`lsxcommon::deepseek_v41_flash1214`), its own registry id
(`deepseek-v4.1-flash-1214`), its own gates and its own artifact.

Converted 2026-12-15 into
`/mnt/fast_storage/lsx_artifact/deepseek-ai/DeepSeek-V4.1-Flash-1214/nvfp4`
(315 346 886 373 B, `logestix-v41-nvfp4`, 1 246 pinned tensors, 15 360 experts,
deferred `engram=12 mtp=2401 vision=266`, `mask=51` f32|bf16|fp8|nvfp4, 15 403
planes, `artifact.fb` sha256 `c50ede5af1292d767c24be7162cb6be56077fe909af542889ee1fb33bbbc8745`).

### T1. Goldens are template-derived, so they pin the converted path only

- **Status: open, no local fix.**
- The 552B FP8/FP4 tilelang reference (`inference/generate.py`, 2×80 GB target)
  cannot execute on one 32 GB card, so `tests/fixtures/{fsi,code,det,mcp}/deepseek-v4.1-flash-1214.json`
  carry the prompt set's Expected Template as `expected`, framed through the
  release's own `encoding/encoding.py` in thinking mode and tokenized with the
  checkpoint's fast tokenizer. `encode_messages` produces a 732-character FSI-01
  prompt identical to 1017's and the reference `tokenize_prompt` agrees with
  plain encoding on all 12 prompt bodies (measured 2026-12-15); all four golden
  `input_ids` arrays equal the 1017 goldens' byte for byte.
- A source-faithful golden needs the vendor stack on 2×80 GB.

### T2. Measured real-weight gates: FSI 1/3, CODE 2/3, MCP 1/3 (model behaviour, not conversion)

- **Status: measured, no engine fix; reds left recorded, no golden rewritten.**
- Measured 2026-12-15 on the RTX 5090 AOCC Release tree, one GPU, serial:
  - **SelfCheck**: PASS — Paris ×3 bit-exact, `logits_hash 4d4390ed84858935`,
    top-1 11111; cooperative cancel and streaming green; native DSML tool
    round-trip `get_weather {"city":"Paris"}`.
  - **DET**: 3/3, `deterministic=true` over 3 runs per case.
  - **FSI 1/3**: FSI-03 passes (`Drawdown>Threshold`); FSI-01/02 never close the
    thinking block within the 512-token budget (a 2048-token re-capture also
    fails: the CoT loops on the Expected Template's parentheses, the FSI-01
    text is identical in class to the parent's `Q` note), so the extractor
    latches onto the reasoning echo (`PV=CF*(1-exp(-r*n))` and
    `Balance_Alpha=(`). Same class as the parent deepseek-v4.1-flash `Q`.
  - **CODE 2/3**: CODE-02 and CODE-03 pass; CODE-01 emits
    `{"root":{"nodes":{"leaf":true}}` — one brace short, the parent `Q` class.
  - **MCP 1/3**: MCP-03 is byte-exact; MCP-01 emits method `tools/all` for
    `tools/call` (no valid payload), MCP-02 emits
    `schema://fsi/asel/three.json` for `schema://fsi/basel_three.json`.
    Single-token template-copy slips in the model's CoT.
- **Not a conversion defect:** a direct decode spot-check of the artifact
  against the source checkpoint verified layer 0's 30 pinned tensors and all 3
  global tensors byte-identical, expert 0 layer 0's packed weights identical and
  every scale pair exactly equal to the source E8M0 scale via the stored
  `global_scale` (0.25). The source weights are already FP8 dense / FP4 routed,
  so the converter is a verbatim/power-of-two repack, not a lossy quantizer.
- A green gate would need a source-faithful reference (T1) or a model that
  answers the template exactly at 4 bit; there is no residual-plane lever here
  because the dense body is already source FP8 and experts source FP4.

### T3. Throughput shape

- **Status: measured.** `perf` and `r3` rows seeded through the harness at the
  canonical 2048-token protocol on 2026-12-15 (numbers in
  `tests/perf/perf_baselines.json` and
  `docs/model-reports/2026-12-15-DeepSeek-V4.1-Flash-1214.md`). Same geometry
  and expert-store residency path as the parent/1017, so the shape matches
  theirs.
