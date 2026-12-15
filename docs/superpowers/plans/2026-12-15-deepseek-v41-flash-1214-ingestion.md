# DeepSeek-V4.1-Flash-1214 — ingestion plan (sibling variant)

Date: 2026-12-15
Branch: `feat/model-DeepSeek-V4.1-Flash-1214`
Protocol: **`ingesting-a-model`** (Stage 0 triage → stages 1–9), TDD per stage.
Hardware: RTX 5090 32 GiB (SM 12.0), CUDA 13.5, AOCC clang 17 Release,
80-core/160-thread host, 750 GiB RAM, profile **nvfp4 only**.

## Stage 0 — triage (the gate before any code)

**Classification: SIBLING VARIANT of `deepseek-v4.1-flash` (same family as
`deepseek-v4.1-flash-1017`).** Not a new family and not a new architecture.

Evidence collected 2026-12-15 from the 1017 and 1214 vault trees side by side:

| file | verdict |
|---|---|
| `config.json` | **byte-identical** (`md5 e1e4964ca281289b9bc74de57a7ebcf5`) |
| `inference/config.json` | **byte-identical** (`md5 54d0b739994195295bb80d59afa04954`) |
| `tokenizer.json` | **byte-identical** (`md5 8a8245dc7f6c6bfcb0684a4be4e17217`) |
| `tokenizer_config.json` | **byte-identical** (`md5 5de7b…` = `debbe6d7735ac3e1f2b1a052ed8d11af`) |
| `inference/model.py`, `kernel.py`, `convert.py` | **byte-identical** (no architecture/forward delta) |
| `model.safetensors.index.json` | same 96 085 tensor keys + metadata total_size 510 286 023 000; 256 vision tensors moved between shards |
| shard headers (all 48) | tensor names / shapes / dtypes **identical** (0 diffs) |
| shard payload bytes | **different** (re-trained weights) |
| `chat_template.jinja` | changed: tool-result content-block handling and reference template only (README: `encoding/encoding.py` is authoritative) |
| `encoding/encoding.py` | `_Prompt` control-token boundary tracking + `tokenize_prompt`; assistant-only grounding markers; simplified namespace handling |
| `README.md` | 1214 release: parallel tool calling, `chat_template.jinja` shipped for reference only |

Geometry is therefore the parent's, verbatim: 40 layers, hidden 5120, 64 heads
× 512, q_lora 1280, o_lora 1024 / 8 groups, 384 routed + 1 shared expert,
top-6, vocab 129280, `rms_eps` 1e-20, CED `compress_ratios`
`[0,0,2×18,1×20]`, kv sources {2,8,14,20}, index sources
{2,8,14,20,24,28,32,36}, candidate source 20, hc_mult 4.

**Tokenizer verdict:** byte-level BPE, `tokenizer_kind 0`, identical bytes →
the parent's tokenizer arrows are the same artifact; bos/eos/pad = 0/1/2 from
config. Single-turn FSI framing through 1017 and 1214 `encoding.py` produces
the identical 732-character prompt and identical 167 token ids; 1214's
`tokenize_prompt` agrees with the fast tokenizer on that prompt (measured
2026-12-15).

**Ballast to strip (unchanged, counted):** vision tower + aligner (266
tensors), engram tables (12 tensors, ~98 GiB each — not converted), DSpark MTP
(2401 tensors, stored-not-applied). The 92 160 routed-expert tensors and 1246
other pinned tensors are the converted payload.

**Stage 0 semantics:** identical to 1017 because `inference/model.py` is
byte-identical and `config.json` is byte-identical. The 1214 runtime changes
are in the host prompt codec only:
- `tokenize_prompt` preserves template control-token boundaries while encoding
  same-named text in user/tool content as ordinary text.
- `_assistant_content` keeps the eight grounding markers
  (`<｜polygon｜>` … `<｜ref｜>`) as control tokens only in assistant content,
  reasoning and tool arguments (multimodal; vision tower is cut).
- Parallel tool calls remain the same DSML ` calls` block with multiple
  ` invoke` children; our shared DSML codec already renders/parses that shape.
- Benchmarks/docs in the release are not model state.

**Feasibility on this box** (RTX 5090 32 GiB, 750 GiB RAM, 1.8 TiB free on
`/mnt/fast_storage`): source 476 GB; artifact estimate ≈ 294 GiB (same layout
as the 1017 sibling, NVFP4 routed experts + FP8-sourced dense projections),
host-mmap expert store + bounded LRU, device slot cache sized from free VRAM.
Fits both disk and host.

### Stage 0 gate

- Registry row to add: `models/deepseek-ai/DeepSeek-V4.1-Flash-1214.json`
  (family `deepseek`, variant `1214`, class `DeepSeekV41Flash1214Model`).
- Geometry: parent's frozen numbers; own passport
  `libs/lsxcommon/src/deepseek_moe_v41_1214_constants.h`, namespace
  `lsxcommon::deepseek_v41_flash1214`, pinned against the parent with
  `static_assert`s.
- Tokenizer verdict: `tokenizer_kind 0`, shared DSML tool codec.
- Stripped: vision 266, engram 12, MTP 2401 (counted, never applied).
- Feasibility: ~294 GiB artifact, 1.8 TiB free, 32 GiB card, 750 GiB RAM.

## Stages (TDD red → green)

| # | change | test that fails first |
|---|---|---|
| A1 | 1214 passport + class + manifest row | `test_deepseek_moe_v41_model`: 1214 factory identity + passport geometry pin |
| A2 | naming vocabulary accepts `1214` | `test_code_naming_guard`: `deepseek_moe_v41_1214_constants` stem |
| A3 | loader card-name gate covers 1214 | `test_deepseek_moe_v41_loader`: `NormalizeCardName`/`MatchesModelType` |
| A4 | tool framing verdict + 1214 parallel-call round-trip | `test_model_suite_guard` verdict table; `test_deepseek_tool_framing` |
| A5 | capture-tool overrides + goldens | `fsi/code/det/mcp_capture.py` for `deepseek-v4.1-flash-1214` |
| A6 | selfcheck/parity/perf targets + manifest profiles | `test_manifest_sync`, `test_model_suite_guard`, `test_ctest_labels_guard`, `test_perf_baseline_logic` |
| B1 | convert real checkpoint to NVFP4 artifact | — (operator step; `lsxforge --deepseek_v41 --codec-profile nvfp4`) |
| B2 | real-weight lifecycle gates | SelfCheck, FSI, CODE, DET, MCP, tool round-trip, perf |
| C | catalogue, matrix, open-tasks, report | `test_manifest_sync --check`, stage-9 report |

## Verification scope

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug
ctest --preset linux-debug -j 24
ctest --test-dir build/linux-debug -L "^model-deepseek-v4_1-flash-1214$" -j 1
# real-weight gates on build/linux-release-znver4-aocc
```

## Execution record (2026-12-15)

| stage | outcome |
|---|---|
| 0 triage | sibling variant on file-by-file evidence (config/tokenizer/model.py identical, headers identical, re-trained payload) |
| 1–2 convert/NVFP4 | shared converter; real conversion of the 1214 vault → 315 346 886 373 B, 1 246 pinned, 15 360 experts, deferred `engram=12 mtp=2401 vision=266`, `mask=51`, `artifact.fb` sha256 `c50ede5af129…`; `--verify` 15 403 files, 0 problems; spot-check decode bit-faithful |
| 3 registry | `DeepSeekV41Flash1214Model` registered; factory resolves all three siblings independently |
| 4/4b tokenizer + tools | byte-identical tokenizer ⇒ parent arrows; 1214 encoder framing equal to 1017 on all 12 prompts; DSML codec + parallel tool-call round-trip pinned by test |
| 5 kernels | parent's kernel set reused verbatim (identical geometry); no new `.cu` |
| 6 sandbox | unchanged (parent implementation) |
| 7 retired | — |
| 8 gates | SelfCheck PASS ×3 (`4d4390ed84858935`), DET 3/3 deterministic, FSI 1/3, CODE 2/3, MCP 1/3 (model behaviour, goldens recorded red), perf 16.72 t/s auto / 16.71 bit-exact seeded through the harness |
| 9 report | `docs/model-reports/2026-12-15-DeepSeek-V4.1-Flash-1214.md`; matrix/open-tasks/catalogue updated |
