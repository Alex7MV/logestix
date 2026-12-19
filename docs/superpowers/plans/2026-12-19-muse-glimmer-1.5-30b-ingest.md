# Muse-Glimmer-1.5-30B — ingestion plan (sibling variant)

Date: 2026-12-19 · Branch `feat/ingest-muse-glimmer-1.5-30b` · Protocol
`ingesting-a-model` (Stage 0 triage → stages 1–9), TDD per stage.
Design/spec: `docs/superpowers/specs/2026-12-19-muse-glimmer-1.5-30b-ingest-design.md`.

## Stage 0 — triage

**Classification: SIBLING VARIANT of `muse-glimmer-30b`.** All 1436 tensor
names/shapes/dtypes identical, tokenizer.json byte-identical, text geometry
identical; deltas: `max_position_embeddings` 131072 → 1048576,
`text_config.pad_token_id` null → 200018, new ATEM `chat_template.jinja`
revision, vision-only config additions. Weights re-trained (payload differs).

## Tasks

| # | change | failing test first |
|---|---|---|
| 1 | sibling passport `muse_dense_15_constants.h` + naming token `15` | `test_muse_dense_15_constants`; naming guard accepts `muse_dense_15_*` |
| 2 | converter stamps the input card name + `max_position_embeddings` round-trip + sibling frozen gate | `test_muse_dense_convert` sibling card/context cases |
| 3 | shared `MuseDenseModelBase` + `MuseGlimmer15_30BModel` + card-name identity + 1M context gate | `test_muse_dense_15_model` factory/Load/wrong-tree/short-context/Infer cases |
| 4b | v15 ATEM renderer/parser (`RenderMuseConversationV15`, `ParseMuseToolCallsV15`) | `test_muse_dense_15_tool_framing` byte-identical HF renders + commentary-channel parse |
| wiring | manifest row, gate binaries, tool verdict, perf TEST_CASE | `test_manifest_sync`, `test_model_suite_guard`, `test_ctest_labels_guard`, `test_perf_baseline_logic` |
| B | convert the real checkpoint (`lsxforge --muse --codec-profile nvfp4`) | preflight `--plan` + artifact |
| C | capture MCP (tokenizer-only) and FSI/CODE/DET goldens from the source text tower | gates run green |
| D | real-weight gates on Release/AOCC: selfcheck, tool round-trip, FSI, CODE, DET, MCP, perf | seeded perf row + profile gates |
| E | stage-9 report + catalogue + matrix + open-tasks (if any debt) | `test_model_report_guard`, `--check --strict` |

## Verification scope

Fast guards (`ctest --preset linux-debug -j 24`) plus this row's own targets
(`-L "^model-muse-glimmer-1_5-30b$" -j 1`); label sweeps are not part of a
model ingestion. Real-weight gates run on `linux-release-znver4-aocc`, one GPU
workload at a time.
