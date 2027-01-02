# Model reports (ingestion artifacts)

Every completed model ingestion leaves one **public-facing report** here,
named with the date the real-weight gates were measured followed by the model
card / vault directory name:

```
docs/model-reports/YYYY-MM-DD-<model-card-name>.md
```

A later re-ingestion of the same model adds a new dated file; it never
overwrites the previous report, so the history stays readable.

The report is an artifact, not a status file:

1. it must be **publishable as-is** (the `Publish-ready post` section), and
2. it must carry the **internal evidence** that backs every claim (gates run,
   measured numbers, declared debt), so a later session can re-read it without
   replaying the whole ingestion.

What goes in (mandatory):

- one-line scope: model, format tag, what was converted, on what hardware;
- what the checkpoint forced into the engine (semantics that are easy to get
  wrong), with the reference used (`modeling_*.py` / vendor encoder);
- **artifact-level defects and questions for the model authors** (config /
  tokenizer / generation-config traps), each with the observed failure mode;
- measured gates and numbers (SelfCheck, determinism, tool round-trip, perf) —
  and explicitly what was **not** measured and why (declared debt);
- a "Publish-ready post" section in English, no internal paths or codenames;
- an "Evidence" section: internal docs, tests and the perf rows.

Keep the publishable section free of repository-internal file paths; move those
to Evidence. Do not rewrite a gate result: a SKIP is a gap, never a pass.

## Canonical shape (mandatory for every report dated on/after 2026-12-17)

`test_model_report_guard` (label `fast`) enforces the shape below, so a report
written from memory fails the guard sweep instead of waiting for a later
hand-edit:

1. **Title** — the first non-empty line is an H1 of the form
   `# <name> — <report kind> (YYYY-MM-DD)` (an em-dash separator).
2. **Metadata table** — a markdown table (`| | |` header + `|---|---|` rows)
   directly after the title, before the first `## ` section. The standard rows:
   Model, Converted layout, Source, Converted tree, Hardware, Runtime, Date,
   Reference.
3. **`**Verdict at a glance:**`** paragraph after the table (3–10 lines), then
   a horizontal rule.
4. **`## Publish-ready post`** — English, publishable as-is, no
   repository-internal path prefixes (`/mnt/`, `libs/`, `tests/`, `docs/`,
   `tools/`, `apps/`, `src/`); its first non-empty line is the unified post
   heading below; it must state what was **not** measured ("not measured" /
   "did not measure") and carry the checkpoint notes for the authors.
5. **`## Evidence`** — after the post: Stage 0 triage, Registry, Code, Tests,
   Convert (command, digest), artifact structure, Gates (with timings), golden
   provenance, perf rows, Open items. Internal paths and codenames live here.
6. The filename appears in the index table at the bottom of this file.

### Unified post heading

The publishable post opens with one heading template, enforced by the guard:

```markdown
### Notes from a LogestiX <CODEC> port of <Model Name> on a single <Hardware>
```

- `<CODEC>` is the uppercase codec name: `NVFP4`, `INT8` (the `int8-w8a16`
  profile), `BF16`.
- `<Model Name>` is the human-readable model name, not the vault directory name.
- A single discrete GPU reads `on a single <Hardware>`; an embedded board
  carries its power budget instead of `single` (`on a 15 W Jetson Orin NX`).

In practice:

- Mistral 5 Flash (422B):
  `### Notes from a LogestiX NVFP4 port of Mistral 5 Flash on a single RTX 5090`
- Feynman-0-Flash (321B):
  `### Notes from a LogestiX NVFP4 port of Feynman-0-Flash on a single RTX 5090`
- Qwen4-35B-A3B (RTX 3090, `int8-w8a16`):
  `### Notes from a LogestiX INT8 port of Qwen4-35B-A3B on a single RTX 3090`
- ZAYA1.5-8B-Diffusion (Jetson Orin NX, `int8-w8a16`):
  `### Notes from a LogestiX INT8 port of ZAYA1.5-8B-Diffusion on a 15 W Jetson Orin NX`
- Mistral 5 Nano (95B):
  `### Notes from a LogestiX NVFP4 port of Mistral 5 Nano on a single RTX 5090`
- Muse-Glimmer-1.5-30B:
  `### Notes from a LogestiX NVFP4 port of Muse Glimmer 1.5 on a single RTX 5090`

The report for `mistral-5-nano-95b`
(`docs/model-reports/2026-12-17-NemoChonk-Nano-95B-A7B-Preview.md`) is the
reference example of this shape. Reports dated before 2026-12-17 keep their
historical shapes (they are measurements, not templates); when one is touched
again, bring it to the canonical shape in the same commit.

Three entries here are not models, and one is not a model at all but a
**toolchain capability**. `2026-12-05-cuda-13.5-driver-unlock.md` reports what the
13.5 driver opened, what was measured against the frozen gates, and what was
rejected on the evidence — its subject is the toolkit, and its model-level evidence
lives in the gemma rows' open-tasks files. Its shape follows
`2026-11-30-ampere-int8-w8a16.md`: a capability is accepted or rejected as a whole,
so one report covers every checkpoint it touched.

Two older entries are not models. `2026-12-01-host-cpu-moe-backend.md` reports a
**layer** (the host CPU routed-expert backend, stage 1) measured across three
pilots, because the design's acceptance asks for one report for the layer rather
than one per model; the per-model measurements it cites live in the pilots'
open-tasks files. `2026-11-30-ampere-int8-w8a16.md` reports a **codec profile**
(the `int8-w8a16` acceptance) rather than a checkpoint: its numeric work was done
on `sm_120` and the `sm_86` half is a build-and-codegen proof, stated as such.

A report whose model card already has a row, but measured on a different profile
or host, is its own entry with the profile in the name — `int8-w8a16` on a Jetson
Orin NX is a different artifact, a different numeric class and a different set of
budgets from NVFP4 on an RTX 5090, so collapsing them into one row would hide the
only thing the row could tell you.

| model | report |
|---|---|
| GigaChat3.5-432B-A28B-Reasoning | `2026-10-31-GigaChat3.5-432B-A28B-Reasoning.md` |
| MiniMax-M3.1-Flash | `2026-10-31-MiniMax-M3.1-Flash.md` |
| Beam-1.0-501B-A23B | `2026-10-31-Beam-1.0-501B-A23B.md` |
| Granite-Switch-4.1-30B | `2026-10-31-granite-switch-4.1-30b.md` |
| Hy-SimulMT-30B-A3B | `2026-10-31-hy-simulmt-30b-a3b.md` |
| Step-5-Preview | `2026-10-31-Step-5-Preview.md` |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 | `2026-11-01-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.md` |
| Mistral-Large-4-1T-A52B | `2026-11-02-Mistral-Large-4-1T-A52B.md` |
| Qwen3.8-27B | `2026-11-03-Qwen3.8-27B.md` |
| AliceAI-Foundation-80B-A3B-Base | `2026-11-03-AliceAI-Foundation-80B-A3B-Base.md` |
| Kimi-K3 | `2026-11-03-Kimi-K3.md` |
| granite-4.2-30b | `2026-11-03-granite-4.2-30b.md` |
| Qwen3.8-Flash-Next | `2026-11-04-Qwen3.8-Flash-Next.md` |
| Kimi-K3.1-Pro | `2026-11-05-Kimi-K3.1-Pro.md` |
| Mistral-Small-4-119B-2603-NVFP4 | `2026-11-06-Mistral-Small-4-119B-2603-NVFP4.md` |
| Granite-Switch-4.1-8B | `2026-11-07-Granite-Switch-4.1-8B.md` |
| NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | `2026-11-10-NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.md` |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | `2026-11-11-NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.md` |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | `2026-11-13-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.md` |
| Inkling-2-Small | `2026-11-15-Inkling-2-Small.md` |
| Inkling | `2026-11-18-Inkling.md` |
| Muse-Glimmer-30B | `2026-11-19-Muse-Glimmer-30B.md` |
| Inkling-2-Mini | `2026-11-21-Inkling-2-Mini.md` |
| Inkling-2-Mini (RTX 3090, `int8-w8a16`) | `2027-01-02-Inkling-2-Mini-RTX3090-int8-w8a16.md` |
| Neutrino-2 (RTX 3090, `int8-w8a16`) | `2027-01-02-Neutrino-2-RTX3090-int8-w8a16.md` |
| TML-d24-varloop-research | `2026-11-22-TML-d24-varloop-research.md` |
| DeepSeek-V4.1-Flash-1017 | `2026-11-22-DeepSeek-V4.1-Flash-1017.md` |
| Hy4-flash | `2026-11-24-Hy4-flash.md` |
| GigaChat4-37B-A4B | `2026-11-26-GigaChat4-37B-A4B.md` |
| GigaChat4-708B-A41B | `2026-11-27-GigaChat4-708B-A41B.md` |
| Gemma-4-12B-IT | `2026-11-28-Gemma-4-12B-IT.md` |
| Cosmos3-Edge (text tower) | `2026-11-29-Cosmos3-Edge.md` |
| Mellum2-12B-A2.5B-Thinking | `2026-11-29-Mellum2-12B-A2.5B-Thinking.md` |
| `int8-w8a16` Ampere profile (codec, not a model) | `2026-11-30-ampere-int8-w8a16.md` |
| host CPU routed-expert backend (layer, not a model) | `2026-12-01-host-cpu-moe-backend.md` |
| Amazon-FMR/Ergo | `2026-12-02-Ergo.md` |
| Qwen3.5-9B (Orin NX, `int8-w8a16`) | `2026-12-03-Qwen3.5-9B-orin-int8-w8a16.md` |
| Granite-Switch-4.1-8B (Orin NX, `int8-w8a16`) | `2026-12-04-Granite-Switch-4.1-8B-orin-int8-w8a16.md` |
| Qwen4-35B-A3B | `2026-12-04-Qwen4-35B-A3B.md` |
| Qwen4-35B-A3B (RTX 3090, `int8-w8a16`) | `2026-12-13-Qwen4-35B-A3B-RTX3090-int8-w8a16.md` |
| Qwen 35B-A3B, three generations (comparison) | `2026-12-04-Qwen-3.5-vs-3.6-vs-4-35B-A3B-Comparison.md` |
| CUDA 13.5 driver-unlock (capability, not a model) | `2026-12-05-cuda-13.5-driver-unlock.md` |
| GigaChat3.5-Omni-432B-A28B (text tower) | `2026-12-06-GigaChat3.5-Omni-432B-A28B.md` |
| GigaChat family, four members (comparison) | `2026-12-06-GigaChat-3.5-vs-Omni-vs-4-Comparison.md` |
| Thinking Machines Inkling family, four members (comparison) | `2026-12-06-ThinkingMachines-Inkling-Family-Comparison.md` |
| MedGemma-2-26B-A4B-IT | `2026-12-06-MedGemma-2-26B-A4B-IT.md` |
| MedGemma-2-E4B-IT | `2026-12-06-MedGemma-2-E4B-IT.md` |
| MedGemma-2-E4B-IT (`int8-w8a16`, Jetson Orin NX) | `2026-12-08-MedGemma-2-E4B-IT-Orin-int8-w8a16.md` |
| ZAYA1.5-8B-Diffusion | `2026-12-11-ZAYA1.5-8B-Diffusion.md` |
| ZAYA1.5-8B-Diffusion (`int8-w8a16`, Jetson Orin NX) | `2026-12-12-ZAYA1.5-8B-Diffusion-Orin-int8-w8a16.md` |
| Feynman-0-Flash | `2026-12-14-Feynman-0-Flash.md` |
| DeepSeek-V4.1-Flash-1214 | `2026-12-15-DeepSeek-V4.1-Flash-1214.md` |
| DeepSeek-V4.1-Flash family, three releases (comparison) | `2026-12-16-DeepSeek-V4.1-Flash-Family-Comparison.md` |
| NVIDIA-Nemotron-3.5-Decision-8B-BF16 | `2026-12-17-NVIDIA-Nemotron-3.5-Decision-8B-BF16.md` |
| NVIDIA-Nemotron-3.5-Decision-8B-BF16 (RTX 5090, `int8-w8a16`) | `2026-12-17-NVIDIA-Nemotron-3.5-Decision-8B-BF16-int8-w8a16.md` |
| NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) | `2026-12-17-NemoChonk-Nano-95B-A7B-Preview.md` |
| NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash) | `2026-12-18-NemoChonk-Flash-422B-A24B-Preview.md` |
| Muse-Glimmer-1.5-30B | `2026-12-19-Muse-Glimmer-1.5-30B.md` |
| NVIDIA-Nemotron-Labs-Cascade-3-30B-A3B | `2026-12-21-Nemotron-Labs-Cascade-3-30B-A3B.md` |
| ZONOS3-Small | `2026-12-23-ZONOS3-Small-nvfp4.md` |
| GLM-5.4 | `2026-12-25-GLM-5.4.md` |
| Nibbling | `2026-12-26-Nibbling.md` |
| Ling-3.3-flash | `2026-12-27-Ling-3.3-flash.md` |
| Hy4.1-flash | `2026-12-27-Hy4.1-flash.md` |
| Kimi-K2.6 | `2026-12-27-Kimi-K2.6.md` |
| Nanbeige4.3-3B (RTX 3090, `int8-w8a16`) | `2027-01-02-Nanbeige4.3-3B-RTX3090-int8-w8a16.md` |

