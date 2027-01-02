# SelfCheck matrix — model x parity gate, as measured

Snapshot of **2026-10-24/25**, updated **2026-10-31** (GigaChat3.5-432B-A28B),
re-verified **2026-11-03** (AliceAI-Foundation-80B-A3B re-ingestion), re-verified
**2026-11-04** (Qwen3.8-Flash-Next full lifecycle; Qwen3.5-35B-A3B and
DeepSeek-V4.1-Flash audited — both had been filed as "no converted tree" while
their trees were in the vault),
re-verified **2026-11-06** (AliceAI-Foundation-80B-A3B
after the inverted workspace predicate was fixed — its row had been unmeasured
since 2026-11-03 19:33, when generation stopped producing tokens at all:
`open-tasks/2026-11-06-alice-workspace-polarity.md`), extended **2026-11-07**
(Granite-Switch 4.1 8B ingested as the sibling of the 30B — see
`docs/model-reports/2026-11-07-Granite-Switch-4.1-8B.md`), extended
**2026-11-10** (NVIDIA-Nemotron-Labs-Dory1.0-4B, looped nGPT — its DET row is
captured in reasoning mode: the letter-match probe answers CRITICAL without a
reasoning trace and CATASTROPHIC with it),
extended **2026-11-15** (Inkling-2-Small: 594B total / 17B active, mixed
NVFP4+MXFP8 experts, all four gates measured on the real 366 GB tree),
extended **2026-11-21** (Inkling-2-Mini: the looped `inkling2_loop`
sibling — 24 layers of which 12 run three passes, so 48 applications per token;
SelfCheck reproduces the release's own greedy ids, and its FSI golden is the
first in the family captured by RUNNING the source rather than from its
template),
extended **2026-11-22** (TML-d24-varloop-research: the `is_varloop` sibling of
Inkling-2-Mini — same tower and artifact layout, with the pass count chosen at
load time from the trained range 1..5; the row's SelfCheck is at the checkpoint's
declared 3 passes, and its goldens are source-captured like the sibling's),
extended **2026-11-28** (Gemma-4-12B-IT, the `gemma4_unified` dense sibling of
the 31B: 48 layers / 3840 wide, 8-bit effective projections via a residual
plane, 12.0 GiB; SelfCheck x3 `31d7a1672d89ccdc`, CODE 3/3, DET 3/3, **MCP 3/3
byte-exact** — the third row wired to the MCP gate; its FSI-02 red is a SOURCE near-tie —
the source itself prefers `1` over `Rate` at the fork by 0.556 logits — see
`docs/model-reports/2026-11-28-Gemma-4-12B-IT.md`),
extended **2026-11-29** (Cosmos3-Edge, the text/Reasoner tower of an omni-modal checkpoint, ingested as a bf16 artifact on a Jetson Orin NX 16 GB / sm_87 — no FP4 on that silicon, so the bf16 profile is a hardware requirement, not a preference),
extended **2026-12-06** (**medgemma-2-26B-A4B-it**: the gemma-4-26B MoE tower
under its own medical row — same geometry, its own passport. SelfCheck Paris ×3
`603e69a5ecf42d05`, MCP 3/3 byte-exact, CODE 3/3, DET 3/3 deterministic,
**FSI 2/3**. Its FSI-02 red is NOT a tie like the 12B's: at the 261-token fork the
source prefers `Rate` by **+4.375** logits while the engine substitutes the
numbers, and four measurements place the remaining error on the routed-expert
plane — see `docs/model-reports/2026-12-06-MedGemma-2-26B-A4B-IT.md` and
`docs/open-tasks/live/models/medgemma-2-26b-a4b-it.md` `M2`. **121.50 t/s** auto /
124.10 bit-exact, ~2.29 GB pinned + 16 GiB expert store),
re-measured **2026-11-28** (**phi-4** and **qwen3.5-9b** — the two bootstrap
artifacts of the hardware-native codec contract, after every converted tree in the
vault was deleted on 2026-11-27). Both were converted from their real checkpoints
into the artifact store and all four gates re-run on the 5090: phi-4
`microsoft/phi-4/nvfp4` (mask 34 = bf16|nvfp4, 83 planes, 17 GiB) SelfCheck x3
`cf51b9bbd5c913dd`; Qwen3.5-9B `Qwen/Qwen3.5-9B/nvfp4` (mask 35 =
f32|bf16|nvfp4, 68 planes, 4.8 GiB) SelfCheck x3 `a2af669548e59c73`. The hashes are
the SAME values §1's reproducibility note records from the pre-deletion trees, so
the new NVFP4 artifacts are bit-identical to the ones they replace — which is the
only useful statement a re-measurement after a format migration can make. The
trees now live under `$LSX_ARTIFACT_ROOT/<org>/<model_dir>/<profile>/`, not
`<models_dir>/<Model>/logestix/`; every path in this file that names the old shape
is historical.
Also measured **2026-11-28** on the 5090, the `bf16` profile of three families
(plan Task 15a — the runtime half of the codec contract, after the loaders learned
to read a tree with no NVFP4 plane): phi-4 `microsoft/phi-4/bf16` SelfCheck x3
`50215d8d9e52acda` (top-1 12366 `Paris`), Qwen3.5-9B `Qwen/Qwen3.5-9B/bf16`
`3c377d3739150430` (11751), Dory1.0-4B
`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/bf16` `90c751f26da60c9f` (6993,
7 584 MiB resident — the profile exists so this 4B model fits a Jetson Orin NX
16 GB). Each hash is stable across its own cycles and each top-1 equals the NVFP4
profile's: the storage encoding moves the hash and not the answer (numeric-contract
§1.1 item 4). FSI/CODE/DET/MCP for these trees are NOT measured — an absence, not
a pass. Also
extended **2026-12-19** (`muse-glimmer-1.5-30b`, the re-trained 30B sibling:
same text tower, 1M declared context, revised ATEM template; `nvfp4` tree
converted from sha256-verified shards after the vault download was found
carrying embedded JSON error payloads — SelfCheck Paris ×3 `01c0c0637c8444b4`,
FSI/CODE/DET/MCP 3/3, 51.99 t/s at 2048),
closed **2026-11-19** (Muse-Glimmer-30B: the FSI golden that had been declared
debt was captured from the source text tower at `reasoning_strength: low` — the
chat template's own switch, which makes the answer channel the canonical formula
— one prompt per run, and the converted model reproduces all three answers;
CODE/DET came from the same oracle the day before),
extended **2026-12-26** (Nibbling: the Inkling-2-Small post-train with a
per-expert source layout, all-NVFP4 routed experts and resident dense NVFP4
base + residual planes; SelfCheck Paris ×3 `6134d5a7c9941f9d`, FSI/CODE/DET/MCP/TOOL
3/3, template-derived FSI/CODE/DET because the 594B source cannot run on this
32 GiB card; measured on CUDA 13.5, see `docs/model-reports/2026-12-26-Nibbling.md`),
on the reference host (RTX 5090, CUDA 13.4, `linux-release-znver4-aocc`),
one test at a time (GPU exclusivity). Commit at capture: `f38fba84`;
GigaChat row measured on `feat/model-GigaChat3.5-432B-A28B-Reasoning`;
`kimi-k3.1-pro` row measured 2026-11-05 on `feat/kimi-k31-pro` (tree converted
that day; SelfCheck green, the parity sweep declared debt — §1 and
`docs/OPEN_TASKS.md` §R17).
This is a **measurement**, not a policy. The machine-checked registry is the
source of truth for which target covers which model and stage:
`tests/test_model_suite_guard.cpp::Suites()` (model passport -> stage ->
ctest target). A row here can go stale; the registry cannot drift silently,
because it fails when a registered target is missing.

<!-- BEGIN GENERATED verification-summary -->
## Verification classes — generated summary

<!-- generated by tools/gen_model_manifest.py from models/<org>/<model>.json;
     do not edit. `--check --strict` fails on drift; regenerate with
     `python3 tools/gen_model_manifest.py --matrix docs/SELFCHECK_MATRIX.md --root .`. -->

71 models: 70 generative_llm, 1 decision_scorer.

| verification_class | required gates | models |
|---|---|---|
| generative_llm | selfcheck, fsi, code, det, mcp, tool | 70 |
| decision_scorer | dec | 1 |

| model | verification_class | SelfCheck | FSI | CODE | DET | MCP | TOOL | DEC | preferred profile gates |
|---|---|---|---|---|---|---|---|---|---|
| alice-foundation-80b-a3b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| beam | generative_llm | declared | debt | debt | debt | debt | debt | — | — |
| cosmos-edge | generative_llm | pass | debt | debt | debt | declared | declared | — | selfcheck=pass |
| deepseek-v4-flash | generative_llm | declared | debt | debt | debt | declared | debt | — | — |
| deepseek-v4-pro-0813 | generative_llm | declared | declared | declared | declared | declared | debt | — | — |
| deepseek-v4.1-flash | generative_llm | declared | declared | declared | declared | declared | debt | — | — |
| deepseek-v4.1-flash-1017 | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| deepseek-v4.1-flash-1214 | generative_llm | pass | fail | fail | pass | fail | declared | — | selfcheck=pass, fsi=fail, code=fail, det=pass, mcp=fail |
| dory-1.0-4b | generative_llm | pass | declared | declared | declared | declared | declared | — | — |
| ergo-1.0 | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| feynman-0-flash | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| flint | generative_llm | declared | debt | debt | debt | debt | debt | — | — |
| gemma-4-12b-it | generative_llm | pass | fail | pass | pass | pass | declared | — | selfcheck=pass, fsi=fail, code=pass, det=pass, mcp=pass |
| gemma-4-26b-a4b-it | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| gemma-4-31b-it | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| gigachat3.5-432b-a28b-omni | generative_llm | pass | fail | pass | pass | pass | declared | — | selfcheck=pass, fsi=fail, code=pass, det=pass, mcp=pass |
| gigachat3.5-432b-a28b-reasoning | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| gigachat4-37b-a4b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| gigachat4-708b-a41b | generative_llm | pass | declared | declared | declared | declared | declared | — | selfcheck=pass |
| glm-5.2 | generative_llm | declared | debt | debt | debt | debt | debt | — | — |
| glm-5.3-flash | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| glm-5.4 | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
| granite-4.2-30b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| granite-switch-4.1-30b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| granite-switch-4.1-8b | generative_llm | pass | pass | pass | fail | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=fail, mcp=pass |
| hy-memory-30b-a3b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| hy-simulmt-30b-a3b | generative_llm | declared | debt | debt | debt | declared | declared | — | — |
| hy4-flash | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| hy4.1-flash | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
| inkling | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| inkling-2-mini | generative_llm | pass | fail | pass | pass | pass | fail | — | selfcheck=pass, fsi=fail, code=pass, det=pass, mcp=pass, tool=fail |
| inkling-2-small | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| kimi-k2.6 | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
| kimi-k2.7-code | generative_llm | declared | debt | debt | debt | declared | debt | — | — |
| kimi-k3 | generative_llm | declared | declared | declared | declared | debt | debt | — | — |
| kimi-k3.1-pro | generative_llm | declared | declared | declared | declared | declared | debt | — | — |
| ling | generative_llm | declared | debt | debt | debt | debt | debt | — | — |
| ling-3.3-flash | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
| medgemma-2-26b-a4b-it | generative_llm | pass | fail | pass | pass | pass | declared | — | selfcheck=pass, fsi=fail, code=pass, det=pass, mcp=pass |
| medgemma-2-e4b-it | generative_llm | pass | pass | pass | fail | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=fail, mcp=pass |
| mellum2-12b-a2.5b-thinking | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| mimo-v2.6-flash-rl | generative_llm | declared | debt | debt | debt | debt | debt | — | — |
| minimax-m3 | generative_llm | declared | declared | declared | declared | debt | debt | — | — |
| minimax-m3.1-flash | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| mistral-5-flash-422b | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| mistral-5-nano-95b | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
| mistral-large-4-1t | generative_llm | declared | declared | declared | declared | debt | debt | — | — |
| mistral-small-4-119b | generative_llm | declared | debt | debt | debt | declared | debt | — | — |
| muse-glimmer-1.5-30b | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| muse-glimmer-30b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| nanbeige4.3-3b | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
| nemotron-3.5-decision-8b | decision_scorer | — | — | — | — | — | — | pass | dec=pass |
| nemotron-3.5-lightning-30b-a3b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| nemotron-3.5-lightning-30b-a3b-nvfp4 | generative_llm | declared | debt | debt | debt | declared | declared | — | — |
| nemotron-labs-cascade-3-30b-a3b | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| nemotron-ultra-550b-a55b | generative_llm | pass | declared | declared | declared | declared | declared | — | selfcheck=pass |
| neutrino-2 | generative_llm | pass | fail | pass | pass | pass | pass | — | selfcheck=pass, fsi=fail, code=pass, det=pass, mcp=pass, tool=pass |
| nibbling | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
| ornith-1.5-35b-a3b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| phi-4 | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| qwen3.5-35b-a3b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| qwen3.5-9b | generative_llm | pass | pass | pass | fail | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=fail, mcp=pass |
| qwen3.6-35b-a3b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| qwen3.8-27b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| qwen3.8-flash-next | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| qwen4-35b-a3b | generative_llm | fail | pass | pass | pass | pass | declared | — | selfcheck=fail, fsi=pass, code=pass, det=pass, mcp=pass |
| step-5-preview | generative_llm | declared | debt | debt | debt | debt | debt | — | — |
| tml-d24-varloop-research | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| xing4.0-29b-a4b | generative_llm | declared | declared | declared | declared | declared | declared | — | — |
| zaya1.5-8b-diffusion | generative_llm | pass | pass | pass | pass | pass | declared | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass |
| zonos3-small | generative_llm | pass | pass | pass | pass | pass | pass | — | selfcheck=pass, fsi=pass, code=pass, det=pass, mcp=pass, tool=pass |
<!-- END GENERATED verification-summary -->














































## What the six gates mean

| gate | oracle | cases |
|---|---|---|
| **SelfCheck** | built-in prompt ("Paris"), token + text + last-logits determinism across stress cycles | 1 (+ family extras, e.g. `*_eos_selfcheck`) |
| **FSI** | generated answer vs a golden captured from the *source* safetensors (`tools/fsi_capture.py`) | 3 prompts |
| **CODE** | same, compiler-syntactic strictness (`tools/code_capture.py`), exact match, no algebraic canonicalisation | 3 prompts |
| **DET** | same, plus R>=3 byte-identical `gen_tokens` runs (`tools/det_capture.py`) | 3 prompts |
| **MCP** | JSON-RPC 2.0 payloads the harness emits (`tools/mcp_prompts.json`), compared as **documents** (key order free), plus a recorded byte-exactness flag | 3 prompts |
| **TOOL** | exact tool selection and argument types (`tools/tool_prompts.json`), plus a closed tool-result loop; three deterministic runs per case | 3 prompts |

### What a recorded `logits_hash` means (2026-12-02)

`logits_hash` is the **device-only reference placement** — the selfcheck target
runs with `LSX_CPU_MOE=off` and passes the recorded value to the runtime as
`LSX_SELFCHECK_EXPECT_HASH`, so a mismatch fails the gate instead of leaving a
stale number in a table. It is not comparable to a run whose routed-expert FFN was
split onto the host.

The `framed` marker in the first column is **advisory and hand-written**, and it is
not verified for every row: `tools/check_selfcheck_matrix.py` reports where it
disagrees with the manifest's `selfcheck_frame_prompt` (which is what actually
decides the probe). The manifest governs the gate; the marker describes provenance.
Outstanding disagreements are declared debt — `docs/OPEN_TASKS.md` §K2.

A model with a host-expert backend has a **second** hash, `logits_hash_hybrid` in
its manifest, measured with `LSX_CPU_MOE=all-cpu` and checked by
`test_<model>_selfcheck_hybrid`. The placement is pinned rather than left
automatic on purpose: the automatic policy is residency-dependent and, measured on
Nemotron Ultra, silently produced the all-GPU hash (`bd82916c6550a2df`) because its
expert set fits the device slots — a target that gated "auto" would grade whatever
the machine has room for. Because the host placement is a declared **R1** class
(`numeric-contract` §1.2) and not bit-identical to the device path, the two hashes
differ by construction: 708B `4c91393c68d0b3e8` vs `a05fe8078c6e6603`, Ultra
`bd82916c6550a2df` vs `83bb4ef566445aa4`, both with top-1 `Paris`.

MCP is a **required lifecycle stage** (operator directive, 2026-11-28), so it is
a per-model column like the other three parity gates. Every row declares the
stage and has a target; a row whose golden could not be captured carries
`golden_debt.mcp` and is called out in §2, exactly like an FSI/CODE/DET debt.
TOOLSelfCheck is required for every generative row as well; its golden is
contract-defined and captured tokenizer-only, and a row that cannot produce
the framed prompt declares `golden_debt.tool`.

`SKIP` (ctest exit code 4) is **not** a pass: it means the converted tree or the
golden is absent. A golden that was never captured looks exactly like a passing
one in a ctest summary, which is why the debt rows are called out below.

## 1. Converted tree in the vault **and** goldens present — real verdicts

| model (passport) | SelfCheck | FSI | CODE | DET | MCP |
|---|---|---|---|---|---|
| alice-foundation-80b-a3b | PASS | 3/3 | 3/3 | 3/3 | — |
| granite-switch-4.1-8b | PASS (x3, `930dd592ea5f5834`) | 3/3 | 3/3 | **2/3** (DET-02) | — |
| granite-switch-4.1-8b **`int8-w8a16`** (Orin NX) | PASS (x3, `91791741df6796cf`) | 3/3 | 3/3 | **2/3** (DET-02) | 3/3 |
| glm-5.3-flash | PASS | 3/3 | 3/3 | 3/3 | — |
| **feynman-0-flash** | PASS (x3, `489da843260a38aa`, framed) | 3/3 | 3/3 | 3/3 | 3/3 (exact) |
| **gemma-4-26b-a4b-it** | PASS | 3/3 | 3/3 | 3/3 | — |
| **gemma-4-31b-it** | PASS | **2/3** (FSI-01) | 3/3 | 3/3 | — |
| **gemma-4-12b-it** | PASS (x3, `31d7a1672d89ccdc`) | **2/3** (FSI-02) | 3/3 | 3/3 | 3/3 |
| **medgemma-2-e4b-it** | PASS (x3, `64ba77f179be0934`) | 3/3 | 3/3 | **2/3** (DET-02) | 3/3 |
| **medgemma-2-e4b-it** **`int8-w8a16`** (Orin NX) | PASS (x3, `34e0ac94296b2fdb`) | 3/3 | 3/3 | **2/3** (DET-02) | 3/3 (exact) |
| **medgemma-2-26b-a4b-it** | PASS (x3, `603e69a5ecf42d05`, framed) | **2/3** (FSI-02) | 3/3 | 3/3 | 3/3 (exact) |
| **mellum2-12b-a2.5b-thinking** | PASS (x3, `6554bd3ed7f0d227`) | 3/3 | 3/3 | 3/3 | 3/3 |
| **zaya1.5-8b-diffusion** | PASS (x3, `b6a1dc1b738c5332`, framed) | 3/3 | 3/3 | 3/3 (deterministic=true) | 3/3 (exact) |
| **zaya1.5-8b-diffusion** **`int8-w8a16`** (Orin NX) | PASS (x3, `42991eab887ecd62`, framed) | 3/3 | 3/3 | 3/3 (deterministic=true) | 3/3 (exact) |
| granite-4.2-30b | PASS | 3/3 | 3/3 | 3/3 | — |
| ornith-1.5-35b-a3b | PASS | 3/3 | 3/3 | 3/3 | — |
| phi-4 | PASS (x3, `cf51b9bbd5c913dd`) | 3/3 | 3/3 | 3/3 | 3/3 |
| **dory-1.0-4b** | PASS (x3, `f100088895adb12d`) | 3/3 | 3/3 | 3/3 (reasoning mode) | — |
| qwen3.5-9b | PASS (x3, `a2af669548e59c73`) | 3/3 | 3/3 | 3/3 | 3/3 |
| **qwen3.5-9b** (`int8-w8a16`, sm_87) | PASS (x3, `603b7243eb891675`) | 3/3 | 3/3 | **2/3** (DET-02) | 3/3 (exact) |
| **qwen3.5-35b-a3b** | PASS (x3, `f4c91be5f2206d56`) | 3/3 | 3/3 | 3/3 | — |
| qwen3.6-35b-a3b | PASS | 3/3 | 3/3 | 3/3 | — |
| qwen3.8-27b | PASS | 3/3 | 3/3 | 3/3 | — |
| qwen3.8-flash-next | PASS (+ eos) | 3/3 | 3/3 | 3/3 | — |
| **qwen4-35b-a3b** (`nvfp4`, sm_120) | PASS (x3, `1dfecc8f7c0a3bdb`) | **1/3** (FSI-01/02 near-ties) | 3/3 | 3/3 | 3/3 |
| **qwen4-35b-a3b** (`int8-w8a16`, sm_86) | **RED** (top1 2894, `5901a1d38e421c62`, R5; the same target's native tool case is also red — R2) | **3/3** | 3/3 | 3/3 | 3/3 |
| xing4.0-29b-a4b | PASS | 3/3 | 3/3 | 3/3 | — |
| **mistral-large-4-1t** | PASS (x3, `747bf131f1ac557f`) | 3/3 (template) | 3/3 (template) | 3/3 | **debt** (§2) |
| **mistral-5-nano-95b** (NemoChonk-Nano-95B) | PASS (x3, `67606aa9053d8a11`, framed) | 3/3 (template) | 3/3 (template) | 3/3 (deterministic=true) | 3/3 (exact) |
| **mistral-5-flash-422b** (NemoChonk-Flash-422B) | PASS (x3, `500927802e8c4401`, framed) | 3/3 (template) | 3/3 (template) | 3/3 (deterministic=true) | 3/3 (exact) |
| deepseek-v4-pro-0813 | PASS | **2/3** (FSI-02) | 3/3 | 3/3 | — |
| **deepseek-v4.1-flash** | PASS (x3, `b759bc84b820b4de`) ‡ | **1/3** | **1/3** | **2/3** (DET-03) | — |
| **deepseek-v4.1-flash-1017** | PASS (x3, `94974df500455a90`, framed) § | 3/3 | **2/3** (CODE-03) § | 3/3 (deterministic=true) | — |
| **deepseek-v4.1-flash-1214** | PASS (x3, `4d4390ed84858935`, framed) ¶ | **1/3** | **2/3** (CODE-01) | 3/3 (deterministic=true) | **1/3** |
| **minimax-m3** | PASS | **2/3** (FSI-01) | 3/3 | 3/3 | **debt** (§2) |
| **minimax-m3.1-flash** | PASS | 3/3 | 3/3 | 3/3 | — |
| **hy-memory-30b-a3b** | PASS | 3/3 | 3/3 | 3/3 | — |
| **hy4-flash** | PASS (x3, `923e8ab7c8027eb2`, framed) ‖ | **2/3** (FSI-02) | 3/3 (template) | 3/3 (template) | — |
| **granite-switch-4.1-30b** | PASS | 3/3 | 3/3 | **2/3** (DET-02) | — |
| **gigachat3.5-432b-a28b-reasoning** | PASS | 3/3 | 3/3 | 3/3 | — |
| **gigachat3.5-432b-a28b-omni** | PASS (x3, `88558c52b20bf065`) | **1/3** (FSI-01 annuity-due `*exp(r)`, FSI-02 numeric substitution; template goldens, neither rewritten) | 3/3 (template) | 3/3 (template) | 3/3 |
| **gigachat4-37b-a4b** | PASS (x3, `20148869d4404e55`, raw BPE) | 3/3 (template) | 3/3 (template) | 3/3 (template) | — |
| **gigachat4-708b-a41b** | PASS (x3, `4c91393c68d0b3e8`, raw BPE) | **2/3** (FSI-02, template golden) | 3/3 (template) | **2/3** (DET-03, template) | — |
| **kimi-k3** | PASS (x3, `5c1e227265d6a27b`, framed) | not run (template golden) | not run (template golden) | not run (template golden) | **debt** (§2) |
| **kimi-k3.1-pro** | PASS (x3, `98ec1bbb372c9181`, framed) | not run (debt: ~1.1 h/case) | not run (debt) | not run (debt) | — |
| **inkling-2-small** | PASS (x3, `323d30463a3d2b72`, framed) | 3/3 (template) | 3/3 (template) | 3/3 | — |
| **nibbling** | PASS (x3, `6134d5a7c9941f9d`, framed, 32-token answer window) | 3/3 (template; `answer_start_token_id=200004`, budgets 1024/768/512) | 3/3 (template) | 3/3 (template; `deterministic=true`) | 3/3 (exact) |
| **inkling** (base) | PASS (x3, framed, inline-reasoning) | 3/3 (template) | 3/3 (template) | 3/3 | — |
| **inkling-2-mini** | PASS (x3, `12e684ecd27e40d7`, framed) | 3/3 (source) | 3/3 (source) | 3/3 | — |
| **tml-d24-varloop-research** | PASS (x3, `98a2c3c532c9b013`, framed, 3 passes) | 3/3 (source) | 3/3 (source) | **2/3** (DET-02: source AND engine resolve the prompt echo `DET-Validation-Core-02`, so both extract `DET`) | — |
| **muse-glimmer-30b** | PASS (x3, `3374b7bc94231955`, raw) | 3/3 | 3/3 | 3/3 | — |
| **muse-glimmer-1.5-30b** | PASS (x3, `01c0c0637c8444b4`, raw) | 3/3 | 3/3 | 3/3 | 3/3 (exact) |
| **ergo-1.0** | **PASS** (x3, `7838945262dba31e`, 2026-12-10) | **3/3** (template; `answer_start_token_id=9`, FSI-01 budget 2048) | **3/3** (template) | **3/3** (template; `answer_start_token_id=9`, 3 deterministic runs/case) | **3/3** |
| **hy4.1-flash** | PASS (x3, `3fafcae3edfb0393`, framed) | 3/3 (template) | 3/3 (template) | 3/3 (template) | 3/3 (exact) |

- **The MCP column is read like the other three.** `3/3` = the gate ran on that
  row's converted artifact and all three JSON-RPC 2.0 payloads matched as
  documents; `**debt**` = the golden could not be captured and the row declares
  `golden_debt.mcp` (§2 names the reason — every one of them is a source-store
  directory that is an empty placeholder, with no artifact either); `—` = the
  golden IS committed but the gate has not run on real weights on this host,
  because there is no converted artifact. The `—` rows are the honest middle
  state the pilot-era "absent stage" used to hide: the gate is wired, its input
  exists, and the artifact is what is missing. Running `ctest -R "_mcp_selfcheck"`
  after converting a row moves it to `3/3` — no code change.
- **Nibbling's TOOL cell is in the dedicated table below.** Its golden is
  contract-defined and tokenizer-only, with a Nibbling-specific system example
  that requires omitting unrequested optional arguments; the first real run
  added `units=metric` to TOOL-01, and the recapture fixed the prompt, not the
  expected call.
- **All 37 SelfCheck targets were re-run serially on 2026-11-07, after the probe
  was restored** (120 min, `-j1`, one GPU). The list is
  `tools/gen_model_manifest.py --print-selfcheck-targets`, derived from the
  manifests — the previous hand-typed filter covered 22 of 37, and an omitted gate
  reads exactly like a passing one.
  **"37 pass" was the wrong reading of that run, and the correction matters more
  than the run:** ctest reported `Passed` for all 37, but only **27** had a
  converted tree and therefore executed the Paris case; the other **10** (the
  models in §4 and the vanished-tree rows) skipped every case that touches weights
  and were green only because an *undeclared-hook* case `SUCCEED`ed in the same
  binary. One non-failing case is enough to keep Catch2 from returning
  `AllTestsSkippedExitCode`, so `SKIP_RETURN_CODE 4` never armed. Those branches
  now `SKIP`, and the honest headline is **27 of 37 measured, 10 skipped with their
  tree named** — `docs/OPEN_TASKS.md` §G6.
  The rows below that carry a hash were checked against the values this run
  produced, not against the previous capture.
- **The SelfCheck probe is per-family, and it is now declared.** Unifying the 35
  per-family selfcheck files into one driver silently flattened four knobs that
  each file had chosen for itself: the prompt framing (17 files fed
  `BuildPromptInputIds`, 18 fed raw BPE), the generation budget (2 for most;
  16/24/32/64/192/256 for the rest), the math mode (14 pinned `FastMathMode::kOff`,
  21 left the kAuto default), and — separately — whether the case also asserted the
  raw greedy continuation (12 files did). All three numeric knobs feed the recorded
  `logits_hash`, so a uniform driver re-baselined every hash in this table and made
  the column unreproducible. They are now manifest fields (`selfcheck_frame_prompt`,
  `selfcheck_max_gen`, `selfcheck_bit_exact`), transcribed from the deleted files
  rather than guessed, and the extra continuation assertion was dropped because the
  canonical contract is `SelfCheck`.
  **Evidence, not intent:** the 2026-11-06 17:08 release binaries predate the
  migration, and replaying four of them against the restored driver reproduces the
  old hashes exactly — phi-4 `cf51b9bbd5c913dd`, ornith `c3fe24e9dbc55b1e`,
  qwen3.5-9b `a2af669548e59c73`, xing `53e18f6dd77a64a2` (top-1 and token count
  identical too). Two of those four were *red* under the uniform driver.

- **A §1 row is a measurement, and three of them are no longer reproducible.**
  Audited 2026-11-07 against the vault: `deepseek-v4-pro-0813`, `gigachat3.5-432b-a28b-reasoning`
  and `mistral-large-4-1t` have **no `logestix/model.index.json`** any more, so
  their three parity gates SKIP today (a SKIP, not a pass) while the row records
  measured cells. The verdicts were real when taken; what is gone is the artifact.
  Two causes, both recorded as open: gigachat was converted into
  `/mnt/fast_storage/tmp/…` and the tmp tree was cleaned (`docs/OPEN_TASKS.md` §G4),
  and the other two are 838 GB / 988 GB trees on a host at 94% disk. Re-running
  those rows needs a re-conversion, not a code change — so the cells stay as
  history and this note is the current state.
- SelfCheck **every row above** (no red), FSI **94/102**, CODE **99/102**,
  DET **97/102** (recounted 2026-11-29 over §1's 36 rows). Counting rule: one
  case per prompt, three prompts per measured row, so the denominators are 3 ×
  the rows that carry a measured cell (34 — `kimi-k3` and `kimi-k3.1-pro` have
  no parity verdict yet); a `not run` cell is excluded rather than counted as a
  pass. The seven FSI reds are gemma-4-31b-it, gemma-4-12b-it,
  deepseek-v4-pro-0813, deepseek-v4.1-flash, minimax-m3, hy4-flash and
  gigachat4-708b-a41b, one case each; the two CODE reds are
  deepseek-v4.1-flash and deepseek-v4.1-flash-1017; the five DET reds are
  granite-switch-4.1-30b DET-02, granite-switch-4.1-8b DET-02,
  deepseek-v4.1-flash DET-03, gigachat4-708b-a41b and
  tml-d24-varloop-research. Both
  granite-switch DET-02 cells are the *source's own* answer (`CRITICAL` where the
  prompt template says `CATASTROPHIC`), so they are family behaviour, not engine
  defects.

  **DET-03 for deepseek-v4.1-flash was recorded as 3/3 until 2026-11-07** and is
  actually 2/3: over three identical runs (deterministic, so not a flake) the
  model answers `BIT_ERO` where the prompt's template says `BIT_ZERO` — it drops
  the `Z`, and reasons its way to the drop (`...Final only BIT_ERO.</think>BIT_ERO`).
  The earlier green was therefore either measured against a different converted
  tree or mis-recorded; the value here is the measured one, from the 294 GB tree
  currently in the vault. Two instrument notes came out of the same run: the DET
  reporter used to fold an inference error into `deterministic=false`, and its
  verdict line embedded the model's raw newlines, so a line-oriented reader
  (`grep`) saw only a prefix of the raw and a real `BIT_ERO` answer looked like a
  clean `BIT_ZERO`. Both fixed in `libs/lsxcommon/src/det_selfcheck.cpp`; the raw
  is now escaped onto one line.
- **kimi-k3.1-pro** added 2026-11-05 (branch `feat/kimi-k31-pro`): the 1.5 TB
  source converted in place to a **1.5 TB** tree (1.4 TB routed-expert arrows,
  23 GB pinned graph, 8.9 GB streamed latent/shared plane) and SelfCheck is green
  on the real weights — Paris ×3 bit-exact, plus the native XTML tool round-trip
  `get_weather {"city":"Paris"}` — so it earned its move out of §3. The three
  parity cells are **not run, and that is a measurement, not a formality**. The
  decode rate is now a harness row rather than prose: **0.50 t/s (perf) / 0.51
  (r3) at 2048 tokens = 2.00 / 1.96 s per token**, seeded 2026-11-06 through
  `test_perf_baseline` (the perf half of §R17 P3 is closed; FSI/CODE/DET remain
  debt). That replaces the earlier 3.23–3.35 s/token estimate, which was
  log-derived — and it also removes the last trace of P5's premise: **the Pro
  measures faster than its parent** (`kimi-k3` seeds at 0.47/0.49 t/s = 2.13/2.04
  s per token), so the indexer is not a net cost at this sequence length. The
  history of the rate: 6.95 s/token when it first landed, when the window was 512
  against a 1472-expert working set — a cyclic scan with a zero hit rate
  (`docs/open-tasks/2026-11-05-kimi-k3-decode-window-and-eviction.md` has the
  sweep and the two prefetch designs that were measured and rejected) — then the
  eviction path in the same loop stopped stalling the host (P5a, archived in the
  same file). At the measured rate the remaining FSI+CODE+DET sweep is ~7 h of
  exclusive GPU, and one 2048-token FSI case is ~1.1 h. An FSI
  run was started and stopped 97 min in — the kill is not a verdict, hence `not run`
  rather than a red. Its goldens are **template-derived** and payload-identical
  to `kimi-k3`'s, so a future green row pins the converted path against the
  template, **not** source parity; and no gate at all observes the DSA indexer,
  whose selection is dormant at the canonical 2048-token protocol. Debt,
  budgets and how to close: `docs/OPEN_TASKS.md` §R17 (P1–P5).
- **Qwen3.5-35B-A3B** was audited on 2026-11-04 (it had been listed under §3 as
  "no converted tree" while its 19 GB tree had been in the vault since
  2026-10-01): SelfCheck Paris ×3 bit-exact (`logits_hash f4c91be5f2206d56`,
  top-1 11751), FSI/CODE/DET 3/3 each with DET `deterministic=true`. Its two
  benchmark rows were stale in opposite directions and were re-seeded — `perf`
  170.10 → 159.81 (the accepted overflow-proof SwiGLU cost its two 35B-A3B
  siblings already carry) and `r3` 13.78 → 77.56 (a superseded strict-mode value,
  5.6× below what the same binary does) — and the missing
  `qwen_moe.router.decode` budget for `rtx 5090` is now recorded —
  [`open-tasks/2026-11-04-qwen35-parity-and-open-tasks-hygiene.md`](open-tasks/2026-11-04-qwen35-parity-and-open-tasks-hygiene.md).
- ‡ **deepseek-v4.1-flash**: the Paris SelfCheck case passes, and since
  2026-11-07 so does the cooperative-cancel case in the same binary. That case
  used to fail (`mid-generation abort: compressor state reset failed`) because a
  cancelled request never recorded its TTFT event and left
  `cudaErrorInvalidResourceHandle` in the thread's last-error state, which the
  **next** request then reported at an unrelated site; root cause and fix:
  `docs/OPEN_TASKS.md` §A2, which also records that the case had stopped running
  at all when the selfcheck driver was unified (§G5).
  Two further corrections, both measured 2026-11-07:
  **CODE is 1/3, not 2/3.** CODE-01 answers with prose instead of the JSON
  envelope (extracted empty) and CODE-03 appends a stray `?` to the regex. The
  same two cases are red on the **pre-refactor** binary built 2026-11-06 17:08
  (`/tmp/pre_refactor/`, string-checked to predate the shared driver), so this is
  a matrix error, not a migration regression.
  **The Paris hash is `b759bc84b820b4de`, not `0ab7077b529eaa3b`,** because of a
  deliberate fix: `total_steps` was `prompt_len + max_gen`, which produced
  `max_gen + 1` tokens (the streaming control run reported 25 for a 24 budget)
  while every other family produces exactly the budget. Reverting just that line
  reproduces `0ab7077b529eaa3b` bit-exactly, which is how the delta was attributed.
  The FSI and DET grids are unchanged by it (both re-measured after the fix).
- **Qwen3.8-Flash-Next** was re-verified end to end on 2026-11-04 (every stage,
  real weights): SelfCheck Paris ×3 bit-exact (`logits_hash 2e3bcd090441ad65`,
  top-1 11751) plus the family's EOS and cross-instance gate, FSI/CODE/DET 3/3
  each, native tool round-trip green. Framing is now template-exact for **every**
  qwen member, not just this one: `render_content|trim` (message content only —
  never tool definitions, parameter names or argument values) and jinja `tojson`
  tool serialisation are unconditional in the shared codec, and only the three
  genuinely per-family fields live in `QwenRenderPolicy` (`enable_thinking`, the
  3.8 `preserve_thinking` default `history_think_block`, and its
  `suppress_empty_system` guard). Pinned against each checkpoint's own
  `chat_template.jinja` in `test_qwen_tool_framing` and, for the model's actual
  policy, in `test_qwen_moe_exp_model`; all six members' real-weight tool
  round-trips are green on that wire — [`open-tasks/2026-11-04-qwen-template-fidelity.md`](open-tasks/2026-11-04-qwen-template-fidelity.md).
  Throughput is expert-cache **capacity** bound
  (43.39 perf / 33.91 r3 t/s at 5350/4319 slots; hit rate 0.86), and the
  section that tracked it left the live list when it closed —
  [`open-tasks/2026-11-04-qwen38-flash-next-lifecycle.md`](open-tasks/2026-11-04-qwen38-flash-next-lifecycle.md)
  §6.
- **GigaChat3.5-432B-A28B-Reasoning** landed green on all four gates in its
  2026-10-31 session (241 GB tree, 219 GB of routed experts pinned, 26.2 GiB
  resident). Its goldens are **template-derived** — the 432B FP8-block-128
  vendor reference is multi-GPU and the BF16 body (864 GB) exceeds this host's
  RAM — captured with the checkpoint's own `chat_template.jinja` and a 1536-token
  budget (FSI-02's reasoning trace overruns 512). SelfCheck is Paris ×3
  bit-exact (`logits_hash 2743ee1c26f859d5`, top-1 19904) and the native
  chatml-v5 tool round-trip returns `get_weather {"city":"Paris"}`. The
  tokenizer moved to `tokenizer_kind 3` (o200k case-run) with a 30/30 parity
  golden; the previous kind-0 split mis-split mixed-case identifiers. Perf by
  the harness: **11.32 t/s (perf) / 11.10 (r3)** at 2048 —
  `docs/model-reports/2026-10-31-GigaChat3.5-432B-A28B-Reasoning.md`.
- **Granite-Switch DET-TEST-02 is the DET red.** The source CPU-BF16 oracle
  itself answers `CRITICAL` where the prompt's Expected Template is
  `CATASTROPHIC` (capture logged the disagreement); source and converted agree
  3/3 deterministically, so this is a source/prompt mismatch, not a 4-bit flip.
  See `docs/OPEN_TASKS.md` §R10.
- **medgemma-2-e4b-it DET-TEST-02 is the same cell on BOTH profiles.** The `int8-w8a16`
  row (Orin NX, `34e0ac94296b2fdb`) reproduces what the nvfp4 row records:
  `CRITICAL` where the template says `CATASTROPHIC`, deterministic across 3 runs.
  The fork is a source preference (+0.750 logits), both words satisfy the prompt's
  own "begins and ends with C" constraint, and the golden was not rewritten. Two
  profiles on two devices answering the same way is evidence about the SOURCE, not
  about the encoding.
- The Pro FSI-02 red is an instruction-following deviation, not a
  numeric one: the prompt requires the symbolic form
  `Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`,
  and the model inlines the constants instead
  (`Balance_Alpha=((100000000*1.083541-0.0005)*83.152402-0.0005)*0.011104-0.0005`);
  FSI-01/03 pass and CODE/DET are 3/3. Its goldens are **template-derived**
  (authored Expected Template, Pro's own `encoding_dsv4.py` framing), because
  the TP-4 FP8 source runner cannot execute on this card — they pin the
  converted path only, not source parity (`docs/OPEN_TASKS.md` §R3).
- MiniMax-M3's FSI-01 red is the same class again: the prompt's Expected
  Template is `PV=CF*((1-exp(-r*n))/(1-exp(-r)))` and the model answers the
  annuity-**due** variant `PV=CF*(1-exp(-r*n))/(1-exp(-r))*exp(r)`. Its goldens
  are **template-derived** (the 428B BF16 source has no 32 GB-card execution
  path), and the converted path is additionally pinned by a host
  re-implementation over the source safetensors
  (`tools/minimax_reference.py`: same greedy continuation) plus a per-layer
  oracle against the checkpoint's own HF modeling code
  (`tools/minimax_hf_layer_oracle.py`). See `docs/OPEN_TASKS.md` §R4.
- MiniMax-M3.1-Flash (the sibling of MiniMax-M3: theta 1e7, MSA on every
  layer, pre-quantized MXFP8+NVFP4 source) landed green on **all four gates**
  in its 2026-10-31 session, each run serially. Its goldens are
  **template-derived** like M3's (the 428B QAT source has no 32 GB-card
  execution path), captured with the M3.1 tokenizer + `chat_template.jinja`
  (`input_ids` differ from M3's by the new system prompt / model-id suffix).
  SelfCheck is bit-exact across three adaptive-thinking cycles
  (`logits_hash 2daad7a5ba024549`) — the answer lands after the model's own
  `<mm:think>` block, so the probe window is 192 tokens. Perf by the harness:
  6.23/6.18 t/s at 2048 — `docs/open-tasks/2026-10-31-minimax-m31-flash-ingest.md`.
- Hy-SimulMT-30B-A3B (the sibling of Hy-Memory with the same text backbone)
  is PASS on SelfCheck and declared debt on the three QA gates: it is a
  translation model, and the measured source output for those prompts is a
  summary (or immediate EOT), not an answer. The serving contract (the
  checkpoint's own direction directive, auto-selected from the source script)
  is pinned by a real-weight bidirectional test — `docs/OPEN_TASKS.md` §R11.
- Hy-Memory-30B-A3B landed green on all four gates with **source-derived**
  goldens (`tools/hy_v3_oracle.py` assembles the fused expert tensors the stock
  HF class expects; the 60 GB bf16 source runs on CPU). FSI-02 answers the
  numeric form, which is exactly what the source answered, so the golden is
  source parity rather than a template match. See `docs/OPEN_TASKS.md` §R5.
- The dense Gemma-4 member is the last red, and it is understood rather than
  mysterious: FSI-01 is a template near-tie where the dense body needs ~8 bits
  on *every* linear (33.7 GiB resident, over this card). Every partial
  placement that fits was measured and moves *away* from the source —
  `docs/OPEN_TASKS.md` §R and
  `open-tasks/2026-10-24-gemma4-moe-residual-plane-closed.md` §5.
- **Inkling-2-Small** is green on all four gates with **template-derived**
  FSI/CODE/DET goldens — the source is 594B with its own NVFP4/MXFP8 stack and
  needs 500 GB of aggregated VRAM, so it cannot be executed here (the same
  deviation GLM-5.3-Flash records). It is also the family whose red gate turned
  out to be a CONVERSION defect that every byte-level check and both of my
  references reproduced: the checkpoint's fused `w13_weight` is row-interleaved
  and the converter split it in half, which cost the model its knowledge
  (perplexity 12 881 -> 30.4 after the fix). See
  `docs/model-reports/2026-11-15-Inkling-2-Small.md`.
- **Nibbling** (2026-12-26) is the Inkling-2-Small post-train with a
  per-expert source layout, all-NVFP4 routed experts (including layers 40–47
  requantized from MXFP8) and resident dense NVFP4 base + residual planes.
  SelfCheck is 3× bit-exact (`6134d5a7c9941f9d`) with top-1 `200001` (the
  `<|message_model|>` marker) and `Paris` inside the 32-token answer window;
  FSI/CODE/DET are template-derived because the 594B source cannot run on this
  32 GiB card. FSI uses `answer_start_token_id=200004` and measured budgets
  1024/768/512; TOOL uses a Nibbling-specific system example to omit
  unrequested optional arguments. See
  `docs/model-reports/2026-12-26-Nibbling.md`.
- **Inkling (base)** is green on all four gates with **template-derived**
  FSI/CODE/DET goldens (952B pure-BF16 source, not runnable locally). The SAME
  row-interleave defect recurred on the routed `w13_weight` (the release
  `Interleave(dim=1)` de-interleaves it; the converter split it in halves) and
  was caught the same way — the release modelling code driven on real weights
  is the only oracle that sees it. The base release additionally forces an
  **FP32 residual stream**: its residual genuinely reaches ~1e6 by the deep
  layers (the model's own bf16 behaviour), overflowing FP16 at five points
  (residual, residual-path convs, expert/shared down GEMV, wo projection).
  Knowledge sanity perplexity **3.84**; framed-Paris generation answers
  "The capital of France is **Paris**." after an inline-reasoning span. CODE
  uses `answer_start_token_id=200004` (`<|content_text|>`) to cut to the final
  answer. See `docs/model-reports/2026-11-18-Inkling.md`.
- gemma-4-26b went green in this session (second NVFP4 plane on attn + dense
  MLP, routed experts left 4-bit): FSI/CODE/DET were 1/3, 2/3, 3/3 before.
- ‖ **hy4-flash**: the row's first measurement, 2026-11-24. `framed` because the
  checkpoint is a chat model (its template renders `<｜hy_start:opensource｜>` and
  the model continues a bare fragment instead of answering it). The hash is
  under `FastMathMode::kOff` with `selfcheck_max_gen=8`, three cycles, all three
  bit-identical. FSI/CODE/DET are `template` goldens (`tools/{fsi,code,det}_prompts.json`
  canonical answers + ids from the checkpoint's own chat template with
  `reasoning_effort=no_think`): the source *runs* — `tools/hy4_flash_reference.py`
  drives transformers PR #50903 and was used to validate the stack layer by layer
  — but its decode is full-prefix and costs ~6 min/step, so a 512-token
  generation is not affordable. FSI-02 is the same failure this family shows
  elsewhere: the model substitutes the prompt's numeric rates where the canonical
  template is symbolic, which is instruction-following, not arithmetic. The three
  stages came up only after the iHC post-term defect was fixed — before that the
  model produced a degenerate bracket loop
  (`docs/open-tasks/live/models/hy4-flash.md` H1).

- **feynman-0-flash** (BenchFlow's agentic-RL fine-tune of GLM-5.3-Flash;
  sibling variant, re-declared passport `lsxcommon::glm_moe_feynman::frozen`,
  BF16 merged-LoRA source, 171 GB NVFP4 artifact, `mask=35`) was measured on
  2026-12-14 on the RTX 5090 AOCC Release tree:
  SelfCheck Paris ×3 bit-exact, `logits_hash 489da843260a38aa`, top-1 785;
  native GLM tool round-trip `get_weather {"city":"Paris"}`; cooperative cancel
  and streaming green; **FSI 3/3, CODE 3/3, DET 3/3 (`deterministic=true` over
  three runs), MCP 3/3 byte-exact.** Its goldens are **template-derived** —
  `glm5_next` has no model class in transformers 5.15.1, so the source cannot
  run locally (the GLM-5.3-Flash precedent) — and their `input_ids` are
  byte-identical to the parent's goldens because the tokenizer files are
  md5-identical and the chat template renders the same frames on the served
  conversation surface. CODE-TEST-01 was initially red on an **echo-cut order
  defect** in the shared CODE harness (the model answered correctly, echoed the
  prompt, then hallucinated a second `</think>` + mutated answer inside the
  echo, which the "last reasoning close" rule kept); fixed test-first in
  `selfcheck::CutPromptEcho` (`code_selfcheck.cpp` had a private stale copy that
  was replaced by the shared implementation), all 132 committed CODE goldens
  re-extract unchanged.
- § **deepseek-v4.1-flash-1017** (the 1017 update of the V4.1 checkpoint;
  sibling, so it reuses the parent's converter/loader/kernels/pipeline and owns
  a re-declared passport) was measured serially on 2026-11-22 on the AOCC
  Release tree, 294 GB tree:
  SelfCheck Paris ×3 bit-exact, `logits_hash 94974df500455a90`, top-1 11111;
  native DSML tool round-trip `get_weather {"city":"Paris"}`;
  cooperative cancel green (the §A2 class the parent's row records);
  **FSI 3/3, DET 3/3 (`deterministic=true` over three runs), CODE 2/3.**
  Its goldens are **template-derived** — the 552B FP8/FP4 tilelang reference
  targets 2×80 GB and cannot execute on one 32 GB card — so they pin the
  converted path only, never source parity, exactly like the parent's.
  The CODE red is a **measurement artifact, not a wrong answer**: CODE-TEST-03
  asks for a regex and the model answers `\b[A-F0-9]{4}\b`, which is the same
  PCRE expression as the template's `\b[0-9A-F]{4}\b` (character-class member
  order carries no meaning), while `ExtractCodeAnswer`'s literal anchor is
  `[0-9A-F]`, so it extracts `''` and reports a failure. It is recorded red
  rather than papered over: a canonicalizing extractor is an **instruments**
  change that must re-measure all 43 rows' CODE gates, and it is filed as
  [`open-tasks/live/instruments-and-guards.md`](open-tasks/live/instruments-and-guards.md)
  §I1 instead of being smuggled in under a model row.
  Perf by the harness at the canonical 2048-token protocol: **16.27 t/s
  (perf and r3), TTFT 488 ms, 231 W** — the parent's shape (16.43 perf), which
  is what an identical geometry with re-trained weights should produce
  (`docs/model-reports/2026-11-22-DeepSeek-V4.1-Flash-1017.md`).
- ¶ **deepseek-v4.1-flash-1214** (the 2026-12-14 update; sibling with a
  re-declared passport; config/tokenizer/`inference/model.py` byte-identical to
  1017, tensor headers identical, re-trained payload) was measured serially on
  2026-12-15 on the AOCC Release tree, 315.3 GB NVFP4 tree (`mask=51`,
  f32|bf16|fp8|nvfp4):
  SelfCheck Paris ×3 bit-exact, `logits_hash 4d4390ed84858935`, top-1 11111;
  native DSML tool round-trip `get_weather {"city":"Paris"}`; cooperative
  cancel and streaming green; **DET 3/3 (`deterministic=true` over three
  runs), FSI 1/3, CODE 2/3, MCP 1/3.** The three red gates are **model
  behaviour, not conversion defects**: a source spot-check decodes layer 0 and
  global pinned tensors byte-identical to the checkpoint, expert packed weights
  identical, and every expert scale pair exact via the global-scale shift
  (tools verified against `deepseek-ai/DeepSeek-V4.1-Flash-1214`); the
  checkpoint's own reference stack targets 2×80 GB so the goldens are
  template-derived like the parent's. FSI-01/02 never close the thinking block
  within the 512-token budget (a 2048-token sweep also fails: the CoT loops on
  the Expected Template's parentheses), so the extractor latches onto the
  reasoning echo — the same class the parent's `Q` records. CODE-01 emits the
  JSON object missing its final brace; CODE-02/03 pass. MCP-01 emits
  `tools/all` for `tools/call` and MCP-02 emits `schema://fsi/asel/three.json`
  for `schema://fsi/basel_three.json` (single-token template-copy slips);
  MCP-03 is byte-exact. All reds are left recorded, no golden rewritten.

### 1a. MCP payload verdicts (measured 2026-11-28)

| model (artifact) | MCP-TEST-01 | MCP-TEST-02 | MCP-TEST-03 | byte-exact vs template |
|---|---|---|---|---|
| phi-4 (`microsoft/phi-4/nvfp4`) | PASS | PASS | PASS | yes — the payload is fenced in a ```json block and otherwise identical |
| qwen3.5-9b (`Qwen/Qwen3.5-9B/nvfp4`) | PASS | PASS | PASS | yes — emitted bare, no fence |
| gemma-4-12b-it (`google/gemma-4-12B-it/nvfp4`) | PASS | PASS | PASS | yes — emitted bare, no fence |
| nibbling (`baselabs/nibbling/nvfp4`) | PASS | PASS | PASS | yes — extracted minified payload is byte-exact; the surrounding reasoning text is not gated |

The first three rows reproduce the committed template exactly, which is why the
byte-exactness flag is `yes` on both even though they disagree on fencing: the
flag compares the extracted payload, not the surrounding stream. A re-keyed
golden still passes with the flag `no`, and a one-token protocol error fails and
names the field (`error.code: -32601 != -32602`).

Nibbling's row is the same contract with a reasoning preamble: the extracted
JSON documents are exact, while the surrounding stream is not gated.

### 1b. TOOL contract verdicts (measured 2026-12-22)

| model (artifact) | TOOL-TEST-01 | TOOL-TEST-02 | TOOL-TEST-03 | determinism |
|---|---|---|---|---|
| mistral-5-nano-95b (`mistralai/NemoChonk-Nano-95B-A7B-Preview/nvfp4`) | PASS — `get_weather_alerts {"city":"Paris"}` | PASS — `get_hourly_forecast {"city":"Paris","hours":12,"units":"metric"}` | PASS — tool result returned, final answer EOS-terminated, no repeated call | 3/3 runs per case, token-identical |
| nibbling (`baselabs/nibbling/nvfp4`) | PASS — `get_weather_alerts {"city":"Paris"}` | PASS — `get_hourly_forecast {"city":"Paris","hours":12,"units":"metric"}` | PASS — tool result returned, final answer EOS-terminated, no repeated call | 3/3 runs per case, token-identical |

TOOL-TEST-01/02 are exact about keys and JSON types; TOOL-TEST-03 gates loop
closure, so its first call may carry the optional `units` argument. The stage
is required for every generative model; the legacy single-`get_weather` hook
is removed. 50 goldens are committed; 15 rows carry `golden_debt.tool`
(declared in their manifests).

## 2. Converted tree present, **no committed golden** — declared debt (FSI/CODE/DET SKIP or measured red)

| model | SelfCheck | FSI | CODE | DET | why |
|---|---|---|---|---|---|
| mistral-small-4-119b | PASS | 1/3 | 0/3 | 0/3 | the three gates were **run** on 2026-11-06 with prompt-derived goldens and measured, not SKIPped; they stay declared debt because a prompt-derived expected value cannot establish parity. The model is coherent but off-format (DET is deterministic across three runs). A source-faithful golden is blocked by the checkpoint's tensor names/expert layout (50 missing / 3118 unexpected vs `Mistral4ForCausalLM`), not by its config — `docs/OPEN_TASKS.md` §T.1, tool `tools/mistral_small4_oracle.py` |
| flint | PASS | SKIP | SKIP | SKIP | source runs only on CPU (`tools/flint_oracle.py`, ~3-5 s/token); the capture set is hours long. The converted model is additionally parity-limited: the 4-bit routed-expert plane is the dominant residual error (an 8-bit expert set needs +21 GB, the card has ~9 GB free) — `docs/OPEN_TASKS.md` §R6 |
| beam | PASS | SKIP | SKIP | SKIP | the 934 GB BF16 source (501B) exceeds this host's 750 GB RAM, so the reference cannot be loaded for a capture; kernel parity + SelfCheck are the instruments. Two real-weight defects (the lost `<|call|>` stop id and a reserved-id decode failure) were found and fixed — `docs/OPEN_TASKS.md` §R8 |
| nemotron-ultra-550b-a55b | PASS | 2/3 | PASS | PASS | separate lineage from the 30B Lightning sibling (own passport, converter, loader, kernels, pipeline, tool codec). Paris x3 bit-exact, `logits_hash bd82916c6550a2df`, top-1 6993; native tool round-trip `get_weather {"city":"Paris"}`; DET 3/3 deterministic. FSI 2/3 committed: **FSI-01 is excluded in writing** because the model appends `*exp(r)` to the form that is already the annuity-due expression (8.7% high at r=0.0835) -- the same deviation the 30B sibling records in `docs/OPEN_TASKS.md` R13, measured here rather than inferred (the fixture carries the exact output). Goldens are template-derived: the 1.1 TB BF16 source cannot be assembled in 750 GB, so source fidelity rests on the slice oracle (`tools/nemotron_ultra_oracle.py`: real layers 0-7, engine vs reference per layer within the measured 4-bit noise) |
| ling | PASS | SKIP | SKIP | SKIP | source is 560B BF16/FP8 with GPU-only FLA KDA kernels; no oracle runnable on one RTX 5090 (a CPU reference was used for single-token probes only). Per-expert global scales + the official SwiGLU clamps were required for a coherent answer — `docs/OPEN_TASKS.md` §R7 |
| step-5-preview | PASS | SKIP | SKIP | SKIP | converted tree present (317 GB, Paris x3 bit-exact, native tool round-trip green); the 606 GB FP8 source oracle (reference `inference/` stack) needs 4x B300 / 8x H200 per the model card, so no source golden can be captured here. The DSA indexer is stored-not-applied (dense-equivalent at <=4096 tokens) — `docs/OPEN_TASKS.md` §R9 |
| hy-simulmt-30b-a3b | PASS | SKIP | SKIP | SKIP | zh<->en simultaneous translator: the source summarises/translates the FSI/CODE/DET bodies instead of answering (two emit EOT immediately), so no source-faithful golden can be extracted; instruments are SelfCheck (translation direction) + a real-weight bidirectional translation test — `docs/OPEN_TASKS.md` §R11 |
| deepseek-v4-flash | PASS | SKIP | SKIP | SKIP | the tree exists (so this is the §2 shape, not §4's "neither"); its three stages SKIP for a golden, not for a tree, and the goldens are declared debt. It was listed under §4 for a day — moved here 2026-11-07 by the vault audit, which is the third time the §4 heading has disagreed with the disk |
| kimi-k2.7-code | PASS | SKIP | SKIP | SKIP | 542 GB tree, 23040 experts; SelfCheck passes on real weights (Paris, tok 17374, 3 cycles identical) and the per-layer reference oracle is green (relL2 0.0034 layer 0 / 0.1226 layer 60, cos ≥ 0.9925). FSI/CODE/DET are declared golden debt (`docs/OPEN_TASKS.md` §R2 K1): the 581 GB `compressed-tensors` source has not been run for a capture |
| nemotron-3.5-lightning-30b-a3b | PASS | 2/3 | 2/3 | 1/3 (det 3/3) | BF16 distribution, converted 2026-11-13. Tree 18 GB, Paris x3 bit-exact `logits_hash 0dba89277c5d1250` top-1 6993; tokenizer 22/22; tool round-trip `get_weather {"city":"Paris"}`; 127.31 t/s (r3 121.16). The goldens have the strongest provenance in this corpus: the checkpoint loads in `transformers` 5.15.1 directly, so all three were captured from the EXECUTED source (9/9 template-exact, 363-1358 tokens each) rather than reconstructed or template-derived. The rows are red on the CONVERTED tree with a measured mechanism: every case runs to its **token budget** (the raw ends mid-repetition) while the source stops at 363-1358 tokens; it re-emits `</think><answer>`, so FSI-02 / CODE-02 / DET-01+03 extract a truncated fragment or nothing, and the verdict is budget-sensitive (FSI-03 passes at 2048, fails at 3072). Residual plane is the documented lever, not taken - `docs/OPEN_TASKS.md` R20 |
| cosmos-edge | PASS (x3, `5a15463afa4eef20`) | SKIP | SKIP | SKIP | the text (Reasoner) tower of nvidia/Cosmos3-Edge converted to a 3.66 GiB bf16 artifact (no FP4 exists on sm_87); the ONLY gate that could be measured green on this board's source. Paris x3 bit-exact, top-1 1784, `The capital of France is Paris.`; perf seeded by the harness at 5.25 t/s (5.26 bit-exact), ttft 966 ms, 2048 tokens, 3740 MiB resident. FSI/CODE/DET are declared debt with a MEASURED reason, not a skipped one: the 4B source degenerates into a repeating run inside ~40 tokens on all nine prompts (raw captured with tools/cosmos_oracle.py and quoted in the report), so no formula, program or single-token answer exists to pin. MCP was run and is measured RED (0/3) for the same reason — the source answers a JSON-RPC request with a markdown fence and a byte-repeat run. The real-weight tool round-trip is red too: the model emits `<parameter=city="Paris">` where the template wants `<parameter=city>` + newline, which is a property of this checkpoint (the host framing test proves render+parse) — `docs/model-reports/2026-11-29-Cosmos3-Edge.md`. **All of the above is the sm_87 (Jetson Orin NX) profile.** The Blackwell `nvfp4` profile of the same checkpoint is a SEPARATE artifact and its SelfCheck is measured RED (top-1 1044, logits_hash `f6861c8882b701ce`): the probe's deciding token is a 0.18-nat tie between `The` (1784) and `th` (1411) in the bf16 tree, while the 4-bit body perturbs the logits by std 0.19 — the noise exceeds the margin. Measured on an RTX 5090 (sm_120), 2026-11-29 |
| nemotron-3.5-lightning-30b-a3b-nvfp4 | PASS | SKIP | SKIP | SKIP | the source IS runnable now — `tools/nemotron_nvfp4_oracle.py` dequantizes the ModelOpt checkpoint (W4A16_NVFP4 experts + FP8 mixers) to a CPU BF16 `NemotronHForCausalLM` and it answers FSI 3/3 per the Expected Template — but the converted tree does not reproduce them (FSI-01 extracts `PV=CF*(1-exp(-r*n))/(1-exp(-r))*exp(r)`, FSI-02/03 emit fenced/repeated bodies), and CODE-TEST-01 / DET-TEST-01/02 make the SOURCE echo the prompt body, so no source-faithful CODE/DET golden can be extracted. Gates stay debt with these measurements; the FSI gap is the 4-bit body precision item in `docs/OPEN_TASKS.md` §R13 |

Both are recorded in the golden-debt list (§K) rather than left to look green.

`mistral-large-4-1t` (2026-11-02) is the third shape: the parity goldens are
**template-derived** (the 988 GB FP8 source is a multi-node FP8 runner and
cannot execute on this card), `expected` comes from each prompt set's own
Expected Template, and the goldens are committed — so the stages RUN rather than
SKIP. All four gates are green: SelfCheck x3 bit-exact, FSI 3/3, CODE 3/3, DET 3/3
with byte-identical streams. The first runs read CODE/FSI as red because the
model reasons inline and its `[THINK]`/`[/THINK]` markers are special ids that
the decoder drops; two opt-in extraction knobs (default off) cut the chain by id
and both final answers are correct — provenance and the trap are recorded in
`docs/OPEN_TASKS.md` §R14.

## 2b. flint — measured engine-vs-source agreement (no golden yet)

`tools/flint_oracle.py` (CPU, BF16, built on the HF Qwen3-MoE primitives plus the
vendor's five deltas) is the external oracle. On the control prompt the
converted engine reproduces the source's greedy continuation token-for-token for
32 steps. On a 160-token tool prompt the top-1 token agrees at prefixes 8/16/32
but diverges at ~64 (engine `4067` vs source `3705`), with first-step logit
deltas of 1-4. The dense-side residual plane (attention + dense MLP + shared
expert) closed part of that gap (prefix 56: top-1 logit -3.70 -> -0.99; prefix
160: -2.10 -> -1.06); the remainder is the routed-expert 4-bit error. This is a
**measurement**, not a pass: the FSI/CODE/DET rows stay SKIP until a capture
fits the budget and the expert precision question is settled.

## 2c. beam — real-weight verification (no golden)

The converted tree (265 GB) exists and SelfCheck answers Paris with the Harmony
framing; the real-weight native tool round-trip returns
`get_weather {"city":"Paris"}` (verified 2026-10-31). The numeric contract is
pinned per kernel against `beam_moe_device_math.h` (plain/per-head RMSNorm,
rotate-half RoPE, NoPE SSMax, sliding-window bounds, group-limited sigmoid
router with correction bias, per-head attention gate, depth-scaled residual,
softcap). FSI/CODE/DET stay SKIP: the BF16 source (934 GB) cannot be loaded in
750 GB of host RAM, so there is no oracle to capture from — a declared debt, not
a pass. Perf is also open (Debug-only observation; rows must come from the
Release harness; now seeded at **1.61 t/s (perf) / 1.60 t/s (r3)**, TTFT ≈27 s,
2048 tokens) — `docs/OPEN_TASKS.md` §R8.

## 3. Golden present, **no converted tree** — SKIP (needs the vault, not a code fix)

**2026-11-04:** both former members were audited and moved into §1
(`qwen3.5-35b-a3b`, 19 GB tree in the vault since 2026-10-01, all four gates
green; and `deepseek-v4.1-flash`, 294 GB tree, SelfCheck green, FSI/CODE red as
recorded in `docs/OPEN_TASKS.md` §Q, and its cooperative-cancel case RED — §A2
there).
**2026-11-05:** empty again. `kimi-k3.1-pro` was the last member; its 1.5 TB tree
was converted that day and the row moved into §1 (SelfCheck green, the parity
sweep declared debt). A row in this section SKIPs (ctest exit 4) and must never
be read as a pass.

| model | SelfCheck | FSI | CODE | DET | why |
|---|---|---|---|---|---|


## 4. Neither — SKIP

Re-audited 2026-11-07 against the vault (`<models_dir>/<vault dir>/logestix/model.index.json`
for all 36 manifests: 26 trees, 24 of them in §1). Every entry here is now checked
against the disk rather than inferred:

| model | tree | goldens | note |
|---|---|---|---|
| `glm-5.2` | no | no | never converted on this host |
| `mimo-v2.6-flash-rl` | no | no | never converted on this host |

`gigachat3.5-432b-a28b-reasoning` moved out of this section on 2026-10-31 (241 GB
tree, all four gates measured) and its row in §1 still carries those verdicts —
but the tree it was measured on **no longer exists** (it was converted under
`/mnt/fast_storage/tmp/` and cleaned), so §1's reproducibility note applies.
`deepseek-v4-pro-0813` moved out on 2026-10-26 (838 GB tree, SelfCheck Paris x3
bit-exact) and is in the same position: the verdict is history, the tree is
gone.

`kimi-k2.7-code` and `deepseek-v4-flash` are in §2's table, not here: both have a
converted tree and a passing SelfCheck, so "neither" was never true for them —
their three parity stages SKIP for a **golden**, not for a tree, and those goldens
are declared debt. Audit 2026-11-07 by checking
`<models_dir>/<vault dir>/logestix/model.index.json` for all 36 manifests: 26 have
a tree, 24 of those were in §1, and the six that were neither in §1 nor in §2 are
what this section's rows had been hiding. The capture for kimi-k2.7-code must come
from the source,
never from the engine. Verification record:
`docs/open-tasks/2026-10-26-kimi-audit-verification.md`.

## Decision models — DECSelfCheck

A decision model (`dec` stage in its manifest) scores options in one
bidirectional read and returns no generated tokens, so the generative
SelfCheck/FSI/CODE/DET/MCP surface does not apply. Its gate is **DECSelfCheck**:
three bit-identical runs per case (`logits_hash`), expected verdict, confidence
threshold, forbidden-option bound, option-order swap, question-order rotation
and shared-layout invariance — all at `FastMathMode::kOff`.

| model (passport) | DECSelfCheck | evidence |
|---|---|---|
| nemotron-3.5-decision-8b | **PASS 3/3** (x3 bit-identical each) | NVFP4 with one residual plane on all 7 projections: DEC-TEST-01 `true` p=0.997006 (BF16 0.996925, delta 0.000081) hash `b809c20dffdc762b`; DEC-TEST-02 level 1 (conf 0.924600 vs BF16 0.914530, delta 0.010070; P(2)=0.000355) hash `a8b070bc63dd6c57`; DEC-TEST-03 `native_edge_c20_engine` conf=0.996468 (BF16 0.996430, delta 0.000039) hash `7cea15833aabc02d`, option-swap/rotation/own-vs-shared layouts all pass; source confidence/probabilities checked with `max_source_delta=0.02`; tree 10 514 675 478 B, 71 planes, mask 34, `--verify` clean. `int8-w8a16` on RTX 5090 (same source-value contract): DEC-TEST-01 `true` p=0.997037 hash `f2a5de2244942263`; DEC-TEST-02 level 1 (conf 0.928332, source delta 0.013802; P(2)=0.000350) hash `3073ad58f0fd2ba8`; DEC-TEST-03 `native_edge_c20_engine` conf=0.996440 hash `3e0e0919b25bb362`; 9 593 519 898 B, 37 planes, mask 10, `--verify` clean |

## Reproduce

```bash
# 1. the real verdicts (the §1 rows: a tree AND goldens), one at a time
ctest --test-dir build/linux-release-znver4-aocc --timeout 1500 -R \
  "alice.*selfcheck|gemma_(moe|dense).*selfcheck|glm_moe_flash.*selfcheck|\
granite_dense.*selfcheck|nemotron_moe_nvfp4.*selfcheck|ornith_moe.*selfcheck|\
phi_dense.*selfcheck|qwen_dense.*selfcheck|qwen_moe.*selfcheck|\
xing_moe.*selfcheck|gigachat_moe.*selfcheck"

# 2. the debt rows (SelfCheck only; the three parity stages SKIP by design)
ctest --test-dir build/linux-release-znver4-aocc -R "mistral.*selfcheck"

# 3. the families with neither tree nor golden (§4) — all SKIP, which proves the
#    SKIP is the vault and not the code
ctest --test-dir build/linux-release-znver4-aocc -R \
  "glm_moe_selfcheck|mimo_moe_selfcheck|nemotron_moe_selfcheck"

# 3b. tree present, golden absent (§2 shape): kimi-k2.7-code runs SelfCheck and
#     SKIPs the three parity stages.
ctest --test-dir build/linux-release-znver4-aocc -R \
  "kimi_moe_selfcheck|deepseek_moe_v41_selfcheck"

# 3c. every SelfCheck in the §1 table. The path now comes from the manifest row
#     (`manifest_query::ModelRoot` → `<artifact root>/<org>/<model>/<profile>`,
#     with the row's `vault_env` override), so no per-family override is needed —
#     the old per-family files defaulted to the retired
#     /mnt/llm_models/models path and SKIPped silently, which is how the
#     deepseek-v4.1-flash cancel defect stayed invisible for weeks.
#     `--print-selfcheck-targets` is derived from the manifests, not typed by hand:
#     the 2026-11-07 audit found a hand-written filter that omitted 15 of the 37.
timeout 9000 ctest --test-dir build/linux-debug -j1 -R \
  "^($(python3 tools/gen_model_manifest.py --root . --print-selfcheck-targets \
        | paste -sd'|'))$"

# 4. the harness' own self-tests (no model): formula extraction/canonicalisation
ctest --test-dir build/linux-release-znver4-aocc -R \
  "test_(fsi|code|det)_selfcheck"
```

The parity stages share one rule: the golden is captured from the source
safetensors and is **never reconciled** to make a conversion pass. When a gate
goes red the question is which instrument is missing, not how to rewrite the
expectation (`docs/OPEN_ENDEDNESS.md`).
