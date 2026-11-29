# nvidia/Cosmos3-Edge — text (Reasoner) tower ingestion report (2026-11-29)

## Publish-ready post

**What was converted.** `nvidia/Cosmos3-Edge` is not a language-model
checkpoint: it is an omni-modal world model shipped as a `diffusers`
`Cosmos3OmniPipeline`, in which ONE joint transformer carries two pathways — an
autoregressive *understanding* (text) stream and a diffusion *generation* stream
— next to a SigLIP-style vision encoder and a Wan-2.2 VAE. 8.6 GB on disk, 549
transformer tensors, all BF16.

This ingestion takes **the text pathway only** and runs it natively on a
NVIDIA Jetson Orin NX 16 GB (sm_87, JetPack 6.2.1, CUDA 12.6, stock 15 W
profile). The result is a **3.66 GiB** artifact holding 171 tensors; the 961
tensors that belong to the generation pathway, the vision encoder, the VAE and
the action/timestep heads are stripped **and counted** — `model.index.json`
carries a `deferred` block naming each group (`gen_pathway` 313,
`vision_encoder` 443, `vae` 196, `time_embedder` 4, `action_head` 5), because a
strip nobody counted is a strip nobody can audit.

**Why `bf16` and not 4-bit.** GA10x (sm_86/sm_87) has no FP4 and no FP8 tensor
core. A 4-bit artifact would be a file this silicon *cannot execute*, and the
engine's admission gate refuses such a tree by design (a codec that is merely
software-decodable is never admitted). The 3.66 GiB bf16 profile is therefore a
hardware requirement, not a quality preference: it is the most-compressed
encoding this board runs natively.

**What the checkpoint forced into the engine.** The text tower is a plain
28-layer GQA decoder, and the four things that would silently break a
transformer-shaped assumption are all bookkeeping details:

1. **`hidden_size == num_attention_heads · head_dim` by coincidence** (2048 =
   16·128). RoPE rotates over `head_dim`, so the rotary dimension is pinned as
   `head_dim` and never re-derived from the hidden width.
2. **relu², not SwiGLU.** `down(relu(up(x))²)` with **no gate projection** — a
   family that looks for `gate_proj` finds nothing and must not invent one.
3. **RMSNorm is a float32 function.** Variance *and* the learned gain multiply
   happen in FP32 and the result is rounded once to the body dtype
   (`Cosmos3NemotronRMSNorm`). An FP16-accumulated norm is a different function
   and the difference is visible in the first token.
4. **qk-norm is OFF for text** (`qk_norm_for_text: false`), so `norm_q`/`norm_k`
   do not exist; the checkpoint's `k_norm_und_for_gen` belongs to the
   generation pathway and is ballast. Its multi-axis mRoPE `[24, 20, 20]` is
   **numerically the identity for text**: a text-only sequence has three equal
   position axes, so the interleaved layout collapses to 1-D RoPE at θ = 1e8.
   The oracle reproduces the interleave and the kernel test pins the equality
   rather than assuming it.

These were not guessed. Both of NVIDIA's own published implementations of this
checkpoint were read and transcribed —
`diffusers/models/transformers/transformer_cosmos3.py` (the forward the
checkpoint runs) and
`cosmos-framework/.../reasoner/nemotron_3_dense_vl/nemotron_3_dense_vl.py` (the
reasoner-side tower) — and the transcription is executable: `tools/cosmos_oracle.py`
is a float32 numpy reimplementation, so every claim above is falsifiable by
running it.

**Artifact-level traps found in the checkpoint.** Two, both of which cost a
golden if missed:

* **The tokenizer emits no BOS.** `add_bos_token` is `false` and the reference
  tokenizer prepends nothing, so the passport carries `bos_id = -1`. The natural
  default (`bos_id = 1`, since `<s>` exists in the vocabulary) injects an id the
  reference never produced.
* **The chat template's generation prompt is not the family's.** The checkpoint
  ends the assistant turn with `<|im_start|>assistant\n<think></think>` — no
  newline inside or after the closed think block — where the Qwen/Nemotron
  renderer this family reuses spells the same thing
  `<think>\n\n</think>\n\n`. The difference is not cosmetic: handed the
  four-newline form the model continues a formatted block, handed its own form
  it answers, and a golden captured under the wrong one encodes prose instead
  of the answer. The engine now swaps that suffix explicitly and a host test
  fails if the renderer stops producing the expected shape.

A third observation is worth handing back to the authors: the checkpoint ships
its chat template as Jinja that **uses `{% break %}`,** which stock `jinja2`
cannot compile (it needs the `loopcontrols` extension). Tooling that renders the
template with a default environment fails on this checkpoint even though the
template is valid for the runtime that ships with it.

**Measured numbers** (Jetson Orin NX 16 GB, 15 W, 2026-11-29):

| quantity | value |
|---|---|
| artifact | 3.66 GiB, 31 planes, codec mask `bf16`, target `nvidia:sm_87` |
| resident on device | 3892547584 B (3.62 GiB) weights; 3740–4160 MiB with KV at 2048 gen tokens |
| SelfCheck (Paris) | **PASS × 3, bit-exact**, `logits_hash 5a15463afa4eef20`, top-1 1784, text `The capital of France is Paris.` |
| throughput, canonical 2048-token protocol | **5.25 t/s** (per-GPU auto policy), **5.26 t/s** bit-exact (a 2.50 t/s reading was taken first, on a tree still competing with the oracle run; the row records the harness re-run) |
| time to first token | 966 ms (auto) / 960 ms (bit-exact) |
| power | not reported: this board's NVML exposes no power sample |
| FSI / CODE / DET | declared debt, **measured reason** (see below) |
| MCP | **measured red, 0/3** (see below) |
| real-weight tool round-trip | **red** (see below) |

**What was not measured, and why.**

* **FSI / CODE / DET have no golden at all**, and this is a property of the
  source, not of the conversion. `tools/cosmos_oracle.py` was run on all nine
  prompts: this 4B model degenerates into a repeating run inside roughly 40
  tokens on every one of them. `FSI-TEST-01` answers
  `[F9-1991111111111111111111111111…`; `CODE-TEST-01` answers
  `{ "root": "1", "2", "3", "3", "3", …`; `DET-TEST-03` answers
  `[CONTEXT]: [CONTEXT]: [CONTEXT]: …`. There is no formula, program or
  single-token answer to pin, so the honest outcome is declared debt with the
  raw text preserved — not a golden fabricated from the Expected Template.
  Asking the prompts as instructions of the length this model does follow does
  work (`…what is the capital of France?` → `Paris` as the first content token),
  which is how the SelfCheck probe below is worded, but no instruction wording
  produced a usable financial formula or program.
* **MCP ran and is red.** All three JSON-RPC prompts get a markdown fence and a
  byte-repeat run; the gate reports `diff='no JSON-RPC … payload'` with the raw
  stream attached. The golden is committed and the gate executes, so this is a
  measured verdict rather than a skipped stage.
* **The real-weight tool round-trip is red.** The model emits
  `<parameter=city="Paris">` where the template specifies
  `<parameter=city>` followed by the value on its own line, so the shared parser
  (correctly) finds no call. The renderer and the parser are proven on a
  synthetic tokenizer, so the gap is the checkpoint's tool-calling fidelity at
  4B, and `tool_roundtrip` is declared `false` rather than left green by
  accident.
* **SelfCheck wording deviates from the canonical probe, deliberately.** Asked to
  *continue* the sentence `The capital of France is`, the source writes prose
  (`The assistant is writing a story.`); asked
  `Answer with one word only: what is the capital of France?` inside its own chat
  frame, it answers `The capital of France is Paris.` The probe is therefore the
  instruction form, framed by the checkpoint's own template, and every other
  part of the gate is unchanged (Paris present in an 8-token window, three
  bit-exact cycles).
* **The `nvfp4` profile was not built.** It cannot load here, so declaring it
  would be a row nothing on this board could exercise.

## Evidence

* Design: `docs/superpowers/specs/2026-11-29-cosmos3-edge-ingest-design.md`
* Plan: `docs/superpowers/plans/2026-11-29-cosmos3-edge-ingest.md`
* Manifest: `models/nvidia/Cosmos3-Edge.json` (profile `bf16`, `status: built`,
  `sha256 abbcdd397e6799026914af80229802bf547c9262eb7650a16b8632336e2f92f2`,
  4408 B, tree 3916604691 B, 31 planes, mask 2).
* Artifact: `<artifact root>/nvidia/Cosmos3-Edge/bf16`.
* Matrix row: `docs/SELFCHECK_MATRIX.md` §2 (declared debt).
* Perf rows: `tests/perf/perf_baselines.json` — `cosmos-edge` / `orin`,
  modes `perf` (5.25 t/s) and `r3` (5.26 t/s), seeded by running
  `test_perf_baseline_cosmos_edge`, never by hand.
* SelfCheck: `test_cosmos_dense_selfcheck` → 3 cycles, identical
  `final_logits`, `logits_hash 5a15463afa4eef20`, `n = 131072`, `tok = 1784`.
* Gates as run: `test_cosmos_dense_mcp_selfcheck` red 0/3 (raw streams in the
  ctest log); `test_cosmos_dense_fsi_selfcheck`,
  `test_cosmos_dense_code_selfcheck`, `test_cosmos_dense_det_selfcheck` SKIP
  because no golden exists (declared in `golden_debt`).
* Source oracle: `tools/cosmos_oracle.py` (`--selftest` pins RMSNorm, relu²,
  the mRoPE-equals-1D-RoPE claim and causal attention without weights);
  `tools/cosmos_golden_capture.py --selftest` pins the frame bytes.
* Host gates: `test_cosmos_dense_convert` (5 cases), `test_cosmos_dense_loader`
  (2), `test_cosmos_dense_model` (3), `test_cosmos_dense_kernels` (4),
  `test_cosmos_tool_framing` (5), `test_source_oracle_cosmos_selftest`,
  `test_source_capture_cosmos_selftest`.
* Verification scope: `ctest --preset` guards plus `-R cosmos` for this row.
  The label sweeps (`linux-debug-inference`, 350 targets) were **not** run —
  this diff cannot reach another family — and no sweep result is claimed.
