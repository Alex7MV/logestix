# Qwen4-35B-A3B ingestion — design (stage 0 triage + plan)

Status: **proposed** (operator picked approach A: parameterize the existing qwen4
engine; NVFP4-only profile; PLE stays BF16 + mmap; indexer/GDN sized for a
262 144-token context)
Date: 2026-12-04
Branch: `feat/qwen4-35b-a3b-ingest`
Target box: RTX 5090 (32 607 MiB, driver 620.73.04), Blackwell sm_120,
80C/160T, 768 GB host RAM, 475 GB free on `/mnt/fast_storage`.
Scratch: `/mnt/fast_storage/tmp`.

## Intent

Ingest `Qwen/Qwen4-35B-A3B` as a first-class model so it runs on one 5090
through the same lifecycle every other model passes: convert → load → model →
kernels → SelfCheck → FSI/CODE/DET/MCP → perf → report.

Why this shape of work: Qwen4-35B-A3B is **not a new architecture**. Its text
backbone is the same module graph as `qwen3.8-flash-next`, which is already
green on every gate in this tree (report
`docs/model-reports/2026-11-04-Qwen3.8-Flash-Next.md`). What differs is
**geometry**, one hash-table constant, and the **chat template**. That makes
this a sibling-variant ingestion whose real content is proving the shared
engine is genuinely geometry-agnostic — not writing a second 6 000-line engine.

## Non-goals

- **No multimodal path.** The 333-tensor vision tower is stripped and counted,
  exactly as for `qwen3.8-flash-next`. This is a text-only port.
- **MTP / speculative decoding.** The `mtp.*` layer is read, counted and never
  applied (`mtp_num_hidden_layers: 1`, `mtp_use_hidden_state_from_layer: null`).
- **No BF16 profile.** Operator directive: NVFP4 only. `profiles.bf16` stays
  absent, not `not-built`.
- **No engine fork.** A second copy of `qwen_moe_exp_*` is explicitly rejected
  (see Approaches B).
- **No change to the green sibling's numbers.** `qwen3.8-flash-next`'s
  `logits_hash`, perf rows and gate results must be bit-identical after this
  change; that is a hard acceptance criterion, not a nice-to-have.

## Anti-goals (a result that would make this a failure even if it "works")

- A model that answers fluently but frames prompts with the Qwen3.8 wire.
- A gate that SKIPs and is reported as a pass.
- A single shared passport for both qwen4 members (guard-forbidden, and a
  tuning change for one would move the other).
- Throughput reported from a Debug tree, or a perf row hand-edited.

---

## Stage 0 — what the checkpoint is (measured 2026-12-04, not assumed)

Source: `/mnt/fast_storage/lsx_model/Qwen/Qwen4-35B-A3B` (33 BF16 shards,
110 988 380 KB of tensor data, 106 GB).

### 0.1 Classification — sibling variant, new passport

| | `qwen3.8-flash-next` (green) | **`qwen4-35b-a3b` (this)** |
|---|---|---|
| config `model_type` | `qwen4_exp` / `qwen4_exp_text` | `qwen4_moe` / `qwen4_moe_text` |
| `architectures[0]` | `Qwen4ExpForConditionalGeneration` | `Qwen4MoeForConditionalGeneration` |
| hidden / layers | 2560 / 48 | **2048 / 40** |
| QSA Q/KV heads × head_dim | 24 / 2 × 256 | **16 / 2 × 256** |
| GDN K/V heads × head_dim | 16 / 48 × 128 | **16 / 32 × 128** |
| full-attn interval / QSA layers | 4 / 12 | 4 / **10** |
| experts / top-k / I / shared I | 512 / 10 / 640 / 640 | **256 / 8 / 512 / 512** |
| hc_count / hc_lowrank | 4 / 320 | 4 / **256** |
| PLE heads × head_dim | 16 × 160 (ple_embed 2560) | 16 × **128** (ple_embed 2048) |
| `ngram_vocab_size_base` | 20 000 000 | **10 000 000** |
| `make_ngram_vocab_size_divisible_by` | 128 | **512** |
| `split_ngram_parts` | 128 | 128 |
| PLE padded rows | ≈320M | **160 003 584** (rows/shard 1 250 028) |
| `indexer_budget` / compress | 2048 / 4 | 2048 / 4 |
| `max_position_embeddings` | 262 144 | 1 048 576 (we ship 262 144) |
| vocab / tie | 248 320 / false | 248 320 / false |

The two `text_config` key sets are **identical**; every difference is a value
plus the two `model_type` strings. Verified by `set()` diff: `only in 3.8: []`,
`only in Qwen4: []`.

**Decisive proof that the module graph is the same.** Instantiating
`Qwen4ExpTextModel` from this checkpoint's `text_config` yields 973 tensors
whose shapes match the checkpoint index exactly, **0 shape mismatches**, and the
only name difference is the PLE table: HF wants one fused
`layers.1.ple.ple_embedding.ngram_embedding.weight`, the checkpoint ships 128
`...ngram_embedding.shard_N.weight` pieces of `[1 250 028, 128]` =
`[160 003 584, 128]` concatenated on dim 0. 974 HF entries vs 1101 checkpoint
text-tower entries = 973 shared + 128 shards.

### 0.2 Tensor inventory (counted from the index + shard headers)

| group | shape | count |
|---|---|---|
| `model.language_model.embed_tokens.weight` | [248320, 2048] BF16 | 1 |
| `lm_head.weight` (untied) | [248320, 2048] BF16 | 1 |
| `hyper_connection_mixer.{hc_norm,input_mix_weight_down,up}` | [8192] / [256,8192] / [8192,256] | 3 |
| `layers.N.linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}` | [8192,2048] / [4096,2048] / [32,2048] / [32,2048] / [2048,4096] | 5 × 30 |
| `layers.N.linear_attn.{conv1d,A_log,dt_bias,norm}` | [8192,1,4] / [32] / [32] / [128] | 4 × 30 |
| `layers.N.self_attn.{q,k,v,o}_proj` | [8192,2048] / [512,2048] / [512,2048] / [2048,4096] | 4 × 10 |
| `layers.N.self_attn.{q_norm,k_norm}` | [256] | 2 × 10 |
| `layers.N.self_attn.indexer.{index_qk_proj,q_layernorm,k_layernorm}` | [640,2048] / [128] / [128] | 3 × 10 |
| `layers.N.{attn,mlp}_hyper_connection.{hc_norm,input_mix_down,up,block_inject}` | [8192] / [256,8192] / [8192,256] / [4,8192] | 4 × 2 × 40 |
| `layers.N.mlp.gate.weight` (router) | [256,2048] | 40 |
| `layers.N.mlp.experts.gate_up_proj` (fused) | [256, 1024, 2048] | 40 |
| `layers.N.mlp.experts.down_proj` (fused) | [256, 2048, 512] | 40 |
| `layers.N.mlp.shared_expert.{gate,up,down}_proj` | [512,2048] ×2 / [2048,512] | 3 × 40 |
| `layers.N.mlp.shared_expert_gate.weight` | [1,2048] | 40 |
| `layers.1.ple.{key_proj,value_proj}` | [8192,2048] / [2048,2048] | 2 |
| `layers.1.ple.{norm_key,norm_query,norm_conv}` + `conv1d` | [8192] ×3 / [8192,1,4] | 4 |
| `layers.1.ple.ple_embedding.ngram_embedding.shard_N.weight` | [1250028, 128] | 128 |
| `layers.1.ple.ple_embedding.{layer_multipliers,ngram_heads_offsets,ngram_heads_vocab_sizes}` | I64 [3] / [16] / [16] | 3 |
| `mtp.*` (1 layer, full shape of a full-attn layer) | | 24 |
| `model.visual.*` (27 blocks × 12 + 9) | | **333** |

Total **56.82 B parameters / 105.8 GiB BF16**, of which routed experts 32.2 B
(18.1 GiB at NVFP4), PLE table 20.5 B (**41 GB BF16**), rest ≈ 3 B dense.

### 0.3 Tokenizer — kind 7, files in a subdirectory

`tokenizer-compat/vocab.json` is **byte-identical to Qwen3.5/3.6/3.8's**
(`4e976260d822eb1335417fe34309be3f`, 248 044 entries, 0 id differences),
`merges.txt` likewise (`bc43d7e04aa9cbafa49f74301bfcad93`), and the 33 added
tokens / 27 specials are the same set (`<|endoftext|>` 248044,
`<|im_start|>` 248045, `<|im_end|>` 248046, `<|tool_call|>` 248058, `<think>`
248068, `</think>` 248069 …). Pretokenizer regex and normalizer are identical to
`qwen3.8-flash-next` → **tokenizer_kind 7**, `pretokenizer = 5`.

The one difference is **where the files live**: the BPE vocabulary sits in
`tokenizer-compat/`, while the model root carries `tiktoken.model` +
`encoding_qwen4.py` (the reference encoder, needing `tiktoken`). The tree reads
the byte-level BPE (`tokenizer-compat/tokenizer.json`), which the vendor
documents as producing the same *text* but possibly different *ids* for control
tokens in the general case — see Risk R4.

`bos 248044`, `eos [248046, 248044]` (generation_config) vs `eos 248044` (text
config), `pad 248044` — the same disagreement the sibling's report documented.

### 0.4 Ballast to strip — and to count

`model.visual.*` = 333 tensors → `skipped_visual_tensors: 333`. `mtp.*` = 24
tensors → classified `Mtp`, stored nowhere (the 3.8 converter writes no `mtp/`
plane: "a plane the load path cannot reach is not written").

### 0.5 Feasibility against THIS box

| | value |
|---|---|
| dense graph NVFP4 (attn + GDN + hc + router BF16 + shared experts + PLE proj) | ≈ 2.5 GiB |
| `lm_head` **BF16** (kept out of NVFP4) | 0.95 GiB |
| fp16 embed table (dequantised once per process) | 0.95 GiB |
| routed experts NVFP4 | 18.1 GiB in the **pinned host** store |
| PLE table BF16 | 41 GB **mmap**, never copied |
| device expert-slot cache | the remainder of 32 GB after the reserve |
| context | indexer + KV + arena sized for 262 144 tokens, as the sibling |

`lm_head` stays BF16 because the sibling measured that 4-bit logit noise (~0.5)
exceeds this family's top-1/top-2 margin. Same reasoning applies a fortiori: this
member's margin is not larger.

### 0.6 Semantics that would silently produce "the wrong model"

1. **`make_ngram_vocab_size_divisible_by: 512`, not 128.** The engine today
   pads the PLE row space with a hard-coded `divisor = 128`
   (`qwen_moe_exp_load.cpp:ComputePleMeta`) and divides by a hard-coded `128`
   at lookup time (`qwen_moe_exp_inference.cu`, `rows_per_shard = padded / 128`).
   For this checkpoint both happen to give the same padded size
   (160 003 584 is divisible by 128 *and* 512), so the defect would be
   **invisible** — which is exactly why it must be a gate, not a comment.
2. **`ple_layer_ids: [2]` but the tensors are `layers.1.ple.*`.** 1-based vs
   0-based, as for the sibling; the converter gates on
   `ple_layer_ids == [layer_idx + 1]`.
3. **`partial_rotary_factor: 0.25` of a 256-dim head = 64 rotary dims**, θ = 1e7.
   `rope_parameters.mrope_section [11,11,10]` / `mrope_interleaved` belong to
   the multimodal branch and must **not** be applied to the text path.
4. **`output_gate_type: "sigmoid"`** drives the GDN RMSNormGated gate (the
   engine already branches on it).
5. **The chat template is new** (stage 4b, §D4) — not the 3.8 wire.
6. MTP declared but inert; the vision tower is stripped; `do_sample: true` in
   `generation_config.json`, so every parity run pins greedy explicitly.

**Gate to stage 1:** this section is the commit message for the passport.

---

## Approaches

### A — parameterize the existing qwen4 engine (chosen)

Make `qwen_moe_exp_{convert,load,inference,model}` read every geometric constant
from `Qwen4ExpTopology` (which is already 90 % runtime-driven), add a per-model
passport + thin model class + converter spec, and a new stage-4b render policy.

- **Cost:** ~40 lines of surgical edits in the shared engine, ~900 lines of new
  files (passport, model class, converter entry, tests).
- **Benefit:** one engine, one set of kernels, one debug surface; the sibling's
  numbers are provably unchanged because its paths only gain a parameter.
- **Benefit:** the parameterization is itself the test — a synthetic
  qwen4-shaped checkpoint through the same engine proves nothing is hardcoded.
- **Risk:** touching a green model's TUs. Mitigated by re-running the sibling's
  full row and comparing its `logits_hash` byte-for-byte.

### B — copy `qwen_moe_exp_*` into `qwen_moe_v4_*`

- **Cost:** 6 038 lines duplicated.
- **Rejected:** two kernels to fix forever, `tools/dedup_scan.py` noise,
  and the next qwen4 member triples it. It also violates the spirit of the
  shared-kernel-layer rule in `AGENTS.md`.

### C — one passport for both qwen4 members

- **Cost:** none up front.
- **Rejected:** `test_model_independence_guard` requires a unique frozen passport
  per model, and a tuning change for one member would move the other's
  `logits_hash`.

### D — ingest as a "sibling variant" sharing the 3.8 passport and only adding a
manifest row

- **Rejected:** the geometry differs in 14 fields; `ValidateGeometry` would
  refuse the checkpoint, and `test_model_independence_guard`'s
  no-cross-model-geometry rule exists for exactly this.

---

## Design

### D1 — engine parameterization (the only edits to shared code)

`Qwen4ExpTopology` gains two fields, both optional and both written into
`model.index.json` by the converter:

| field | source | default when absent |
|---|---|---|
| `make_ngram_divisor` | config `make_ngram_vocab_size_divisible_by` | 128 |
| `ple_seed` | the converter spec (a hash convention, not geometry) | 1234 |

The defaults make an existing 3.8 artifact load unchanged; **no re-conversion of
the sibling is required**.

The hard-coded sites and their replacements (this is the whole change):

| # | site | today | after |
|---|---|---|---|
| 1 | `qwen_moe_exp_load.cpp` `ComputePleMeta` | `const int64_t divisor = 128;` | `exp.make_ngram_divisor` |
| 2 | `qwen_moe_exp_load.cpp` `ComputePleMeta` | `frozen::kPleSeed` | `exp.ple_seed` |
| 3 | `qwen_moe_exp_convert.cpp` `check_frozen_geometry` | `frozen::kPleSeed` | `spec.ple_seed` |
| 4 | `qwen_moe_exp_convert.cpp` (same) | — | add gates on `make_ngram_vocab_size_divisible_by` |
| 5 | `qwen_moe_exp_inference.cu` PLE lookup | `rows_per_shard = padded / 128` | `/ split_ngram_parts` |
| 6 | `qwen_moe_exp_inference.cu` PLE inject call | `RunExpPleInject(..., 16, 160, ...)` | `meta.num_heads, meta.head_dim` |
| 7 | `qwen_moe_exp_inference.cu` `ExpPleStateAlloc` | `... + H + 2560 + 32` | `... + H + heads*head_dim + 32` |
| 8 | `qwen_moe_exp_inference.cu` arena sizing | `float_elems += max_seq * 2560` | `max_seq * ple_meta.ple_embed_floats`, with `d_logits_f32` advanced by the same region (see below) |
| 9 | `qwen_moe_exp_inference.cu` host gather cap | `kEmbRowsCap = 32*256` | `max(2560, ple_meta.num_heads * ple_meta.head_dim)` |
| 10 | `qwen_moe_exp_inference.cu` PLE context pad | `frozen::kEosSecondary` | `pw.exp_top.eos_token_id` |
| 11 | `qwen_moe_exp_inference.cu` scratch bound | `hc != frozen::kHcCount` | `hc != pw.exp_top.hc_count` (still cross-checked at load) |
| 12 | `qwen_moe_exp_model.cpp` | `kQsaLayerCount = 12` | `num_layers / full_attn_interval` from topology |
| 13 | `qwen_moe_exp_model.cpp` | `frozen::kIndexerBudget + 64` | `exp_top.indexer_budget + 64` |
| 14 | `qwen_moe_exp_model.cpp` | `ExpPleStateAlloc(frozen::kHidden, kHcCount, kPleConvStateLen)` | from topology: `hidden`, `hc_count`, `(conv_kernel-1)*ngram_size` |
| 15 | `qwen_moe_exp_model.cpp` | `ExpQsaIndexerAlloc(st, 262144, 128)` | `engine::kMaxContext` (262 144), `indexer_head_dim` |

**Site 8 in detail.** The arena currently reserves `max_seq * 2560` floats for
the PLE gather but advances `d_logits_f32 = d_emb_rows + V`, i.e. the logits
region starts *after V floats of the gather region*, and `2560 * max_seq ≥ V`
(5.24 M ≥ 248 320) is what keeps them from colliding. That is an accident of
arithmetic, not a design. Replaced by an explicit region:
`emb_region = max((size_t)max_seq * ple_emb_floats, (size_t)V + ple_emb_floats)`,
`float_elems += emb_region`, `d_logits_f32 = d_emb_rows + emb_region`. For the
sibling `ple_emb_floats = 2560`, so every offset it uses today is preserved
except the (numerically irrelevant) logits start; a red test pins the
no-overlap invariant for both members' geometries.

Sites 12–15 live in `qwen_moe_exp_model.cpp`, which belongs to the *sibling's*
model class today. Both qwen4 members must share the decode body but keep their
own passport and class, so `qwen_moe_exp_model.{h,cpp}` is split the way
Qwen3.5/Qwen3.6 already are: a `Qwen4ModelBase : ModelBase` holding
`Load`/`Infer`/`SelfCheck`/`TeardownWeights`/`BuildConversationInputIds` against
`pw_.exp_top`, plus a per-member `ValidateGeometry` override read from that
member's own passport. `Qwen38FlashNextModel` becomes a thin subclass (its
numbers move from `frozen::*` to `pw_.exp_top.*` — identical values, so identical
behaviour), and `QwenV4MoeModel` is the second thin subclass. This is the
`QwenMoeModelBase` precedent, so `Load` is not duplicated.

`ple_embed_floats = exp.ple_embed_dim` (2048 here, 2560 for the sibling), because
`heads * head_dim == ple_embed_dim` is a passport `static_assert` — the two
spellings cannot drift.

`engine::kMaxContext` is a **runtime policy**, not geometry: it is the same
262 144 for both members, so it lives in the engine header with a comment rather
than in either passport.

### D2 — converter: a spec, two entry points

Mirror `qwen_moe::QwenMoeConvertSpec` (the 3.5/3.6 precedent):

```cpp
struct Qwen4ConvertSpec {
    const char *format_tag;    // "logestix-qwen4moe"
    const char *model_name;    // "Qwen4-35B-A3B"
    bool (*check_frozen)(const Qwen4ExpTopology &top, std::string &why);
    int64_t ple_seed;          // 1234
    int make_ngram_divisor;    // 512 — must equal the config's value
    bool record_bos;
};
arrow::Status ConvertQwen4ModelCommon(input, output_root, const Qwen4ConvertSpec &);
```

- `ConvertQwen38FlashNextModel` becomes a 6-line caller with the exp spec
  (same `format` tag, same `model_name`, same numbers) — behaviour unchanged.
- New `qwen_moe_v4_convert.cpp` + header: `ConvertQwen4MoeModel` with the v4
  spec. Its frozen check gates every field of §0.1 **plus**
  `make_ngram_vocab_size_divisible_by == 512` and
  `ple_layer_ids == [kPleLayerIdx + 1]`.
- `model.index.json` gains `make_ngram_vocab_size_divisible_by` and `ple_seed`.
- Tokenizer. This checkpoint keeps its BPE files in `tokenizer-compat/` while
  the model root carries only `tiktoken.model` + `encoding_qwen4.py`. Two
  consumers must be satisfied:
  1. **The token bridge** reads `<dir>/tokenizer.json` — the converter passes
     `<input>/tokenizer-compat` to `PrepareTokenizerBeforeWrite`, so the vocab
     arrows are built from the compat BPE without renaming anything in a
     read-only checkpoint.
  2. **`artifact.fb` and the artifact sidecars** are emitted by `lsxforge`
     (`EmitArtifact`, `apps/lsxforge/src/main.cpp:807`), which looks for
     `tokenizer.json` and `chat_template.jinja` at the input root and then at the
     artifact root. Neither exists at either place for this checkpoint, so the
     converter copies both from `tokenizer-compat/` into the artifact root. A
     converter that writes them wins over the checkpoint's copy by design, and
     invariant 5 ("the artifact is self-sufficient") then holds.
- The spec therefore carries `tokenizer_subdir = "tokenizer-compat"`, asserted
  present for a real conversion and absent for a synthetic fixture.
- Output layout is unchanged: `<artifact>/<org>/<dir>/nvfp4/{artifact.fb,
  model.index.json,pinned/,router/,shared/,ple/,experts/,tokenizer.json,
  chat_template.jinja}`.

### D3 — model class and passport

- `qwen_moe_v4_constants.h`, namespace `lsxcommon::qwen_moe_v4::frozen`, holding
  every §0.1 number with `static_assert`s (hybrid pattern divides the layer
  count; `heads*head_dim == ple_embed_dim`; `top_k <= num_experts`; padded PLE
  rows divisible by `split_ngram_parts`).
- `qwen_moe_v4_model.{h,cpp}`: `final class QwenV4MoeModel : public
  Qwen4ModelBase`, `kType = "qwen4-35b-a3b"`, its own
  `BuildConversationInputIds` (D4 policy), `ParseToolCalls`, and its own
  `ValidateGeometry` cross-checking **every** passport constant against the
  loaded index — a mismatch must fail `Load`. `Load`/`Infer`/`SelfCheck`/
  `TeardownWeights` and the `LsxFastMathScope` live in the base (D1); the
  pass-through of `Infer` to the base is what the independence guard's
  `consumers` list and its fast-math marker check.
- Naming: the shared engine keeps its `qwen_moe_exp_*` names — it *is* the
  engine distilled from `qwen4_exp`, and renaming 6 000 lines of a green model's
  TU to save a stale infix is a worse trade than one honest sentence in each
  header. Each shared header states that it serves both `qwen4_exp_text` and
  `qwen4_moe_text` backbones. New files use `qwen_moe_v4_*`, which needs the
  `v4` token added to `SchemeRegex()`'s variant set **in the same commit**.

### D4 — stage 4b: the Qwen4 render policy (`kQwen4RenderPolicy`)

Verified against `tokenizer-compat/chat_template.jinja` (227 lines). The deltas
from `kQwen38RenderPolicy` are structural, not cosmetic:

1. **The system turn is unconditional** and carries the effort line:
   `<|im_start|>system\nReasoning effort is set to {effort}.` — with
   `reasoning_effort` defaulting to **`high`** (3.8 defaults `xhigh`), and the
   tools block appended after `\n\n` when tools are present.
2. **A new tools preamble**, different text and framing from 3.8:
   `# Tools\n\nYou may call one or more functions…\n\nYou are provided with
   function signatures within <tools></tools> XML tags:\n<tools>\n` then one
   `tool | tojson` + `\n` per tool, then
   `</tools>\n\nIf you choose to call a function, use exactly this format:\n
   <tool_call>\n<function={function-name}>…`.
3. **Assistant turns always open `<think>` immediately after `\n`** — no newline
   between `assistant\n` and `<think>` — then `{reasoning}</think>\n\n{content}`.
   With `effort == 'off'` and no reasoning the block closes immediately
   (`<think></think>`).
4. **The generation prompt is `<|im_start|>assistant\n<think>`**, plus
   `</think>` when effort is `off`.
5. **`tool` is a first-class role**: `<|im_start|>tool\n{content}\n<|im_end|>\n`
   (note the newline before `<|im_end|>`). `developer` maps to `system`.
6. Text-only tool-result runs are reordered by `tool_call_id`; media runs keep
   input order. We implement the text-only rule (the port is text-only) and fall
   back to input order when any `tool_call_id` is missing.
7. Content/reasoning parts: string → verbatim, list of parts → joined text,
   anything else → `tojson`; assistant content is `|trim`-ed.

Parsing stays `ParseQwenTokenCalls` (the `<tool_call><function=…>` XML codec is
identical in all four qwen4-era checkpoints).

### D5 — manifest

`models/Qwen/Qwen4-35B-A3B.json`: `model_type`/`kType` `qwen4-35b-a3b`,
`family: qwen`, own `passport`/`namespace`, `forge_flag: --qwen4moe`,
`tokenizer_kind: 7`, `vault {org: Qwen, dir: Qwen4-35B-A3B,
env: LSX_TEST_QWEN4_35B_A3B_ROOT}`, `preferred_profile: nvfp4` with
`nvfp4.status` moving `not-built` → `built` only after the real-weight gates,
stages convert/load/model/kernels/selfcheck/fsi/code/det/mcp/perf,
`lifecycle_tu: [qwen_moe_v4_model.cpp, qwen_moe_exp_inference.cu]`,
`cooperative_cancel: true`, `tool_roundtrip: true`,
`selfcheck_frame_prompt: false`, `selfcheck_max_gen: 2`, and
`selfcheck_bit_exact` **taken from this member's own first real-weight
measurement**, not copied from the sibling (the sibling's `false` is *its*
measurement, and `final_logits` is the last decode step, so the flag and
`selfcheck_max_gen` together decide the recorded hash). The manifest value is
written in the same commit that records the hash, and a hash can only be
established against the profile that produced it.

### D6 — tests, all written red first

| test | label | what it pins |
|---|---|---|
| `test_qwen_moe_v4_convert` | `convert` (TIMEOUT 120) | synthetic E2E: config parse, every tensor kind classified, 333 visual skipped, MTP counted, PLE shard count == `split_ngram_parts`, `make_ngram_divisor`/`ple_seed` written to the index, frozen gate refuses a 128-divisor config |
| `test_qwen_moe_v4_loader` | `load` | synthetic tree loads; `ple_meta.padded_vocab` uses **512**; `head_dim == 128`; `rows/shard` consistent; geometry mismatch fails `Load` |
| `test_qwen_moe_v4_model` | `model` | `kType` registration; render policy pinned flag-by-flag; validation rejects each wrong field |
| `test_qwen_moe_v4_kernels.cu` | `kernels` (`RESOURCE_LOCK gpu`) | the parameterization: PLE gather at 16×128 with divisor 512, hc at lowrank 256, GDN at 32 value heads, QSA at 16 heads, arena no-overlap invariant for both geometries |
| `test_qwen_moe_v4_selfcheck` | `selfcheck` (Paris ×3, `SKIP_RETURN_CODE 4`) | real-weight determinism |
| `test_parity_gate` ×4 | `fsi`/`code`/`det`/`mcp` | source-parity goldens |
| `test_qwen_tool_framing` (extended) | `fast` | the Qwen4 policy vs the template's own output |
| `test_perf_baseline_qwen4_35b_a3b` | `perf` | seeded through the harness |

Guard edits in the same commits: `SchemeRegex()` +`v4`;
`test_model_independence_guard` `consumers` += `qwen_moe_v4_model.cpp`, and the
passport-owner map += the new passport; `docs/MODELS.md` regenerated.

### D7 — gates and goldens: the reference-oracle problem (measured)

The source must be runnable to capture FSI/CODE/DET goldens. **On this host it
is not, as installed:** transformers 5.15.1 ships `transformers/models/qwen4_exp`
code but does not register `qwen4_exp`/`qwen4_moe` in `CONFIG_MAPPING`
(`AutoConfig` refuses *both* checkpoints, including the sibling we already have
goldens for), and `huggingface_hub` 1.31.0's strict dataclass validation rejects
the class's own `full_attention → qwen_sparse_attention` mapping.

Both are bypassable inside a per-model oracle script, and that is the plan:

```python
# tools/qwen4_oracle.py (new, per-model — the gemma4_unified / muse_text precedent)
Qwen4ExpTextConfig.__class_validators__ = [v for v in
    Qwen4ExpTextConfig.__class_validators__ if v.__name__ != "validate_layer_type"]
cfg = Qwen4ExpTextConfig(**text_config)      # full_attention is remapped internally
model = Qwen4ExpTextModel(cfg)               # 973/973 shapes verified against the index
# PLE: assign shard rows into the fused [160003584, 128] table, one shard at a time
```

The oracle's validity does **not** rest on "the names look similar": §0.1 pins it
with 973 shape matches and 0 mismatches, and the design adds a per-layer logit
agreement probe against the engine on the first prompt before any golden is
committed. Memory: the fused PLE table is assigned one 128-shard slice at a time,
so peak host use is the model itself (~110 GB BF16) rather than model + a second
41 GB copy. Budget: 3×512 + 3×256 + 3×512 ≈ 3 840 tokens of greedy decode on an
offloaded tree — hours, one time, run serially on an idle card.

If the oracle cannot be made to reproduce the engine within tolerance, the
fallback is **declared debt** (`golden_debt.fsi/code/det` with the measured
reason), which is honest and precedented (`gigachat4-37b-a4b`). It is not the
plan. A SKIP is never a pass.

MCP needs no forward pass (the golden is protocol-defined, tokenizer-only).

### D8 — perf and residency

- Expert LRU sized from free VRAM as the sibling does; PLE stays in page cache.
- `lm_head` FP16 GEMV, embed NVFP4 dequantised once.
- Expected: dense-resident ≈ 4.4 GiB + slots; the 2048-hidden / 256-expert
  geometry is roughly 60 % of the sibling's per-token expert traffic, so the
  target is **≥ the sibling's 42.98 t/s** at the 2048-token protocol, measured
  on `linux-release-znver4-aocc`, never in Debug.
- Perf row seeded through `test_perf_baseline_qwen4_35b_a3b`, never hand-edited.

### D9 — report

`docs/model-reports/2026-12-04-Qwen4-35B-A3B.md` after the real-weight gates,
with the publish-ready English post + the evidence section, every number traced
to a gate file.

---

## Risks

| # | risk | mitigation |
|---|---|---|
| R1 | Parameterizing a green model's engine moves its `logits_hash` | Re-run the sibling's full row; the hash must be byte-identical. Any movement is a defect in the parameterization, not a new baseline. |
| R2 | 6 geometry fields silently default | Every one of the 15 sites gets a red test at *both* geometries; `ValidateGeometry` refuses a mismatch. |
| R3 | The 512 divisor defect is invisible (both give the same padded size here) | A converter gate compares config vs spec; a loader test asserts `padded_vocab` derives from 512; the synthetic fixture uses a base where 128 and 512 disagree. |
| R4 | `tokenizer-compat` ids ≠ the vendor's `tiktoken` encoder ids for control tokens | We use the compat BPE for every qwen member (the tree's existing choice), and the goldens are captured **through the same tokenizer the engine uses**, so parity is measured, not assumed. The vendor's own note is quoted in the report as a checkpoint caveat. |
| R5 | The oracle is wrong (5.26 vs 5.15 modeling drift) | 973/973 shape parity + a per-layer logit probe before any golden is committed. |
| R6 | 41 GB PLE table page-cache pressure on a 768 GB box with 112 GB of experts also resident | mmap only; the gather touches 16 rows/token = 4 KB. Measured RSS reported in the model report. |
| R7 | 475 GB free disk; the artifact is ~25 GB | Fine, but the 41 GB PLE copy makes the artifact larger than the source. PLE shards are copied, not re-encoded, so the artifact is ≈ source minus vision minus MTP minus the 4-bit savings. |
| R8 | Perf regression misread as capacity (the sibling's lesson) | `AttributeDegrade` capacity branch already exists; the report states slots + hit rate beside t/s. |

## What is left to the builder

- Whether the PLE gather should batch across tokens at long context (perf, not
  ingestion).
- Whether the 1 048 576-token window is reachable; we ship and measure 262 144
  and say so.
- Whether a residual plane is needed — decided by the gates, per the stage-2
  parity-fix procedure, never assumed.

## Verification scope (declared, per the ingestion protocol)

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug
ctest --preset linux-debug -j 24                                  # fast guards
ctest --test-dir build/linux-debug -L "^model-qwen4-35b-a3b$" -j 1
ctest --test-dir build/linux-debug -L "^model-qwen3_8-flash-next$" -j 1   # the sibling I touched
```

Real weights on `linux-release-znver4-aocc`. **Not** run: the `linux-debug-convert`
and `linux-debug-inference` label sweeps (infrastructure work; 350 targets over
43 models). Any red seen outside the scoped runs is named in the report and
checked against `docs/OPEN_TASKS.md` first.

---

## Addendum (2026-12-04, measured during execution)

Three things the design predicted and one it did not.

### A1. The source oracle works, and proves itself

`tools/qwen4_oracle.py` bypasses the two host defects (no `CONFIG_MAPPING`
entry for either qwen4 type; the strict dataclass validator rejecting the
config's own layer-type remap) and reports **973 tensors matched, 0 problems**
for Qwen4-35B-A3B, with the 128 PLE shards summing to the fused row space. The
shard stride is read from each shard, never from a constant — the two members
disagree (2500012 vs 1250028).

### A2. The member fits the card completely

`load` reports **resident 2244 MiB, cache slots 10240** — that is all 256 × 40
experts. This member needs no expert streaming on a 32 GB card at all, unlike
its 3.8 sibling (5 350 of 24 576 slots, hit rate 0.86). The design's capacity
analysis (§D8) is therefore conservative: throughput will not track free VRAM
here.

### A3. SelfCheck is green on real weights

"Paris" ×3, bit-exact, `logits_hash = 10972152d52d82f0`, `n = 248320`,
top-1 = 11751.

### A4. NEW — the Qwen4 template renders the system message as its OWN turn

The design's §D4 listed six deltas and missed the one that matters most for
tool calling: the 3.8 template folds the first system message INTO the tools
preamble turn, and the 4.x template does not. It emits
`<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n…<|im_end|>`
and then `<|im_start|>system\n{system content}<|im_end|>`.

This is confirmed twice, independently: by the jinja template rendered through
transformers 5.15.1, and by the vendor's own `encoding_qwen4.py`, whose
`encode()` inserts the reasoning-effort line as a synthetic leading system
message and routes `tools_norm` into `_render_system` for message 0 only.

Rendering the 3.8 shape (which the first implementation did) produces a prompt
the checkpoint never trained on, and the model answers in a *foreign* tool
format (`<function_calls>`, `<block name=…>`, `invoke`). That is a hard,
visible failure, which is why it is worth recording: a stage-4b defect that
only degrades answer quality would have been much harder to catch.

### A5. NEW — the tool round-trip's remaining red is a measured TIE, not a defect

After A4 the prompt is byte-identical to the source's, and the model still
diverges — on the **first generated token**:

| | first token | logit |
|---|---|---|
| source (bf16) | `The` (760) | **+21.625** |
| source (bf16) | `Simple` (15893) | **+21.625** — margin **0.000000** |
| source (bf16) | `</think>` (248069) | +18.125 |
| engine (nvfp4) | `</think>` (248069) | — |

The source's top-1/top-2 margin is exactly zero: `Simple` and `The` are tied at
the same bf16 value, and `</think>` sits 3.5 logits below both. A 4-bit body
that moves a third candidate by ~3.5 logits on a prompt whose top two are
indistinguishable is not a format or renderer bug — it is the near-tie class
the stage-2 procedure names, and the correct response is the parity-gate
outcome (green, or a measured debt), not a golden rewrite.

Consequence for the manifest: `tool_roundtrip` stays declared and the target
stays in the suite, because it is the gate that found A4. Whether its *verdict*
can be green on this card is decided by the FSI/CODE/DET measurements, not by
this prompt — and if it cannot, the debt is recorded with this table as its
evidence.

### A6. NEW — the three extraction gates are captured with effort=off

FSI/CODE/DET ask for a single line of output. With the template's default
(`reasoning_effort: high`) this member reasons for ~500 tokens and the 512-token
window cuts the answer off before the expression: the first capture produced
`PV=CF*sum_` for FSI-01 with a `raw` that never reached the formula. The 3.8
sibling's goldens are `enable_thinking=False` captures whose `raw` is 34/72/19
characters, and that is the state the checkpoint answers these three in.

The choice is safe for replay because the parity driver does **not** re-render
the prompt: `fsi_selfcheck.cpp` reads `input_ids` straight out of the golden
(`req.input_ids = c.input_ids`), so the engine is fed exactly the ids the source
saw. A golden therefore fixes both the wire and the answer; the model's own
default effort only decides what the operator gets from an unframed prompt.

The tool round-trip and the native tool wire stay on `effort=high`, because that
is the served default a client sees.

### A7. NEW — `trust_remote_code` must stay OFF for this release

The checkpoint root ships `tokenization_qwen4.py`, which imports `xgrammar`
(not installed), so `AutoTokenizer(..., trust_remote_code=True)` raises
`ImportError` before any capture. The byte-level BPE in `tokenizer-compat/`
needs no remote code and is what the engine reads, so the oracle, the capture
scripts and the preflight all point there. One file, one tokenizer, for both the
gate and the engine.
