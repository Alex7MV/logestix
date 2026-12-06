# gemma-4-26b-a4b-it — MoE pilot; artifact cannot be published

Source: `google/gemma-4-26B-A4B-it` (49 GB BF16, two safetensors shards,
`architectures: ["Gemma4ForConditionalGeneration"]`). Family `gemma`, class
`Gemma4_26BA4BModel`, `models/google/gemma-4-26B-A4B-it.json`.

This is the pilot family for the CUDA 13.5 router work
(`docs/model-reports/2026-12-05-cuda-13.5-driver-unlock.md`): it owns a `[seq][E]`
fp32 logits scratch and batches one block per token, so a shared top-k selection can
be exercised on a real segment count.

## Open

### `R28` the artifact cannot be published — the whole real-weight lifecycle is unmeasured

**The blocker is gone as of 2026-12-06** (`infra-migrations.md` `M1` closed): the
family converter now names its codecs (`NVFP4` / `F8_E4M3`) instead of `U8`, and
the medgemma-2-26B sibling — same converter, same layout — publishes and passes
its real-weight gates. This row is still `not-built` only because nobody has
re-converted it since; the text below is the state as measured on 2026-12-05.

`lsxforge --gemma4` converts the checkpoint completely (15 GiB of `pinned/` and
`experts/` on disk) and the artifact scan then refuses:

```
artifact scan: converter wrote pinned/layer_0.arrow with dtype U8 for
'model.language_model.layers.0.mlp.down_proj.weight.packed';
rule D1 requires the codec to be named (NVFP4/F8_E4M3/I8/BF16/F32)
```

Full analysis and the two candidate fixes: `live/infra-migrations.md` `M1`. The row
is `status: not-built` in the manifest, so this is a recorded gap rather than a
surprise — the manifest was telling the truth.

What this means for the CUDA 13.5 adoption: the router change is verified at kernel
level and by bit-exact parity between its two implementations, **not** by a
`logits_hash` on real weights. SelfCheck, FSI, CODE, DET, MCP, the native tool
round-trip and the perf row all need weights and are all unmeasured for this model.

### `A3.15` the model-stage test is red on the untouched tree

```
[gemma4-26b-a4b] geometry mismatch: hidden_size: expected 2816, got 64
```

The synthetic fixture builds at `hidden 64`; the class validates against its frozen
passport. Confirmed identical with the adoption branch stashed. Fix the fixture, not
the validator.

## Verified (2026-12-05, no weights required)

| stage | result |
|---|---|
| kernels | **pass** — norm 2254 assertions, rotary 140, attn 215, MoE+router 468 |
| load (synthetic) | **pass** |
| router parity | in-block tail and dispatcher arm agree **bit for bit** on four fixtures (tie-at-K, all-8-tied, strictly distinct, seq=1); a reversed tie comparator fails the comparison |
| router perf | dispatcher loses: seq=1 +115 %, seq=512 +20 % — so production stays on the in-block tail |

The four kernel targets had **no build rule** until 2026-12-05: the manifest
registered them and ctest ran binaries compiled on 2026-11-06 while the sources moved
on. Restored, and all four build from current sources and pass.
