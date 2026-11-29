# Cosmos3-Edge (text tower) — open items

Model: `nvidia/Cosmos3-Edge`, ingested 2026-11-29 as `cosmos-edge` (family
`cosmos`, dense, bf16 profile). Report:
`docs/model-reports/2026-11-29-Cosmos3-Edge.md`. Matrix:
`docs/SELFCHECK_MATRIX.md` §2.

The row is green where the SOURCE let it be green: Paris SelfCheck ×3 bit-exact
(`logits_hash 5a15463afa4eef20`) and a harness-seeded perf row on a Jetson Orin
NX 16 GB (5.25 t/s auto / 2.50–5.26 t/s bit-exact, ttft ≈ 966 ms). Three gaps
remain, and none of them is a kernel question.

## R23 — FSI/CODE/DET goldens cannot be captured from this source

`golden_debt.{fsi,code,det}` in the manifest. **Measured, not assumed:** the
float32 source oracle (`tools/cosmos_oracle.py`, `--selftest` green) was run on
all nine prompts and the 4B checkpoint degenerates into a repeating run inside
roughly 40 tokens on every one:

```
FSI-TEST-01  -> '[F9-19911111111111111111111111111111…'
FSI-TEST-02  -> '[C, [],[],[],[],[],[],[],[],[],…'
CODE-TEST-01 -> '{ "root": "1", "2", "3", "3", "3", "3", …'
DET-TEST-03  -> '[CONTEXT]: [CONTEXT]: [CONTEXT]: [CONTEXT]: …'
```

So there is no formula, program or single-token answer to pin, and a golden
built from the prompts' Expected Template would record a template rather than
the model. Asking an *instruction* of the length this model follows does work
(`…what is the capital of France?` → `Paris` as the first content token), which
is why the SelfCheck probe is worded that way, but no instruction wording tried
produced a usable financial formula or program.

**What would close it:** a larger Cosmos3 checkpoint ingested into the same
family (the converter, loader and kernels are size-agnostic), or a
vendor-published reasoning sample for this checkpoint. Neither exists today, and
the honest state is debt with the raw streams preserved.

## R24 — MCP gate measured red (0/3)

`test_cosmos_dense_mcp_selfcheck` runs and fails, it does not skip. All three
JSON-RPC prompts get a markdown fence and then a byte-repeat run, so the gate
reports `diff='no JSON-RPC … payload'` with the raw stream attached. The failure
mode is the same source degeneration as R23, on a gate whose expected payload is
protocol-defined — which makes it the cleanest available measurement of how far
this checkpoint is from instruction-following.

**Not fixable on our side**: the golden is the protocol, and the model does not
emit it. Re-measure if a larger sibling is ingested.

## R25 — real-weight tool round-trip red

The converted model emits `<parameter=city="Paris">` where the checkpoint's own
template specifies `<parameter=city>` followed by the value on its own line, so
the shared parser (correctly) finds no call. `tool_roundtrip` is declared
`false` in the manifest for this row.

The renderer and the parser are NOT in question: `test_cosmos_tool_framing`
proves render+parse round-trip on a synthetic tokenizer, and it pins the
generation prompt this checkpoint actually uses
(`<|im_start|>assistant\n<think></think>`, no newline inside the closed block —
the shared Qwen renderer spells it differently and the engine now swaps the
suffix explicitly).

**What would close it:** a Cosmos3 checkpoint whose tool-calling fidelity is
better than 4B. The gap is the source's, and it is recorded rather than papered
over with a lenient parser.
