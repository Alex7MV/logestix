# Parity goldens — declared debt and how a golden is captured

### K. Golden-debt: the declared list, and why it is not a hard failure (2026-10-06)

Vector 2 of the three "will it recur" holes is now closed. `test_model_suite_guard`
carries a new case that pairs every `Suites()` row against `tests/fixtures/{fsi,code,det}`
and is machine-enforced in **both** directions:

- a parity golden that is missing **and not declared** in `kGoldenDebt` fails;
- a `kGoldenDebt` row whose golden now exists fails too, so the list cannot outlive
  the problem and rot;
- a `kGoldenDebt` row matching no live gap fails, so renames do not leave dead entries.

Current state: **39 declared debt entries** across thirteen model rows that have
none (or only some) of the three goldens. That number is the honest coverage figure, and
until now it was only obtainable by diffing two directories by hand.

The design choice worth recording: this is **declared debt, not a hard requirement**.
A hard requirement would paint nine families red on the next fast run and demand
capturing goldens for every one — including models with no local safetensors, which
is hours of work plus vault access we do not have here. Declared debt gets the
property that actually matters (a new family cannot be added quietly without
goldens, and the remaining gap is enumerable from test output) without pretending the
existing debt is smaller than it is. A missing golden stays a SKIP; what changes is
that it can no longer be invisible.

The last single-stage entry here, `granite-4.2-30b:code`, closed 2026-11-03
(its golden had existed since 2026-10-07; archived with the inference defect
found alongside it). The mechanism remains: a family can look fully wired across
all four parity stages and still have a hole in one of them.

§L (the MCP rollout) is closed — see
[`../2026-11-28-mcp-gate-rollout-closed.md`](../2026-11-28-mcp-gate-rollout-closed.md).
The `mcp` stage is now a required lifecycle stage with 39 goldens and 9 declared
debt rows, so the mechanism described above applies to it unchanged.

### K2. The matrix's `framed` annotation is hand-written and partly unverified (2026-12-02)

`docs/SELFCHECK_MATRIX.md` marks some SelfCheck rows `framed`, which tells a reader
how to interpret that row's recorded `logits_hash`: a family whose chat template is
applied answers a different probe than one fed the raw BPE sentence. The probe
itself is a manifest field (`selfcheck_frame_prompt`, `selfcheck_max_gen`,
`selfcheck_bit_exact`) and is enforced; the **annotation is typed by hand** and was
never checked against it.

`tools/check_selfcheck_matrix.py` now reports the disagreement. It changes nothing:
rewriting an annotation asserts which probe produced a hash, and that is a
measurement, not an edit. Run by hand (`--root .`), deliberately not in ctest — the
same rule as `tools/check_open_tasks.py`, since a docs guard does not belong in the
fast sweep.

**Measured 2026-12-02** (47 matrix rows read):

- **1 contradiction** — `gigachat4-37b-a4b` is annotated `framed` while its
  manifest says `selfcheck_frame_prompt: false`. The manifest governs the gate (it
  decides the ids the selfcheck feeds), so the annotation is a stale claim about
  provenance, not a gate that passes wrongly.
- **17 rows with `selfcheck_frame_prompt: true` and no annotation**:
  `alice-foundation-80b-a3b`, `glm-5.3-flash`, `gemma-4-26b-a4b-it`,
  `mellum2-12b-a2.5b-thinking`, `ornith-1.5-35b-a3b`, `xing4.0-29b-a4b`,
  `mistral-large-4-1t`, `deepseek-v4.1-flash`, `minimax-m3`, `minimax-m3.1-flash`,
  `hy-memory-30b-a3b`, `mistral-small-4-119b`, `flint`, `beam`, `ling`,
  `step-5-preview`, `cosmos-edge`. Absent provenance is weaker than a wrong one and
  does not fail the tool (exit 0), because nobody claimed anything.

**Why debt and not a fix.** A wrong annotation misleads a reader; it cannot make a
gate pass. That is the same argument §K makes for missing goldens, and it is why
this is declared rather than enforced.

**How it closes, mechanically.** Since 2026-12-02 a row's gate enforces the hash its
own manifest declares (`LSX_SELFCHECK_EXPECT_HASH` is emitted from
`gates.selfcheck.logits_hash`, and the probe comes from the same row), so a declared
probe that disagrees with the one that produced the recorded hash shows up as a RED
gate. That makes closure a measurement per row:

- **3 of the 17 are measurable on this host** — `gemma-4-12b-it`,
  `mellum2-12b-a2.5b-thinking`, `cosmos-edge` have converted trees in the artifact
  store. Run their selfcheck target: green means the declared probe reproduces the
  recorded hash, so the row needs the annotation added, not the manifest changed.
- **14 of the 17 cannot be checked here** — no artifact on disk (the store holds 14
  profile directories in total), so they stay debt until the trees are converted.
- `gigachat4-37b-a4b` is the same measurement with the opposite finding to look for.

The 708B's row was corrected from `framed` to `raw BPE` on 2026-12-02 because the
measurement already existed: its gate ran on this driver's probe (raw BPE,
`selfcheck_max_gen=2`) and reproduced `4c91393c68d0b3e8`, the value the row already
carried. That is the evidence standard the remaining 18 rows need — an annotation
may not be corrected without it.

**Closed 2026-12-17 — the 37B contradiction.** The contradiction bullet above is
history: `gigachat4-37b-a4b`'s artifact had been reclaimed, so the checkpoint was
re-converted to a scratch tree (`/mnt/fast_storage/tmp/gigachat4-37b-a4b-nvfp4`,
23.2 GiB, nvfp4 mask 34, 6019 planes, `lsxforge --verify` 0 problems) and the
manifest's own probe was run on it: raw BPE (`selfcheck_frame_prompt: false`),
`selfcheck_max_gen=2`, `kAuto` (`selfcheck_bit_exact: false`), `LSX_CPU_MOE=off`.
Three cycles reproduced `logits_hash 20148869d4404e55`, top-1 19904 `Paris`, and
the tool round-trip returned `get_weather {"city":"Paris"}`. The probe the
manifest declares reproduces the recorded hash — the same evidence standard the
708B met — so the matrix annotation was corrected from `framed` to `raw BPE`;
the manifest field was already right. `tools/check_selfcheck_matrix.py --root .`
now reports 0 contradictions (the 19 unannotated rows remain the live part of
§K2).
