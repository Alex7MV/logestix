# finmayak_advisor — reference instantiation of GuidedAdvisoryDag

A declarative example, not a product surface. Two files drive it:

| file | what it is |
|---|---|
| `advisory_dag.json` | the whole pipeline: slots, intents, catalogue schema, hard constraints, scoring weights, guard rules and reply templates |
| `funds_catalog.json` | 15 funds over seven asset classes — money market ×2, short OFZ ×2, long OFZ ×2, corporate bonds ×2, broad equity ×3, gold ×2, mixed ×2 |

**The values are illustrative and written for this demo.** Names, management
companies and every percentage are invented; nothing here is an offer, a quote or
market data. What is real is the *shape*: the fields, the relationships the tests
assert (a money-market fund is the least drawdown-exposed thing in the catalogue,
exactly one fund is qualification-gated, a long-horizon fund never claims a short
minimum term), and the fact that the pipeline is driven entirely from these two
documents.

Nothing in `libs/taskmosaic/` mentions funds, tickers, OFZ bonds or PIFs (Russian
mutual funds). That is
machine-checked by
`tests/test_taskmosaic_guided_advisory_dag.cpp` → "library source carries no
domain vocabulary", so this directory is the only place the vertical exists. A
second domain is a second pair of files like these, not a second library.

## Run it

```bash
build/linux-debug/apps/taskmosaic/taskmosaic_advisory_demo \
  --config examples/finmayak_advisor/advisory_dag.json \
  --catalog examples/finmayak_advisor/funds_catalog.json
```

The built-in script is the three-turn scenario the tests pin:

1. the beginner utterance ("I don't understand anything about funds") → a
   beginner asking for the basics: the
   clarifier opens with the explanation preamble and asks at most two questions.
2. the three-slot utterance ("for 5 years, drawdown up to 20 percent, I am
   unqualified") → slots complete,
   the deterministic solver filters and scores, the reply compares the Top-3 and
   carries the disclaimer.
3. the objection utterance ("what if the market falls?") → the objection is
   answered from the *same*
   `DecisionEvidence` the comparison used.

Every turn prints its trace — matched slots, how many candidates each hard
constraint removed, the resulting order, the guard verdict, and
`solver_us` / `guard_us` / `turn_us` in microseconds:

```
[turn 2] SlotExtractor | extract | matched=3 missing=0 (14 us)
[turn 2] Solver | solve | catalog=15 eligible=9 rejected=6 (31 us)
[turn 2] PostRenderGuard | check | attempt 0 accepted (7 us)
[turn 2] turn total: 58 us
```

Flags:

| flag | effect |
|---|---|
| `--config <path>` | the DAG document (required unless `--check` fails loudly) |
| `--catalog <path>` | the catalogue (required) |
| `--script <path>` | one utterance per line, instead of the built-in scenario |
| `--inject-violation <kind>` | `fake_ticker`, `distorted_number`, `directive_phrase`, `no_disclaimer` — the first render attempt is sabotaged so the retry and the fallback are observable |
| `--dump-evidence` | print the full `DescribeEvidence` breakdown for each recommendation |
| `--check` | validate both documents and exit (0 ok, 2 invalid) |

`--inject-violation` is the interesting one: it proves the guard is doing work,
because the trace shows the rejected attempt, the diagnostic handed to the retry,
and the clean answer that follows.
