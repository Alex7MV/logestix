# 2026-12-05 — the uncatalogued ERNIE-Base download is evicted (§W)

## The item as it stood (verbatim from `live/infra-migrations.md`, 2026-11-28)

### W. A checkpoint in the store that no registry row describes (2026-11-28)

`<LSX_SOURCE_ROOT>/baidu/ERNIE-5.5-Flash-Base-BF16` is a complete download (128
safetensors shards, `config.json`) and there is no
`models/baidu/ERNIE-5.5-Flash-Base-BF16.json`. The store is org-nested, so this is
not a layout defect — it is a model the registry cannot describe: no converter, no
passport, no geometry, therefore no row (`status: not-built` requires the row's
architecture fields, and inventing them would claim an ingestion that does not
exist).

Measured 2026-11-28: 23 org directories on disk, 22 in the registry; 39
checkpoints with weights on disk, 2 with a built artifact.

**Fix shape:** either ingest it (Stage 0 triage in `ingesting-a-model`) or evict
it, and add the reverse-direction check — "every checkpoint under the source root
belongs to a row, or is declared as an uningested download" — to
`test_model_suite_guard`, so the store and the registry cannot drift silently.

## What closed it

**Operator decision, 2026-12-05: evict.** The checkpoint was deleted, not
ingested:

```
rm -rf /mnt/fast_storage/lsx_model/baidu/ERNIE-5.5-Flash-Base-BF16
rmdir  /mnt/fast_storage/lsx_model/baidu          # left empty by the removal
```

534 GB reclaimed — the store went from 1.5 TB to 2.0 TB available on `/dev/md0`.
The waiver entry for `baidu/ERNIE-5.5-Flash-Base-BF16` was removed from
`tools/store_drift.json` in the same change, because a waiver whose subject is
gone is a **stale waiver**, which the check reports as a FAIL by design
(`tools/gen_model_manifest.py` → `load_drift_waivers`).

Why eviction and not ingestion: this is the **pretrained BASE** checkpoint, and
the three instruction-following gates cannot be green on it. That was measured on
a complete 150 GB conversion and is recorded in
`docs/model-reports/2026-11-19-ERNIE-5.5-Flash.md` — FSI 0/3, CODE 0/3, DET 0/3,
each extracting an empty string because the base weights degenerate into a
repeated token cycle on out-of-distribution instruction bodies, while DET's
3 runs x 3 prompts were bit-identical (so the decode path was stable and the red
was capability, not instability). The row that replaces it is
`baidu/ERNIE-5.5-Flash-Preview` — the same architecture and, byte for byte, the
same `tokenizer.json` (15 883 304 B), post-trained, i.e. the variant those gates
can actually pass.

## Verification of the close

Both halves of the store check, measured on this host after the removal:

```
$ LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact \
    python3 tools/gen_model_manifest.py --check-store
artifact directories read: 16
WAIVED Amazon-FMR/Ergo/nvfp4: ... [feat/ergo-1-0-ingest]
every contradiction is either fixed or declared in tools/store_drift.json (1 declared)

$ python3 tools/gen_model_manifest.py --check-store-source \
    --source-root /mnt/fast_storage/lsx_model
FAIL ai-sage/GigaChat3.5-Omni-432B-A28B (source)
error: 1 undeclared contradiction(s) and 0 stale waiver(s)
```

`0 stale waiver(s)` is the half this close is responsible for: the ERNIE entry was
removed and nothing on disk matches it any more. The `GigaChat3.5-Omni` FAIL is
**independent of this change and pre-existing** — the identical verdict was
measured with the `store_drift.json` restored from `HEAD`, i.e. before the ERNIE
waiver was touched. It is an undeclared download that appeared after the
2026-12-03 measurement in `live/instruments-and-guards.md` §I4 and belongs to that
item, not to §W.

## What this does not close

§I4 stays open: the store check's remaining declared drift (Ergo's artifact and
source, the Mellum2.1 partial download), the 10 rows with no `source_class`, and
the newly appeared `GigaChat3.5-Omni` contradiction above. The reverse-direction
check that §W proposed did land, in a different shape than the one it sketched —
`--check-store` / `--check-store-source` with declared waivers in
`tools/store_drift.json`, enforced in both directions (an undeclared contradiction
fails; so does a stale waiver) rather than inside `test_model_suite_guard`.
