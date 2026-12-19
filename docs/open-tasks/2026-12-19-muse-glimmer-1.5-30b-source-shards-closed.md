# Muse-Glimmer-1.5-30B source shards: 716 embedded JSON error payloads (2026-12-19)

Not a logestix defect — a download-integrity incident in the source vault that
produced a failed ingestion attempt and was resolved before gating.

## What was observed

- The first conversion of `meta-models/Muse-Glimmer-1.5-30B` built an artifact
  whose `ScanArtifactTree` pass failed on rule D1 (`dtype U8` for the NVFP4
  planes — the parent's converter predated the codec-name rule; fixed to
  `NVFP4`/`F8_E4M3` for both siblings).
- After the D1 fix the artifact published (19 GiB, `mask=34`, 1459 pinned
  records), but SelfCheck failed with `tok=-1` and NaN logits; layer-0 probes
  showed `global_scale` values of 3.17e+36 / 4.45e+31 on most projections.
- Root cause: **all 12** `model-XXXXX-of-00012.safetensors` shards carried
  embedded 145-byte JSON error payloads from the earlier modelscope download:
  `{"Code":10990101007,"Message":"获取模型文件失败，文件内容为空","RequestId":"…","Success":false}`
  — 716 occurrences in total (72/63/73/67/69/63/56/70/53/46/41/43 per shard),
  each overwriting BF16 weight bytes. Every shard failed its sha256 against the
  modelscope repository manifest; metadata files (config/tokenizer/template)
  matched.

## Resolution

- The shards were re-downloaded externally (operator) and verified: all 12
  match the manifest sha256, 0 embedded JSON payloads remain.
- The corrupted artifact was removed and re-converted from the verified shards
  (`lsxforge --muse --codec-profile nvfp4`, ~2.5 min): 52 layers, 809 vision
  tensors counted, 1459 pinned records, `artifact.fb` sha256
  `241287cc174b208f6476f4e119f412aa2f65096182ba18e69dc46c19f9200c40`.
- All gates re-run green on the clean tree: SelfCheck Paris ×3
  `01c0c0637c8444b4` (top-1 13796), ATEM tool round-trip, FSI/CODE/DET/MCP 3/3,
  perf 51.99 t/s (perf) / 52.35 t/s (r3) at 2048 tokens.
- Recorded as a checkpoint-level note in
  `docs/model-reports/2026-12-19-Muse-Glimmer-1.5-30B.md` (advise authors/users
  to gate shards on sha256; the symptom is trivially detectable NaN logits).
