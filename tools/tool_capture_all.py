#!/usr/bin/env python3
"""Capture TOOLSelfCheck goldens for every generative manifest row.

The expected calls are contract-defined, so this is tokenizer-only work (no
source-model forward pass). It is the loop that produced
`tests/fixtures/tool/*.json`, kept so the capture is reproducible instead of a
transcript of shell history.

Failures are collected, not fatal: a row whose checkpoint is absent or whose
chat template cannot render tools declares `golden_debt.tool` in its manifest.
"""
import os
import subprocess
import sys

import lsx_paths

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def main():
    only = set(sys.argv[1:]) or None
    rows = []
    for doc in lsx_paths.rows():
        if doc.get("verification_class") != "generative_llm":
            continue
        model_type = doc["model_type"]
        if only and model_type not in only:
            continue
        checkpoint = lsx_paths.source_dir(model_type)
        if not checkpoint.is_dir():
            rows.append((model_type, "", "no checkpoint directory at " +
                         str(checkpoint)))
            continue
        has_checkpoint = any(
            entry.name in ("config.json", "params.json") or
            entry.name.endswith(".safetensors")
            for entry in checkpoint.iterdir())
        if not has_checkpoint:
            rows.append((model_type, "", "empty placeholder (weights not "
                                         "downloaded) at " + str(checkpoint)))
            continue
        rows.append((model_type, str(checkpoint), ""))

    failed = []
    for model_type, checkpoint, why in rows:
        if not checkpoint:
            print("SKIP %-32s %s" % (model_type, why), flush=True)
            failed.append((model_type, why))
            continue
        out = os.path.join(REPO, "tests", "fixtures", "tool",
                           model_type + ".json")
        cmd = [sys.executable, os.path.join(HERE, "tool_capture.py"),
               "--model", checkpoint, "--type", model_type, "--out", out]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-1:] or [""]
            print("FAIL %-32s %s" % (model_type, tail[0][:160]), flush=True)
            failed.append((model_type, tail[0][:160]))
        else:
            print("OK   %-32s" % model_type, flush=True)
    print("\n%d ok, %d failed" % (len(rows) - len(failed), len(failed)))
    for model_type, why in failed:
        print("  failed: %s (%s)" % (model_type, why))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
