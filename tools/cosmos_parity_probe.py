#!/usr/bin/env python3
"""Engine-vs-source parity probe for the Cosmos3-Edge text tower.

The lifecycle gates answer "does the artifact agree with the goldens"; this
answers the prior question — "does the ENGINE compute what the source
checkpoint computes". It runs the same framed prompt through

  * tools/cosmos_oracle.py  (float32 numpy reimplementation of NVIDIA's
    published forward), and
  * the converted artifact through `lsxbenchmark --prompt ... --max-gen 1`

and compares the first generated token id.

A disagreement is a kernel/semantics defect, not a quantization one: this
family has no quantization (bf16 profile), so there is nothing between the
source's arithmetic and ours except the kernels themselves.

    python3 tools/cosmos_parity_probe.py --model <ckpt> --artifact-id cosmos-edge
"""
import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cosmos_oracle  # noqa: E402
import cosmos_golden_capture as cg  # noqa: E402

# Prompts whose continuation the source reproduces deterministically at several
# lengths (padded contexts included), so a mismatch cannot be blamed on a
# near-tie: "France" wins by a wide margin at 13, 73 and 193 tokens.
PROBES = [
    "The Eiffel Tower is located in Paris, the capital of",
    "The quick brown fox jumps over the lazy",
    "def add(a, b):\n    return",
]

# `--selfcheck` prints `first token : 1234 ' Paris'`: the engine's own
# framed first token, which is what the oracle must agree with.
TOKEN_RE = re.compile(r"first token\s*:\s*(\d+)")


def engine_first_token(benchmark, artifact_id):
    out = subprocess.run(
        [benchmark, "--model", artifact_id, "--selfcheck", "--prompt",
         PROBES[0]],
        capture_output=True, text=True, timeout=3600)
    text = out.stdout + out.stderr
    m = TOKEN_RE.search(text)
    if m is None:
        return None, text
    return int(m.group(1)), text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifact-id", default="cosmos-edge")
    ap.add_argument("--benchmark",
                    default="build/jetson-orin-release/apps/lsxbenchmark/lsxbenchmark")
    ap.add_argument("--oracle-only", action="store_true")
    args = ap.parse_args(argv)

    tok = cg.load_tokenizer(args.model)
    oracle = cosmos_oracle.Oracle(args.model)

    rows = []
    for probe in PROBES:
        ids = cg.render_frame(tok, probe)
        gen = oracle.generate(ids, max_new_tokens=1)
        rows.append((probe, gen[0], tok.decode(gen)))
        print(f"[oracle] {probe!r} -> {gen[0]} {tok.decode(gen)!r}",
              file=sys.stderr)
    if args.oracle_only:
        return 0

    engine_tok, log = engine_first_token(args.benchmark, args.artifact_id)
    if engine_tok is None:
        print(log[-2000:], file=sys.stderr)
        raise SystemExit("could not read the engine's token from the log")
    want = rows[0][1]
    print(f"[engine] {PROBES[0]!r} -> {engine_tok}")
    print("[parity]", "PASS" if engine_tok == want else
          f"FAIL (engine {engine_tok} != oracle {want})")
    return 0 if engine_tok == want else 1


if __name__ == "__main__":
    sys.exit(main())
