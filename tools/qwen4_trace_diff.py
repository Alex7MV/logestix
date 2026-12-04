#!/usr/bin/env python3
"""Compare the engine's layer trace with the BF16 oracle's, record by record.

Both files use the same layout: 16-byte label, [layer:i32, dtype:i32, count:i32],
then `count` f32. The comparison answers one question per component:

    which is the FIRST layer/tap where the engine leaves the source?

Every tap before it is clean, so the culprit lies in the code between that tap and
the previous one — that is the whole value of doing this instead of guessing.

Rel-L2 is reported, because a 4-bit body is expected to differ slightly: what
identifies a BUG is a tap whose error is orders of magnitude above its neighbour,
or a sign/scale discontinuity, not a small uniform offset.

Usage: python3 tools/qwen4_trace_diff.py engine.bin oracle.bin [--top N]
"""
import argparse
import struct
import sys

import numpy as np


def read(path):
    """{ (label, layer): np.array } plus the write order."""
    out, order = {}, []
    with open(path, "rb") as fh:
        while True:
            label = fh.read(16)
            if len(label) < 16:
                break
            label = label.rstrip(b"\0").decode()
            layer, dtype, count = struct.unpack("<3i", fh.read(12))
            payload = fh.read(4 * count)
            if len(payload) < 4 * count:
                break
            out[(label, layer)] = np.frombuffer(payload, dtype=np.float32)
            order.append((label, layer))
    return out, order


def rel_l2(a, b):
    """Relative L2, matching the converter's/audit's convention: ||a-b||/||b||."""
    den = float(np.linalg.norm(b.astype(np.float64)))
    num = float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)))
    return num / den if den > 0 else float("nan")


def cosine(a, b):
    na = float(np.linalg.norm(a.astype(np.float64)))
    nb = float(np.linalg.norm(b.astype(np.float64)))
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("oracle")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    eng, _ = read(args.engine)
    ora, _ = read(args.oracle)
    common = [k for k in ora if k in eng]
    if not common:
        print("no common records — do the two files cover the same taps?")
        print("engine labels:", sorted({k[0] for k in eng}))
        print("oracle labels:", sorted({k[0] for k in ora}))
        return 1

    rows = []
    for key in common:
        a, b = eng[key], ora[key]
        if a.shape != b.shape:
            # The engine's post-scatter stream is 8192-wide (H*hc); HF keeps
            # that tensor inside GatedResidual and hands its MLP the 2048-wide
            # mixed view instead, so the two are not the same quantity and no
            # amount of slicing makes them comparable. Reported, not compared.
            rows.append((key, float("nan"), float("nan"),
                         f"not comparable ({a.shape[0]} vs {b.shape[0]}): HF does "
                         f"not expose this tap"))
            continue
        rows.append((key, rel_l2(a, b), cosine(a, b), ""))

    # Order by layer, then by the tap order within a layer.
    tap_order = {"layer_in": 0, "after_ple": 1, "attn_out": 2, "after_attn": 3,
                 "moe_out": 4, "pre_head": 5}
    rows.sort(key=lambda r: (r[0][1], tap_order.get(r[0][0], 9)))

    print(f"{'layer':>5} {'tap':<11} {'relL2':>10} {'cosine':>10}  note")
    for (label, layer), err, cos, note in rows:
        flag = ""
        if note:
            flag = "  <-- " + note
        elif err > 0.30:
            flag = "  <-- DIVERGED"
        print(f"{layer:>5} {label:<11} {err:>10.6f} {cos:>10.6f}{flag}")

    valid = [r for r in rows if not r[3] and np.isfinite(r[1])]
    if not valid:
        return 1
    worst = max(valid, key=lambda r: r[1])
    print(f"\nworst tap: {worst[0][0]} layer {worst[0][1]}  relL2 {worst[1]:.6f}")
    # The first tap whose error jumps by more than 3x over the previous tap of
    # the same kind is the divergence point; uniform small error is 4-bit noise.
    print("\nper-tap error profile (mean relL2 over layers):")
    for tap in tap_order:
        vals = [r[1] for r in valid if r[0][0] == tap]
        if vals:
            print(f"  {tap:<11} mean {np.mean(vals):>9.6f}  max {np.max(vals):>9.6f}"
                  f"  (n={len(vals)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
