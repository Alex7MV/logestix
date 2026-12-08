#!/usr/bin/env python3
"""Where does the Ergo stack stop depending on its input?

Reads the whole-prefill residual map (`LSX_ERGO_DUMP=<dir>` writes
`prefill_rows.f32`: row (step, l) is the stream INTO layer l at position `step`,
row (step, num_layers) the final residual) and reports, per layer:

  * how many of the positions predict a DISTINCT next token under a logit lens
    against the artifact's own `norm.weight` / `output.weight` — a healthy deep
    layer keeps most of them, a collapsed one predicts one token everywhere;
  * the DC share of the stream (|mean over positions| / mean |row|): a stream
    that is one direction shared by every position is nearly 1.0;
  * the same two numbers for the LAYER CHANGE, which separates "the layer
    stopped contributing" from "the layer contributes the same thing everywhere".

The distinction matters: a stream that is position-invariant because the model
finished its work looks different from one where every branch injects its own
constant, and the second is a defect.

Usage:
    python3 tools/ergo_collapse_probe.py --dump /mnt/fast_storage/tmp/ergo/dump
    python3 tools/ergo_collapse_probe.py --dump DIR --sweep   # the full table
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lsx_paths  # noqa: E402

ART = lsx_paths.artifact_dir('ergo-1.0')


def arrow(path):
    return pa.ipc.open_file(pa.memory_map(path, 'r')).read_all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True)
    ap.add_argument('--sweep', action='store_true', help='every layer')
    ap.add_argument('--step', type=int, default=4)
    args = ap.parse_args()

    idx = json.load(open(f'{ART}/model.index.json'))
    H = int(idx['hidden_size'])
    V = int(idx['vocab_size'])
    L = int(idx['num_layers'])

    g = arrow(f'{ART}/pinned/global.arrow')
    gm = {g.column(0)[i].as_py(): i for i in range(g.num_rows)}
    w = np.frombuffer(bytes(g.column(3)[gm['norm.weight']].as_py()),
                      dtype=np.float32)
    b = bytes(g.column(3)[gm['output.weight']].as_py())
    head = (np.frombuffer(b, dtype=np.uint16).astype(np.uint32) << 16)
    head = head.view(np.float32).reshape(V, H)

    rows = np.fromfile(f'{args.dump}/prefill_rows.f32', dtype=np.float32)
    S = rows.size // ((L + 1) * H)
    rows = rows.reshape(S, L + 1, H)
    print(f'{S} positions x {L + 1} rows')

    def lens(x):
        xn = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-12) * w
        return xn @ head.T

    def dc(x):
        return float(np.linalg.norm(x.mean(0)) / np.linalg.norm(x, axis=1).mean())

    print()
    print('layer | distinct top1 | DC(stream) | DC(change) | |change|/|stream|')
    layers = range(0, L, 1 if args.sweep else args.step)
    for l in layers:
        x = rows[:, l]
        d = rows[:, l + 1] - x
        t1 = [int(np.argmax(lens(x[i]))) for i in range(S)]
        print(f'{l:5d} | {len(set(t1)):5d} / {S:3d}  | {dc(x):10.4f} | '
              f'{dc(d):10.4f} | '
              f'{np.linalg.norm(d, axis=1).mean() / np.linalg.norm(x, axis=1).mean():.4f}')

    final = rows[:, L]
    t1f = [int(np.argmax(lens(final[i]))) for i in range(S)]
    print(f'\nfinal: {len(set(t1f))} distinct top1 over {S} positions, '
          f'DC {dc(final):.4f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
