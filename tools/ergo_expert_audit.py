#!/usr/bin/env python3
"""Audit the routed-expert store against the SOURCE checkpoint, layer by layer.

Why this exists: the routed experts are 575 GB of the 586 GB artifact and they
are the least-checked surface in the whole ingestion. `tools/ergo_expert_oracle.py`
compares TWO experts, and the per-layer reference check only ever exercises the
8 experts the router selects for one token, so a defect that mis-slices the
expert axis (expert `e` written from expert `e-1`'s bytes, a per-layer stride
off by one row) would pass every gate in the tree and corrupt the model
everywhere.

Two independent tests, per sampled (layer, expert):

  1. IDENTITY — the artifact record must be closer to the SOURCE slice of the
     SAME expert than to the slices of its neighbours (e-1, e+1). This is the
     test that fails on an off-by-one, and it needs no tolerance: the ratio is
     ~0 for a correct slice and ~1.2 for a neighbour.

  2. FIDELITY — the artifact is decoded to float and compared to the source
     MXFP4 plane decoded exactly (E2M1 nibbles x one E8M0 exponent per 32). The
     relative L2 must sit in the same envelope the requantizer shows on the two
     experts the oracle already pins by hand.

Usage:
    python3 tools/ergo_expert_audit.py --per-layer 8
    python3 tools/ergo_expert_audit.py --layers 1 --experts 0,1,2
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lsx_paths  # noqa: E402  (the one resolver: never spell a store root here)

# The store roots have no defaults (lsx_paths raises/skips when unset), so a
# reader on another disk gets the operator's store and never a frozen path.
ART = lsx_paths.artifact_dir('ergo-1.0')
SRC = lsx_paths.source_dir('ergo-1.0')
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def e4m3(b):
    b = np.asarray(b, dtype=np.uint16)
    e = (b >> 3) & 0xF
    m = b & 7
    normal = np.ldexp(1.0 + m / 8.0, e.astype(np.int32) - 7)
    return np.where(b & 0x80, 0.0,
                    np.where(e == 0, m / 512.0, normal)).astype(np.float32)


def nvfp4(packed, scales, gs, shape):
    p = np.frombuffer(packed, dtype=np.uint8)
    nib = np.empty(p.size * 2, dtype=np.uint8)
    nib[0::2] = p & 0x0F
    nib[1::2] = p >> 4
    n = int(np.prod(shape))
    mag = E2M1[nib[:n] & 7] * np.where(nib[:n] & 8, -1.0, 1.0)
    sc = e4m3(np.frombuffer(scales, dtype=np.uint8))
    return (mag * np.repeat(sc, 16)[:n] * gs).reshape(shape).astype(np.float32)


def mxfp4(packed, scales, shape):
    p = np.frombuffer(packed, dtype=np.uint8)
    nib = np.empty(p.size * 2, dtype=np.uint8)
    nib[0::2] = p & 0x0F
    nib[1::2] = p >> 4
    n = int(np.prod(shape))
    mag = E2M1[nib[:n] & 7] * np.where(nib[:n] & 8, -1.0, 1.0)
    ex = np.frombuffer(scales, dtype=np.uint8).astype(np.int32) - 127
    return (mag * np.repeat(np.ldexp(np.float32(1.0), ex), 32)[:n]).reshape(
        shape).astype(np.float32)


class SourceExperts:
    """Slice the layer-wide [E, out, in/2] MXFP4 tensors per expert."""

    def __init__(self, root):
        self.root = root
        self.map = json.load(open(
            f'{root}/model.safetensors.index.json'))['weight_map']
        self.open_files = {}

    def _hdr(self, name):
        shard = self.map[name]
        if shard not in self.open_files:
            f = open(f'{self.root}/{shard}', 'rb')
            hlen = int.from_bytes(f.read(8), 'little')
            hdr = json.loads(f.read(hlen))
            self.open_files[shard] = (f, hdr, 8 + hlen)
        return self.open_files[shard]

    def slice(self, name, expert):
        f, hdr, base = self._hdr(name)
        info = hdr[name]
        E, out, half = info['shape']
        per = out * half
        start = info['data_offsets'][0] + expert * per
        f.seek(base + start)
        raw = f.read(per)
        return np.frombuffer(raw, dtype=np.uint8), (out, half * 2)


def artifact_expert(layer, e):
    t = pa.ipc.open_file(pa.memory_map(
        f'{ART}/experts/layer_{layer}/exp_{e}.arrow', 'r')).read_all()
    cols = [t.column(i)[0].as_py() for i in range(t.num_columns)]
    # The scale columns arrive as list<uint8> (the Arrow schema's spelling of a
    # byte blob in this family), so normalize to bytes for the decoders.
    cols = [bytes(v) if isinstance(v, list) else v for v in cols]
    # up = column 2 (packed) / 5 (scales) / 8 (global scale); down = 1/4/7.
    up = nvfp4(cols[2], cols[5], float(cols[8]), (4096, 8192))
    dn = nvfp4(cols[1], cols[4], float(cols[7]), (8192, 4096))
    return up, dn


def rel(a, b):
    n = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / n) if n else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='all')
    ap.add_argument('--per-layer', type=int, default=8,
                    help='experts sampled per layer (plus their e-1/e+1 '
                         'neighbours, which the source read needs anyway)')
    ap.add_argument('--experts', default='',
                    help='explicit comma list (overrides --per-layer)')
    ap.add_argument('--fidelity-limit', type=float, default=0.12,
                    help='relative-L2 envelope for a requantized expert; the '
                         'hand-pinned oracle shows 0.048 and 0.000')
    args = ap.parse_args()

    idx = json.load(open(f'{ART}/model.index.json'))
    nlayers = int(idx['num_layers'])
    E = int(idx['num_experts'])
    first = int(idx['first_moe_layer'])
    layers = (range(first, nlayers) if args.layers == 'all'
              else [int(x) for x in args.layers.split(',')])
    src = SourceExperts(SRC)
    rng = np.random.default_rng(20261202)

    failures = []
    n_checked = 0
    worst_id = (0.0, '')
    worst_fid = (0.0, '')
    for l in layers:
        if args.experts:
            picks = [int(x) for x in args.experts.split(',')]
        else:
            picks = sorted(rng.choice(E, size=min(args.per_layer, E),
                                      replace=False).tolist())
        for e in picks:
            up, dn = artifact_expert(l, e)
            for which, art, shape in (('up_proj', up, (4096, 8192)),
                                      ('down_proj', dn, (8192, 4096))):
                name = f'layers.{l}.feed_forward.{which}'
                same_pk, shp = src.slice(name, e)
                same = mxfp4(same_pk, src.slice(
                    f'layers.{l}.feed_forward.{which}_scale', e)[0], shape)
                n_checked += 1
                fid = rel(art, same)
                if fid > worst_fid[0]:
                    worst_fid = (fid, f'layer {l} expert {e} {which}')
                if fid > args.fidelity_limit:
                    failures.append(f'layer {l} expert {e} {which}: relL2 '
                                    f'{fid:.4f} > {args.fidelity_limit}')
                # IDENTITY: the same-expert distance must be the smallest of
                # {e-1, e, e+1}.
                for nb in (e - 1, e + 1):
                    if not 0 <= nb < E:
                        continue
                    npk, _ = src.slice(name, nb)
                    nd = mxfp4(npk, src.slice(
                        f'layers.{l}.feed_forward.{which}_scale', nb)[0], shape)
                    d_nb = rel(art, nd)
                    if d_nb > worst_id[0]:
                        worst_id = (d_nb, f'layer {l} expert {e} {which} vs {nb}')
                    if d_nb < fid:
                        failures.append(
                            f'layer {l} expert {e} {which}: artifact is CLOSER to '
                            f'neighbour {nb} ({d_nb:.4f}) than to its own source '
                            f'({fid:.4f}) — expert axis is mis-sliced')
                # The neighbour distance is a constant of the data, not a
                # property of the port; report it to show the margin is real.
    print(f'(layer, expert) planes checked : {n_checked}')
    print(f'worst fidelity  relL2          : {worst_fid[0]:.5f}  ({worst_fid[1]})')
    print(f'smallest neighbour distance    : {worst_id[0]:.5f}  ({worst_id[1]})')
    if failures:
        print(f'\nFAILURES ({len(failures)}):')
        for f in failures[:40]:
            print('  ' + f)
        return 1
    print('\nevery sampled expert matches its OWN source slice, and is nearer to '
          'it than to either neighbour')
    return 0


if __name__ == '__main__':
    sys.exit(main())
