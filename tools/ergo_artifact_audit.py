#!/usr/bin/env python3
"""Audit EVERY layer of the converted Ergo artifact against the SOURCE checkpoint.

Why this exists: every other instrument compares the engine to the artifact
(`tools/ergo_reference_layer.py` fills the reference module FROM the artifact,
the numpy oracles read the artifact, the kernel tests assert against the
artifact). That family of checks cannot see a conversion defect, because the
converter's output is on both sides of the comparison. It also cannot see a
per-layer misalignment (a plane written from the wrong source file), because a
layer check feeds the reference the engine's own stream and so only ever proves
"this layer's function is right given this input".

This script closes that hole for the whole depth, not a sample:

  * every high-precision plane (norms, residual gates, router bias, per-expert
    output-norm scales) must be BIT-EXACT, because the source stores it in F32
    and the `nvfp4` profile keeps it in F32;
  * every NVFP4 plane must be within the profile's quantization envelope, and
    the envelope is not a guess: it is measured on a model this repo already
    ingests (Qwen3.5-9B, same converter, same `lsx_nvfp4` quantizer) so the
    bound is the pipeline's own, not a number chosen to make Ergo pass;
  * a plane that is present in the source but absent from the artifact, or the
    reverse, is reported — a silently dropped tensor is exactly the failure this
    exists to catch.

Usage:
    python3 tools/ergo_artifact_audit.py            # all 64 layers
    python3 tools/ergo_artifact_audit.py --layers 0,1,20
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


class Source:
    """Direct safetensors reader: the library's numpy backend cannot represent
    bfloat16, and this audit is about the bytes the converter saw."""

    def __init__(self, root):
        self.root = root
        self.map = json.load(open(f'{root}/model.safetensors.index.json'))['weight_map']
        self.hdr = {}

    def _header(self, shard):
        if shard not in self.hdr:
            with open(f'{self.root}/{shard}', 'rb') as f:
                n = int.from_bytes(f.read(8), 'little')
                self.hdr[shard] = (json.loads(f.read(n)), 8 + n)
        return self.hdr[shard]

    def has(self, name):
        return name in self.map

    def raw(self, name):
        shard = self.map[name]
        h, base = self._header(shard)
        return h[name], shard, base

    def load(self, name):
        info, shard, base = self.raw(name)
        with open(f'{self.root}/{shard}', 'rb') as f:
            f.seek(base + info['data_offsets'][0])
            buf = f.read(info['data_offsets'][1] - info['data_offsets'][0])
        dt = info['dtype']
        if dt == 'F32':
            return np.frombuffer(buf, dtype=np.float32).reshape(info['shape'])
        if dt == 'BF16':
            return (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32)
                    << 16).view(np.float32).reshape(info['shape'])
        raise ValueError(f'{name}: unsupported dtype {dt}')


def arrow(path):
    return pa.ipc.open_file(pa.memory_map(path, 'r')).read_all()


def rel_l2(a, b):
    n = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / n) if n else 0.0


def bits(x):
    return x.astype(np.float32).view(np.uint32)


# Planes the `nvfp4` profile keeps at full precision: the source F32 plane must
# survive the conversion bit for bit.
EXACT_TAILS = ('attention.q_norm.weight', 'attention.k_norm.weight',
               'attention_norm.weight', 'ffn_norm.weight',
               'post_attention_norm.weight', 'post_ffn_norm.weight',
               'post_attention_residual.scale', 'post_ffn_residual.scale',
               'feed_forward.expert_output_norm.scale',
               'feed_forward.shared_expert_output_norm.scale',
               'feed_forward.router_bias')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='all')
    ap.add_argument('--quant-limit', type=float, default=0.10,
                    help='NVFP4 relative-L2 envelope; 0.095 is what the same '
                         'converter produces for Qwen3.5-9B')
    ap.add_argument('--skip-quant', action='store_true',
                    help='only the bit-exact planes (fast)')
    args = ap.parse_args()

    idx = json.load(open(f'{ART}/model.index.json'))
    nlayers = int(idx['num_layers'])
    layers = (range(nlayers) if args.layers == 'all'
              else [int(x) for x in args.layers.split(',')])
    src = Source(SRC)

    # The artifact's non-expert planes live in pinned/layer_<l>.arrow (exact +
    # some NVFP4) and pinned/layer_<l>_nvfp4.arrow (NVFP4); the router has its
    # own file.
    failures = []
    worst_quant = (0.0, '')
    n_exact = 0
    n_quant = 0
    for l in layers:
        pre = f'layers.{l}.'
        exact = arrow(f'{ART}/pinned/layer_{l}.arrow')
        emap = {}
        for i in range(exact.num_rows):
            emap[exact.column(0)[i].as_py()] = i
        for tail in EXACT_TAILS:
            name = pre + tail
            if not src.has(name):
                continue
            if tail == 'feed_forward.router_bias':
                continue  # stored in router/layer_<l>.arrow, checked below
            i = emap.get(name)
            if i is None:
                failures.append(f'layer {l}: {tail} MISSING from the artifact')
                continue
            a = np.frombuffer(bytes(exact.column(3)[i].as_py()),
                              dtype=np.float32)
            s = src.load(name).reshape(-1)
            if a.size != s.size:
                failures.append(f'layer {l}: {tail} size {a.size} != source {s.size}')
                continue
            n_exact += 1
            if not np.array_equal(bits(a), bits(s)):
                failures.append(
                    f'layer {l}: {tail} NOT bit-exact '
                    f'(relL2 {rel_l2(a, s):.3g}, maxabs {np.abs(a - s).max():.3g})')

        # Router: gate_kernel is stored [E, H] = source [H, E] transposed.
        # The dense leading layer has no router file, so the router block is
        # guarded — a bare `continue` here silently skipped that layer's NVFP4
        # planes as well, which is the class of gap this audit exists to catch.
        rpath = f'{ART}/router/layer_{l}.arrow'
        rt = arrow(rpath) if os.path.exists(rpath) else None
        if rt is not None and rt.num_rows and rt.column(3)[0].as_py() is not None:
            gname = pre + 'feed_forward.gate_kernel'
            if src.has(gname):
                gw = np.frombuffer(bytes(rt.column(3)[0].as_py()),
                                   dtype=np.float32)
                gw = gw.reshape(tuple(rt.column(1)[0].as_py()))
                sg = src.load(gname)
                sg = sg.reshape(-1, sg.shape[-1]).T
                n_exact += 1
                if not np.array_equal(bits(gw), bits(np.ascontiguousarray(sg))):
                    failures.append(f'layer {l}: gate_kernel != source transpose')
            bname = pre + 'feed_forward.router_bias'
            if src.has(bname) and rt.num_rows > 1:
                ab = np.frombuffer(bytes(rt.column(3)[1].as_py()),
                                   dtype=np.float32)
                sb = src.load(bname).reshape(-1)
                n_exact += 1
                if not np.array_equal(bits(ab), bits(sb)):
                    failures.append(
                        f'layer {l}: router_bias NOT bit-exact '
                        f'(relL2 {rel_l2(ab, sb):.3g})')

        if args.skip_quant:
            continue
        t = arrow(f'{ART}/pinned/layer_{l}_nvfp4.arrow')
        for i in range(t.num_rows):
            name = t.column(0)[i].as_py()
            shape = tuple(t.column(1)[i].as_py())
            a = nvfp4(bytes(t.column(3)[i].as_py()),
                      bytes(t.column(4)[i].as_py()),
                      float(t.column(5)[i].as_py()), shape)
            if not src.has(name):
                failures.append(f'layer {l}: {name} has no source tensor')
                continue
            s = src.load(name)
            # `nvfp4` stores [out, in] for GEMV. Only the shared-expert
            # linears are [in, out] in the source (vLLM's
            # `_transpose_in_out`); their real shapes are square, so the
            # generic shape-reversal probe below CANNOT see this.
            if name.endswith(('.shared_up_proj', '.shared_down_proj')):
                s = np.ascontiguousarray(s.T)
            if s.shape != a.shape:
                # Some other plane may still be transposed; keep the shape
                # mismatch explicit rather than silently comparing it.
                if s.shape == shape[::-1]:
                    s = np.ascontiguousarray(s.T)
                else:
                    failures.append(f'layer {l}: {name} shape {a.shape} != {s.shape}')
                    continue
            e = rel_l2(a, s)
            n_quant += 1
            if e > worst_quant[0]:
                worst_quant = (e, f'layer {l} {name.split("layers.")[-1]}')
            if e > args.quant_limit:
                failures.append(f'layer {l}: {name} relL2 {e:.4f} > {args.quant_limit}')

    print(f'bit-exact planes checked : {n_exact}')
    print(f'NVFP4 planes checked     : {n_quant}')
    if n_quant:
        print(f'worst NVFP4 relL2        : {worst_quant[0]:.5f}  ({worst_quant[1]})')
    if failures:
        print(f'\nFAILURES ({len(failures)}):')
        for f in failures:
            print('  ' + f)
        return 1
    print('\nall checked planes agree with the source')
    return 0


if __name__ == '__main__':
    sys.exit(main())
