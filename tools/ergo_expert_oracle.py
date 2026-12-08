#!/usr/bin/env python3
"""Verify one converted Ergo routed expert against the SOURCE MXFP4 tensor.

Independent of the C++ converter: reads a source safetensors slice with numpy,
decodes the E2M1 nibbles with their per-32 F8_E8M0 exponent, then decodes the
converted NVFP4 record out of the artifact's Arrow file (per-16 E4M3 scale x
per-tensor global scale) and compares the two planes value by value.

Why this exists: the real checkpoint's expert exponents span 20 steps
(E8M0 bytes 102..122), past the 13-step pow2-E4M3 window, so the converter
REQUANTIZES those tensors instead of repacking them. The failure mode a
requantize can hide is a systematic POWER-OF-TWO shift (a wrong block scale
still yields plausible weights, plausible logits and fluent text). The median
magnitude ratio is the discriminator: ~1.00 is correct, ~0.5 or ~2.0 is a shift.

Measured on 2026-12-02 (RTX 5090 host):

    layer 1 / expert 0
      up   (4096, 8192)  relL2 0.0480  median|ratio| 1.0000  p99 1.0312
      down (8192, 4096)  relL2 0.0000  median|ratio| 1.0000  p99 1.0000

`down` is bit-exact (its values land on the finer per-16 grid unchanged); `up`
carries the 4-bit requantize error against a finer block, with the tensor absmax
preserved exactly (0.1875 in, 0.1875 out) and no systematic shift.

Usage: python3 tools/ergo_expert_oracle.py [--layer N] [--expert E]
"""
import argparse
import json
import struct
import sys
import numpy as np
import pyarrow as pa

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lsx_paths  # noqa: E402  (the one resolver: never spell a store root here)

# The store roots have no defaults (lsx_paths raises/skips when unset), so a
# reader on another disk gets the operator's store and never a frozen path.
ART = lsx_paths.artifact_dir('ergo-1.0')
SRC = lsx_paths.source_dir('ergo-1.0')

# E2M1 nibble -> magnitude (sign is bit 3)
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

def e4m3_to_float(b):
    """Complete E4M3FN table over the unsigned scale domain (bit 7 clear)."""
    b = np.asarray(b, dtype=np.uint16)
    e = (b >> 3) & 0xF
    m = (b & 0x7)
    normal = np.ldexp(1.0 + m / 8.0, e.astype(np.int32) - 7)
    sub = m / 512.0
    out = np.where(e == 0, sub, normal).astype(np.float32)
    return np.where(b & 0x80, 0.0, out).astype(np.float32)

def e8m0_to_float(b):
    b = np.asarray(b, dtype=np.int32)
    return np.where(b == 0, 0.0, np.ldexp(1.0, b - 127)).astype(np.float32)

def read_tensor(shard, name, row_slice=None):
    path = f'{SRC}/{shard}'
    f = open(path, 'rb')
    n = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(n))
    info = hdr[name]
    base = 8 + n
    begin, end = info['data_offsets']
    dt = {'U8': np.uint8, 'F32': np.float32, 'BF16': np.uint16}[info['dtype']]
    shape = info['shape']
    itemsize = np.dtype(dt).itemsize
    if row_slice is None:
        f.seek(base + begin)
        raw = f.read(end - begin)
        out = np.frombuffer(raw, dtype=dt).reshape(shape)
        f.close()
        return out
    lo, hi = row_slice
    stride = int(np.prod(shape[1:])) * itemsize
    f.seek(base + begin + lo * stride)
    raw = f.read((hi - lo) * stride)
    out = np.frombuffer(raw, dtype=dt).reshape((hi - lo,) + tuple(shape[1:]))
    f.close()
    return out

def source_plane(up_or_down, layer, expert, out_dim, in_dim):
    """Decode one expert's MXFP4 projection to float32 [out, in]."""
    idx = json.load(open(f'{SRC}/model.safetensors.index.json'))['weight_map']
    packed_name = f'layers.{layer}.feed_forward.{up_or_down}_proj'
    scale_name = packed_name + '_scale'
    packed = read_tensor(idx[packed_name], packed_name, (expert, expert + 1))[0]
    scales = read_tensor(idx[scale_name], scale_name, (expert, expert + 1))[0]
    lo = (packed & 0x0F).astype(np.uint8)
    hi = (packed >> 4).astype(np.uint8)
    nib = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    # element (r, c) sits in scale tile (r, c // 32)
    mag = E2M1[nib & 7] * np.where(nib & 8, -1.0, 1.0)
    blk = e8m0_to_float(scales)[:, : in_dim // 32]
    dec = mag * np.repeat(blk, 32, axis=1)
    return dec.astype(np.float32)

def artifact_plane(up_or_down, layer, expert, out_dim, in_dim):
    """Decode the converted NVFP4 record for the same projection."""
    table = pa.ipc.open_file(pa.memory_map(
        f'{ART}/experts/layer_{layer}/exp_{expert}.arrow', 'r')).read_all()
    # ExpertSchema: 0=w1(empty), 1=w2(down), 2=w3(up), 3..5 scales, 6..8 gs
    col = 2 if up_or_down == 'up' else 1
    packed = np.frombuffer(table.column(col)[0].as_py(), dtype=np.uint8)
    scl_col = 5 if up_or_down == 'up' else 4
    scales = np.frombuffer(bytes(table.column(scl_col)[0].as_py()), dtype=np.uint8)
    gs_col = 8 if up_or_down == 'up' else 7
    gs = float(table.column(gs_col)[0].as_py())
    nib = np.empty(packed.size * 2, dtype=np.uint8)
    nib[0::2] = packed & 0x0F
    nib[1::2] = packed >> 4
    numel = out_dim * in_dim
    assert nib.size >= numel, (nib.size, numel)
    mag = E2M1[nib[:numel] & 7] * np.where(nib[:numel] & 8, -1.0, 1.0)
    dec = mag * np.repeat(e4m3_to_float(scales), 16)[:numel] * gs
    return dec.reshape(out_dim, in_dim), gs, scales

_ap = argparse.ArgumentParser()
_ap.add_argument('--layer', type=int, default=1)
_ap.add_argument('--expert', type=int, default=0)
_args = _ap.parse_args()
LAYER, EXPERT = _args.layer, _args.expert

for up_or_down, out_dim, in_dim in (('up', 4096, 8192), ('down', 8192, 4096)):
    src = source_plane(up_or_down, LAYER, EXPERT, out_dim, in_dim)
    got, gs, scales = artifact_plane(up_or_down, LAYER, EXPERT, out_dim, in_dim)
    d = got - src
    rel = float(np.sqrt((d * d).sum() / (src * src).sum()))
    nz = np.abs(src) > 1e-3
    ratio = got[nz] / src[nz]
    print(f'layer{LAYER} exp{EXPERT} {up_or_down}: shape {src.shape} gs={gs:.6g} '
          f'relL2={rel:.4f} median|ratio|={np.median(np.abs(ratio)):.4f} '
          f'p99={np.percentile(np.abs(ratio), 99):.4f} '
          f'src_absmax={np.abs(src).max():.5g} got_absmax={np.abs(got).max():.5g}')
