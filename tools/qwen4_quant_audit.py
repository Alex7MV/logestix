#!/usr/bin/env python3
"""Host-side quantization audit: decode the artifact's NVFP4 records and compare
them with the source tensors.

This is stage-2 step 2 of the ingestion protocol ("bug checklist before any
precision work"), and the numbers it prints are the ones that decide whether a
red parity gate is a quantization-margin problem or a codec bug:

  base relL2 ~0.09   -> normal 4-bit error, a residual plane is the remedy
  base relL2 >> 0.2  -> the codec is broken (dropped global_scale, wrong scale
                        tile stride, wrong nibble order), and no amount of extra
                        precision will fix it

Usage:
  python3 tools/qwen4_quant_audit.py <checkpoint> <artifact-profile-dir> [--limit N]
"""
import argparse
import json
import os
import struct

import numpy as np
import pyarrow as pa

# E2M1 code -> value (the engine's kE2M1).
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def e4m3_scale(sb: np.ndarray) -> np.ndarray:
    """The converter's E4M3FN block-scale byte -> float (see dequant_row)."""
    sb = sb.astype(np.uint32)
    e4 = (sb >> 3) & 0x0F
    m = sb & 0x07
    normal = np.ldexp(1.0 + m / 8.0, (e4.astype(np.int32) - 7))
    subnormal = m.astype(np.float32) * 0.001953125
    return np.where(e4 == 0, subnormal, normal).astype(np.float32)


def dequant(packed: np.ndarray, scales: np.ndarray, gs: float,
            rows: int, cols: int) -> np.ndarray:
    """[rows, cols] fp32 from the record's packed nibbles + per-16 scales."""
    p = packed.reshape(rows, cols // 2)
    lo = (p & 0x0F).astype(np.int64)
    hi = ((p >> 4) & 0x0F).astype(np.int64)
    codes = np.empty((rows, cols), dtype=np.int64)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    vals = E2M1[codes]
    sc = e4m3_scale(scales.reshape(rows, cols // 16))
    sc = np.repeat(sc, 16, axis=1)
    return vals * sc * np.float32(gs)


def load_arabic(path, want):
    """Records we need, as {name: (shape, packed, scales, global_scale)}."""
    with pa.memory_map(path, "r") as src:
        tbl = pa.ipc.open_file(src).read_all()
    names = tbl.column("name").to_pylist()
    out = {}
    for i, name in enumerate(names):
        if name not in want:
            continue
        shape = tbl.column("shape")[i].as_py()
        # `packed` is large_binary and `scales` is list<uint8>: two different
        # ways of asking Arrow for the same bytes.
        packed = np.frombuffer(tbl.column("packed")[i].as_buffer(), dtype=np.uint8)
        scales = np.asarray(tbl.column("scales")[i].values, dtype=np.uint8)
        gs = tbl.column("global_scale")[i].as_py()
        out[name] = (shape, packed, scales, float(gs))
    return out


def source_tensor(ckpt, index, name):
    shard = index[name]
    path = os.path.join(ckpt, shard)
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        meta = header[name]
        off = 8 + n + meta["data_offsets"][0]
        ln = meta["data_offsets"][1] - meta["data_offsets"][0]
        fh.seek(off)
        raw = fh.read(ln)
    dtype = meta["dtype"]
    shape = meta["shape"]
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape), "BF16"
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape), "F32"
    raise SystemExit(f"unsupported dtype {dtype} for {name}")


def rel_l2(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(a)
    return float(num / den) if den > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("artifact")
    ap.add_argument("--limit", type=int, default=6,
                    help="how many tensors per class to audit")
    args = ap.parse_args()

    with open(os.path.join(args.checkpoint, "model.safetensors.index.json")) as fh:
        src_index = json.load(fh)["weight_map"]
    with open(os.path.join(args.artifact, "model.index.json")) as fh:
        art = json.load(fh)
    print(f"hidden={art['hidden_size']} layers={art['num_layers']} "
          f"experts={art['num_experts']}")

    # Pick one of each interesting class from layer 0 (and the globals).
    grouped = {"attn/gdn": [], "hc": [], "shared": [], "router": [],
               "ple_proj": [], "expert": []}
    for name in src_index:
        base = name.replace("model.language_model.", "")
        if "layers.0." in base or "layers.1.ple" in base:
            if "experts." in base:
                grouped["expert"].append(name)
            elif "hyper_connection" in base and "hc_norm" not in base:
                grouped["hc"].append(name)
            elif "shared_expert" in base:
                grouped["shared"].append(name)
            elif base.endswith("mlp.gate.weight"):
                grouped["router"].append(name)
            elif "ple" in base and "ngram" not in base and "norm" not in base:
                grouped["ple_proj"].append(name)
            elif "linear_attn" in base or "self_attn" in base:
                if "norm" not in base and "A_log" not in base and "dt_bias" not in base \
                        and "conv1d" not in base and "layernorm" not in base:
                    grouped["attn/gdn"].append(name)

    # Records live in per-layer nvfp4 arrow files; index them by name.
    records = {}
    pinned = os.path.join(args.artifact, "pinned")
    for f in sorted(os.listdir(pinned)):
        if not f.endswith(".arrow"):
            continue
        with pa.memory_map(os.path.join(pinned, f), "r") as src:
            tbl = pa.ipc.open_file(src).read_all()
        if "global_scale" not in tbl.column_names:
            continue
        for i, n in enumerate(tbl.column("name").to_pylist()):
            records[n] = (f, i, tbl.column("shape")[i].as_py(),
                          float(tbl.column("global_scale")[i].as_py()))

    print(f"\n{'class':10} {'tensor':52} {'relL2':>8} {'gs':>10} dtype")
    worst = {}
    for cls, names in grouped.items():
        for name in names[: args.limit]:
            if name not in records:
                continue
            f, _, shape, gs = records[name]
            got = load_arabic(os.path.join(pinned, f), {name})
            if name not in got:
                continue
            shape_r, packed, scales, gs_r = got[name]
            rows, cols = shape_r[0], shape_r[1]
            deq = dequant(packed, scales, gs_r, rows, cols)
            ref, dtype = source_tensor(args.checkpoint, src_index, name)
            r = rel_l2(ref.reshape(rows, cols), deq)
            worst.setdefault(cls, []).append(r)
            short = name.replace("model.language_model.", "")
            print(f"{cls:10} {short[-52:]:52} {r:8.5f} {gs_r:10.4g} {dtype}")

    print("\n=== summary (base relL2 per class; ~0.09 is the valid 4-bit band) ===")
    for cls, vals in worst.items():
        arr = np.array(vals)
        print(f"  {cls:10} mean {arr.mean():.5f}  max {arr.max():.5f}  n={len(arr)}")


if __name__ == "__main__":
    main()
