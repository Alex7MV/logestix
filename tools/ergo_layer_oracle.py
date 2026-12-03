#!/usr/bin/env python3
"""Layer-by-layer oracle for the Ergo artifact.

Reads the SAME converted artifact the engine loads (pinned/*.arrow for the dense
graph, experts/*.arrow for the routed set), computes ONE token's forward pass in
numpy, and compares it against the engine's own intermediate dumps. The engine
writes those dumps when `LSX_ERGO_DUMP=<dir>` is set (see
libs/lsxcommon/src/ergo_moe_inference_pipeline.cu).

Why this exists: "the model answers with commas" has many possible causes (a
conversion defect, a kernel defect, a framing defect, a numerics defect) and
they are indistinguishable from the output alone. Comparing stage by stage says
WHICH stage diverges, so the fix goes at the cause instead of at the symptom.

Usage:
    LSX_ERGO_DUMP=/tmp/ergo_dump lsxfabric --localmodel Ergo --testprompt \
        --prompt "The capital of France is" --max-gen 1
    python3 tools/ergo_layer_oracle.py --dump /tmp/ergo_dump --layers 3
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


def e4m3_to_float(b):
    b = np.asarray(b, dtype=np.uint16)
    e = (b >> 3) & 0xF
    m = (b & 0x7)
    normal = np.ldexp(1.0 + m / 8.0, e.astype(np.int32) - 7)
    sub = m / 512.0
    out = np.where(e == 0, sub, normal).astype(np.float32)
    return np.where(b & 0x80, 0.0, out).astype(np.float32)


def nvfp4_decode(packed, scales, gs, numel, shape):
    p = np.frombuffer(packed, dtype=np.uint8)
    nib = np.empty(p.size * 2, dtype=np.uint8)
    nib[0::2] = p & 0x0F
    nib[1::2] = p >> 4
    mag = E2M1[nib[:numel] & 7] * np.where(nib[:numel] & 8, -1.0, 1.0)
    sc = e4m3_to_float(np.frombuffer(scales, dtype=np.uint8))
    dec = mag * np.repeat(sc, 16)[:numel] * gs
    return dec.reshape(shape).astype(np.float32)


def read_arrow(path):
    return pa.ipc.open_file(pa.memory_map(path, 'r')).read_all()


def nvfp4_batch(layer):
    """name -> [N, K] float plane for one layer's NVFP4 records."""
    t = read_arrow(f'{ART}/pinned/layer_{layer}_nvfp4.arrow')
    out = {}
    for i in range(t.num_rows):
        name = t.column(0)[i].as_py()
        shape = tuple(t.column(1)[i].as_py())
        packed = bytes(t.column(3)[i].as_py())
        scales = bytes(t.column(4)[i].as_py())
        gs = float(t.column(5)[i].as_py())
        out[name] = nvfp4_decode(packed, scales, gs, shape[0] * shape[1], shape)
    return out


def raw_batch(layer):
    t = read_arrow(f'{ART}/pinned/layer_{layer}.arrow')
    out = {}
    for i in range(t.num_rows):
        name = t.column(0)[i].as_py()
        shape = tuple(t.column(1)[i].as_py())
        dt = t.column(2)[i].as_py()
        buf = bytes(t.column(3)[i].as_py())
        if dt == 'F32':
            out[name] = np.frombuffer(buf, dtype=np.float32).reshape(shape)
        else:  # BF16
            b = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            out[name] = b.view(np.float32).reshape(shape)
    return out


def globals_():
    t = read_arrow(f'{ART}/pinned/global.arrow')
    out = {}
    for i in range(t.num_rows):
        name = t.column(0)[i].as_py()
        shape = tuple(t.column(1)[i].as_py())
        dt = t.column(2)[i].as_py()
        buf = bytes(t.column(3)[i].as_py())
        if dt == 'F32':
            out[name] = np.frombuffer(buf, dtype=np.float32).reshape(shape)
        else:
            b = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            out[name] = b.view(np.float32).reshape(shape)
    return out


def norm(x, w, eps):
    x = x.astype(np.float32)
    return x / np.sqrt((x * x).mean() + eps) * w


def head_norm(x, heads, hd, w, eps):
    v = x.reshape(heads, hd).astype(np.float32)
    v = v / np.sqrt((v * v).mean(axis=-1, keepdims=True) + eps)
    return (v * w).reshape(-1)


def rope_interleaved(x, heads, hd, theta, pos):
    v = x.reshape(heads, hd).astype(np.float64)
    out = np.empty_like(v)
    for j in range(hd // 2):
        ang = pos * theta ** (-2.0 * j / hd)
        c, s = np.cos(ang), np.sin(ang)
        a, b = v[:, 2 * j], v[:, 2 * j + 1]
        out[:, 2 * j] = a * c - b * s
        out[:, 2 * j + 1] = b * c + a * s
    return out.reshape(-1).astype(np.float32)


def relu2(x):
    return np.square(np.maximum(x, 0.0))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def residual_gate(branch, resid, w):
    b = sigmoid(w)
    r = np.sqrt(1.0 + b) * np.exp(-0.5 * np.log1p(np.exp(w)))
    return b * branch + r * resid


def expert_plane(layer, eid, which):
    t = read_arrow(f'{ART}/experts/layer_{layer}/exp_{eid}.arrow')
    col = 2 if which == 'up' else 1
    scl = 5 if which == 'up' else 4
    gs_c = 8 if which == 'up' else 7
    shape = (4096, 8192) if which == 'up' else (8192, 4096)
    return nvfp4_decode(bytes(t.column(col)[0].as_py()),
                        bytes(t.column(scl)[0].as_py()),
                        float(t.column(gs_c)[0].as_py()),
                        shape[0] * shape[1], shape)


def load_dump(dump, name, dtype):
    path = os.path.join(dump, name)
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=dtype)


def compare(tag, got, want):
    if got is None:
        print(f'  {tag:<22} MISSING (engine dump absent)')
        return
    got = got.astype(np.float32).ravel()
    want = want.astype(np.float32).ravel()
    d = got - want
    denom = np.linalg.norm(want)
    rel = float(np.linalg.norm(d) / denom) if denom > 0 else float('nan')
    print(f'  {tag:<22} relL2={rel:.5f}  '
          f'absmax got={np.abs(got).max():.4f} want={np.abs(want).max():.4f}  '
          f'{"OK" if rel < 0.02 else "DIVERGED"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True)
    ap.add_argument('--layers', type=int, default=2)
    args = ap.parse_args()

    idx = json.load(open(f'{ART}/model.index.json'))
    H = idx['hidden_size']
    NH = idx['num_attention_heads']
    NKV = idx['num_key_value_heads']
    HD = idx['head_dim']
    E = idx['num_experts']
    K = idx['num_experts_per_tok']
    MOE_I = idx['moe_intermediate_size']
    SI = idx['shared_intermediate_size']
    DI = idx['dense_intermediate_size']
    eps = idx['rms_norm_eps']
    theta = idx['rope_theta']
    routed_scale = idx['router_scaling_factor']
    window = idx['local_attention_window']
    full = idx['full_attention']
    print(f'index: H={H} NH={NH} NKV={NKV} HD={HD} E={E} K={K} '
          f'MOE_I={MOE_I} SI={SI} DI={DI} eps={eps} theta={theta}')

    g = globals_()
    token = int(load_dump(args.dump, 'token.i32', np.int32)[0])
    print(f'\ntoken = {token}')

    embed_ref = g['tok_embeddings.weight'][token]
    compare('embed', load_dump(args.dump, 'embed.f32', np.float32), embed_ref)

    act = embed_ref.astype(np.float32)
    for layer in range(args.layers):
        print(f'\n--- layer {layer} ({"MoE" if idx["mlp_layer_types"][layer]=="sparse" else "dense"}, '
              f'{"full" if full[layer] else "sliding"} attention) ---')
        nv = nvfp4_batch(layer)
        raw = raw_batch(layer)
        tag = f'l{layer}_'

        attn_in = norm(act, raw[f'layers.{layer}.attention_norm.weight'], eps)
        compare(tag + 'attn_in', load_dump(args.dump, tag + 'attn_in.f32',
                                           np.float32), attn_in)

        qkv = nv[f'layers.{layer}.attention.wqkv.weight'] @ attn_in
        qkv_e = load_dump(args.dump, tag + 'qkv.f32', np.float32)
        compare(tag + 'qkv', qkv_e, qkv)

        q = head_norm(qkv[: NH * HD], NH, HD,
                      raw[f'layers.{layer}.attention.q_norm.weight'], eps)
        k = head_norm(qkv[NH * HD:(NH + NKV) * HD], NKV, HD,
                      raw[f'layers.{layer}.attention.k_norm.weight'], eps)
        v = qkv[(NH + NKV) * HD:]
        if not full[layer]:
            q = rope_interleaved(q, NH, HD, theta, 0)
            k = rope_interleaved(k, NKV, HD, theta, 0)
        # pos 0: attention over one position == v, per head repeat
        attn_flat = np.repeat(v.reshape(NKV, HD), NH // NKV, axis=0).reshape(-1)
        compare(tag + 'attn', load_dump(args.dump, tag + 'attn.f32',
                                        np.float32), attn_flat)

        attn_out = nv[f'layers.{layer}.attention.wo.weight'] @ attn_flat
        compare(tag + 'attn_out', load_dump(args.dump, tag + 'attn_out.f32',
                                            np.float32), attn_out)

        post_attn = norm(attn_out, raw[f'layers.{layer}.post_attention_norm.weight'],
                         eps)
        mixed = residual_gate(post_attn, act,
                              raw[f'layers.{layer}.post_attention_residual.scale'])
        compare(tag + 'post_attn_mix',
                load_dump(args.dump, tag + 'post_attn_mix.f32', np.float32), mixed)

        ffn_in = norm(mixed, raw[f'layers.{layer}.ffn_norm.weight'], eps)
        if idx['mlp_layer_types'][layer] == 'dense':
            mlp = nv[f'layers.{layer}.feed_forward.down.weight'] @ relu2(
                nv[f'layers.{layer}.feed_forward.up.weight'] @ ffn_in)
        else:
            rt = read_arrow(f'{ART}/router/layer_{layer}.arrow')
            gate = np.frombuffer(bytes(rt.column(3)[0].as_py()),
                                 dtype=np.float32).reshape(E, H)
            bias = np.frombuffer(bytes(rt.column(3)[1].as_py()),
                                 dtype=np.float32).reshape(E)
            scores = sigmoid(gate @ ffn_in)
            order = np.argsort(-(scores + bias), kind='stable')[:K]
            eids = np.sort(order)
            eids_e = load_dump(args.dump, tag + 'eids.i32', np.int32)
            print(f'  router eids            engine={list(eids_e)} want={list(eids)}'
                  f'  {"OK" if np.array_equal(eids_e, eids) else "DIVERGED"}')
            sel = scores[eids]
            coeff = sel / (sel.sum() + 1e-20) * routed_scale
            scale = raw[f'layers.{layer}.feed_forward.expert_output_norm.scale']
            acc = np.zeros(H, dtype=np.float32)
            for kk, eid in enumerate(eids):
                y = expert_plane(layer, int(eid), 'down') @ relu2(
                    expert_plane(layer, int(eid), 'up') @ ffn_in)
                y = y / np.sqrt((y * y).mean() + eps) * scale[eid]
                acc += coeff[kk] * y
            shared = nv[f'layers.{layer}.feed_forward.shared_down_proj'] @ relu2(
                nv[f'layers.{layer}.feed_forward.shared_up_proj'] @ ffn_in)
            shared = norm(shared,
                          raw[f'layers.{layer}.feed_forward.shared_expert_output_norm.scale'],
                          eps)
            compare(tag + 'shared', load_dump(args.dump, tag + 'shared.f32',
                                              np.float32), shared)
            mlp = acc + shared
        compare(tag + 'mlp', load_dump(args.dump, tag + 'mlp.f32', np.float32), mlp)

        post_ffn = norm(mlp, raw[f'layers.{layer}.post_ffn_norm.weight'], eps)
        act = residual_gate(post_ffn, mixed,
                            raw[f'layers.{layer}.post_ffn_residual.scale'])
        compare(tag + 'residual', load_dump(args.dump, tag + 'residual.f32',
                                            np.float32), act)


if __name__ == '__main__':
    main()
