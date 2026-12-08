#!/usr/bin/env python3
"""Verify the sliding-window branch of the attention path, which short prompts
cannot reach.

WHY THIS EXISTS. Every prompt this model was checked on is under 512 tokens, so
`pos + 1 > window` in `ergo_moe_inference_pipeline.cu` never fired: the code that
shifts the K/V row base (`kv_base = pos - start`) and hands the neutral attention
kernel `start * pos_stride` was never executed by any test. That is a real gap —
the shift is exactly the kind of arithmetic that is right at 0 and wrong at 512.

The check is a parity pass, not a new reference: take the engine's own
`prefill_rows.f32` (the residual stream INTO each layer, per position), recompute
one sliding layer in float32 with the window applied, and compare. Only the layers
whose window actually binds contribute evidence — a full-attention layer reads
every row anyway, so it cannot detect a wrong row base.

Usage:
    python3 tools/ergo_window_check.py --dump DIR [--layers 0,1,2]
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ergo_full_forward as F  # noqa: E402


def window_attention(q, k, v, positions, window, full, heads, kv_heads):
    """Causal attention with the reference's window semantics, per position.

    `lo = 0` for a full-attention layer; otherwise the window INCLUDES the
    current token (vLLM notes its window counts it), so lo = max(0, t+1-window).
    """
    seq, head_dim = q.shape[0], q.shape[-1]
    group = heads // kv_heads
    scale = 1.0 / np.sqrt(head_dim)
    # Head h reads kv head h//group; expand once so the inner loop is a single
    # matmul over all heads at position t (538 positions x 64 heads of Python
    # matvecs is minutes, and this check needs to be cheap enough to run).
    kg = np.repeat(k, group, axis=1)          # [seq, heads, head_dim]
    vg = np.repeat(v, group, axis=1)
    out = np.zeros_like(q)
    for t in range(seq):
        lo = 0 if full else max(0, t + 1 - window)
        s = np.einsum('khd,hd->hk', kg[lo:t + 1], q[t]) * scale
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        out[t] = np.einsum('hk,khd->hd', p, vg[lo:t + 1])
    return out


def layer_pass(residual, l, idx, lw):
    """One dense layer in float32, dense-MLP layers only (the window lives in the
    attention path, so a MoE layer needs its experts and is out of scope here)."""
    H = int(idx['hidden_size'])
    NH = int(idx['num_attention_heads'])
    NKV = int(idx['num_key_value_heads'])
    HD = int(idx['head_dim'])
    eps = float(idx['rms_norm_eps'])
    theta = float(idx['rope_theta'])
    window = int(idx['local_attention_window'])
    full = bool(idx['full_attention'][l])
    seq = residual.shape[0]

    xn = F.rms_norm(residual, lw.raw['attention_norm.weight'], eps)
    qkv = xn @ lw.nv['attention.wqkv.weight'].T
    q = F.head_norm(qkv[:, :NH * HD].reshape(seq, NH, HD),
                    lw.raw['attention.q_norm.weight'], eps)
    k = F.head_norm(qkv[:, NH * HD:NH * HD + NKV * HD].reshape(seq, NKV, HD),
                    lw.raw['attention.k_norm.weight'], eps)
    v = qkv[:, NH * HD + NKV * HD:].reshape(seq, NKV, HD)
    if not full:
        q = F.rope_interleaved(q.reshape(seq * NH, HD), theta,
                               np.repeat(np.arange(seq), NH)).reshape(seq, NH, HD)
        k = F.rope_interleaved(k.reshape(seq * NKV, HD), theta,
                               np.repeat(np.arange(seq), NKV)).reshape(seq, NKV, HD)
    attn = window_attention(q, k, v, None, window, full, NH, NKV)
    a = attn.reshape(seq, NH * HD) @ lw.nv['attention.wo.weight'].T
    mixed = F.residual_gate(
        F.rms_norm(a, lw.raw['post_attention_norm.weight'], eps), residual,
        lw.raw['post_attention_residual.scale'])
    xn2 = F.rms_norm(mixed, lw.raw['ffn_norm.weight'], eps)
    if 'feed_forward.up.weight' in lw.nv:
        up = xn2 @ lw.nv['feed_forward.up.weight'].T
        out = F.relu2(up) @ lw.nv['feed_forward.down.weight'].T
    else:
        # MoE: shared expert (relu2 MLP + its own output norm) plus the routed
        # experts, each normalised per route BEFORE the weighted sum.
        su = xn2 @ lw.nv['feed_forward.shared_up_proj'].T
        shared = F.rms_norm(
            F.relu2(su) @ lw.nv['feed_forward.shared_down_proj'].T,
            lw.raw['feed_forward.shared_expert_output_norm.scale'], eps)
        k_top = int(idx['num_experts_per_tok'])
        rst = float(idx['router_scaling_factor'])
        scores = 1.0 / (1.0 + np.exp(-(xn2 @ lw.router[0].T)))
        out = np.zeros_like(xn2)
        for t in range(seq):
            pick = np.argsort(-(scores[t] + lw.router[1]))[:k_top]
            w = scores[t, pick]
            w = w / (w.sum() + 1e-20) * rst
            acc = np.zeros(xn2.shape[1], dtype=np.float32)
            for slot, eid in enumerate(pick):
                up_w, dn_w = lw.expert(int(eid))
                y = F.relu2(xn2[t] @ up_w.T) @ dn_w.T
                y = F.rms_norm(y, lw.raw['feed_forward.expert_output_norm.scale'][
                    int(eid)], eps)
                acc += w[slot] * y
            out[t] = acc + shared[t]
        lw.drop_experts()
    branch = F.rms_norm(out, lw.raw['post_ffn_norm.weight'], eps)
    return F.residual_gate(branch, mixed, lw.raw['post_ffn_residual.scale'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True)
    ap.add_argument('--layers', default='0',
                    help='comma-separated sliding layers to check (dense MLP '
                         'layers only; the default 0 is one)')
    args = ap.parse_args()

    idx = json.load(open(f'{F.ART}/model.index.json'))
    H = int(idx['hidden_size'])
    L = int(idx['num_layers'])
    window = int(idx['local_attention_window'])
    d = pathlib.Path(args.dump)
    rows = np.fromfile(d / 'prefill_rows.f32', dtype=np.float32)
    if rows.size == 0:
        print('empty prefill_rows.f32: the run never wrote a row')
        return 2
    rows = rows.reshape(-1, L + 1, H)
    S = rows.shape[0]
    print(f'{S} positions, {L} layers, window {window}')
    if S <= window:
        print(f'NO EVIDENCE: {S} positions never exceed the window, so '
              f'`pos + 1 > window` never fires and the branch is untested')
        return 3

    # Only these positions have lo > 0 for a sliding layer.
    first = window
    print(f'positions {first}..{S - 1} have lo > 0 (the only ones that test the '
          f'row-base shift)')

    worst = (0.0, -1, -1)
    for l in [int(x) for x in args.layers.split(',')]:
        if bool(idx['full_attention'][l]):
            print(f'layer {l}: full attention, cannot detect a window shift — '
                  f'skipping')
            continue
        lw = F.Layer(l, idx)
        got = layer_pass(rows[:, l, :].astype(np.float32), l, idx, lw)
        del lw
        want = rows[:, l + 1, :]
        per = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
        inside = per[:window]
        beyond = per[first:]
        print(f'layer {l} (sliding): relL2  positions <{window}: max '
              f'{inside.max():.5f} | positions >={first}: max {beyond.max():.5f}')
        if beyond.max() > worst[0]:
            worst = (float(beyond.max()), l, first + int(beyond.argmax()))
    print(f'\nworst beyond the window: layer {worst[1]}, position {worst[2]}, '
          f'relL2 {worst[0]:.6f}')
    # The threshold is the same 1e-2 every other layer check in this family uses:
    # f16 storage of the branch outputs plus the engine's tensor-core GEMM.
    return 0 if worst[0] < 1e-2 else 1


if __name__ == '__main__':
    sys.exit(main())
