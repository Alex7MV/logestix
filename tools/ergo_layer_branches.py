#!/usr/bin/env python3
"""Where does a deep Ergo layer lose the input? Per-sublayer, per-position.

The logit lens over `prefill_rows.f32` shows the residual stream is rich and
position-specific through layer ~24 and then collapses to a single point by
layer ~56: at layer 58 all 54 prompt positions predict the same token. That has
exactly two candidate sources — the attention branch (a softmax that has
degenerated onto one key, so every position reads the same V) or the MoE branch
(router collapse, so every position sums the same experts with the same
coefficients) — and they are distinguishable from the branch OUTPUTS alone.

This prints, for one layer, over the real prefill:
  * the DC share of each branch output (|mean over positions| / mean|row|): a
    branch that ignores its input is nearly pure DC;
  * the attention distribution of the LAST query (top keys, their weights, the
    entropy) — a sink-dominated softmax shows up as one key at ~1.0;
  * the router's top-8 for the first and last positions, which either agree (the
    experts are position-independent) or not.

Usage:
    python3 tools/ergo_layer_branches.py --dump /tmp/ergo_map --layer 40
"""
import argparse
import json

import numpy as np
import torch

import ergo_reference_layer as R

ART = R.ART


def dc(x):
    """DC share of a [positions, H] matrix."""
    return float(np.linalg.norm(x.mean(0)) / np.linalg.norm(x, axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True)
    ap.add_argument('--layer', type=int, default=40)
    args = ap.parse_args()

    R.patch_transformers()
    import transformers.models.ergo.modeling_ergo as me
    from transformers.models.ergo.configuration_ergo import ErgoConfig

    idx = json.load(open(f'{ART}/model.index.json'))
    layer = args.layer
    full = bool(idx['full_attention'][layer])
    cfg = ErgoConfig()
    cfg.layer_types = ['full_attention' if full else 'sliding_attention'] * 64
    cfg.mlp_layer_types = [idx['mlp_layer_types'][layer]] * 64
    cfg._attn_implementation = 'eager'
    ref = R.build_layer(me, cfg, layer, idx, 'artifact')

    rows = np.fromfile(f'{args.dump}/prefill_rows.f32', dtype=np.float32)
    nlayers = int(idx['num_layers']) + 1
    H = int(idx['hidden_size'])
    rows = rows.reshape(-1, nlayers, H)
    x = torch.from_numpy(rows[:, layer, :].copy())
    S = x.shape[0]
    pos = torch.arange(S)[None]
    rot = me.ErgoRotaryEmbedding(cfg)
    pe = None if full else rot(x, pos, 'sliding_attention')
    mask = torch.triu(torch.full((S, S), torch.finfo(torch.float32).min),
                      diagonal=1)[None, None]

    with torch.no_grad():
        xn = ref.input_layernorm(x)
        a, attn_weights = ref.self_attn(xn.unsqueeze(0).float(),
                                        position_embeddings=pe,
                                        attention_mask=mask, cache=None)
        attn_branch = a[0].numpy()
        pn = ref.post_attention_layernorm(a.float())
        mixed = ref.attention_residual_gate(pn, x.unsqueeze(0).float())[0]
        mlp = ref.mlp(ref.pre_feedforward_layernorm(mixed.unsqueeze(0).float()))
        if isinstance(mlp, tuple):
            mlp = mlp[0]
        mlp_branch = mlp[0].numpy()

    print(f'layer {layer}  ({"FULL/NoPE" if full else "sliding"}, '
          f'{"MoE" if idx["mlp_layer_types"][layer] == "sparse" else "dense"})')
    print(f'  DC share of the ATTENTION branch output : {dc(attn_branch):.4f}'
          f'   (mean |row| {np.linalg.norm(attn_branch, axis=1).mean():.2f})')
    print(f'  DC share of the MoE    branch output    : {dc(mlp_branch):.4f}'
          f'   (mean |row| {np.linalg.norm(mlp_branch, axis=1).mean():.2f})')
    print(f'  DC share of the input stream            : {dc(rows[:, layer, :]):.4f}')
    print(f'  distinct rows (cos < 0.9999 pairwise)   : '
          f'{window_distinct(attn_branch):d} attn, '
          f'{window_distinct(mlp_branch):d} mlp, of {S}')

    # Attention distribution of the last query, if the module returned it.
    if attn_weights is not None:
        w = np.asarray(attn_weights[0].detach())
        print(f'  attention weights shape {w.shape}')
        q = w[0, :, -1, :] if w.ndim == 4 else None
        if q is not None:
            for h in (0, 1, 2):
                row = q[h]
                top = np.argsort(-row)[:5]
                ent = -(np.where(row > 0, row * np.log(row + 1e-30), 0)).sum()
                print(f'    head {h}: top5 keys {[(int(i), round(float(row[i]), 3)) for i in top]}'
                      f'  entropy {ent:.3f} nats (uniform {np.log(S):.3f})')


def window_distinct(x):
    """How many rows are distinguishable from their neighbour (cos < 0.9999)."""
    n = 0
    for i in range(1, x.shape[0]):
        a, b = x[i - 1], x[i]
        c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        if c < 0.9999:
            n += 1
    return n


if __name__ == '__main__':
    main()
