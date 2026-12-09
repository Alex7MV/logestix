#!/usr/bin/env python3
"""Authoritative per-layer check for the Ergo ingestion (one MoE/dense layer).

Loads the REFERENCE `ErgoDecoderLayer` from `transformers/models/ergo/
modeling_ergo.py` (huggingface/transformers main), fills it with the weights the
CONVERTED ARTIFACT holds (dequantized NVFP4 + the stored high-precision planes),
feeds it the stream the ENGINE saw at the last prompt position (dumped with
`LSX_ERGO_DUMP`), and compares stage by stage.

Every other instrument in this tree (the numpy oracle, the kernel tests, the
expert oracle) encodes the same reading of the architecture that the engine does:
if that reading is wrong they all agree and are all wrong together. The reference
code is the only witness independent of it.

The two installed-transformers patches below are version gaps, not semantic
changes:
  * `RotaryEmbeddingConfigMixin.validate_rope` predates `rope_parameters` entries
    that are literally None (Ergo's full-attention layers carry no position
    embedding);
  * `slice_logits_to_keep` is a newer helper only the LM head uses, which this
    script does not exercise.

Usage:
    LSX_ERGO_DUMP=/tmp/ergo_dump lsxfabric --localmodel Ergo --testprompt \\
        --prompt "The capital of France is" --max-gen 1
    python3 tools/ergo_reference_layer.py --dump /tmp/ergo_dump --layer 3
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


def patch_transformers():
    import transformers.modeling_rope_utils as ru
    import transformers.modeling_utils as mu

    def tolerant(self):
        d = getattr(self, 'rope_parameters', None)
        if not d:
            return
        items = d if (getattr(self, 'layer_types', None) and
                      set(d.keys()).issubset(self.layer_types)) else {
                          'full_attention': d}
        for _, v in list(items.items()):
            if v is None:
                continue
            rt = v.get('rope_type', v.get('type', 'default'))
            v['rope_type'] = rt
            fn = getattr(self, f'_validate_{rt}_rope_parameters', None)
            if fn is not None:
                fn(v, ignore_keys=self.ignore_keys_at_rope_validation)

    ru.RotaryEmbeddingConfigMixin.validate_rope = tolerant
    if not hasattr(mu, 'slice_logits_to_keep'):
        mu.slice_logits_to_keep = lambda h, n: h if not n else h[:, -n:, :]


def e4m3_to_float(b):
    b = np.asarray(b, dtype=np.uint16)
    e = (b >> 3) & 0xF
    m = b & 7
    normal = np.ldexp(1.0 + m / 8.0, e.astype(np.int32) - 7)
    sub = m / 512.0
    return np.where(b & 0x80, 0.0, np.where(e == 0, sub, normal)).astype(np.float32)


def nvfp4(packed, scales, gs, shape):
    p = np.frombuffer(packed, dtype=np.uint8)
    nib = np.empty(p.size * 2, dtype=np.uint8)
    nib[0::2] = p & 0x0F
    nib[1::2] = p >> 4
    n = shape[0] * shape[1]
    mag = E2M1[nib[:n] & 7] * np.where(nib[:n] & 8, -1.0, 1.0)
    sc = e4m3_to_float(np.frombuffer(scales, dtype=np.uint8))
    return (mag * np.repeat(sc, 16)[:n] * gs).reshape(shape).astype(np.float32)


def arrow(path):
    return pa.ipc.open_file(pa.memory_map(path, 'r')).read_all()


def nvfp4_records(layer):
    t = arrow(f'{ART}/pinned/layer_{layer}_nvfp4.arrow')
    return {t.column(0)[i].as_py(): nvfp4(
        bytes(t.column(3)[i].as_py()), bytes(t.column(4)[i].as_py()),
        float(t.column(5)[i].as_py()), tuple(t.column(1)[i].as_py()))
        for i in range(t.num_rows)}


def raw_records(layer):
    t = arrow(f'{ART}/pinned/layer_{layer}.arrow')
    out = {}
    for i in range(t.num_rows):
        shape = tuple(t.column(1)[i].as_py())
        b = bytes(t.column(3)[i].as_py())
        out[t.column(0)[i].as_py()] = (
            np.frombuffer(b, dtype=np.float32).reshape(shape)
            if t.column(2)[i].as_py() == 'F32' else
            (np.frombuffer(b, dtype=np.uint16).astype(np.uint32) << 16)
            .view(np.float32).reshape(shape))
    return out


E2M1_T = None


def mxfp4(packed, scales, shape):
    """Decode a SOURCE MXFP4 plane exactly: block of 32, one E8M0 (power-of-two)
    shared exponent per block, E2M1 elements. This is the grid the checkpoint
    was trained on, so it is the ground truth the converter's requantization is
    measured against."""
    p = np.frombuffer(packed, dtype=np.uint8)
    nib = np.empty(p.size * 2, dtype=np.uint8)
    nib[0::2] = p & 0x0F
    nib[1::2] = p >> 4
    n = int(np.prod(shape))
    mag = E2M1[nib[:n] & 7] * np.where(nib[:n] & 8, -1.0, 1.0)
    ex = np.frombuffer(scales, dtype=np.uint8).astype(np.int32) - 127
    exp = np.repeat(np.ldexp(np.float32(1.0), ex), 32)[:n]
    return (mag * exp).reshape(shape).astype(np.float32)


def source_experts(layer, which):
    """The layer's routed experts straight from the SOURCE checkpoint."""
    import numpy as np
    root = SRC
    wmap = json.load(open(f'{root}/model.safetensors.index.json'))['weight_map']
    name = f'layers.{layer}.feed_forward.{which}'

    def read(nm):
        shard = wmap[nm]
        with open(f'{root}/{shard}', 'rb') as f:
            hlen = int.from_bytes(f.read(8), 'little')
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
        info = hdr[nm]
        with open(f'{root}/{shard}', 'rb') as f:
            f.seek(base + info['data_offsets'][0])
            return f.read(info['data_offsets'][1] - info['data_offsets'][0]), info

    pk, info = read(name)
    sc, _ = read(name + '_scale')
    # [E, out, in/2] packed, [E, out, in/32] scales
    E, O, half = info['shape']
    in_dim = half * 2
    return mxfp4(pk, sc, (E, O, in_dim))


_SRC_MAP = None


def source_tensor(name):
    """One high-precision plane straight from the SOURCE checkpoint (BF16/F32)."""
    import numpy as np
    global _SRC_MAP
    if _SRC_MAP is None:
        _SRC_MAP = json.load(
            open(f'{SRC}/model.safetensors.index.json'))['weight_map']
    shard = _SRC_MAP[name]
    with open(f'{SRC}/{shard}', 'rb') as f:
        hlen = int.from_bytes(f.read(8), 'little')
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
    info = hdr[name]
    with open(f'{SRC}/{shard}', 'rb') as f:
        f.seek(base + info['data_offsets'][0])
        buf = f.read(info['data_offsets'][1] - info['data_offsets'][0])
    if info['dtype'] == 'F32':
        return np.frombuffer(buf, dtype=np.float32).reshape(info['shape'])
    if info['dtype'] == 'BF16':
        return (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32)
                << 16).view(np.float32).reshape(info['shape'])
    raise ValueError(f'{name}: unsupported dtype {info["dtype"]}')


def build_layer(cfg_mod, cfg, layer, idx, experts='artifact',
                planes='artifact'):

    import torch
    me, = (cfg_mod,)
    ref = me.ErgoDecoderLayer(cfg, layer_idx=layer).eval()
    nv = nvfp4_records(layer)
    raw = raw_records(layer)
    p = f'layers.{layer}.'

    def cp(mod, attr, value):
        getattr(mod, attr).copy_(torch.from_numpy(np.ascontiguousarray(value)))

    # Which projection planes to use. `artifact` is what the ENGINE runs (the
    # NVFP4 planes it loads); `source` is the checkpoint's own BF16, which is
    # what vLLM's recipe says a working deployment keeps for everything except
    # the routed experts. The DIFFERENCE between the two runs is the cost of
    # 4-bit storing these six planes per layer.
    def proj(name):
        if planes == 'source':
            w = source_tensor(name)
            # vLLM `_transpose_in_out`: the shared-expert linears are the
            # source's [in, out] pair; `up_proj`/`down_proj` are [out, in].
            if name.endswith(('.shared_up_proj', '.shared_down_proj')):
                w = w.T.copy()
            return w
        return nv[name]

    with torch.no_grad():
        cp(ref.self_attn.qkv_proj, 'weight', proj(p + 'attention.wqkv.weight'))
        cp(ref.self_attn.o_proj, 'weight', proj(p + 'attention.wo.weight'))
        cp(ref.self_attn.q_norm, 'weight', raw[p + 'attention.q_norm.weight'])
        cp(ref.self_attn.k_norm, 'weight', raw[p + 'attention.k_norm.weight'])
        cp(ref.input_layernorm, 'weight', raw[p + 'attention_norm.weight'])
        cp(ref.post_attention_layernorm, 'weight',
           raw[p + 'post_attention_norm.weight'])
        cp(ref.pre_feedforward_layernorm, 'weight', raw[p + 'ffn_norm.weight'])
        cp(ref.post_feedforward_layernorm, 'weight',
           raw[p + 'post_ffn_norm.weight'])
        cp(ref.attention_residual_gate, 'weight',
           raw[p + 'post_attention_residual.scale'])
        cp(ref.feedforward_residual_gate, 'weight',
           raw[p + 'post_ffn_residual.scale'])
        if idx['mlp_layer_types'][layer] == 'dense':
            cp(ref.mlp.up_proj, 'weight', proj(p + 'feed_forward.up.weight'))
            cp(ref.mlp.down_proj, 'weight', proj(p + 'feed_forward.down.weight'))
        else:
            E, I, H = (cfg.num_experts, cfg.moe_intermediate_size,
                       cfg.hidden_size)
            cp(ref.mlp.shared_experts.up_proj, 'weight',
               proj(p + 'feed_forward.shared_up_proj'))
            cp(ref.mlp.shared_experts.down_proj, 'weight',
               proj(p + 'feed_forward.shared_down_proj'))
            cp(ref.mlp.shared_experts.norm, 'weight',
               raw[p + 'feed_forward.shared_expert_output_norm.scale'])
            rt = arrow(f'{ART}/router/layer_{layer}.arrow')
            cp(ref.mlp.gate.linear, 'weight',
               np.frombuffer(bytes(rt.column(3)[0].as_py()), dtype=np.float32)
               .reshape(E, H))
            ref.mlp.gate.e_score_correction_bias = torch.from_numpy(
                np.frombuffer(bytes(rt.column(3)[1].as_py()),
                              dtype=np.float32).copy())
            # `is_transposed=True`: the expert parameters are [E, in, out].
            up = torch.empty(E, H, I)
            dn = torch.empty(E, I, H)
            if experts == 'source':
                su = source_experts(layer, 'up_proj')   # [E, I, H]
                sd = source_experts(layer, 'down_proj')  # [E, H, I]
                up.copy_(torch.from_numpy(np.ascontiguousarray(su.transpose(0, 2, 1))))
                dn.copy_(torch.from_numpy(np.ascontiguousarray(sd.transpose(0, 2, 1))))
            else:
                for e in range(E):
                    t = arrow(f'{ART}/experts/layer_{layer}/exp_{e}.arrow')
                    u = nvfp4(bytes(t.column(2)[0].as_py()),
                              bytes(t.column(5)[0].as_py()),
                              float(t.column(8)[0].as_py()), (I, H))
                    d = nvfp4(bytes(t.column(1)[0].as_py()),
                              bytes(t.column(4)[0].as_py()),
                              float(t.column(7)[0].as_py()), (H, I))
                    up[e] = torch.from_numpy(np.ascontiguousarray(u.T))
                    dn[e] = torch.from_numpy(np.ascontiguousarray(d.T))
            ref.mlp.experts.up_proj = torch.nn.Parameter(up)
            ref.mlp.experts.down_proj = torch.nn.Parameter(dn)
            ref.mlp.experts.post_expert_norm.weight = torch.nn.Parameter(
                torch.from_numpy(np.ascontiguousarray(
                    raw[p + 'feed_forward.expert_output_norm.scale'])))
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', required=True)
    ap.add_argument('--layer', type=int, default=0)
    ap.add_argument('--prefix', default='l',
                    help="file prefix: 'l' (last prompt position) or 'p0' ("
                         "position 0, where a single-position reference is exact)")
    ap.add_argument('--planes', choices=('artifact', 'source'),
                    default='artifact',
                    help="projection planes from the ARTIFACT (NVFP4, what the "
                         "engine runs) or from the SOURCE checkpoint (BF16, what "
                         "a working deployment keeps) — the difference is the "
                         "cost of storing these planes at 4 bits")
    ap.add_argument('--experts', choices=('artifact', 'source'),
                    default='artifact',
                    help="load the routed experts from the ARTIFACT (what the "
                         "engine runs) or from the SOURCE checkpoint's MXFP4 "
                         "plane (the grid the model was trained on) — the "
                         "difference is what the converter's requantize costs")
    ap.add_argument('--prefill', action='store_true',
                    help="read <dump>/prefill_rows.f32 and verify the layer with "
                         "its REAL context (every prompt position, causal mask) "
                         "instead of a single row")
    args = ap.parse_args()
    patch_transformers()
    import torch
    import transformers.models.ergo.modeling_ergo as me
    from transformers.models.ergo.configuration_ergo import ErgoConfig

    idx = json.load(open(f'{ART}/model.index.json'))
    layer = args.layer
    full = bool(idx['full_attention'][layer])
    cfg = ErgoConfig()
    cfg.layer_types = ['full_attention' if full else 'sliding_attention'] * 64
    cfg.mlp_layer_types = [idx['mlp_layer_types'][layer]] * 64
    cfg._attn_implementation = 'eager'
    ref = build_layer(me, cfg, layer, idx, args.experts, args.planes)

    if args.prefill:
        # Row (step, l) of prefill_rows.f32 is the stream INTO layer l at
        # position `step`; row (step, num_layers) is the final residual. So the
        # layer's input for every position and its output at the last position
        # are both in the file, and the reference can be run causally over the
        # real context instead of over one row.
        rows = np.fromfile(f'{args.dump}/prefill_rows.f32', dtype=np.float32)
        nlayers = int(idx['num_layers']) + 1
        S, H = rows.size // (nlayers * int(idx['hidden_size'])), int(
            idx['hidden_size'])
        rows = rows.reshape(S, nlayers, H)
        x = torch.from_numpy(rows[:, layer, :].copy())
        target = rows[-1, layer + 1, :]
        pos = torch.arange(S)[None]
        rot = me.ErgoRotaryEmbedding(cfg)
        pe = None if full else rot(x, pos, 'sliding_attention')
        # Explicit causal mask: eager attention would have to infer one, and the
        # point of this check is to depend on as little of the harness as
        # possible. Sliding layers only differ by the 512-row window, which a
        # 54-row prompt cannot reach.
        neg = torch.finfo(torch.float32).min
        mask = torch.triu(torch.full((S, S), neg, dtype=torch.float32),
                          diagonal=1)[None, None]
        with torch.no_grad():
            out = ref(x.unsqueeze(0).float(), attention_mask=mask,
                      position_embeddings=pe, cache=None)
        if isinstance(out, tuple):
            out = out[0]
        r = out[0].numpy()
        e = rows[:, layer + 1, :]
        print(f'layer {layer} ({"FULL/NoPE" if full else "sliding"}, '
              f'{"MoE" if idx["mlp_layer_types"][layer] == "sparse" else "dense"})'
              f'  ALL {S} positions causal')
        print(f'  {"layer output":18s} relL2 {np.linalg.norm(r - e) / np.linalg.norm(e):.6f}'
              f'   ref {np.abs(r).max():9.4f}  engine {np.abs(e).max():9.4f}')
        per = np.linalg.norm(r - e, axis=1) / np.linalg.norm(e, axis=1)
        print(f'  {"per position":18s} relL2 max {per.max():.6f}  median '
              f'{np.median(per):.6f}  (position {int(per.argmax())})')
        return

    if args.prefix == 'lastrow':
        # One row (no context) taken from the whole-prefill map: the cheap
        # variant of --prefix l for a layer whose single-row dump was not
        # captured. Attention over one row is V*W_o, so this is a MoE-only
        # probe — which is exactly what the expert-plane question needs.
        rows = np.fromfile(f'{args.dump}/prefill_rows.f32', dtype=np.float32)
        nlayers = int(idx['num_layers']) + 1
        Hd = int(idx['hidden_size'])
        rows = rows.reshape(-1, nlayers, Hd)
        x = torch.from_numpy(rows[-1, layer, :].copy()).reshape(1, 1, -1)
    else:
        x = torch.from_numpy(np.fromfile(
            f'{args.dump}/{args.prefix}_l{layer}_stream_in.f32',
            dtype=np.float32).copy()).reshape(1, 1, -1)
    rot = me.ErgoRotaryEmbedding(cfg)
    pe = (rot(x, torch.tensor([[0]]), 'sliding_attention') if not full else None)

    # The engine's single-row dumps are named with prefix 'l'; `lastrow` only
    # changes where the layer's INPUT comes from.
    dump_prefix = '' if args.prefix == 'lastrow' else args.prefix

    def cmp(tag, rv, f):
        r = rv.reshape(-1).detach().numpy()
        path = f'{args.dump}/{f}'
        if not os.path.exists(path):
            # A comparison run between two REFERENCE configurations (artifact
            # vs source planes) has no engine dump for a layer the engine never
            # wrote; the value is still needed for the caller's npz.
            print(f'  {tag:18s} (no engine dump; ref absmax '
                  f'{np.abs(r).max():9.4f})')
            return r
        d = np.fromfile(path, dtype=np.float32)
        print(f'  {tag:18s} relL2 {np.linalg.norm(r - d) / np.linalg.norm(d):.6f}'
              f'   ref {np.abs(r).max():9.4f}  engine {np.abs(d).max():9.4f}')
        return r

    print(f'layer {layer} ({"FULL/NoPE" if full else "sliding"}, '
          f'{"MoE" if idx["mlp_layer_types"][layer] == "sparse" else "dense"}) '
          f'expert plane: {getattr(args, "experts", "artifact")}')
    with torch.no_grad():
        a, _ = ref.self_attn(ref.input_layernorm(x), position_embeddings=pe,
                             attention_mask=None, cache=None)
        got_attn = np.asarray(cmp('self_attn(o_proj)', a[0, -1],
                                  f'{dump_prefix}l{layer}_attn_out.f32'))
        pn = ref.post_attention_layernorm(a.float())
        mx = ref.attention_residual_gate(pn, x)
        cmp('post_attn_mix', mx[0, -1], f'{dump_prefix}l{layer}_post_attn_mix.f32')
        mlp = ref.mlp(ref.pre_feedforward_layernorm(mx))
        got_mlp = np.asarray(cmp('mlp', mlp[0, -1], f'{dump_prefix}l{layer}_mlp.f32'))
        pm = ref.post_feedforward_layernorm(mlp.float())
        got_res = np.asarray(cmp('residual',
                                 ref.feedforward_residual_gate(pm, mx)[0, -1],
                                 f'{dump_prefix}l{layer}_residual.f32'))
    # Hand the branch output to the caller so two runs (artifact vs source
    # expert plane) can be differenced without re-deriving it.
    out_npz = os.environ.get('LSX_ERGO_LAYER_NPZ')
    if out_npz:
        np.savez(out_npz, mlp=got_mlp, attn=got_attn, res=got_res)
    return


if __name__ == '__main__':
    main()
