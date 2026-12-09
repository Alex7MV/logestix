#!/usr/bin/env python3
"""Whole-stack reference forward for Ergo, end to end, on the artifact.

WHY THIS EXISTS — and why every other tool in this directory is not enough.

`tools/ergo_reference_layer.py` takes its INPUT from the engine's own dump
(`prefill_rows.f32`), so it proves "if this stream is fed, the layer computes
correctly". It cannot see a defect that produces a wrong stream, because the
wrong stream is what both sides then agree on. Eight layers matched to ~1e-3
while the model answered `,` for every prompt, which is exactly the blind spot
that shape of check has.

This tool runs the OTHER direction: from the prompt's token ids, through all 64
layers, to logits — with no engine intermediate anywhere in the loop. Then the
two trajectories can be compared at the output, and if they differ, layer by
layer with `--dump-stages`.

The routed experts are 575 GB, so a naive forward is impossible in RAM. It is
not necessary either: the router only needs `gate_kernel` (256x8192, 8 MB), so
each layer's needed experts can be known BEFORE any expert weight is read. Only
`top_k * positions` distinct experts per layer are ever touched, which for a
54-position prompt is at most 256 — and the layer's experts are then dropped.
Peak RAM is one layer's expert set (~9 GB for all 256), not the tree.

Usage:
    # whole stack, compare to the engine's logits
    python3 tools/ergo_full_forward.py --prompt "The capital of France is"

    # same, but write every layer's residual so a divergence can be located
    python3 tools/ergo_full_forward.py --prompt "..." --dump-stages DIR

    # reproduce a capture without re-framing
    python3 tools/ergo_full_forward.py --ids-file prompt_ids.i32

    # THE DECISIVE ONE: read the SOURCE safetensors, not the converted artifact.
    # If the source gives coherent text the conversion is the defect; if it also
    # answers with punctuation, the reading of the published semantics is wrong.
    python3 tools/ergo_full_forward.py --planes source --prompt "..."
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lsx_paths  # noqa: E402

ART = lsx_paths.artifact_dir('ergo-1.0')
SRC = lsx_paths.source_dir('ergo-1.0')

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


# ── codec decode (the artifact's own planes) ────────────────────────────────

def e4m3_to_float(b):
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
    sc = e4m3_to_float(np.frombuffer(scales, dtype=np.uint8))
    return (mag * np.repeat(sc, 16)[:n] * gs).reshape(shape).astype(np.float32)


def mxfp4(packed, scales, shape):
    """OCP MXFP4: E2M1 nibbles, one F8_E8M0 exponent per 32 values, low nibble
    first. This is the SOURCE's format (no global scale), unlike the artifact's
    NVFP4/16 (E4M3 per-16 plus a tensor-wide scale)."""
    p = np.frombuffer(packed, dtype=np.uint8)
    nib = np.empty(p.size * 2, dtype=np.uint8)
    nib[0::2] = p & 0x0F
    nib[1::2] = p >> 4
    n = int(np.prod(shape))
    mag = E2M1[nib[:n] & 7] * np.where(nib[:n] & 8, -1.0, 1.0)
    ex = np.frombuffer(scales, dtype=np.uint8).astype(np.int32) - 127
    return (mag * np.repeat(np.ldexp(np.float32(1.0), ex), 32)[:n]).reshape(
        shape).astype(np.float32)


class Source:
    """Direct safetensors reader (numpy has no bfloat16), with per-expert
    slicing out of the layer-wide [E, out, in/2] MXFP4 tensors.

    Reads go through pread on a held descriptor: the expert payloads are
    multi-gigabyte tensors in 9 GB shards, so nothing is mmapped whole and no
    seek state is shared between concurrent readers.
    """

    def __init__(self, root):
        self.root = root
        self.map = json.load(open(
            f'{root}/model.safetensors.index.json'))['weight_map']
        self.hdr = {}
        self.fd = {}

    def has(self, name):
        return name in self.map

    def info(self, name):
        shard = self.map[name]
        if shard not in self.hdr:
            with open(f'{self.root}/{shard}', 'rb') as f:
                n = int.from_bytes(f.read(8), 'little')
                self.hdr[shard] = (json.loads(f.read(n)), 8 + n)
        hdr, base = self.hdr[shard]
        return hdr[name], base

    def _fd(self, name):
        shard = self.map[name]
        if shard not in self.fd:
            self.fd[shard] = os.open(f'{self.root}/{shard}', os.O_RDONLY)
        return self.fd[shard]

    # A single pread() cannot return more than 0x7ffff000 bytes: the kernel
    # truncates silently, which for the 8.6 GB embedding table looked like a
    # reshape error rather than a short read. So read in chunks and join.
    READ_CHUNK = 1 << 30

    def _read(self, name, offset, count):
        info, base = self.info(name)
        lo, hi = info['data_offsets']
        if offset < 0 or count < 0 or offset + count > hi - lo:
            raise ValueError(f'{name}: read {offset}+{count} outside tensor')
        fd = self._fd(name)
        at = base + lo + offset
        parts = []
        while count > 0:
            n = min(count, self.READ_CHUNK)
            buf = os.pread(fd, n, at)
            if len(buf) != n:
                raise IOError(f'{name}: short read {len(buf)} of {n} at {at}')
            parts.append(buf)
            at += n
            count -= n
        return parts[0] if len(parts) == 1 else b''.join(parts)

    def load(self, name):
        info, _ = self.info(name)
        lo, hi = info['data_offsets']
        buf = self._read(name, 0, hi - lo)
        dt = info['dtype']
        if dt == 'F32':
            return np.frombuffer(buf, dtype=np.float32).reshape(info['shape'])
        if dt == 'BF16':
            return (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32)
                    << 16).view(np.float32).reshape(info['shape'])
        raise ValueError(f'{name}: unsupported dtype {dt}')

    def expert_planes(self, name, eid):
        """(packed [out, in/2] uint8, scales [out, in/32] uint8) for one id."""
        info, _ = self.info(name)
        _, out, half = info['shape']
        packed = np.frombuffer(self._read(name, eid * out * half, out * half),
                               dtype=np.uint8).reshape(out, half)
        sinfo, _ = self.info(name + '_scale')
        _, sout, nb = sinfo['shape']
        assert sout == out, (name, sout, out)
        scales = np.frombuffer(self._read(name + '_scale', eid * out * nb,
                                          out * nb),
                               dtype=np.uint8).reshape(out, nb)
        return packed, scales


def arrow(path):
    return pa.ipc.open_file(pa.memory_map(path, 'r')).read_all()


# ── math, mirroring modeling_ergo.py / vllm/models/ergo ────────────────────

def rms_norm(x, w, eps):
    x = np.asarray(x, dtype=np.float32)
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def head_norm(x, w, eps):
    """Per-head RMSNorm: x is [heads, head_dim]."""
    return rms_norm(x, w, eps)


def rope_interleaved(x, theta, positions):
    """GPT-J style: pairs (2j, 2j+1), angle = pos * theta^(-2j/d).

    `x` is [rows, head_dim] and `positions[r]` is the absolute position of row r.
    The angle is formed in float64: the reference multiplies in float64 because
    float32 angles lose their phase at the positions a 1M context reaches.
    """
    rows, d = x.shape
    assert len(positions) == rows, (len(positions), rows)
    pos = np.asarray(positions, dtype=np.float64)[:, None]
    freq = theta ** (-2.0 * np.arange(d // 2) / d)      # [d/2]
    ang = pos * freq                                     # [rows, d/2]
    c = np.cos(ang)
    sn = np.sin(ang)
    x0 = x[:, 0::2].astype(np.float64)
    x1 = x[:, 1::2].astype(np.float64)
    out = np.empty_like(x, dtype=np.float64)
    out[:, 0::2] = x0 * c - x1 * sn
    out[:, 1::2] = x1 * c + x0 * sn
    return out.astype(np.float32)


GATE_VARIANT = 'hf'


def residual_gate(branch, resid, w):
    """out = sigmoid(w)*branch + sqrt(1-sigmoid(w)^2)*resid  (norm preserving).

    `--gate` can flip which coefficient multiplies which term. The checkpoint
    only stores ONE number per channel (`post_attention_residual.scale`), and
    which of the two norm-preserving coefficients it names is not visible in the
    tensor: a reading that makes the trained weights a coherent schedule is
    evidence for that reading. All published implementations agree with the
    default, so they are a single witness, not three.
    """
    b = 1.0 / (1.0 + np.exp(-w))
    # The large-scale form avoids the cancellation vLLM's ErgoResidual documents.
    r = np.where(w < 1.0,
                 np.sqrt(1.0 - b * b),
                 b * np.sqrt(2.0 * np.exp(-w) + np.exp(-2.0 * w)))
    if GATE_VARIANT == 'swap':
        # The plane is named `..._residual.scale`: read it as the RESIDUAL's
        # coefficient and derive the branch's. Early layers then keep the
        # residual (sigmoid(+3.2) = 0.96) instead of discarding it.
        return r * branch + b * resid
    if GATE_VARIANT == 'plain':
        return branch + resid
    if GATE_VARIANT == 'noresid':
        return b * branch + resid
    return b * branch + r * resid


def relu2(x):
    return np.square(np.maximum(x, 0.0))


# ── weights ────────────────────────────────────────────────────────────────

class Layer:
    """One layer's dense planes, plus a lazily-opened expert store handle."""

    def __init__(self, l, idx):
        self.l = l
        self.p = f'layers.{l}.'
        self.nv = {}
        t = arrow(f'{ART}/pinned/layer_{l}_nvfp4.arrow')
        for i in range(t.num_rows):
            name = t.column(0)[i].as_py()
            self.nv[name[len(self.p):]] = nvfp4(
                bytes(t.column(3)[i].as_py()), bytes(t.column(4)[i].as_py()),
                float(t.column(5)[i].as_py()),
                tuple(t.column(1)[i].as_py()))
        self.raw = {}
        t = arrow(f'{ART}/pinned/layer_{l}.arrow')
        for i in range(t.num_rows):
            name = t.column(0)[i].as_py()[len(self.p):]
            b = bytes(t.column(3)[i].as_py())
            shape = tuple(t.column(1)[i].as_py())
            self.raw[name] = (
                np.frombuffer(b, dtype=np.float32).reshape(shape)
                if t.column(2)[i].as_py() == 'F32' else
                (np.frombuffer(b, dtype=np.uint16).astype(np.uint32) << 16)
                .view(np.float32).reshape(shape))
        self.router = None
        rp = f'{ART}/router/layer_{l}.arrow'
        if os.path.exists(rp):
            rt = arrow(rp)
            self.router = (
                np.frombuffer(bytes(rt.column(3)[0].as_py()),
                              dtype=np.float32).reshape(256, -1),
                np.frombuffer(bytes(rt.column(3)[1].as_py()),
                              dtype=np.float32))
        self._experts = {}

    def expert(self, eid):
        if eid not in self._experts:
            t = arrow(f'{ART}/experts/layer_{self.l}/exp_{eid}.arrow')
            up = nvfp4(bytes(t.column(2)[0].as_py()), bytes(t.column(5)[0].as_py()),
                       float(t.column(8)[0].as_py()), (4096, 8192))
            dn = nvfp4(bytes(t.column(1)[0].as_py()), bytes(t.column(4)[0].as_py()),
                       float(t.column(7)[0].as_py()), (8192, 4096))
            self._experts[eid] = (up, dn)
        return self._experts[eid]

    def drop_experts(self):
        self._experts.clear()


class SourceLayer:
    """The same interface as `Layer`, reading the SOURCE checkpoint.

    Nothing here is quantised beyond what the checkpoint shipped: the attention
    and shared-expert projections are BF16, the norms/scales are F32, and the
    routed experts are the published MXFP4. That is the point of this mode — it
    removes the conversion from the experiment, so a wrong answer cannot be the
    converter's.
    """

    def __init__(self, l, idx, src):
        self.l = l
        self.p = f'layers.{l}.'
        self.raw = {}
        for n in ('attention_norm.weight', 'ffn_norm.weight',
                  'post_attention_norm.weight', 'post_ffn_norm.weight',
                  'post_attention_residual.scale', 'post_ffn_residual.scale',
                  'attention.q_norm.weight', 'attention.k_norm.weight'):
            self.raw[n] = src.load(self.p + n)
        self.nv = {
            'attention.wqkv.weight': src.load(self.p + 'attention.wqkv.weight'),
            'attention.wo.weight': src.load(self.p + 'attention.wo.weight'),
        }
        self.sparse = src.has(self.p + 'feed_forward.up_proj')
        self.router = None
        if self.sparse:
            self.raw['feed_forward.expert_output_norm.scale'] = src.load(
                self.p + 'feed_forward.expert_output_norm.scale')
            self.raw['feed_forward.shared_expert_output_norm.scale'] = src.load(
                self.p + 'feed_forward.shared_expert_output_norm.scale')
            for n in ('feed_forward.shared_up_proj',
                      'feed_forward.shared_down_proj'):
                # vLLM `_transpose_in_out`: these two are stored [in, out],
                # unlike the attention/dense linears. Keep `nv` in the
                # engine's [out, in] orientation so the shared `.T` below is
                # the actual matmul orientation.
                self.nv[n] = src.load(self.p + n).T.copy()
            # The source stores the router TRANSPOSED [hidden, experts].
            self.router = (src.load(self.p + 'feed_forward.gate_kernel').T.copy(),
                           src.load(self.p + 'feed_forward.router_bias'))
        else:
            for n in ('feed_forward.up.weight', 'feed_forward.down.weight'):
                self.nv[n] = src.load(self.p + n)
        self._src = src
        self._experts = {}

    def expert(self, eid):
        if eid not in self._experts:
            up_p, up_s = self._src.expert_planes(
                self.p + 'feed_forward.up_proj', eid)
            dn_p, dn_s = self._src.expert_planes(
                self.p + 'feed_forward.down_proj', eid)
            self._experts[eid] = (mxfp4(up_p, up_s, (4096, 8192)),
                                  mxfp4(dn_p, dn_s, (8192, 4096)))
        return self._experts[eid]

    def drop_experts(self):
        self._experts.clear()


def f16(x):
    """Round to f16 and back, the boundary the engine's __half buffers impose."""
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def compare_only(args):
    """Diff a reference stage dump against the engine's prefill map.

    Row (step, l) of `prefill_rows.f32` is the stream INTO layer l at position
    `step`, so the reference's OUTPUT of layer l is compared to row l+1. Every
    position the reference produced is compared, not just the last one: with
    more than one position the attention path is exercised (causal mask, KV row
    addressing, RoPE at a non-zero angle), which a single position cannot touch.
    """
    if not args.dump_stages or not args.engine_rows:
        print('--compare-only needs --dump-stages and --engine-rows')
        return 2
    idx = json.load(open(f'{ART}/model.index.json'))
    H = int(idx['hidden_size'])
    L = int(idx['num_layers'])
    ref_files = sorted(pathlib.Path(args.dump_stages).glob('residual_*.f32'))
    if not ref_files:
        print(f'no residual_*.f32 in {args.dump_stages}')
        return 2
    S = np.fromfile(ref_files[0], dtype=np.float32).size // H
    rows = np.fromfile(args.engine_rows, dtype=np.float32)
    SE = rows.size // ((L + 1) * H)
    rows = rows.reshape(SE, L + 1, H)
    if SE < S:
        print(f'engine has {SE} positions, reference {S}')
        return 2
    print(f'reference {S} positions vs engine {S} of {SE}')
    print()
    print('layer |  pos0    pos1    pos2    pos4    pos7   | worst position')
    worst = (0.0, -1, -1)
    for l in range(L):
        f = pathlib.Path(args.dump_stages) / f'residual_{l:02d}.f32'
        if not f.exists():
            continue
        r = np.fromfile(f, dtype=np.float32).reshape(S, H)
        e = rows[:S, l + 1, :]
        per = np.linalg.norm(r - e, axis=1) / np.linalg.norm(e, axis=1)
        if per.max() > worst[0]:
            worst = (float(per.max()), l, int(per.argmax()))
        if l < 4 or l >= L - 3 or l % 8 == 7:
            show = ' '.join(f'{per[i]:7.4f}' for i in range(min(S, 5))) if S >= 5 \
                else ' '.join(f'{per[i]:7.4f}' for i in range(S))
            print(f'{l:5d} | {show} | {per.max():.4f} @ {int(per.argmax())}')
    print(f'\nworst: layer {worst[1]}, position {worst[2]}, relL2 {worst[0]:.6f}')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt', default='The capital of France is')
    ap.add_argument('--ids-file', help='raw int32 ids instead of framing --prompt')
    ap.add_argument('--dump-stages', help='write <dir>/residual_<l>.f32 per layer')
    ap.add_argument('--engine-rows',
                    help='prefill_rows.f32 from LSX_ERGO_DUMP, to diff the '
                         'trajectories layer by layer')
    ap.add_argument('--fp16-stream', action='store_true',
                    help="round the residual stream to f16 each layer, as the "
                         "engine's __half buffers do; the reference keeps f32")
    ap.add_argument('--stop-after', type=int, default=0,
                    help='run only the first N layers (0 = all); a prefix is '
                         'enough to check that the attention path agrees')
    ap.add_argument('--compare-only', action='store_true',
                    help='skip the forward; diff --dump-stages against '
                         '--engine-rows (both must already exist)')
    ap.add_argument('--gate', choices=('hf', 'swap', 'plain', 'noresid'),
                    default='hf',
                    help='which residual-gate reading to use; `hf` is the one '
                         'transformers and vLLM both implement')
    ap.add_argument('--planes', choices=('artifact', 'source'), default='artifact',
                    help='read the converted artifact (default) or the SOURCE '
                         'safetensors; source removes the conversion from the '
                         'experiment, so a wrong answer cannot be its fault')
    ap.add_argument('--out', default=None,
                    help='where to write the final logits (default: a temp file)')
    args = ap.parse_args()
    global GATE_VARIANT
    GATE_VARIANT = args.gate

    if args.compare_only:
        return compare_only(args)

    idx = json.load(open(f'{ART}/model.index.json'))
    H = int(idx['hidden_size'])
    V = int(idx['vocab_size'])
    L = int(idx['num_layers'])
    NH = int(idx['num_attention_heads'])
    NKV = int(idx['num_key_value_heads'])
    HD = int(idx['head_dim'])
    E = int(idx['num_experts'])
    K = int(idx['num_experts_per_tok'])
    I = int(idx['moe_intermediate_size'])
    DI = int(idx['dense_intermediate_size'])
    SI = int(idx['shared_intermediate_size'])
    eps = float(idx['rms_norm_eps'])
    theta = float(idx['rope_theta'])
    window = int(idx['local_attention_window'])
    scale = 1.0 / np.sqrt(HD)
    rst = float(idx['router_scaling_factor'])

    # ── prompt ids ────────────────────────────────────────────────────────
    if args.ids_file:
        ids = np.fromfile(args.ids_file, dtype=np.int32).tolist()
    else:
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(
            tokenizer_file=f'{SRC}/tokenizer.json', bos_token='<bos>',
            eos_token='<eos>', pad_token='<pad>', unk_token='<unk>')
        tok.chat_template = open(f'{SRC}/chat_template.jinja',
                                 encoding='utf-8').read()
        enc = tok.apply_chat_template([{'role': 'user', 'content': args.prompt}],
                                      tokenize=True, add_generation_prompt=True)
        # Recent transformers returns a BatchEncoding (a UserDict, NOT a dict)
        # whose input_ids is [[ids]] — one row per conversation. Testing
        # `isinstance(enc, dict)` failed and iterated the KEYS, which then
        # indexed the embedding table with the string 'input_ids'.
        ids = getattr(enc, 'input_ids', enc)
        if not isinstance(ids, (list, tuple)):
            ids = list(ids)
        while isinstance(ids, (list, tuple)) and ids and isinstance(
                ids[0], (list, tuple)):
            if len(ids) != 1:
                raise ValueError(f'expected one conversation, got {len(ids)}')
            ids = ids[0]
        ids = [int(i) for i in ids]
    S = len(ids)
    print(f'prompt: {S} tokens')

    src = Source(SRC) if args.planes == 'source' else None
    if src is not None:
        # The source keeps the embedding table in F32 and the head in BF16 —
        # i.e. MORE precision than the artifact's bf16 pair, so if the two
        # disagree the conversion did it.
        emb = src.load('tok_embeddings.weight')
        head = src.load('output.weight')
        final_norm = src.load('norm.weight')
    else:
        g = arrow(f'{ART}/pinned/global.arrow')
        gm = {g.column(0)[i].as_py(): i for i in range(g.num_rows)}

        def glob(name, dtype, shape):
            b = bytes(g.column(3)[gm[name]].as_py())
            return np.frombuffer(b, dtype=dtype).reshape(shape)

        emb = glob('tok_embeddings.weight', np.uint16, (V, H))
        emb = (emb.astype(np.uint32) << 16).view(np.float32)
        head = glob('output.weight', np.uint16, (V, H))
        head = (head.astype(np.uint32) << 16).view(np.float32)
        final_norm = glob('norm.weight', np.float32, (H,))

    # The reference keeps the residual stream in f32.
    residual = emb[np.asarray(ids)].copy()

    if args.out is None:
        import tempfile
        args.out = os.path.join(tempfile.gettempdir(), 'ergo_logits.f32')

    dump = args.dump_stages
    if dump:
        os.makedirs(dump, exist_ok=True)

    last = args.stop_after if args.stop_after > 0 else L
    for l in range(last):
        lw = (SourceLayer(l, idx, src) if src is not None else Layer(l, idx))
        full = bool(idx['full_attention'][l])
        sp = 'sparse' == idx['mlp_layer_types'][l]

        # ── attention branch ──
        xn = rms_norm(residual, lw.raw['attention_norm.weight'], eps)
        qkv = xn @ lw.nv['attention.wqkv.weight'].T          # [S, 10240]
        q = head_norm(qkv[:, :NH * HD].reshape(S, NH, HD),
                      lw.raw['attention.q_norm.weight'], eps)
        k = head_norm(qkv[:, NH * HD:NH * HD + NKV * HD].reshape(S, NKV, HD),
                      lw.raw['attention.k_norm.weight'], eps)
        v = qkv[:, NH * HD + NKV * HD:].reshape(S, NKV, HD)
        if not full:
            # q is [position, head, head_dim], so q.reshape(S*NH, HD) already
            # lays the rows out as (position, head) and row r belongs to
            # position r // NH. Do NOT transpose to (head, position) first: the
            # rows would then be head-major while `positions` stays
            # position-major, which is invisible at S == 1 and scrambles every
            # later position — measured as relL2 0.30 at position 1 of layer 0
            # against the engine, growing to 22.0 by layer 11.
            q = rope_interleaved(q.reshape(S * NH, HD), theta,
                                 np.repeat(np.arange(S), NH)).reshape(S, NH, HD)
            k = rope_interleaved(k.reshape(S * NKV, HD), theta,
                                 np.repeat(np.arange(S), NKV)).reshape(S, NKV, HD)
        attn = np.zeros((S, NH, HD), dtype=np.float32)
        group = NH // NKV
        for t in range(S):
            lo = 0 if full else max(0, t + 1 - window)
            for h in range(NH):
                kv = h // group
                s = (k[lo:t + 1, kv, :] @ q[t, h, :]) * scale
                s -= s.max()
                p = np.exp(s)
                p /= p.sum()
                attn[t, h, :] = p @ v[lo:t + 1, kv, :]
        a = attn.reshape(S, NH * HD) @ lw.nv['attention.wo.weight'].T
        mixed = residual_gate(
            rms_norm(a, lw.raw['post_attention_norm.weight'], eps),
            residual, lw.raw['post_attention_residual.scale'])
        if args.fp16_stream:
            mixed = f16(mixed)

        # ── feed-forward branch ──
        xn = rms_norm(mixed, lw.raw['ffn_norm.weight'], eps)
        if not sp:
            up = xn @ lw.nv['feed_forward.up.weight'].T
            out = relu2(up) @ lw.nv['feed_forward.down.weight'].T
        else:
            # shared expert: relu2 MLP + its own output RMSNorm
            su = xn @ lw.nv['feed_forward.shared_up_proj'].T
            shared = rms_norm(relu2(su) @ lw.nv['feed_forward.shared_down_proj'].T,
                              lw.raw['feed_forward.shared_expert_output_norm.scale'],
                              eps)
            # router: sigmoid scores, +bias for SELECTION only, weights from
            # the plain scores, renormalized, times the routed scale.
            logits = xn @ lw.router[0].T
            scores = 1.0 / (1.0 + np.exp(-logits))
            pick = np.argsort(-(scores + lw.router[1]), axis=1)[:, :K]
            out = np.zeros((S, H), dtype=np.float32)
            for t in range(S):
                w = scores[t, pick[t]]
                w = w / (w.sum() + 1e-20) * rst
                acc = np.zeros(H, dtype=np.float32)
                for slot in range(K):
                    eid = int(pick[t, slot])
                    up_w, dn_w = lw.expert(eid)
                    y = relu2(xn[t] @ up_w.T) @ dn_w.T
                    # per-expert output RMSNorm, applied BEFORE the weighted sum
                    y = rms_norm(y, lw.raw['feed_forward.expert_output_norm.scale'][eid],
                                 eps)
                    acc += w[slot] * y
                out[t] = acc + shared[t]
            lw.drop_experts()
        residual = residual_gate(rms_norm(out, lw.raw['post_ffn_norm.weight'], eps),
                                 mixed, lw.raw['post_ffn_residual.scale'])
        if args.fp16_stream:
            residual = f16(residual)
        if dump:
            np.asarray(residual, dtype=np.float32).tofile(
                f'{dump}/residual_{l:02d}.f32')
        print(f'  layer {l:2d} {"FULL" if full else "slid"} '
              f'{"moe " if sp else "dense"} |res| {np.linalg.norm(residual, axis=1).mean():8.2f}')
        del lw

    # ── head ──
    xf = rms_norm(residual, final_norm, eps)
    logits = xf[-1] @ head.T
    np.asarray(logits, dtype=np.float32).tofile(args.out)
    top = np.argsort(-logits)[:8]
    print(f'\nwritten: {args.out}')
    print('top-8:', [(int(i), round(float(logits[i]), 3)) for i in top])

    if args.engine_rows:
        rows = np.fromfile(args.engine_rows, dtype=np.float32).reshape(
            -1, L + 1, H)
        print(f'\nengine rows: {rows.shape[0]} positions')
        if not dump:
            print('  (pass --dump-stages to compare the trajectories per layer)')
        else:
            # Row (step, l) of prefill_rows is the stream INTO layer l, so the
            # reference's output of layer l must be compared to row l+1.
            print(' layer   relL2(ref, engine stream INTO l+1)')
            worst = (0.0, -1)
            for l in range(L):
                r = np.fromfile(f'{dump}/residual_{l:02d}.f32',
                                dtype=np.float32).reshape(S, H)
                e = rows[:S, l + 1, :]
                d = float(np.linalg.norm(r - e) / np.linalg.norm(e))
                if d > worst[0]:
                    worst = (d, l)
                if l < 4 or l >= L - 3 or l % 8 == 7:
                    print(f'{l:6d} {d:18.6f}')
            print(f'worst: layer {worst[1]} at {worst[0]:.6f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
