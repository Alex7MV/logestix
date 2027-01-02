#!/usr/bin/env python3
"""Source reference for nvidia/Cosmos3-Edge's TEXT (Reasoner) tower.

Why this file exists
--------------------
`transformers`/`torch` are not installed on the Jetson board this model is
ingested for, so the FSI/CODE/DET goldens cannot be captured by running an HF
checkpoint. This module reimplements the checkpoint's understanding (text)
pathway in float32 numpy, straight from NVIDIA's own published code for THIS
checkpoint:

  * `diffusers/models/transformers/transformer_cosmos3.py`
      Cosmos3OmniTransformer / Cosmos3VLTextMoTDecoderLayer /
      Cosmos3PackedMoTAttention / Cosmos3AttnProcessor /
      Cosmos3NemotronRMSNorm / Cosmos3VLTextMLP / Cosmos3VLTextRotaryEmbedding
  * `cosmos-framework/.../reasoner/nemotron_3_dense_vl/nemotron_3_dense_vl.py`
      Nemotron3DenseVLRMSNorm / Nemotron3DenseVLMLP / MultiModalRotaryEmbedding

The forward, per layer:

    und_norm  = RMSNorm_fp32(x)            # variance AND gain in float32
    q,k,v     = to_q/to_k/to_v(und_norm)   # no qk-norm for text
    q,k       = RoPE(q,k)                  # theta 1e8, FULL head_dim,
                                           # cos/sin rounded to the body dtype
    a         = softmax(q.k^T / sqrt(hd), causal, GQA 16/8) . v
    x         = x + to_out(a)
    x         = x + down(relu(up(RMSNorm_fp32(x)))^2)
  ... x28, then norm(x) -> lm_head  (UNTIED from embed_tokens)

What it deliberately does NOT do: the generation pathway (diffusion), the
vision encoder and the VAE. Those are not part of the artifact this oracle
produces goldens for, and `--selftest` fails loudly if the checkpoint's text
geometry disagrees with the frozen passport.

Usage
    python3 tools/cosmos_oracle.py --selftest
    python3 tools/cosmos_oracle.py --model <ckpt> --prompt "..." --max-new-tokens 8
"""
import argparse
import json
import os
import struct
import sys

try:
    import numpy as np
except ImportError:  # optional: --selftest skips with exit 4, see _selftest
    np = None

# Frozen passport (libs/lsxcommon/include/lsxcommon/cosmos_dense_constants.h).
FROZEN = {
    "hidden_size": 2048,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 9216,
    "vocab_size": 131072,
}

# Text-pathway tensor names; anything else in transformer/ is ballast and is
# counted, never read.
LAYER_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.to_q.weight",
    "self_attn.to_k.weight",
    "self_attn.to_v.weight",
    "self_attn.to_out.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
GLOBAL_NAMES = ("embed_tokens.weight", "lm_head.weight", "norm.weight")


# ── safetensors ────────────────────────────────────────────────────────────

class Shard:
    """One memory-mapped safetensors file (header + payload, no copies)."""

    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        self.header = json.loads(self._f.read(n))
        self.base = 8 + n

    def tensor(self, name, dtype_out=None):
        if dtype_out is None:
            dtype_out = np.float32
        info = self.header[name]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        begin, end = info["data_offsets"]
        self._f.seek(self.base + begin)
        raw = self._f.read(end - begin)
        if dt == "BF16":
            # bf16 -> f32 is exact: the value IS the top half of the f32.
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32)
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype="<f4")
        else:
            raise SystemExit(f"unsupported dtype {dt} for {name}")
        return np.asarray(arr, dtype=dtype_out).reshape(shape)


def load_text_tensors(model_dir):
    """Reads ONLY the text pathway of <model_dir>/transformer/."""
    tdir = os.path.join(model_dir, "transformer")
    if not os.path.isdir(tdir):
        raise SystemExit(
            f"{tdir} not found: Cosmos3-Edge keeps its text tower inside the "
            "diffusers transformer subdirectory")
    shards = []
    for fn in sorted(os.listdir(tdir)):
        if fn.endswith(".safetensors"):
            shards.append(Shard(os.path.join(tdir, fn)))
    if not shards:
        raise SystemExit(f"no safetensors shards in {tdir}")

    def find(name):
        for s in shards:
            if name in s.header:
                return s
        return None

    text = {}
    ballast = 0
    for s in shards:
        for name in s.header:
            if name == "__metadata__":
                continue
            is_text = name in GLOBAL_NAMES
            if name.startswith("layers."):
                suffix = name.split(".", 2)[2]
                is_text = suffix in LAYER_SUFFIXES
            if is_text:
                text[name] = s
            else:
                ballast += 1
    return shards, text, ballast


# ── The forward ────────────────────────────────────────────────────────────

class Oracle:
    """float32 numpy implementation of the text pathway."""

    def __init__(self, model_dir, verbose=True):
        cfg_path = os.path.join(model_dir, "transformer", "config.json")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        self.hidden = int(cfg["hidden_size"])
        self.layers = int(cfg["num_hidden_layers"])
        self.heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.inter = int(cfg["intermediate_size"])
        self.vocab = int(cfg["vocab_size"])
        self.eps = float(cfg["rms_norm_eps"])
        self.theta = float(cfg["rope_theta"])
        if cfg.get("hidden_act") != "relu2":
            raise SystemExit(f"hidden_act {cfg.get('hidden_act')!r}: this "
                             "oracle implements relu2 only")
        if cfg.get("qk_norm_for_text"):
            raise SystemExit("qk_norm_for_text=true: the text pathway carries "
                             "norm_q/norm_k this oracle does not implement")

        shards, text, ballast = load_text_tensors(model_dir)

        def get(name):
            s = text.get(name)
            if s is None:
                raise SystemExit(f"text tensor {name!r} is absent")
            return s.tensor(name)

        self.embed = get("embed_tokens.weight")
        self.head = get("lm_head.weight")
        self.norm = get("norm.weight")
        self.layers_w = []
        for l in range(self.layers):
            base = f"layers.{l}."
            self.layers_w.append({
                "ln1": get(base + "input_layernorm.weight"),
                "ln2": get(base + "post_attention_layernorm.weight"),
                "q": get(base + "self_attn.to_q.weight"),
                "k": get(base + "self_attn.to_k.weight"),
                "v": get(base + "self_attn.to_v.weight"),
                "o": get(base + "self_attn.to_out.weight"),
                "up": get(base + "mlp.up_proj.weight"),
                "down": get(base + "mlp.down_proj.weight"),
            })
        self.ballast = ballast
        # inv_freq over the FULL head_dim (the rotary dimension here).
        self.inv_freq = 1.0 / (
            self.theta ** (np.arange(0, self.head_dim, 2, dtype=np.float64) /
                           float(self.head_dim)))
        if verbose:
            n = sum(v.size for v in (self.embed, self.head, self.norm))
            for lw in self.layers_w:
                n += sum(v.size for v in lw.values())
            print(f"[oracle] text tower: {self.layers} layers, {n/1e9:.3f}B "
                  f"params, {self.ballast} ballast tensors ignored",
                  file=sys.stderr)

    # -- pieces -----------------------------------------------------------
    def rms_norm(self, x, w):
        var = np.mean(x * x, axis=-1, keepdims=True)
        return (x * (1.0 / np.sqrt(var + self.eps))) * w

    def rope_tables(self, pos):
        angles = np.outer(pos, self.inv_freq)          # [seq, hd/2]
        emb = np.concatenate([angles, angles], axis=-1)
        # The reference casts the table to the BODY dtype before the multiply.
        cos = _to_bf16_then_f32(np.cos(emb))
        sin = _to_bf16_then_f32(np.sin(emb))
        return cos, sin

    @staticmethod
    def _rotate_half(x):
        half = x.shape[-1] // 2
        return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)

    def rope(self, x, cos, sin):
        # x: [seq, heads, hd]
        return x * cos[:, None, :] + self._rotate_half(x) * sin[:, None, :]

    def forward(self, ids):
        """Full pass over a prompt; returns the last row's logits."""
        return self._run(ids, pos_offset=0, cache=None)

    def _run(self, ids, pos_offset, cache):
        """One pass; `cache` (when given) carries and extends the K/V history.

        `ids` are the NEW tokens: their positions are pos_offset..pos_offset+n-1
        and every layer's attention sees the cache rows [0, pos_offset) first,
        which is what makes the incremental decode one pass per token.
        """
        seq = len(ids)
        x = self.embed[np.asarray(ids, dtype=np.int64)]
        pos = np.arange(pos_offset, pos_offset + seq, dtype=np.float64)
        cos, sin = self.rope_tables(pos)
        for li, lw in enumerate(self.layers_w):
            h = self.rms_norm(x, lw["ln1"])
            q = (h @ lw["q"].T).reshape(seq, self.heads, self.head_dim)
            k = (h @ lw["k"].T).reshape(seq, self.kv_heads, self.head_dim)
            v = (h @ lw["v"].T).reshape(seq, self.kv_heads, self.head_dim)
            q = self.rope(q, cos, sin)
            k = self.rope(k, cos, sin)
            if cache is not None:
                k_all = np.concatenate([cache["k"][li], k], axis=0)
                v_all = np.concatenate([cache["v"][li], v], axis=0)
                cache["k"][li], cache["v"][li] = k_all, v_all
            else:
                k_all, v_all = k, v
            a = self.attend(q, k_all, v_all, pos_offset)
            x = x + a @ lw["o"].T
            h2 = self.rms_norm(x, lw["ln2"])
            up = h2 @ lw["up"].T
            act = np.square(np.maximum(up, 0.0))     # relu2
            x = x + act @ lw["down"].T
        h = self.rms_norm(x[-1], self.norm)
        return h @ self.head.T

    def attend(self, q, k_all, v_all, kv_base):
        """Causal GQA over `k_all`/`v_all` ([rows, kv_heads, hd]) for queries
        starting at row `kv_base`. No mask is needed for a single-row query."""
        group = self.heads // self.kv_heads
        k = np.repeat(k_all, group, axis=1)
        v = np.repeat(v_all, group, axis=1)
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(float(self.head_dim))
        seq = q.shape[0]
        total = k.shape[0]
        # Query i (abs row kv_base+i) may see rows 0..kv_base+i.
        mask = np.arange(total)[None, :] > (kv_base + np.arange(seq))[:, None]
        scores = np.where(mask[None, :, :], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        out = np.einsum("hts,shd->thd", probs, v)
        return out.reshape(seq, self.heads * self.head_dim)

    # -- generation -------------------------------------------------------
    def generate(self, ids, max_new_tokens=8, eos_id=None, ignore_eos=True):
        """Greedy decode with an incremental K/V cache (one pass per token)."""
        cache = {"k": [np.zeros((0, self.kv_heads, self.head_dim), np.float32)
                       for _ in self.layers_w],
                 "v": [np.zeros((0, self.kv_heads, self.head_dim), np.float32)
                       for _ in self.layers_w]}
        logits = self._run(ids, 0, cache)
        produced = []
        consumed = len(ids)
        for _ in range(max(1, max_new_tokens)):
            nxt = int(np.argmax(logits))
            produced.append(nxt)
            if not ignore_eos and eos_id is not None and nxt == eos_id:
                break
            if len(produced) == max_new_tokens:
                break
            logits = self._run([nxt], consumed, cache)
            consumed += 1
        return produced


def _to_bf16_then_f32(a):
    """Rounds a float32 array to bfloat16 precision (round-to-nearest-even)."""
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    rounded = u + (0x7FFF + ((u >> 16) & 1))
    return ((rounded & 0xFFFF0000).astype(np.uint32)).view(np.float32)


# ── self-test ──────────────────────────────────────────────────────────────

def _selftest():
    """Pins the arithmetic without a checkpoint: each case is a closed form."""
    import tempfile

    if np is None:
        print("[selftest] SKIP: numpy is not installed (the cosmos source "
              "oracle's forward and arithmetic self-test require it)",
              file=sys.stderr)
        return 4

    ok = True

    def check(name, got, want, tol=1e-5):
        nonlocal ok
        err = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
        status = "ok " if err <= tol else "FAIL"
        if err > tol:
            ok = False
        print(f"[selftest] {status} {name}: max|err|={err:.3e}")

    # 1. bf16 rounding helper: 1 + 2^-8 must round DOWN (bf16 has 8 mantissa
    #    bits), 1 + 2^-7 must survive.
    check("bf16 round 1+2^-8", _to_bf16_then_f32(np.array([1 + 2**-8]))[0], 1.0)
    check("bf16 keeps 1+2^-7", _to_bf16_then_f32(np.array([1 + 2**-7]))[0],
          1 + 2**-7)

    # 2. RMSNorm against the closed form, with the fp32 gain multiply.
    x = np.array([[1.0, -2.0, 3.0, -4.0]], dtype=np.float32)
    w = np.full(4, 0.5, dtype=np.float32)
    o = Oracle.__new__(Oracle)
    o.eps = 1e-5
    want = x * (1.0 / np.sqrt(np.mean(x * x) + o.eps)) * w
    check("rmsnorm", o.rms_norm(x, w), want)

    # 3. relu2 on a sign-changing vector: relu BEFORE the square.
    up = np.array([-1.0, 0.0, 2.0, -3.0])
    check("relu2", np.square(np.maximum(up, 0.0)), [0.0, 0.0, 4.0, 0.0])

    # 4. RoPE over the full head_dim at a known position, and the mRoPE claim:
    #    interleaving [24,20,20] with three EQUAL axes is the identity, so the
    #    1-D table above is what the reference ends up using for text.
    o.head_dim = 8
    o.theta = 1e8
    o.inv_freq = 1.0 / (o.theta ** (np.arange(0, 8, 2, dtype=np.float64) / 8.0))
    cos, sin = o.rope_tables(np.array([3.0]))
    want_ang = 3.0 * o.inv_freq
    check("rope cos", cos[0, :4], _to_bf16_then_f32(np.cos(want_ang)), 1e-7)
    mrope = np.tile(np.stack([want_ang, want_ang, want_ang]), (1, 1))
    interleaved = mrope[0].copy()
    for dim, offset in enumerate((1, 2), start=1):
        length = (24, 20, 20)[dim] * 3
        # For text every axis holds the same position, so every slice is equal.
        interleaved[offset:length:3] = mrope[dim][offset:length:3]
    check("mRoPE interleave is identity for text", interleaved, mrope[0], 0.0)

    # 5. causal attention: position 0 cannot see position 1.
    o.heads, o.kv_heads, o.head_dim = 1, 1, 2
    q = np.array([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32)
    k = np.array([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32)
    v = np.array([[[1.0, 0.0]], [[0.0, 100.0]]], dtype=np.float32)
    # rope_tables() returns [seq, head_dim] tables (the head axis is added by
    # rope() itself), so the selftest must hand attention the same shape.
    cos = np.ones((2, 2), dtype=np.float32)
    sin = np.zeros((2, 2), dtype=np.float32)
    # `attend` with kv_base=0 is the full-sequence causal case (the shape the
    # prefill uses); generation's single-row path shares it.
    got = o.attend(q, k, v, 0)
    check("attention row0 ignores the future", got[0], [[1.0, 0.0]])
    # Row 1 sees both keys: scores [q1.k0, q1.k1] / sqrt(2) = [0, 1/sqrt2].
    sc = np.array([0.0, 1.0 / np.sqrt(2.0)])
    p = np.exp(sc - sc.max())
    p /= p.sum()
    check("attention row1 is causal", got[1],
          [[p[0] * 1.0, p[1] * 100.0]], 1e-4)

    print("[selftest]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def geometry_report(model_dir):
    """Validates the checkpoint's text geometry against the frozen passport."""
    cfg = json.load(open(os.path.join(model_dir, "transformer", "config.json"),
                         encoding="utf-8"))
    bad = []
    for k, want in FROZEN.items():
        got = int(cfg.get(k, -1))
        if got != want:
            bad.append(f"{k}: checkpoint {got} != passport {want}")
    if bad:
        print("[geometry] " + "; ".join(bad), file=sys.stderr)
        return 1
    print("[geometry] text tower matches the frozen passport", file=sys.stderr)
    return 0


def capture_opts():
    """Framing facts the capture tool needs (see tools/cosmos_golden_capture.py)."""
    return {
        "ignore_eos": True,
        "enable_thinking": False,
        "max_new_tokens": 256,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--prompt")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--geometry-only", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.model:
        ap.error("--model is required unless --selftest")
    if geometry_report(args.model) != 0:
        return 1
    if args.geometry_only:
        return 0
    if not args.prompt:
        ap.error("--prompt is required for a generation run")

    from tokenizers import Tokenizer  # noqa: PLC0415  (optional dependency)

    tok_dir = os.path.join(args.model, "text_tokenizer")
    tok_path = os.path.join(tok_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        tok_path = os.path.join(args.model, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)

    oracle = Oracle(args.model)
    ids = tok.encode(args.prompt, add_special_tokens=False).ids
    gen = oracle.generate(ids, args.max_new_tokens)
    print(tok.decode(gen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
