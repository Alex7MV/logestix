#!/usr/bin/env python3
"""Compare this tree's Ergo output against an external deployment's, and say
which of the two remaining hypotheses it supports.

WHY THIS EXISTS. Everything this host can execute is this tree's own reading of
the published semantics: the CUDA engine and the numpy reference agree to 1e-3
because they implement the same interpretation. A shared misreading would make them
agree and both be wrong, and nothing local can see that. Two measurements narrowed
it to two possibilities (see docs/model-reports/2026-12-02-Ergo.md):

  1. this tree's reading is wrong, or
  2. the released weights do not match the published code.

Both are decided by one comparison against a working deployment — Bedrock
(`global.amazon.ergo-1.0`), or a vLLM image. This tool is that comparison, so the
step is a command rather than a paragraph.

WHAT A DEPLOYMENT ACTUALLY RETURNS determines the mode:

  * Bedrock's chat APIs return TEXT. Use --oracle-text with the continuation the
    deployment produced for the same framed prompt. This is the strongest and
    cheapest test: this tree currently continues with ',' for every prompt, so if
    the deployment says anything else, hypothesis 1 or 2 is true and this tree is
    wrong somewhere.
  * vLLM can return LOGITS (`logits_processors` / `--return-logits`). Use
    --oracle-logits with a raw f32 or .npy vector of vocab_size. That localises the
    disagreement instead of just proving one exists.

The verdict vocabulary is deliberately narrow, and the tool REFUSES to report
agreement when the inputs cannot support it (exit 2), because "we could not tell"
must never render as "they agree".

Usage:
    # text mode: what did the deployment continue with?
    python3 tools/ergo_oracle_compare.py --our-logits our.f32 \
        --oracle-text "Paris is the capital"

    # logits mode
    python3 tools/ergo_oracle_compare.py --our-logits our.f32 \
        --oracle-logits theirs.npy

    # what this tree currently produces, so the comparison has a baseline
    python3 tools/ergo_oracle_compare.py --our-logits our.f32
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lsx_paths  # noqa: E402


def load_logits(path):
    p = pathlib.Path(path)
    if p.suffix == '.npy':
        return np.load(p).astype(np.float32).ravel()
    return np.fromfile(p, dtype=np.float32)


def encode_oracle_text(text, src):
    """First token id of the deployment's continuation, via the shipped tokenizer.

    Bedrock returns text, so the comparison is "the deployment's first token vs
    this tree's top-1". The tokenizer is the checkpoint's own, so the mapping is
    the model's, not a guess about whitespace.
    """
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(
        tokenizer_file=f'{src}/tokenizer.json', bos_token='<bos>',
        eos_token='<eos>', pad_token='<pad>', unk_token='<unk>')
    if text is None or text == '':
        return None, tok
    ids = tok.encode(text, add_special_tokens=False)
    return (int(ids[0]) if ids else None), tok


def topk(vec, k):
    idx = np.argsort(-vec)[:k]
    return idx.astype(np.int64), vec[idx].astype(np.float64)


def describe(vec, tok, k=8):
    idx, val = topk(vec, k)
    rows = []
    for i, v in zip(idx, val):
        try:
            piece = tok.decode([int(i)])
        except Exception:
            piece = ''
        rows.append((int(i), float(v), piece))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--our-logits', required=True,
                    help='this tree\'s final logits, raw f32 or .npy '
                         '(from tools/ergo_full_forward.py --out)')
    ap.add_argument('--oracle-logits',
                    help='the deployment\'s logits for the same prompt')
    ap.add_argument('--oracle-text',
                    help='the deployment\'s continuation TEXT (what Bedrock '
                         'returns); its first token is compared to our top-1')
    ap.add_argument('--k', type=int, default=8)
    args = ap.parse_args()

    src = lsx_paths.source_dir('ergo-1.0')
    ours = load_logits(args.our_logits)
    if ours.size == 0:
        print(f'{args.our_logits}: empty')
        return 2

    # The tokenizer is needed only for rendering pieces; a missing tokenizer must
    # not stop a numeric comparison.
    try:
        _, tok = encode_oracle_text(None, src)
    except Exception as exc:            # noqa: BLE001 - report, do not crash
        print(f'note: tokenizer unavailable ({exc}); ids only, no pieces')
        tok = None

    print(f'this tree: {ours.size} logits')
    for i, v, piece in describe(ours, tok, args.k):
        print(f'  {i:7d} {v:9.4f} {piece!r}')
    our_top1 = int(np.argmax(ours))

    if args.oracle_logits:
        theirs = load_logits(args.oracle_logits)
        if theirs.size != ours.size:
            print(f'REFUSING: oracle has {theirs.size} logits, ours {ours.size} — '
                  f'a different vocabulary cannot be compared')
            return 2
        if not np.isfinite(theirs).all() or not np.isfinite(ours).all():
            print('REFUSING: non-finite logits on one side')
            return 2
        cos = float(ours @ theirs /
                    (np.linalg.norm(ours) * np.linalg.norm(theirs) + 1e-30))
        rel = float(np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))
        # KL needs a common normalisation; log-softmax is the logits' own.
        def logp(v):
            m = v.max()
            z = v - m - np.log(np.exp(v - m).sum())
            return z
        po, pt = logp(ours), logp(theirs)
        kl = float(np.sum(np.exp(po) * (po - pt)))
        t_idx, _ = topk(theirs, args.k)
        print()
        print('oracle:')
        for i, v, piece in describe(theirs, tok, args.k):
            print(f'  {i:7d} {v:9.4f} {piece!r}')
        print()
        print(f'cosine {cos:.6f}   relL2 {rel:.4f}   KL(ours||theirs) {kl:.4f} nats')
        print(f'top-1 ours {our_top1} vs theirs {int(t_idx[0])}: '
              f'{"SAME" if our_top1 == t_idx[0] else "DIFFERENT"}')
        overlap = len(set(topk(ours, args.k)[0].tolist()) &
                      set(t_idx.tolist()))
        print(f'top-{args.k} overlap: {overlap}/{args.k}')
        print()
        # Bands, not a binary. A cosine of 0.98 with an identical top-k SET is a
        # reordering inside one cluster, not a wrong computation — conflating the
        # two would have reported this tree's own quantization as "wrong
        # somewhere", which is exactly the kind of over-claim this tool must not
        # make when a real oracle arrives.
        if cos >= 0.9995 and our_top1 == int(t_idx[0]):
            print('VERDICT: parity. Either both are right or both share a '
                  'misreading — this comparison cannot tell those apart, and a '
                  'third implementation is needed.')
            return 0
        if cos >= 0.95 and overlap >= args.k - 1:
            print(f'VERDICT: same distribution, different top-{args.k} ORDER '
                  f'(cos {cos:.4f}, {overlap}/{args.k} shared). That is the '
                  f'signature of a numeric or quantization difference inside one '
                  f'cluster, not of a different computation. If the oracle is a '
                  f'working deployment, this tree is NOT exonerated — it means the '
                  f'deployment picks from the same candidates, so the next step is '
                  f'`--dump-stages` per layer to find where the ORDER diverges.')
            return 0
        print('VERDICT: materially different distributions. This tree computes '
              'something else, and the next step is to localise it with '
              '`--dump-stages` (residual per layer) against the oracle\'s own '
              'layer dump if it can produce one.')
        return 1

    if args.oracle_text:
        oid, _ = encode_oracle_text(args.oracle_text, src)
        if oid is None:
            print('REFUSING: the oracle text encoded to no tokens')
            return 2
        print()
        print(f'oracle continuation: {args.oracle_text!r}')
        print(f'  first token id {oid}, ours {our_top1}: '
              f'{"SAME" if oid == our_top1 else "DIFFERENT"}')
        print()
        if oid == our_top1:
            print('VERDICT: the deployment continues with the same token. This '
                  'tree is not wrong about the first step; the blocker is upstream '
                  'of the port (weights or reading), and a longer oracle '
                  'continuation is needed to say which.')
            return 0
        print('VERDICT: the deployment continues with a DIFFERENT token. This tree '
              'is wrong somewhere — most likely the reading of the published '
              'semantics — and the port is not exonerated.')
        return 1

    print()
    print('No oracle supplied. Above is what this tree produces; to decide the '
          'remaining question pass --oracle-text (Bedrock) or --oracle-logits '
          '(vLLM). See docs/model-reports/2026-12-02-Ergo.md.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
