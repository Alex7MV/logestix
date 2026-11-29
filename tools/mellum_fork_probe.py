#!/usr/bin/env python3
"""Teacher-forced fork comparison: source checkpoint vs the engine's artifact.

Stage-2 of the Model Ingestion Protocol says a parity gate that goes red on a
borderline answer must first be classified as "a tie" or "a bug", and the way to
do that is to force the SAME prefix through both models and compare the logits at
the fork. This script runs the SOURCE half on the host (the 12.1B BF16 tree does
not fit beside the engine on a 32 GiB card): it takes a list of token ids, one
context length, and prints the top-K logits of the next token plus the raw
[V]-sized row on request.

Usage:
  python tools/mellum_fork_probe.py --model <ckpt> --prompt "The capital of France is" \
      --framed --topk 5
  python tools/mellum_fork_probe.py --model <ckpt> --ids 27,1397,233 --topk 5
"""
import argparse
import json
import sys

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--framed", action="store_true",
                    help="wrap the prompt in the checkpoint's chat template")
    ap.add_argument("--no-think", action="store_true",
                    help="with --framed: pass enable_thinking=False, which is "
                         "how the goldens were captured")
    ap.add_argument("--ids", default="", help="explicit token ids (comma separated)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--dump-dir", default="",
                    help="dump the full [V] f32 logits row of EVERY generated "
                         "step into this directory (step_<n>.f32), mirroring the "
                         "engine's LSX_MELLUM_DUMP_LOGITS seam")
    ap.add_argument("--dump-row", default="",
                    help="write the full [V] f32 logits row of the LAST prompt "
                         "position to this path (engine comparison)")
    ap.add_argument("--gen", type=int, default=0,
                    help="greedy-generate this many tokens and print the text")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        if args.framed:
            msgs = [{"role": "user", "content": args.prompt}]
            kwargs = {}
            if args.no_think:
                kwargs["enable_thinking"] = False
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          tokenize=True, **kwargs)
        else:
            ids = tok.encode(args.prompt, add_special_tokens=False)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    print("ids len:", len(ids))

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, trust_remote_code=True).to(args.device).eval()

    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=args.device))
        logits = out.logits[0, -1].float()
    if args.gen > 0:
        with torch.no_grad():
            seq = model.generate(input_ids=torch.tensor([ids], device=args.device),
                                 max_new_tokens=args.gen, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        new = seq[0][len(ids):].tolist()
        print("gen_ids:", json.dumps(new))
        print("gen_text:", repr(tok.decode(new)))
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=args.device))
            logits = out.logits[0, -1].float()
    if args.dump_dir:
        import os
        os.makedirs(args.dump_dir, exist_ok=True)
        past = None
        cur = list(ids)
        with torch.no_grad():
            for step in range(args.gen):
                out = model(input_ids=torch.tensor([cur], device=args.device),
                            past_key_values=past, use_cache=True)
                past = out.past_key_values
                row = out.logits[0, -1].float()
                row.numpy().astype("<f4").tofile(
                    os.path.join(args.dump_dir, "step_%d.f32" % step))
                nxt = int(torch.argmax(row).item())
                print("step %d: argmax %d %r" % (step, nxt, tok.decode([nxt])))
                cur = [nxt]
        print("dumped %d rows to %s" % (args.gen, args.dump_dir))
        return 0

    if args.dump_row:
        logits.numpy().astype("<f4").tofile(args.dump_row)
        print("row:", args.dump_row, logits.numel())
    top = torch.topk(logits, args.topk)
    for val, idx in zip(top.values.tolist(), top.indices.tolist()):
        print("top%d %6d %12.6f %r" % (0, idx, val,
                                       tok.decode([idx])))
    print("argmax:", int(top.indices[0].item()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
