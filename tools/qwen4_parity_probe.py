#!/usr/bin/env python3
"""First-token parity probe: source bf16 vs the converted engine artifact.

The question this answers is the one the stage-2 parity procedure starts with:
is a divergent continuation a TIE (quantization noise on a near-tie) or a BUG
(a flipped >10-logit preference)? It prints, for the same framed prompt:

  * the source's top-5 ids, logits and the top1-top2 margin;
  * the engine's `final_logits` for the same prompt (via the model's own
    SelfCheck hook path is not usable here, so the engine side comes from
    `tools/qwen4_logits_dump` -- see that target's usage in the plan).

Usage:
  python3 tools/qwen4_parity_probe.py source <checkpoint> [--json out.json]
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import qwen4_oracle  # noqa: E402

# The exact conversation the legacy single get_weather round-trip used
# (retired; this probe keeps its own copy for the parity comparison).
SYSTEM = "You are a helpful assistant. Use the provided tools when needed."
USER = "What is the current weather in Paris? Use the get_weather tool."
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


def framed_ids(tok):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER}]
    text = tok.apply_chat_template(msgs, tools=[TOOL], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=True,
                                   reasoning_effort="high")
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids, text


def probe_golden(args, tok):
    """For every case in a parity golden: the source's top-5 and top1-top2
    margin at the FIRST generated position.

    This is the stage-2 question in one number. A margin near zero means the
    engine's divergence is the near-tie class (accumulated 4-bit body error on a
    coin-flip); a large margin means a bug, and the stage-2 bug checklist
    applies before any precision work.
    """
    import torch

    with open(args.golden, encoding="utf-8") as fh:
        doc = json.load(fh)
    cases = doc["prompts"]
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]
    lm = qwen4_oracle.load(args.model)
    lm.eval()
    rows = []
    for c in cases:
        prompt = list(c["input_ids"])
        if args.prefix:
            extra = tok(args.prefix, add_special_tokens=False).input_ids
            prompt = prompt + extra
        ids = torch.tensor([prompt], dtype=torch.long)
        with torch.no_grad():
            logits = lm(ids).logits[0, -1].float()
        top = torch.topk(logits, 5)
        vals = top.values.tolist()
        idxs = top.indices.tolist()
        margin = vals[0] - vals[1]
        tag = f" + prefix {args.prefix!r}" if args.prefix else ""
        print(f"\n=== {c['id']} ({len(prompt)} tokens{tag}) ===")
        for v, i in zip(vals, idxs):
            print(f"  {i:>7} {v:+.6f}  {tok.decode([i])!r}")
        print(f"  margin top1-top2: {margin:.6f}")
        rows.append({"id": c["id"], "top5_ids": idxs, "top5_logits": vals,
                     "margin": margin})
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh)
        print("\nwrote", args.json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["source"])
    ap.add_argument("model")
    ap.add_argument("--json")
    ap.add_argument("--golden", help="fsi/code/det golden JSON: probe its cases")
    ap.add_argument("--only", help="restrict --golden to one case id")
    ap.add_argument("--prefix", help="teacher-force this continuation before "
                                     "reading the logits (stage-2 fork probe)")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        os.path.join(args.model, "tokenizer-compat"),
        trust_remote_code=False)
    if args.golden:
        probe_golden(args, tok)
        return
    ids, text = framed_ids(tok)
    print("prompt tokens:", ids.shape[1])

    lm = qwen4_oracle.load(args.model)
    lm.eval()
    with torch.no_grad():
        out = lm(ids)
    logits = out.logits[0, -1].float()
    top = torch.topk(logits, 5)
    vals = top.values.tolist()
    idxs = top.indices.tolist()
    print("source top-5:")
    for v, i in zip(vals, idxs):
        print(f"  {i:>7} {v:+.6f}  {tok.decode([i])!r}")
    print(f"margin top1-top2: {vals[0] - vals[1]:.6f}")

    payload = {"prompt_tokens": int(ids.shape[1]),
               "top5_ids": idxs, "top5_logits": vals,
               "margin": vals[0] - vals[1],
               "logits": logits.tolist()}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
