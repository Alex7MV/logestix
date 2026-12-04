#!/usr/bin/env python3
"""Is the tool-format divergence a BUG at the format token, or drift from an
earlier benign fork?

The engine and the source differ at generated index 4 ("for" vs "about") — a
paraphrase between two near-tied continuations. Everything after that is
conditioned on a different history, so a 17-logit margin measured at the SOURCE's
prefix is not yet evidence about the engine.

This probe teacher-forces the ENGINE's exact 21-token prefix through the source.
If the source, given the engine's own history, ALSO prefers `_calls`, the format
difference is drift, not a defect. If it still prefers `=get`, the engine lost a
confident preference and there is a real bug to find.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import qwen4_oracle  # noqa: E402

# The engine's actual output prefix, verbatim from the gate log.
ENGINE_PREFIX = [760, 1156, 369, 9859, 883, 279, 8831, 303, 11751, 13, 353,
                 3172, 1562, 279, 5224, 13, 248069, 248058, 198, 27, 1628]
# `_calls` (what the engine emitted) and `=get` (what the source emitted from its
# own prefix).
ENGINE_CHOICE = 44116
SOURCE_CHOICE = 27362


def main():
    model_path = sys.argv[1]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        os.path.join(model_path, "tokenizer-compat"), trust_remote_code=False)
    lm = qwen4_oracle.load(model_path)
    lm.eval()

    msgs = [{"role": "system",
             "content": "You are a helpful assistant. Use the provided tools when needed."},
            {"role": "user",
             "content": "What is the current weather in Paris? Use the get_weather tool."}]
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string",
                                                   "description": "City name"}},
                           "required": ["city"]},
        },
    }
    text = tok.apply_chat_template(msgs, tools=[tool], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=True,
                                   reasoning_effort="high")
    base = tok(text, add_special_tokens=False).input_ids
    ids = base + ENGINE_PREFIX
    print("teacher-forcing the ENGINE's prefix:", repr(
        tok.decode(ENGINE_PREFIX, skip_special_tokens=False)))
    with torch.no_grad():
        logits = lm(torch.tensor([ids], dtype=torch.long)).logits[0, -1].float()
    vals, idxs = torch.topk(logits, 6)
    for v, i in zip(vals.tolist(), idxs.tolist()):
        tag = ""
        if i == ENGINE_CHOICE:
            tag = "   <- the engine's choice (_calls)"
        if i == SOURCE_CHOICE:
            tag = "   <- the source's choice from its own prefix (=get)"
        print(f"  {i:>7} {v:+10.6f}  {tok.decode([i])!r}{tag}")
    print(f"  margin top1-top2: {vals[0].item() - vals[1].item():+.6f}")
    # Where do the two candidates actually rank?
    rank = {int(i): r for r, i in enumerate(idxs.tolist())}
    print(f"  rank of _calls: {rank.get(ENGINE_CHOICE, '>5')}   "
          f"rank of =get: {rank.get(SOURCE_CHOICE, '>5')}")


if __name__ == "__main__":
    main()
