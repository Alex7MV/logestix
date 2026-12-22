#!/usr/bin/env python3
"""Stage-2 fork measurement for the two remaining qwen4-35b-a3b red gates.

Both gates now fail at a SPECIFIC token, not somewhere in a drifting sequence,
so the question the decision table asks is answerable exactly: at the position
where the engine and the source disagree, what are the source's top-k logits?

  margin > 10 logits  -> the engine flipped a confident preference: a BUG, and
                         the codec/kernel checklist applies.
  margin ~ 0-2        -> a tie class: 4-bit body error on a near-tie. The honest
                         verdict is "not reachable at this precision".

Run:  python3 tools/qwen4_fork_probe.py <checkpoint>
One model load, both forks measured (a 35B bf16 forward is ~6 minutes).
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import qwen4_oracle  # noqa: E402

# The legacy single get_weather round-trip prompt (retired; this probe keeps
# its own copy for the fork comparison), and the exact ids the
# SOURCE emits up to and including `<function` — the last token the two agree on.
TOOL_SYSTEM = "You are a helpful assistant. Use the provided tools when needed."
TOOL_USER = "What is the current weather in Paris? Use the get_weather tool."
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
# "The user is asking for the weather in Paris. I'll call the tool.</think>
#  <tool_call>\n<function"
TOOL_PREFIX_IDS = [760, 1156, 369, 9859, 364, 279, 8831, 303, 11751, 13, 353,
                   3172, 1562, 279, 5224, 13, 248069, 248058, 198, 27, 1628]


def topk(tok, logits, k=6):
    vals, idxs = torch.topk(logits, k)
    for v, i in zip(vals.tolist(), idxs.tolist()):
        print(f"    {i:>7} {v:+10.6f}  {tok.decode([i])!r}")
    print(f"    top1-top2 margin: {vals[0].item() - vals[1].item():+.6f}")


def main():
    model_path = sys.argv[1]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        os.path.join(model_path, "tokenizer-compat"), trust_remote_code=False)

    lm = qwen4_oracle.load(model_path)
    lm.eval()

    # ── fork 1: the tool call format ──────────────────────────────────────
    msgs = [{"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": TOOL_USER}]
    text = tok.apply_chat_template(msgs, tools=[TOOL], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=True,
                                   reasoning_effort="high")
    ids = tok(text, add_special_tokens=False).input_ids + TOOL_PREFIX_IDS
    print("=" * 70)
    print("FORK 1  tool format, teacher-forced through the source")
    print("  prefix tail:", repr(tok.decode(TOOL_PREFIX_IDS[-4:],
                                           skip_special_tokens=False)))
    with torch.no_grad():
        logits = lm(torch.tensor([ids], dtype=torch.long)).logits[0, -1].float()
    topk(tok, logits)

    # ── fork 2: FSI-01 symbolic vs numeric ────────────────────────────────
    # The engine now emits the prompt's own template (symbolic `CF`);
    # the golden holds the numeric substitution. Force the golden's own
    # framing and read the source at the token after `PV=`.
    import json
    golden_path = os.path.join(os.path.dirname(HERE), "tests", "fixtures", "fsi",
                               "qwen4-35b-a3b.json")
    with open(golden_path, encoding="utf-8") as fh:
        golden = json.load(fh)
    case = next(c for c in golden["prompts"] if c["id"] == "FSI-TEST-01")
    fsi_ids = list(case["input_ids"]) + tok("PV=", add_special_tokens=False).input_ids
    print("=" * 70)
    print("FORK 2  FSI-01 after 'PV=' (symbolic CF vs numeric 2500000)")
    with torch.no_grad():
        logits = lm(torch.tensor([fsi_ids], dtype=torch.long)).logits[0, -1].float()
    topk(tok, logits)

    # ── fork 3: FSI-02, the fork already measured at 1.375, re-read here so ──
    #    both gates are classified from the SAME load.
    case2 = next(c for c in golden["prompts"] if c["id"] == "FSI-TEST-02")
    fsi2 = list(case2["input_ids"]) + tok("Balance_Alpha=(((100000000*",
                                          add_special_tokens=False).input_ids
    print("=" * 70)
    print("FORK 3  FSI-02 after 'Balance_Alpha=(((100000000*' (Rate vs 1)")
    with torch.no_grad():
        logits = lm(torch.tensor([fsi2], dtype=torch.long)).logits[0, -1].float()
    topk(tok, logits)


if __name__ == "__main__":
    main()
