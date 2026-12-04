#!/usr/bin/env python3
"""Is the tool-call format failure the PORT's or the MODEL's?

Runs one greedy tool-call turn through the SOURCE checkpoint (bf16, CPU) on the
exact prompt the engine frames, and prints the decoded continuation. Run it when
`test_selfcheck_driver`'s tool round-trip fails: a source that also emits a
foreign tool format means the prompt/effort is wrong or the checkpoint does not
follow its own template, while a source that emits
`<tool_call><function=NAME>...` means the port lost something.

Usage: python3 tools/qwen4_tool_probe.py <checkpoint> [max_new_tokens]
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import qwen4_oracle  # noqa: E402


def main():
    model_path = sys.argv[1]
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 96

    from transformers import AutoTokenizer

    # `trust_remote_code` stays OFF: the checkpoint's root `tokenization_qwen4.py`
    # pulls in `xgrammar`, which is not a dependency. `tokenizer-compat/` is the
    # plain tokenizer this tree ships, and it is what the converter reads.
    tok = AutoTokenizer.from_pretrained(
        os.path.join(model_path, "tokenizer-compat"), trust_remote_code=False)

    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        },
    }
    messages = [
        {"role": "system",
         "content": "You are a helpful assistant. Use the provided tools when needed."},
        {"role": "user",
         "content": "What is the current weather in Paris? Use the get_weather tool."},
    ]
    # Exactly the kwargs the engine's kQwen4RenderPolicy renders with.
    text = tok.apply_chat_template(messages, tools=[tool],
                                   add_generation_prompt=True, tokenize=False,
                                   enable_thinking=True, reasoning_effort="high")
    print("=== PROMPT ===")
    print(text)
    print("=== END PROMPT ===")
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids

    lm = qwen4_oracle.load(model_path)
    lm.eval()
    with torch.no_grad():
        out = lm.generate(ids, max_new_tokens=max_new, do_sample=False,
                          pad_token_id=tok.eos_token_id)
    gen = out[0, ids.shape[1]:].tolist()
    print("=== NEW TOKENS ===", gen[:48])
    print("=== DECODED ===")
    print(repr(tok.decode(gen, skip_special_tokens=False)))


if __name__ == "__main__":
    main()
