#!/usr/bin/env python3
"""Capture ZAYA chat-framing goldens from the checkpoint's own chat_template.

The engine's renderer (`lsxcommon::zaya::RenderZayaConversation`) must reproduce
these strings byte-for-byte, so the goldens are produced by transformers'
`apply_chat_template` against the SAME conversation records the C++ test loads —
no second transcription of the conversation in C++.

Usage:
    python3 tools/zaya_chat_framing_capture.py \
        --model "$LSX_SOURCE_ROOT/Zyphra/ZAYA1.5-8B-Diffusion" \
        --out tests/fixtures/zaya/chat_framing.jsonl
"""
import argparse
import json
import pathlib
import sys

# One record per framing rule. `arguments` are ordered dicts on purpose: the
# template renders them in insertion order, so the C++ side must too.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name."},
                    "units": {
                        "type": "string",
                        "description": "Unit system.",
                        "enum": ["metric", "imperial"],
                    },
                    "options": {
                        "type": "object",
                        "description": "Extra provider options.",
                        "properties": {
                            "lang": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "noop",
            "description": "Does nothing.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def cases():
    return [
        {
            "name": "plain_user_assistant",
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Name the capital of France."},
                {"role": "assistant", "content": "Paris."},
                {"role": "user", "content": "And of Italy?"},
            ],
            "tools": [],
            "enable_thinking": "hybrid",
        },
        {
            "name": "tools_preamble",
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Weather in Lisbon?"},
            ],
            "tools": TOOLS,
            "enable_thinking": "hybrid",
        },
        {
            "name": "assistant_reasoning_and_tool_calls",
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Weather in Lisbon?"},
                {
                    "role": "assistant",
                    "reasoning_content": "The user wants Lisbon weather.",
                    "content": "Checking.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {
                                    "city": "Lisbon",
                                    "options": {"lang": "pt"},
                                    "units": "metric",
                                },
                            },
                        },
                        {
                            "type": "function",
                            "function": {
                                "name": "noop",
                                "arguments": {
                                    "note": "line one\nline two",
                                    "flag": True,
                                },
                            },
                        },
                    ],
                },
                {"role": "tool", "content": "18C, clear"},
                {"role": "tool", "content": "ok"},
                {"role": "user", "content": "Thanks."},
            ],
            "tools": TOOLS,
            "enable_thinking": "hybrid",
        },
        {
            "name": "thinking_disabled_generation_prompt",
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Name the capital of France."},
            ],
            "tools": [],
            "enable_thinking": False,
        },
        {
            "name": "no_system_message",
            "messages": [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hi."},
                {"role": "user", "content": "Bye."},
            ],
            "tools": [],
            "enable_thinking": "hybrid",
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # imported late: --help stays cheap

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if getattr(tok, "chat_template", None) is None:
        print("checkpoint has no chat_template", file=sys.stderr)
        return 2

    records = []
    for c in cases():
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        kwargs["enable_thinking"] = c["enable_thinking"]
        tools = c["tools"] or None
        text = tok.apply_chat_template(c["messages"], tools=tools, **kwargs)
        records.append({**c, "text": text})

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} cases to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
