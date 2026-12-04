#!/usr/bin/env python3
"""Reference layer dump for the qwen4-35b-a3b parity localisation.

Companion to the engine's `LSX_EXP_DUMP_LAYERS` recorder: same four points per
layer, same dtype on disk (f32), so the two files can be compared record by
record. The point is to make one run answer "which component diverges", instead
of guessing between the embed, the PLE inject, GDN, QSA, the hc mixers and the
MoE.

Points, per layer l:
  layer_in   the residual stream entering layer l   [H*hc]  (= HF hidden_states)
  after_ple  after the PLE n-gram add (layer 1 only) [H*hc]
  attn_out   the attention branch output            [H]     (= HF attention result)
  after_attn after the injection scatter            [H*hc]
  moe_out    the MoE branch output                  [H]     (= HF self.mlp result)
pre_head     the input to the LM head               [H]

Usage:
  python3 tools/qwen4_layer_dump.py <checkpoint> <out.bin> [--prompt tool|fsi1]
One forward over the prompt; the dumps describe the LAST position.
"""
import argparse
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import qwen4_oracle  # noqa: E402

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


def record(fh, label, layer, tensor):
    """Same layout the engine writes: 16-byte label, 3 int32, f32 payload."""
    flat = tensor.detach().reshape(-1).float()
    fh.write(label.encode().ljust(16, b"\0"))
    fh.write(struct.pack("<3i", int(layer), 1, flat.numel()))
    fh.write(flat.numpy().tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--prompt", default="tool", choices=["tool", "fsi1"])
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        os.path.join(args.checkpoint, "tokenizer-compat"),
        trust_remote_code=False)
    if args.prompt == "tool":
        msgs = [{"role": "system", "content": TOOL_SYSTEM},
                {"role": "user", "content": TOOL_USER}]
        text = tok.apply_chat_template(msgs, tools=[TOOL],
                                       add_generation_prompt=True, tokenize=False,
                                       enable_thinking=True,
                                       reasoning_effort="high")
        ids = tok(text, add_special_tokens=False).input_ids
    else:
        import json
        golden = os.path.join(os.path.dirname(HERE), "tests", "fixtures", "fsi",
                              "qwen4-35b-a3b.json")
        with open(golden, encoding="utf-8") as fh:
            doc = json.load(fh)
        ids = next(c for c in doc["prompts"] if c["id"] == "FSI-TEST-01")["input_ids"]

    print(f"prompt tokens: {len(ids)}")
    lm = qwen4_oracle.load(args.checkpoint)
    lm.eval()
    text_model = lm.model if hasattr(lm, "model") else lm

    captured = []

    def hook(name, layer, take_hidden):
        def fn(module, inputs, output):
            hs = inputs[0] if take_hidden else output
            if isinstance(hs, (tuple, list)):
                hs = hs[0]
            captured.append((name, layer, hs[0, -1]))
        return fn

    handles = []
    for l, layer in enumerate(text_model.layers):
        handles.append(layer.register_forward_hook(hook("layer_in", l, True)))
        if getattr(layer, "ple", None) is not None:
            handles.append(layer.ple.register_forward_hook(
                hook("after_ple", l, False)))
        attn = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
        handles.append(attn.register_forward_hook(hook("attn_out", l, False)))
        # the MLP's INPUT is the residual stream after the attention scatter
        # (8192-wide), and its OUTPUT is the MoE branch alone (2048-wide).
        handles.append(layer.mlp.register_forward_hook(hook("after_attn", l, True)))
        handles.append(layer.mlp.register_forward_hook(hook("moe_out", l, False)))
    # The head's input is the mixer's output, which lives on the text model.
    handles.append(text_model.hyper_connection_mixer.register_forward_hook(
        lambda m, i, o: captured.append(("pre_head", 0, o[0, -1]))))
    with torch.no_grad():
        lm(torch.tensor([ids], dtype=torch.long))
    for h in handles:
        h.remove()

    with open(args.out, "wb") as fh:
        for name, layer, tensor in captured:
            record(fh, name, layer, tensor)
    print(f"wrote {args.out}: {len(captured)} records")
    for name, layer, t in captured[:3]:
        print(f"  {name} l{layer} shape={tuple(t.shape)} "
              f"rms={t.float().pow(2).mean().sqrt().item():.6f}")


if __name__ == "__main__":
    main()
