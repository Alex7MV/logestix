#!/usr/bin/env python3
"""medgemma-2 oracle for golden capture (the `gemma4` conditional-generation
checkpoints of the medgemma line).

Both checkpoints are `Gemma4ForConditionalGeneration` — the gemma4 conditional-
generation wrapper: a `gemma4_text` decoder plus a vision transformer (and, on
the E4B, an audio Conformer) tower, all stripped at conversion and counted. The
installed transformers 5.15.1 ships the class, so no weight surgery is needed and
the oracle's numerics are the checkpoint's own.

Two facts make a dedicated loader worth having rather than the generic branch:

1. `AutoModelForCausalLM` has no mapping for `Gemma4ForConditionalGeneration`
   (it is the image-text-to-text class), so the generic branch cannot load it.
   `AutoModelForImageTextToText` does map it, and with text-only `input_ids`
   the wrapper routes straight to the text tower — which is exactly the
   sub-graph logestix ingests.

2. The generation prompt is a PER-CHECKPOINT property, and the two members of
   this line disagree, so it is verified against the checkpoint's own template
   render rather than assumed:

     medgemma-2-E4B-it      `<|turn>model\\n` alone (no thinking channel) —
                            the engine serves gemma::kFramingE4B. Measured on
                            bf16 weights, greedy continuation of
                            "The capital of France is":
                                with the channel    -> "The capital of France.\\nFrance.\\nIdentify"
                                without it          -> "The capital of France is **Paris**."
     medgemma-2-26B-A4B-it  the canonical Gemma-4 template, i.e. the empty
                            `<|channel>thought\\n<channel|>` IS appended (its
                            chat_template.jinja is byte-identical to
                            gemma-4-26B-A4B-it's) — the engine serves
                            gemma::kFraming. Its gate goldens are therefore
                            captured in the FAMILY frame.

The 26B is a 49.8 GiB bf16 tree and does NOT fit the 32 GB card, so its default
capture device map is "auto" (accelerate offloads the tail to the 750 GiB host)
unless the caller passes --device-map.

The torch/transformers imports are lazy so this module imports cleanly on a host
without the checkpoint stack (tools/*_capture.py --selftest).
"""
import json
import os

MODEL_TYPE = "medgemma-2-e4b-it"

# What each checkpoint's own `add_generation_prompt` block renders after
# `<|turn>model`: the empty thinking channel, or nothing. Mis-framing a capture
# produces goldens for a prompt the engine never serves, which then looks like a
# quantization defect at the gate.
EXPECT_THINKING_CHANNEL = {
    "medgemma-2-e4b-it": False,
    "medgemma-2-26b-a4b-it": True,
}

# The channel the canonical Gemma-4 template appends when thinking is off.
CHANNEL = "<|channel>thought\n<channel|>"


def load(model, device_map=None):
    """Load the whole conditional-generation checkpoint (bf16)."""
    import torch
    from transformers import AutoModelForImageTextToText

    lm = AutoModelForImageTextToText.from_pretrained(
        model,
        dtype=torch.bfloat16,
        device_map=device_map or "auto",
    )
    lm.eval()
    return lm


def _expect_channel(model_type):
    if model_type not in EXPECT_THINKING_CHANNEL:
        raise SystemExit(
            "medgemma-2 oracle has no capture fact for %r; measure the "
            "checkpoint's generation prompt before capturing goldens "
            "(known: %s)" % (model_type, sorted(EXPECT_THINKING_CHANNEL)))
    return EXPECT_THINKING_CHANNEL[model_type]


def verify_generation_prompt(model, tokenizer, model_type=MODEL_TYPE):
    """Assert the checkpoint renders the generation prompt the ENGINE serves,
    and return the rendered string.

    This is the fact `capture_opts()` is built on, so it is checked against the
    checkpoint instead of trusted: a re-shipped template that flips the thinking
    channel turns every golden captured here into a different frame from the one
    the engine serves, and the parity gate would then fail for a reason that
    looks like a quantization defect.

    `model` is accepted (and unused) so the call site reads the same as the other
    oracles' verifiers, which do need the weight path.
    """
    del model
    expect = _expect_channel(model_type)
    msgs = [{"role": "user", "content": "probe"}]
    rendered = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)
    tail = rendered.split("<|turn>model")[-1]
    has_channel = CHANNEL in tail
    if has_channel != expect:
        raise SystemExit(
            "%s: the checkpoint's template now renders the generation prompt "
            "%s the empty thinking channel, but the engine serves the frame "
            "WITH%s it:\n%s\nFraming is per checkpoint — re-measure the framing "
            "decision before capturing goldens."
            % (model_type, "WITH" if has_channel else "WITHOUT",
               "" if expect else "OUT",
               repr(tail)))
    return rendered


def capture_opts(model_type=MODEL_TYPE):
    """Capture overrides contributed by this loader (merged by the capture
    tools after the loader module is imported).

    Thinking is off for both members (their templates' default), and the frame
    is the checkpoint's own render — the engine serves exactly that render for
    each row, so `frame_prompt` stays on.
    """
    _expect_channel(model_type)   # refuse an unmeasured checkpoint
    return {
        "template_kwargs": {"enable_thinking": False},
        "frame_prompt": True,
    }
