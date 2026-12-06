#!/usr/bin/env python3
"""medgemma-2-E4B-it oracle for golden capture.

The checkpoint is `Gemma4ForConditionalGeneration` — the gemma4 conditional-
generation wrapper: a `gemma4_text` decoder plus a vision transformer and an
audio Conformer tower, both stripped at conversion and counted. The installed
transformers 5.15.1 ships the class, so no weight surgery is needed and the
oracle's numerics are the checkpoint's own.

Two facts make a dedicated loader worth having rather than the generic branch:

1. `AutoModelForCausalLM` has no mapping for `Gemma4ForConditionalGeneration`
   (it is the image-text-to-text class), so the generic branch cannot load it.
   `AutoModelForImageTextToText` does map it, and with text-only `input_ids`
   the wrapper routes straight to the text tower — which is exactly the
   sub-graph logestix ingests.

2. The generation prompt DIFFERS from the rest of the family. The canonical
   Gemma-4 template appends an empty `<|channel>thought\\n<channel|>` when
   `enable_thinking` is false; medgemma-2's `chat_template.jinja` does not.
   Measured on bf16 weights, greedy continuation of
   "The capital of France is":
       with the channel    -> "The capital of France.\\nFrance.\\nIdentify"
       without it          -> "The capital of France is **Paris**."
   The engine serves the second frame (gemma::kFramingE4B), so the golden must
   be captured from it — `capture_opts()` pins it, and it is verified against
   the checkpoint's own rendered template below rather than assumed.

The 8B bf16 tree fits the 32 GB card with room to spare, so the default capture
device map is "auto" (cuda when free).

The torch/transformers imports are lazy so this module imports cleanly on a host
without the checkpoint stack (tools/*_capture.py --selftest).
"""
import json
import os

MODEL_TYPE = "medgemma-2-e4b-it"

# The frame the engine serves: the turn header, no default thinking channel.
EXPECTED_GENERATION_SUFFIX_WITH_CHANNEL = "<|turn>model\n"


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


def verify_generation_prompt(model, tokenizer):
    """Assert the checkpoint renders the generation prompt WITHOUT the default
    thinking channel, and return the rendered string.

    This is the fact `capture_opts()` is built on, so it is checked against the
    checkpoint instead of trusted: a re-shipped template that adds the channel
    turns every golden captured here into a different frame from the one the
    engine serves, and the parity gate would then fail for a reason that looks
    like a quantization defect.
    """
    msgs = [{"role": "user", "content": "probe"}]
    rendered = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)
    if "<|channel>" in rendered.split("<|turn>model")[-1]:
        raise SystemExit(
            "medgemma-2-E4B: the checkpoint's template now appends a thinking "
            "channel to the generation prompt:\n" + repr(rendered) +
            "\nThe engine's framing (gemma::kFramingE4B) would no longer match "
            "it. Re-measure the framing decision before capturing goldens.")
    return rendered


def capture_opts():
    """Capture overrides contributed by this loader (merged by the capture
    tools after the loader module is imported).

    Nothing to override beyond the framing, which the tools take from the
    checkpoint's own template render (the engine serves exactly that render for
    this row). Declared explicitly so a future reader does not wonder whether
    the difference was noticed.
    """
    return {
        "template_kwargs": {"enable_thinking": False},
        "frame_prompt": True,
    }
