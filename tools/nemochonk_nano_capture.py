#!/usr/bin/env python3
"""Template-derived parity goldens for Mistral 5 Nano (NemoChonk-Nano-95B).

The 63 GB MXFP4 consolidated source needs the vendor's multi-GPU runner (and the
checkpoint layout has no HF/transformers classes), so the goldens are
template-derived: `expected` is each prompt set's own Expected Template, while
`input_ids` come from the checkpoint's OWN tokenizer (tekken.json v15) framed by
mistral-common's InstructTokenizerV15 -- the same frame the engine's
`Mistral5NanoMoeModel::BuildPromptInputIds` renders
(`<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]body[/INST]`).

The TOOL golden is contract-defined as well: `tool_capture.capture` writes
`tool/mistral-5-nano-95b.json` from the same tokenizer, with the three tool
schemas and the exact expected call/argument contract.

`answer_start_token_id` is `[/THINK]` (id 35): the model reasons inline and the
verifier reads only the final answer after the thinking block closes.

Usage (needs mistral_common 1.13.x and LSX_SOURCE_ROOT exported):
    python3 tools/nemochonk_nano_capture.py
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fsi_capture  # noqa: E402
import lsx_paths  # noqa: E402
import code_capture  # noqa: E402
import det_capture  # noqa: E402
import mcp_capture  # noqa: E402
import tool_capture  # noqa: E402

MODEL_TYPE = "mistral-5-nano-95b"
ANSWER_START_TOKEN_ID = 35  # [/THINK] in tekken v15
FRAME_RUNTIME = (
    "tekken.json v15 (mistral-common) + the engine's Nano-5 frame "
    "(<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
    "[INST]body[/INST])"
)
UNRUNNABLE = (
    "63 GB MXFP4 consolidated source (params.json, no HF config); the vendor "
    "reference needs its multi-GPU runner and Mistral 5 is absent from "
    "transformers"
)


def _encoder(model_dir):
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    import mistral_common

    tok = MistralTokenizer.from_file(os.path.join(model_dir, "tekken.json"))
    if tok.version != "v15":
        raise SystemExit("expected tekken v15, got %r" % tok.version)

    def encode(body):
        req = ChatCompletionRequest(messages=[UserMessage(content=body)])
        enc = tok.encode_chat_completion(req)
        return [int(i) for i in enc.tokens]

    return encode, mistral_common.__version__


def _write(path, doc):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    print("wrote", path, "(%d cases)" % len(doc["prompts"]))


def capture(model_dir, out_dir, max_new_tokens):
    encode, mc_version = _encoder(model_dir)
    runtime = "%s (%s, mistral-common %s)" % (
        FRAME_RUNTIME, model_dir.rsplit("/", 1)[-1], mc_version)
    source = "prompt-template (source not runnable locally: %s)" % UNRUNNABLE

    # ── FSI ────────────────────────────────────────────────────────────────
    cases = []
    for p in fsi_capture.load_prompts():
        got = fsi_capture.extract(p["kind"], p["anchor"], p["expected"])
        if not got:
            raise SystemExit("%s: empty template extraction" % p["id"])
        cases.append({
            "id": p["id"],
            "kind": p["kind"],
            "anchor": p["anchor"],
            "input_ids": encode(p["body"]),
            "max_new_tokens": max_new_tokens,
            "expected": got,
            "raw": p["expected"],
            "answer_start_token_id": ANSWER_START_TOKEN_ID,
        })
    _write(os.path.join(out_dir, "fsi", MODEL_TYPE + ".json"), {
        "format": "logestix-fsi-golden", "version": 1,
        "model_type": MODEL_TYPE, "source": source, "runtime": runtime,
        "prompts": cases,
    })

    # ── CODE ───────────────────────────────────────────────────────────────
    cases = []
    for p in code_capture.load_prompts():
        got = code_capture.extract(p["kind"], p["anchor"], p["expected"])
        assert got == p["expected"], (p["id"], got, p["expected"])
        cases.append({
            "id": p["id"],
            "kind": p["kind"],
            "anchor": p["anchor"],
            "input_ids": encode(p["body"]),
            "max_new_tokens": max_new_tokens,
            "body": p["body"],
            "expected": p["expected"],
            "raw": "",
            "answer_start_token_id": ANSWER_START_TOKEN_ID,
        })
    _write(os.path.join(out_dir, "code", MODEL_TYPE + ".json"), {
        "format": "logestix-code-golden", "version": 1,
        "model_type": MODEL_TYPE, "source": source, "runtime": runtime,
        "prompts": cases,
    })

    # ── DET ────────────────────────────────────────────────────────────────
    cases = []
    for p in det_capture.load_prompts():
        got = det_capture.extract(p["kind"], p["expected"])
        assert got == p["expected"], (p["id"], got, p["expected"])
        cases.append({
            "id": p["id"],
            "kind": p["kind"],
            "input_ids": encode(p["body"]),
            "max_new_tokens": max_new_tokens,
            "stress_runs": det_capture._STRESS_RUNS,
            "body": p["body"],
            "expected": p["expected"],
            "raw": "",
            "answer_start_token_id": ANSWER_START_TOKEN_ID,
        })
    _write(os.path.join(out_dir, "det", MODEL_TYPE + ".json"), {
        "format": "logestix-det-golden", "version": 1,
        "model_type": MODEL_TYPE, "source": source, "runtime": runtime,
        "prompts": cases,
    })

    # ── MCP (protocol-defined expected payload; tokenizer-only capture) ────
    cases = []
    for p in mcp_capture.load_prompts():
        cases.append({
            "id": p["id"],
            "kind": p["kind"],
            "anchor": p["anchor"],
            "input_ids": encode(p["body"]),
            "max_new_tokens": max_new_tokens,
            "ignore_eos": False,
            "expected": p["expected"],
            "raw": "",
            "answer_start_token_id": ANSWER_START_TOKEN_ID,
        })
    _write(os.path.join(out_dir, "mcp", MODEL_TYPE + ".json"), {
        "format": "logestix-mcp-golden", "version": 1,
        "model_type": MODEL_TYPE,
        "source": mcp_capture.SOURCE,
        "runtime": runtime,
        "prompts": cases,
    })

    # ── TOOL (contract-defined tool calls; tokenizer-only capture) ─────────
    tool_capture.capture(
        model_dir, MODEL_TYPE,
        os.path.join(out_dir, "tool", MODEL_TYPE + ".json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="checkpoint dir (default: the registry's source dir)")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(HERE), "tests", "fixtures"))
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()
    model = args.model or str(lsx_paths.source_dir(MODEL_TYPE))
    capture(model, args.out, args.max_new_tokens)


if __name__ == "__main__":
    main()
