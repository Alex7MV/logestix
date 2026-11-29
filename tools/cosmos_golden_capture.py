#!/usr/bin/env python3
"""FSI / CODE / DET golden capture for nvidia/Cosmos3-Edge (text tower).

Why a dedicated script: the shared capture tools (`tools/{fsi,code,det}_capture.py`)
drive a Hugging Face checkpoint through `transformers`, and neither `torch` nor a
`Cosmos3Edge*` class is available on this board. What they own and this script
REUSES, so the family cannot drift from the other 48 rows:

  * the prompt sets            (tools/{fsi,code,det}_prompts.json)
  * the answer extraction      (fsi_capture.extract / code_capture.extract …)
  * the golden schema          ("logestix-<kind>-golden", version 1)

What it replaces is only the two ends: the FRAME (rendered by the same ChatML
policy the engine's `BuildConversationInputIds` uses — reproduced here
character for character, and pinned by `--selftest`) and the MODEL (the float32
numpy oracle in tools/cosmos_oracle.py, which implements NVIDIA's published
forward for this checkpoint).

Greedy, float32, no sampling: a golden is a source fact, not a sample.

    python3 tools/cosmos_golden_capture.py --selftest
    python3 tools/cosmos_golden_capture.py --model <ckpt> --kind fsi \
        --out tests/fixtures/fsi/cosmos-edge.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fsi_capture  # noqa: E402
import code_capture  # noqa: E402
import det_capture  # noqa: E402
import cosmos_oracle  # noqa: E402

MODEL_TYPE = "cosmos-edge"

# The checkpoint's own marker ids (tokenizer.json / added_tokens).
IM_START = 10
IM_END = 11
THINK_OPEN = 12
THINK_CLOSE = 13

# The checkpoint's OWN generation prompt (chat_template.jinja, add_generation_
# prompt with enable_thinking false): no newline inside or after the closed
# block. cosmos_dense_model.cpp swaps the shared renderer's spelling for this
# one, so the capture and the engine emit the same ids.
GENERATION_PROMPT = "<|im_start|>assistant\n<think></think>"

KINDS = {
    "fsi": fsi_capture,
    "code": code_capture,
    "det": det_capture,
}

FORMATS = {
    "fsi": "logestix-fsi-golden",
    "code": "logestix-code-golden",
    "det": "logestix-det-golden",
}

SOURCE = ("numpy source oracle (tools/cosmos_oracle.py) over the checkpoint's "
          "transformer/ shards; float32, greedy")


def load_tokenizer(model_dir):
    from tokenizers import Tokenizer  # noqa: PLC0415

    for rel in (("text_tokenizer", "tokenizer.json"), ("tokenizer.json",)):
        path = os.path.join(model_dir, *rel)
        if os.path.exists(path):
            return Tokenizer.from_file(path)
    raise SystemExit(f"tokenizer.json not found under {model_dir}")


def render_frame(tok, body):
    """ChatML frame for one user turn, byte-identical to the engine's renderer.

    The engine path is BuildConversationInputIds -> RenderQwenConversation ->
    AppendQwenChatIds; with one user message and thinking closed it is exactly
    `<|im_start|>user\\n{content}<|im_end|>\\n` + GENERATION_PROMPT, with the
    control markers carried as their own token ids.
    """
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    ids = [IM_START] + enc("user") + enc("\n" + body) + [IM_END] + enc("\n")
    ids += [IM_START] + enc("assistant") + enc("\n") + [THINK_OPEN] + [
        THINK_CLOSE]
    return ids


def extract_answer(kind, prompt, raw):
    """Each gate's own extractor: FSI/CODE take (kind, anchor, raw), DET takes
    (kind, raw) — its anchor is the answer TOKEN, so there is none."""
    module = KINDS[kind]
    if kind == "det":
        return module.extract(prompt["kind"], raw)
    return module.extract(prompt["kind"], prompt["anchor"], raw)


def capture(kind, model_dir, out_path, max_new_tokens):
    module = KINDS[kind]
    prompts = module.load_prompts()
    tok = load_tokenizer(model_dir)
    oracle = cosmos_oracle.Oracle(model_dir)

    cases = []
    for p in prompts:
        ids = render_frame(tok, p["body"])
        gen = oracle.generate(ids, max_new_tokens=max_new_tokens,
                              ignore_eos=True)
        raw = tok.decode(gen)
        got = extract_answer(kind, p, raw)
        if not got:
            # An empty extraction is a capture defect, not a golden: dump the
            # stream so the framing or the budget can be fixed deliberately.
            dump = out_path + f".{p['id']}.raw.txt"
            with open(dump, "w", encoding="utf-8") as fh:
                fh.write(raw)
            raise SystemExit(
                f"{p['id']}: empty extraction (raw dumped to {dump}); "
                f"raw[:300]={raw[:300]!r}")
        cases.append({
            "id": p["id"],
            "kind": p["kind"],
            "anchor": p.get("anchor", ""),
            "input_ids": list(ids),
            "max_new_tokens": max_new_tokens,
            "body": p["body"],
            "expected": got,
            "raw": raw,
        })
        print(f"[capture] {kind} {p['id']}: {got!r}", file=sys.stderr)

    golden = {
        "format": FORMATS[kind],
        "version": 1,
        "model_type": MODEL_TYPE,
        "source": SOURCE,
        "runtime": "python3 + numpy (no torch): tools/cosmos_oracle.py",
        "prompts": cases,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(golden, fh, indent=2)
    print(f"[capture] wrote {out_path} ({len(cases)} prompts)", file=sys.stderr)


def selftest():
    """Pins the frame and the schema without weights."""
    ok = True

    # 1. The frame the engine builds, verbatim: markers as ids, closed think.
    class FakeTok:
        def encode(self, s, add_special_tokens=False):  # noqa: N803
            class R:
                ids = [42]
            return R()

    ids = render_frame(FakeTok(), "hi")
    want = [IM_START, 42, 42, IM_END, 42, IM_START, 42, 42, THINK_OPEN,
            THINK_CLOSE]
    if ids != want:
        ok = False
        print(f"[selftest] FAIL frame: {ids} != {want}")
    else:
        print("[selftest] ok frame markers are ids and thinking is closed")

    # 2. The prompt sets load and every kind has a formatter.
    for kind, module in KINDS.items():
        prompts = module.load_prompts()
        if len(prompts) != 3:
            ok = False
            print(f"[selftest] FAIL {kind}: {len(prompts)} prompts (want 3)")
        for p in prompts:
            for key in ("id", "kind", "body"):
                if key not in p:
                    ok = False
                    print(f"[selftest] FAIL {kind} {p.get('id')}: no {key}")
            if not extract_answer(kind, p, p["expected"]):
                ok = False
                print(f"[selftest] FAIL {kind} {p['id']}: the expected answer "
                      "does not survive its own extractor")
    if ok:
        print("[selftest] ok prompt sets: 3 prompts per gate")

    print("[selftest]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--kind", choices=sorted(KINDS))
    ap.add_argument("--out")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.model or not args.kind or not args.out:
        ap.error("--model, --kind and --out are required (or --selftest)")
    if cosmos_oracle.geometry_report(args.model) != 0:
        return 1
    capture(args.kind, args.model, args.out, args.max_new_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
