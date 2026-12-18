#!/usr/bin/env python3
"""Mellum2 tokenizer parity golden capture.

Writes `{text, ids}` lines from the CHECKPOINT'S OWN tokenizer, not from our
encoder: the golden is the reference, and the engine-side test asserts exact
equality against it (libs side: tests/test_mellum_moe_tokenizer_parity.cpp).

Why a committed golden and not a live comparison: the checkpoint store is not
present on every machine, and a test that needs the 5-shard tokenizer.json
SKIPs where it matters. The capture runs once, on a machine that has it.

The case list is chosen for what a composite pre-tokenizer gets WRONG:
digit boundaries (Digits runs before the byte-level regex), whitespace
backtracking, contractions, non-ASCII letters, and the fullwidth/Arabic digit
classes.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CASES = [
    # Digit isolation (the whole reason tokenizer_kind 14 exists).
    "1234",
    " 12",
    "12 34",
    "a 1234 b",
    "v1.2",
    "3.14159",
    "x=1,234.56",
    "--flag=12",
    "12345678",
    "1 2 3",
    # Whitespace: the original GPT-2 pattern has no CRLF alternative.
    "\n\n\n",
    "  \n\nx",
    "a\t\tb",
    "    indented",
    "trailing   ",
    "line1\r\nline2",
    # Contractions are case-SENSITIVE in the original GPT-2 pattern.
    "don't",
    "Don'T",
    "I'm we're they've he'll she'd",
    # Letters, marks and case.
    "café naïve",
    "Grüße",
    "PYTHON_CONSTANT",
    "CamelCaseIdentifier",
    "iPhone15Pro",
    # CJK / Cyrillic / emoji.
    "你好世界",
    "こんにちは",
    "\u041f\u0440\u0438\u0432\u0435\u0442\u0020\u043c\u0438\u0440",
    "🙂🙃",
    "a🙂b",
    # Code shapes (this is a coding model).
    "def f(x):\n    return x+1\n",
    "for (int i = 0; i < n; ++i) {}",
    '{"key": "value"}',
    "</tools>",
    "<|im_start|>user",
    "SELECT * FROM t WHERE id = 42;",
    "\t\"quoted\"\n",
    "self.assertEqual(a, b)",
    # Punctuation runs.
    "!!!???",
    "...",
    "(())",
    "a-b_c",
    # Mixed.
    "The capital of France is",
    "Temperature is 21.5 degrees.",
    "50% off!",
    "10:30am",
    "$1,000.00",
    # Unicode digits (Nd is not ASCII-only).
    "１２３",
    "٣٤",
    "Mixed ９ and 9 digits",
]

# Systematic coverage on top of the hand-picked list: every digit width against
# its neighbouring characters, every whitespace shape, and a sweep of real code
# and prose lines. Generated here so the golden stays reproducible from the
# script alone.
_GENERATED = []
for sep in ("", " ", ".", ",", ":", "/", "-", "_", "=", ")"):
    for digits in ("0", "7", "42", "1234", "98765"):
        _GENERATED.append("a%s%s" % (sep, digits))
        _GENERATED.append("%s%sb" % (digits, sep))
for ws in (" ", "  ", "\t", "\n", "\r\n", " \t ", "\n\n", "   \n   "):
    _GENERATED.append("x%sy" % ws)
    _GENERATED.append("%sx" % ws)
for word in ("Paris", "Mellum", "JetBrains", "tokenizer", "12B", "A2.5B"):
    _GENERATED.append("The %s model." % word)
    _GENERATED.append("%s, %s!" % (word, word))
for line in (
    "int main() { return 0; }",
    "if (a && b) { c(); }",
    "std::vector<int32_t> ids;",
    "func (r *Repo) Get(ctx context.Context) error {",
    "const x = await fetch(url);",
    "assert x == 1, f\"got {x}\"",
    "git commit -m \"feat: x\"",
    "SELECT id, name FROM users;",
    "https://example.com/path?q=1",
    "/usr/local/bin/lsxforge",
    "0x1F", "1e-9", "-3.14", "1_000_000",
    "\\n escape", "\\u00e9 escape",
    "1.5e10 + 2.5e-3", "i = 0; i < 10; i++",
    "width=1024&height=768", "a1b2c3d4",
    "0b1010", "007", "3.0.0",
    "1 + 1 = 2", "100%", "24/7",
):
    _GENERATED.append(line)

CASES = CASES + _GENERATED


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--out", required=True, help="golden .jsonl path")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok_path = os.path.join(args.model, "tokenizer.json")
    if not os.path.isfile(tok_path):
        raise SystemExit("tokenizer.json not found: %s" % tok_path)
    tok = Tokenizer.from_file(tok_path)

    lines = []
    for text in CASES:
        enc = tok.encode(text, add_special_tokens=False)
        lines.append(json.dumps({"text": text, "ids": list(enc.ids)},
                                ensure_ascii=False))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("# Mellum2 tokenizer parity, captured from the checkpoint's "
                 "tokenizer.json\n")
        fh.write("# (pre_tokenizer = Digits(individual_digits) + "
                 "ByteLevel(use_regex)). Regenerate with "
                 "tools/mellum_tokenizer_capture.py.\n")
        for line in lines:
            fh.write(line + "\n")
    print("wrote %d cases to %s" % (len(lines), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
