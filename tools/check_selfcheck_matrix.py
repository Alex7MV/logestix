#!/usr/bin/env python3
"""Check docs/SELFCHECK_MATRIX.md's hand-written annotations against the registry.

The matrix marks some SelfCheck rows `framed`, because a family whose chat
template is applied answers a different probe than one fed the raw BPE sentence.
That annotation decides how a reader interprets a recorded `logits_hash`, and it
is TYPED BY HAND -- so it can disagree with the manifest, which is machine-checked
everywhere else.

This tool reports the disagreement and changes nothing. It does not rewrite the
matrix: the truthful fix is to re-measure which probe produced each hash, and that
is a measurement, not an edit.

    rows annotated 'framed' whose manifest says selfcheck_frame_prompt == false
        -> a contradiction, exit 1
    rows with selfcheck_frame_prompt == true and no annotation
        -> unknown provenance, reported, exit 0

Run by hand, deliberately not in ctest (same rule as tools/check_open_tasks.py: a
docs guard does not belong in the fast sweep).

    python3 tools/check_selfcheck_matrix.py --root .
    python3 tools/check_selfcheck_matrix.py --selftest
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

# `| **model-type** | PASS ... |` — the first cell of a matrix row. Bold markers
# are optional because older rows are not bold.
ROW = re.compile(r"^\|\s*\*{0,2}([a-z0-9][a-z0-9.\-]+)\*{0,2}\s*\|")
# A row that makes a SelfCheck claim at all; the matrix has other tables.
PASS = re.compile(r"\bPASS\b")


def load_manifests(root: Path) -> dict[str, bool]:
    """model_type -> selfcheck_frame_prompt, from the registry."""
    out = {}
    for path in sorted((root / "models").glob("*/*.json")):
        if path.name.startswith("."):
            continue
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        mt = doc.get("model_type")
        if mt:
            out[mt] = bool(doc.get("selfcheck_frame_prompt", False))
    return out


def matrix_rows(root: Path):
    """(model_type, annotated_framed) for every PASS row of the matrix."""
    path = root / "docs" / "SELFCHECK_MATRIX.md"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        if not line.startswith("|"):
            continue
        m = ROW.match(line)
        if not m or not PASS.search(line):
            continue
        rows.append((m.group(1), "framed" in line))
    return rows


def compare(frame_prompt: dict[str, bool], rows) -> tuple[list, list]:
    """(contradictions, unannotated).

    A contradiction is an annotation the registry denies. An unannotated row is
    a row whose provenance nobody wrote down -- weaker than a contradiction and
    not the same thing, so it does not fail.
    """
    contradictions, unannotated = [], []
    for mt, annotated in rows:
        declared = frame_prompt.get(mt)
        if declared is None:
            continue
        if annotated and not declared:
            contradictions.append(mt)
        elif declared and not annotated:
            unannotated.append(mt)
    return contradictions, unannotated


def report(frame_prompt, rows) -> int:
    contradictions, unannotated = compare(frame_prompt, rows)
    print(f"matrix rows read: {len(rows)}")
    if contradictions:
        print(f"\nrows annotated 'framed' whose manifest says false "
              f"({len(contradictions)}):", file=sys.stderr)
        for mt in contradictions:
            print(f"  {mt}", file=sys.stderr)
    if unannotated:
        print(f"\nrows with selfcheck_frame_prompt=true and no annotation "
              f"({len(unannotated)}):")
        for mt in unannotated:
            print(f"  {mt}")
    if contradictions:
        print("\nthe annotation is hand-written; the manifest is checked. Neither "
              "is corrected here -- re-measure which probe produced the hash.",
              file=sys.stderr)
        return 1
    print("\nno annotation contradicts the registry")
    return 0


def selftest() -> int:
    """Both directions, on a synthetic tree.

    A checker that only ever sees an agreeing tree has not been shown to catch
    anything; the contradiction case is the one that has to fire.
    """
    ok = total = 0
    cases = [
        ("contradiction_reported",
         {"m": False}, [("m", True)], 1),
        ("agreement_silent",
         {"m": True}, [("m", True)], 0),
        ("unannotated_is_not_a_failure",
         {"m": True}, [("m", False)], 0),
        ("unknown_model_ignored",
         {}, [("m", True)], 0),
        ("unframed_and_unannotated",
         {"m": False}, [("m", False)], 0),
    ]
    for name, frame_prompt, rows, want in cases:
        got = len(compare(frame_prompt, rows)[0])
        total += 1
        if got == want:
            ok += 1
        else:
            print(f"error: selftest {name}: expected {want} contradictions, "
                  f"got {got}", file=sys.stderr)
    # And the parser itself, on a matrix written to a temporary tree.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "docs").mkdir()
        (root / "models" / "org").mkdir(parents=True)
        (root / "docs" / "SELFCHECK_MATRIX.md").write_text(
            "| model | selfcheck |\n|---|---|\n"
            "| **framed-model** | PASS (x3, `aa`, framed) |\n"
            "| plain-model | PASS (x3, `bb`) |\n",
            encoding="utf-8")
        for mt, framed in (("framed-model", True), ("plain-model", False)):
            (root / "models" / "org" / f"{mt}.json").write_text(
                json.dumps({"model_type": mt, "selfcheck_frame_prompt": framed}))
        rows = matrix_rows(root)
        total += 1
        if rows == [("framed-model", True), ("plain-model", False)]:
            ok += 1
        else:
            print(f"error: selftest parser: got {rows}", file=sys.stderr)
        total += 1
        if load_manifests(root) == {"framed-model": True, "plain-model": False}:
            ok += 1
        else:
            print("error: selftest manifest load", file=sys.stderr)
    print(f"{ok}/{total} matrix-check behaviours proven")
    return 0 if ok == total else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    root = Path(args.root).resolve()
    return report(load_manifests(root), matrix_rows(root))


if __name__ == "__main__":
    sys.exit(main())
