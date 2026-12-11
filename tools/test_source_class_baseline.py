#!/usr/bin/env python3
"""Non-vacuity checks for the source_class declaration baseline.

The baseline is an exact set, not a ceiling: a NEW undeclared row fails, a row
that gains its declaration makes the old entry stale, and an unknown model_type
in the file fails too. A missing baseline is an empty baseline.
"""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import gen_model_manifest as g


def row(name, declared):
    return SimpleNamespace(
        model_type=name,
        source_class_type="declared_type" if declared else None,
        source_class_arch="DeclaredArch" if declared else None,
    )


def baseline(root: Path, entries):
    tools = root / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    (tools / g.SOURCE_CLASS_BASELINE_FILE).write_text(
        json.dumps({"entries": entries}))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="lsx_source_class_baseline_") as td:
        root = Path(td)
        manifests = [row("a", False), row("b", True)]
        baseline(root, [{"model_type": "a", "reason": "source slice",
                         "owner": "test"}])
        assert g.check_source_class_declarations(manifests, root) == 0

        # Downgrade a second row: the new undeclared row must be visible.
        assert g.check_source_class_declarations(
            manifests + [row("c", False)], root) == 1

        # Fix the declared row: the old baseline entry is now stale and must go.
        assert g.check_source_class_declarations(
            [row("a", True), row("b", True)], root) == 1

        # A typo in the baseline must not silently cover a real row.
        baseline(root, [{"model_type": "a", "reason": "source slice"},
                        {"model_type": "ghost", "reason": "typo"}])
        assert g.check_source_class_declarations(manifests, root) == 1

        # Missing baseline is the empty set: declarations pass, debt does not.
        (root / "tools" / g.SOURCE_CLASS_BASELINE_FILE).unlink()
        assert g.check_source_class_declarations(
            [row("b", True)], root) == 0
        assert g.check_source_class_declarations(
            [row("a", False)], root) == 1

        # Malformed entries are a declaration error, not a silent pass.
        baseline(root, [{"model_type": "a"}])
        assert g.check_source_class_declarations(manifests, root) == 2

    print("source_class baseline checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())