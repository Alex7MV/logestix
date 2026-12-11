#!/usr/bin/env python3
"""Prove that every ctest command naming a build-tree executable has one.

A manifest may emit an add_test without a matching add_executable. CTest then
advertises the test and reports "Not Run" only after the operator asked for it,
which reads like coverage. This guard is the cheap half of the fix: it audits
the configured test graph and fails before a sweep starts.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def audit_build_commands(ctest_info: dict, build_dir: Path):
    """Return (checked, missing) for build-tree executable commands.

    A ctest command may be a Python interpreter, a shell or a source-tree
    script; none of those is a build artifact. Only an absolute first argument
    inside `build_dir` is a build output and must exist after `cmake --build`.
    """
    root = Path(os.path.abspath(os.fspath(build_dir)))
    checked = 0
    missing = []
    for test in ctest_info.get("tests", []):
        command = test.get("command") or []
        if not command or not isinstance(command[0], str) or not command[0]:
            continue
        exe = Path(command[0])
        if not exe.is_absolute():
            continue
        exe = Path(os.path.abspath(os.fspath(exe)))
        try:
            inside = os.path.commonpath([os.fspath(exe), os.fspath(root)]) == \
                     os.fspath(root)
        except ValueError:
            inside = False       # different Windows drives
        if not inside:
            continue
        checked += 1
        if not exe.is_file():
            missing.append((str(test.get("name", "<unnamed>")),
                            os.fspath(exe)))
    return checked, missing


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="lsx_ctest_build_rules_") as td:
        root = Path(td)
        present = root / "present_test"
        present.write_text("binary")
        info = {
            "tests": [
                {"name": "present", "command": [str(present)]},
                {"name": "missing", "command": [str(root / "absent_test")]},
                {"name": "outside", "command": ["/bin/sh", "script.sh"]},
                {"name": "relative", "command": ["python3", "tool.py"]},
                {"name": "no-command"},
            ]
        }
        checked, missing = audit_build_commands(info, root)
        assert checked == 2, checked
        assert [name for name, _ in missing] == ["missing"], missing

        # Mutation: remove the one file the first audit considered present.
        # The guard must notice the changed verdict, not just count commands.
        present.unlink()
        checked, missing = audit_build_commands(info, root)
        assert checked == 2, checked
        assert {name for name, _ in missing} == {"present", "missing"}, missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--ctest", default="ctest")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    self_test()
    if args.self_test_only:
        return 0

    cp = subprocess.run(
        [args.ctest, "--test-dir", args.build_dir, "--show-only=json-v1"],
        check=True, text=True, capture_output=True)
    info = json.loads(cp.stdout)
    checked, missing = audit_build_commands(info, Path(args.build_dir))
    if checked < 500:
        print(f"ctest build rules: only {checked} build-tree commands found; "
              "the audit is not seeing the real test graph", file=sys.stderr)
        return 1
    for name, path in missing:
        print(f"MISSING {name}: {path}", file=sys.stderr)
    print(f"ctest build rules: {checked} build-tree commands, "
          f"{len(missing)} missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
