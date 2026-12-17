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




GPU_LABELS = {
    "convert", "load", "model", "kernels", "selfcheck", "fsi", "code",
    "det", "mcp", "dec", "perf", "inference",
}
# Labels that imply device work but are provably host-only. Keep this in step
# with test_ctest_labels_guard's C++ allowlist; the check below is the
# configured-tree half of the same contract.
HOST_ONLY_GPU_LABEL = {
    "test_arrow_tree_integrity": "host-only Arrow/vault integrity scan",
}
GPU_LOCK_ENV = "LSX_GPU_TEST_LOCK=1"


def _props(test):
    return {p.get("name"): p.get("value")
            for p in test.get("properties", []) if p.get("name")}


def _list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def audit_gpu_lock_contract(ctest_info: dict):
    """Verify the CONFIGURED test graph, not CMake source spellings.

    A hand-written parser cannot see a test registered through a group property
    call or a foreach list. CTest's own JSON can. Every GPU-labelled test must
    hold RESOURCE_LOCK gpu, and every holder must request the cross-process
    file lock the harness installs (LSX_GPU_TEST_LOCK=1).
    """
    violations = []
    gpu_locked = 0
    for test in ctest_info.get("tests", []):
        name = test.get("name", "<unnamed>")
        props = _props(test)
        labels = set(_list(props.get("LABELS")))
        locks = set(_list(props.get("RESOURCE_LOCK")))
        env = _list(props.get("ENVIRONMENT"))
        if "gpu" in locks:
            gpu_locked += 1
            if GPU_LOCK_ENV not in env:
                violations.append(
                    f"{name}: RESOURCE_LOCK gpu but {GPU_LOCK_ENV} is not in "
                    f"its environment")
        implied = labels & GPU_LABELS
        if implied and "gpu" not in locks and name not in HOST_ONLY_GPU_LABEL:
            violations.append(
                f"{name}: label(s) {sorted(implied)} imply GPU work but the "
                f"configured test has no RESOURCE_LOCK gpu")
    return gpu_locked, violations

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

        # Configured-tree GPU lock contract. This is deliberately synthetic:
        # the C++ CMake parser used to miss a GPU label set through a group
        # property call, while the configured JSON sees the property directly.
        def props(**kw):
            return [{"name": k, "value": v} for k, v in kw.items()]

        gpu_ok = {
            "name": "locked",
            "properties": props(LABELS=["inference"],
                                RESOURCE_LOCK=["gpu"],
                                ENVIRONMENT=[GPU_LOCK_ENV]),
        }
        host_ok = {"name": "host", "properties": props(LABELS=["fast"])}
        info2 = {"tests": [gpu_ok, host_ok]}
        seen, violations = audit_gpu_lock_contract(info2)
        assert (seen, violations) == (1, []), (seen, violations)

        missing_lock = {
            "name": "missing_lock",
            "properties": props(LABELS=["inference"]),
        }
        seen, violations = audit_gpu_lock_contract(
            {"tests": [gpu_ok, missing_lock]})
        assert seen == 1
        assert any("RESOURCE_LOCK" in v for v in violations), violations

        # Mutation: remove the cross-process environment from an otherwise
        # locked test. The verdict must change.
        no_env = {
            "name": "locked",
            "properties": props(LABELS=["inference"],
                                RESOURCE_LOCK=["gpu"]),
        }
        seen, violations = audit_gpu_lock_contract({"tests": [no_env]})
        assert seen == 1
        assert any(GPU_LOCK_ENV in v for v in violations), violations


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
    gpu_locked, lock_violations = audit_gpu_lock_contract(info)
    if checked < 500:
        print(f"ctest build rules: only {checked} build-tree commands found; "
              "the audit is not seeing the real test graph", file=sys.stderr)
        return 1
    if gpu_locked < 300:
        print(f"ctest build rules: only {gpu_locked} GPU-locked tests found; "
              "the configured-tree lock audit is not seeing the real graph",
              file=sys.stderr)
        return 1
    for name, path in missing:
        print(f"MISSING {name}: {path}", file=sys.stderr)
    for violation in lock_violations:
        print(f"GPU_LOCK {violation}", file=sys.stderr)
    print(f"ctest build rules: {checked} build-tree commands, "
          f"{len(missing)} missing; {gpu_locked} GPU-locked tests, "
          f"{len(lock_violations)} lock-contract violations")
    return 1 if missing or lock_violations else 0


if __name__ == "__main__":
    sys.exit(main())
