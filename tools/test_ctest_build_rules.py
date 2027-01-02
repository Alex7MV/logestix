#!/usr/bin/env python3
"""Prove every advertised build-tree test command has a build rule.

A manifest may emit an add_test without a matching add_executable. CTest then
advertises the test and reports "Not Run" only after the operator asked for it,
which reads like coverage. This guard audits the configured test graph and the
build target graph, so it catches that defect without requiring a full build:
an unbuilt target is valid, a command with no rule that could produce it is not.

CTest's JSON is still used for the configured GPU-lock properties, but not for
commands: CTest omits `command` when the executable has not been built.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


# CTest's JSON omits `command` for an executable that has not been built, so a
# fast-only tree looks like a broken parse. Read the configured test graph with
# CMake itself instead. The script shadows the three commands CTestTestfile.cmake
# uses and writes length-prefixed records, so spaces, quotes and semicolons in a
# path survive without a hand-written CMake-language parser.
CTESTFILE_DUMP_CMAKE = r"""
cmake_policy(SET CMP0054 NEW)
set(_out "${OUT}")
file(WRITE "${_out}" "")

function(_lsx_record name command)
    string(LENGTH "${name}" _name_len)
    string(LENGTH "${command}" _command_len)
    file(APPEND "${_out}"
        "${_name_len}:${name}${_command_len}:${command}\n")
endfunction()

function(add_test)
    set(_args "${ARGN}")
    list(LENGTH _args _len)
    if(_len EQUAL 0)
        return()
    endif()
    list(GET _args 0 _first)
    set(_named FALSE)
    if(_len GREATER 2)
        list(GET _args 1 _maybe_name)
        list(GET _args 2 _maybe_command)
        if(_first STREQUAL "NAME" AND _maybe_command STREQUAL "COMMAND"
           AND NOT IS_ABSOLUTE "${_maybe_name}")
            set(_named TRUE)
        endif()
    endif()
    if(_named)
        set(_name "")
        set(_command "")
        if(_len GREATER 1)
            list(GET _args 1 _name)
        endif()
        set(_i 2)
        while(_i LESS _len)
            list(GET _args ${_i} _arg)
            if(_arg STREQUAL "COMMAND")
                math(EXPR _i "${_i} + 1")
                if(_i LESS _len)
                    list(GET _args ${_i} _command)
                endif()
                break()
            endif()
            math(EXPR _i "${_i} + 1")
        endwhile()
        if(_name)
            _lsx_record("${_name}" "${_command}")
        endif()
    else()
        if(_len GREATER 1)
            list(GET _args 1 _command)
        else()
            set(_command "")
        endif()
        _lsx_record("${_first}" "${_command}")
    endif()
endfunction()

function(set_tests_properties)
endfunction()

function(subdirs)
    foreach(_dir IN LISTS ARGN)
        if(IS_ABSOLUTE "${_dir}")
            set(_file "${_dir}/CTestTestfile.cmake")
        else()
            set(_file "${CMAKE_CURRENT_LIST_DIR}/${_dir}/CTestTestfile.cmake")
        endif()
        if(EXISTS "${_file}")
            include("${_file}")
        endif()
    endforeach()
endfunction()

include("${ROOT}/CTestTestfile.cmake")
"""


def _path_key(path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _parse_length_records(data: bytes):
    records = []
    i = 0
    while i < len(data):
        colon = data.find(b":", i)
        if colon < 0:
            raise ValueError("truncated CTestTestfile record")
        name_len = int(data[i:colon])
        i = colon + 1
        name = data[i:i + name_len]
        if len(name) != name_len:
            raise ValueError("truncated CTestTestfile name")
        i += name_len
        colon = data.find(b":", i)
        if colon < 0:
            raise ValueError("truncated CTestTestfile record")
        command_len = int(data[i:colon])
        i = colon + 1
        command = data[i:i + command_len]
        if len(command) != command_len or i + command_len >= len(data) \
                or data[i + command_len:i + command_len + 1] != b"\n":
            raise ValueError("truncated CTestTestfile command")
        i += command_len + 1
        records.append((name.decode(), command.decode()))
    return records


def parse_ctest_testfile(build_dir, cmake):
    """Return (test name, first command argument) for the configured graph."""
    build_dir = Path(build_dir)
    with tempfile.TemporaryDirectory(prefix="lsx_ctestfile_") as td:
        td = Path(td)
        script = td / "dump.cmake"
        out = td / "commands.txt"
        script.write_text(CTESTFILE_DUMP_CMAKE)
        subprocess.run(
            [os.fspath(cmake), f"-DROOT={build_dir}", f"-DOUT={out}",
             "-P", os.fspath(script)],
            check=True, text=True, capture_output=True)
        return _parse_length_records(out.read_bytes())


def _read_cmake_cache(build_dir: Path):
    cache = {}
    path = build_dir / "CMakeCache.txt"
    if not path.is_file():
        return cache
    for line in path.read_text(errors="replace").splitlines():
        if not line or line.startswith(("//", "#")) or "=" not in line:
            continue
        key_type, value = line.split("=", 1)
        key, sep, _type = key_type.partition(":")
        if sep:
            cache[key] = value
    return cache


def _target_directory_outputs(build_dir: Path, cache):
    """Generator-independent fallback: CMakeFiles/TargetDirectories.txt.

    It names every configured target directory even when nothing has been
    built. This covers Makefile and Visual Studio generators; Ninja's exact
    output list is added separately by `_ninja_outputs`.
    """
    outputs = set()
    listing = build_dir / "CMakeFiles" / "TargetDirectories.txt"
    if not listing.is_file():
        return outputs
    configs = [c for c in cache.get("CMAKE_CONFIGURATION_TYPES", "").split(";")
               if c]
    runtime_dirs = []
    if os.name == "nt":
        # The top-level CMakeLists puts every Windows executable in bin/.
        runtime_dirs.append(build_dir / "bin")
    cache_runtime = cache.get("CMAKE_RUNTIME_OUTPUT_DIRECTORY")
    if cache_runtime:
        runtime_dir = Path(cache_runtime)
        if not runtime_dir.is_absolute():
            runtime_dir = build_dir / runtime_dir
        runtime_dirs.append(runtime_dir)
    output_dirs = list(runtime_dirs)
    for runtime_dir in runtime_dirs:
        output_dirs.extend(runtime_dir / c for c in configs)
    for line in listing.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        target_dir = Path(line.strip())
        if not target_dir.is_absolute():
            target_dir = build_dir / target_dir
        if not target_dir.name.endswith(".dir"):
            continue
        name = target_dir.name[:-4]
        binary_dir = target_dir.parent.parent
        directories = [binary_dir] + [binary_dir / c for c in configs]
        directories += output_dirs
        for directory in directories:
            outputs.add(_path_key(directory / name))
            outputs.add(_path_key(directory / (name + ".exe")))
    return outputs


def _ninja_unescape(value: str) -> str:
    value = value.replace("$$", "\0")
    value = value.replace("$ ", " ").replace("$:", ":")
    return value.replace("\0", "$")


def _ninja_target_path(line: str):
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
        elif ch == "$":
            escaped = True
        elif ch == ":":
            return line[:i]
    return None


def _ninja_outputs(build_dir: Path, cache):
    outputs = set()
    if not cache.get("CMAKE_GENERATOR", "").startswith("Ninja"):
        return outputs
    ninja = cache.get("CMAKE_MAKE_PROGRAM") or shutil.which("ninja")
    if not ninja or not Path(ninja).is_file():
        return outputs
    try:
        cp = subprocess.run(
            [ninja, "-C", os.fspath(build_dir), "-t", "targets", "all"],
            check=True, text=True, capture_output=True, errors="replace")
    except (OSError, subprocess.CalledProcessError):
        return outputs
    for line in cp.stdout.splitlines():
        if not line or line.startswith("ninja:"):
            continue
        target = _ninja_target_path(line)
        if target is None:
            continue
        path = Path(_ninja_unescape(target))
        if not path.is_absolute():
            path = build_dir / path
        outputs.add(_path_key(path))
    return outputs


def load_build_outputs(build_dir):
    """Return paths the configured build system can produce.

    The set is independent of what has actually been built, which is what lets
    the audit distinguish an unbuilt target from an `add_test` with no rule.
    """
    build_dir = Path(build_dir)
    cache = _read_cmake_cache(build_dir)
    outputs = _target_directory_outputs(build_dir, cache)
    outputs |= _ninja_outputs(build_dir, cache)
    return outputs


def audit_build_commands(commands, build_dir, build_outputs):
    """Return (checked, missing, unbuilt) for build-tree test commands.

    A command is checked only when its first argument is an absolute path
    inside `build_dir`. A missing executable is a defect only when the build
    graph has no rule that could produce it; a target that simply has not been
    built in this tree is counted as `unbuilt`, not failed.
    """
    root = Path(os.path.abspath(os.fspath(build_dir)))
    root_key = _path_key(root)
    checked = 0
    unbuilt = 0
    missing = []
    for name, command in commands:
        if not isinstance(command, str) or not command:
            continue
        exe = Path(command)
        if not exe.is_absolute():
            continue
        exe = Path(os.path.abspath(os.fspath(exe)))
        try:
            inside = os.path.commonpath(
                [_path_key(exe), root_key]) == root_key
        except ValueError:
            inside = False       # different Windows drives
        if not inside:
            continue
        checked += 1
        if exe.is_file():
            continue
        if _path_key(exe) in build_outputs:
            unbuilt += 1
            continue
        missing.append((str(name), os.fspath(exe)))
    return checked, missing, unbuilt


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


def self_test(cmake: str) -> None:
    with tempfile.TemporaryDirectory(prefix="lsx_ctest_build_rules_") as td:
        root = Path(td)

        # CTest's JSON omits `command` when the executable has not been built,
        # so the guard must read the configured CTestTestfile graph itself.
        (root / "sub").mkdir()
        (root / "CTestTestfile.cmake").write_text(
            'add_test(alpha "/build/alpha")\n'
            'add_test(NAME beta COMMAND "/build/with space/beta" arg)\n'
            'add_test(gamma "/build/with\\;semi/gamma")\n'
            'add_test(unicode "/build/café/unicode")\n'
            'add_test(NAME "/build/name-test" COMMAND)\n'
            'subdirs("sub")\n')
        (root / "sub" / "CTestTestfile.cmake").write_text(
            'add_test(delta "/build/delta")\n')
        parsed = dict(parse_ctest_testfile(root, cmake))
        assert parsed == {
            "alpha": "/build/alpha",
            "beta": "/build/with space/beta",
            "gamma": "/build/with;semi/gamma",
            "delta": "/build/delta",
            "NAME": "/build/name-test",
            "unicode": "/build/café/unicode",
        }, parsed

        # An unbuilt target with a build rule is not a missing executable; a
        # command with neither a file nor a rule is.
        build = root / "build"
        (build / "tests").mkdir(parents=True)
        present = build / "tests" / "present_test"
        present.write_text("binary")
        unbuilt = build / "tests" / "unbuilt_test"
        commands = [
            ("present", str(present)),
            ("unbuilt", str(unbuilt)),
            ("missing", str(build / "tests" / "absent_test")),
            ("windows-unbuilt",
             str(build / "bin" / "Debug" / "unbuilt_test.exe")),
            ("outside", "/bin/sh"),
            ("relative", "python3"),
            ("no-command", ""),
        ]
        outputs = {_path_key(present), _path_key(unbuilt),
                   _path_key(build / "bin" / "Debug" / "unbuilt_test.exe")}
        checked, missing, unbuilt_count = audit_build_commands(
            commands, build, outputs)
        assert checked == 4, checked
        assert [name for name, _ in missing] == ["missing"], missing
        assert unbuilt_count == 2, unbuilt_count

        # Mutation: remove both the file and its build rule. The verdict must
        # change, not just the count.
        present.unlink()
        outputs.remove(_path_key(present))
        checked, missing, unbuilt_count = audit_build_commands(
            commands, build, outputs)
        assert checked == 4, checked
        assert {name for name, _ in missing} == {"present", "missing"}, missing

        # TargetDirectories fallback: a configured target is a build rule even
        # when no executable has been produced yet.
        fallback = root / "fallback"
        target_dir = fallback / "tests" / "CMakeFiles" / "test_unbuilt.dir"
        target_dir.mkdir(parents=True)
        (fallback / "CMakeFiles").mkdir()
        (fallback / "CMakeFiles" / "TargetDirectories.txt").write_text(
            f"{target_dir}\n")
        (fallback / "CMakeCache.txt").write_text(
            "CMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022\n"
            "CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\n"
            "CMAKE_RUNTIME_OUTPUT_DIRECTORY:PATH=bin\n")
        outputs = load_build_outputs(fallback)
        assert _path_key(fallback / "tests" / "test_unbuilt") in outputs
        assert _path_key(fallback / "bin" / "Debug" / "test_unbuilt") in outputs
        assert _path_key(
            fallback / "bin" / "Debug" / "test_unbuilt.exe") in outputs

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
    ap.add_argument("--cmake", default="cmake")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    self_test(args.cmake)
    if args.self_test_only:
        return 0

    cp = subprocess.run(
        [args.ctest, "--test-dir", args.build_dir, "--show-only=json-v1"],
        check=True, text=True, capture_output=True)
    info = json.loads(cp.stdout)
    try:
        commands = parse_ctest_testfile(Path(args.build_dir), args.cmake)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"ctest build rules: cannot read the configured test graph: "
              f"{exc}", file=sys.stderr)
        return 1
    build_outputs = load_build_outputs(Path(args.build_dir))
    if not build_outputs:
        print("ctest build rules: the configured build target graph is empty; "
              "the audit is not seeing the real build", file=sys.stderr)
        return 1
    checked, missing, unbuilt = audit_build_commands(
        commands, Path(args.build_dir), build_outputs)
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
        print(f"MISSING {name}: {path} (no build rule)", file=sys.stderr)
    for violation in lock_violations:
        print(f"GPU_LOCK {violation}", file=sys.stderr)
    print(f"ctest build rules: {checked} build-tree commands, "
          f"{len(missing)} without a build rule, {unbuilt} not built; "
          f"{gpu_locked} GPU-locked tests, "
          f"{len(lock_violations)} lock-contract violations")
    return 1 if missing or lock_violations else 0


if __name__ == "__main__":
    sys.exit(main())
