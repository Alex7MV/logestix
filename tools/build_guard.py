#!/usr/bin/env python3
"""Run a build under a STALL watchdog, not just a wall-clock timeout.

Why this exists (measured 2026-12-08 on a Jetson Orin NX 16 GB): a build hung for
8 h 40 min with `cudafe++` at 99 % CPU on one translation unit. A plain
`timeout 600` would have killed it — but only after burning the whole window, and
without saying WHICH TU was stuck. `ninja` prints a progress line only when a step
FINISHES, so a build that is stuck and a build that is merely slow look identical
from the outside.

This wrapper watches the two things that distinguish them:

  * the build log's size, which grows on every finished step; and
  * the elapsed time of the oldest live compiler process, read from /proc.

A build that finishes steps keeps resetting the stall clock. A build whose oldest
compiler has been spinning past --tu-seconds is reported with that TU named, then
killed. Both numbers matter: slow-but-alive is normal on a 4-core board (a single
`cc1plus` on gemma_dense_convert.cpp takes ~50 s there), while 8 hours on one file
is not.

Exit codes: the build's own code, 124 when the stall watchdog fired, 125 when the
wall-clock limit fired.

Usage:
  tools/build_guard.py --preset jetson-orin-release --target foo [--target bar]
  tools/build_guard.py --stall-seconds 300 --tu-seconds 600 -- -j 4 test_x
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time

# Compilers that can spin on a single TU. `cc1plus` and `cudafe++` are the two
# that have actually done it in this tree (8h40m: cudafe++ on a .cu; the same
# failure shape would apply to a pathological .cpp).
COMPILER_RE = re.compile(r"(cc1plus|cudafe\+\+|nvcc|cicc|clang\+\+|/bin/c\+\+)")


def compiler_pids_and_tus():
    """[(elapsed_s, pid, tu)] for live compiler processes, oldest first."""
    out = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
            if not COMPILER_RE.search(cmd):
                continue
            # Age from the process directory's ctime: cheap and monotonic enough.
            age = time.time() - os.stat("/proc/%d" % pid).st_ctime
        except (OSError, IOError):
            continue
        # The TU under work: the first argument that is a source file, else the
        # last -o target. Naming it is the whole point.
        tu = ""
        for token in cmd.split():
            if token.endswith((".cu", ".cpp", ".cc", ".cxx")):
                tu = token
                break
        if not tu:
            m = re.search(r"-o\s+(\S+)", cmd)
            tu = m.group(1) if m else "?"
        out.append((age, pid, tu))
    out.sort(reverse=True)
    return out


def kill_tree(pids):
    for pid in pids:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.kill(pid, sig)
            except OSError:
                break
            time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--preset", help="cmake preset to build")
    ap.add_argument("--target", action="append", default=[],
                    help="target(s); repeatable. Omit to build all.")
    ap.add_argument("--log", default="/tmp/opencode/build_guard.log")
    ap.add_argument("--stall-seconds", type=int, default=240,
                    help="no finished step for this long -> suspicious")
    ap.add_argument("--tu-seconds", type=int, default=420,
                    help="one compiler on one TU for this long -> report and kill")
    ap.add_argument("--max-seconds", type=int, default=3600,
                    help="hard wall clock for the whole build")
    ap.add_argument("-j", "--jobs", default=str(max(2, os.cpu_count() or 2)))
    # No REMAINDER: it swallows the options that follow it, which silently sent a
    # --log to the default path once. Everything this wrapper needs is a flag.
    args = ap.parse_args()

    if args.preset:
        cmd = ["cmake", "--build", "--preset", args.preset, "-j", args.jobs]
    else:
        cmd = ["cmake", "--build", "."]
    for t in args.target:
        cmd += ["--target", t]

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    sys.stderr.write("[build_guard] %s\n" % " ".join(cmd))
    sys.stderr.write("[build_guard] log: %s  stall=%ss tu=%ss max=%ss\n"
                     % (args.log, args.stall_seconds, args.tu_seconds,
                        args.max_seconds))

    with open(args.log, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        start = time.monotonic()
        last_size = 0
        last_progress = start
        verdict = 0
        while proc.poll() is None:
            now = time.monotonic()
            size = os.path.getsize(args.log)
            if size != last_size:
                last_size = size
                last_progress = now
            live = compiler_pids_and_tus()
            oldest = live[0] if live else None
            if now - start > args.max_seconds:
                sys.stderr.write(
                    "[build_guard] WALL CLOCK %ds exceeded; killing. Oldest: %s\n"
                    % (args.max_seconds,
                       "%s for %ds" % (oldest[2], oldest[0]) if oldest else "none"))
                kill_tree([proc.pid] + [p for _, p, _ in live])
                verdict = 125
                break
            if oldest and oldest[0] > args.tu_seconds:
                sys.stderr.write(
                    "[build_guard] STALL: a compiler has been on ONE translation "
                    "unit for %ds (limit %ds):\n    %s\n"
                    "[build_guard] This is a compiler hang, not a slow build: kill "
                    "it, fix or exclude that TU, and record the reason in "
                    "docs/OPEN_TASKS.md. Killing now.\n"
                    % (oldest[0], args.tu_seconds, oldest[2]))
                kill_tree([proc.pid] + [p for _, p, _ in live])
                verdict = 124
                break
            if now - last_progress > args.stall_seconds and oldest is None:
                sys.stderr.write(
                    "[build_guard] no finished step for %ds and no live compiler: "
                    "the build is blocked, not compiling. Killing.\n"
                    % (now - last_progress))
                kill_tree([proc.pid])
                verdict = 124
                break
            time.sleep(2)
        if verdict == 0:
            verdict = proc.wait()

    sys.stderr.write("[build_guard] exit=%d wall=%.0fs\n"
                     % (verdict, time.monotonic() - start))
    if verdict != 0:
        with open(args.log, "rb") as log:
            log.seek(max(0, os.path.getsize(args.log) - 4000))
            sys.stderr.write(log.read().decode("utf-8", "replace"))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
