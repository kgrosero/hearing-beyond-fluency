"""Stall watchdog for long vLLM jobs (TP=2 NCCL hangs are silent: the process lives, nothing is written).

    python -m hbf.common.watchdog --stall 1800 --watch <file-or-glob> [--watch ...] -- <command ...>

Runs the command in its own process group. Every 60 s it looks at the size + mtime of every watched path (globs are
re-expanded, so files created later count); when none changed for `--stall` seconds it kills the group and exits
with 75 (the job is then resubmitted / requeued by hand). With --max-seconds it also kills the group once that much wall
time has passed and exits with 124 (time box). Otherwise it exits with the command's status.
"""
from __future__ import annotations

import argparse
import glob
import os
import signal
import subprocess
import sys
import time


def snapshot(pats: list[str]) -> tuple:
    out = []
    for p in pats:
        for f in sorted(glob.glob(p)):
            try:
                st = os.stat(f)
                out.append((f, st.st_size, st.st_mtime))
            except OSError:
                pass
    return tuple(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: python -m hbf.common.watchdog --stall S --watch P [...] -- cmd ...")
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stall", type=int, default=1800)
    ap.add_argument("--watch", action="append", default=[])
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--max-seconds", type=int, default=0)
    args = ap.parse_args(argv[:i])
    cmd = argv[i + 1:]
    proc = subprocess.Popen(cmd, start_new_session=True)
    last, t_change = snapshot(args.watch), time.time()
    t_start = t_change
    while True:
        try:
            return proc.wait(timeout=args.poll)
        except subprocess.TimeoutExpired:
            pass
        cur = snapshot(args.watch)
        if cur != last:
            last, t_change = cur, time.time()
        elif time.time() - t_change > args.stall:
            print(f"[watchdog] no change in {args.watch} for {args.stall}s: killing {cmd[:4]}...", flush=True)
            kill(proc)
            return 75
        if args.max_seconds and time.time() - t_start > args.max_seconds:
            print(f"[watchdog] time box of {args.max_seconds}s reached: killing {cmd[:4]}...", flush=True)
            kill(proc)
            return 124


def kill(proc):
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main())
