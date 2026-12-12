#!/usr/bin/env python3
"""
run.py — execute the diagnostic scripts in this directory and log every run.

    python claude_tests/run.py                  # run everything
    python claude_tests/run.py ccc_window_sweep # run matching scripts
    python claude_tests/run.py --cheap           # only the fast ones
    python claude_tests/run.py --list

Each run writes claude_tests/logs/<script>.log containing a header (timestamp,
git commit, command, duration, exit status) followed by the combined stdout and
stderr. Logs are overwritten per script so the directory always reflects the
current code, and the previous log is kept as <script>.log.prev.

These are investigation scripts, not assertions. They print numbers for a human
to read; the permanent checks live in tests/ as pytest cases. When one of these
establishes something worth keeping, it should become a pytest case too.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LOGS = HERE / "logs"

# Scripts that finish in roughly a minute or less on CPU. The rest involve CCC
# sweeps or sympy lambdify and take minutes.
CHEAP = {
    "ccc_grid_breakdown",
    "ccc_periods_per_window",
    "lkif_structure_probe",
    "lkif_parameter_trends",
    "lkif_raw_flow_growth",
    "solver_grid_steps",
    "q_rank_and_column_saturation",
    "symbolic_lambdify_cost",
}

# Memory ceiling in KiB for a child run. This machine has ~7 GB total, and an
# unbounded JAX job here once took the editor down with it.
MEM_LIMIT_KIB = 4_000_000


def git_commit() -> str:
    """Returns the current short commit hash, or 'unknown'.

    Returns:
        commit: short hash plus a dirty marker when the tree has changes.
    """
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                           capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                               capture_output=True, text=True, timeout=10)
        if h.returncode != 0:
            return "unknown"
        return h.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def scripts(patterns, cheap_only: bool):
    """Selects which scripts to run.

    Args:
        patterns: substrings to match against stems; empty means all.
        cheap_only: restrict to the CHEAP set.

    Returns:
        paths: sorted list of script paths.
    """
    out = []
    for p in sorted(HERE.glob("*.py")):
        if p.name == "run.py":
            continue
        if cheap_only and p.stem not in CHEAP:
            continue
        if patterns and not any(pat in p.stem for pat in patterns):
            continue
        out.append(p)
    return out


def run_one(path: Path, timeout: int) -> int:
    """Runs one script and writes its log.

    Args:
        path: the script to run.
        timeout: seconds before the child is killed.

    Returns:
        code: the child's exit status, or -1 on timeout.
    """
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{path.stem}.log"
    if log.exists():
        shutil.copy2(log, log.with_suffix(".log.prev"))

    python = REPO / ".venv" / "bin" / "python"
    python = str(python) if python.exists() else sys.executable
    cmd = f"ulimit -v {MEM_LIMIT_KIB}; exec {python} {path}"

    started = datetime.now(timezone.utc)
    t0 = time.time()
    try:
        proc = subprocess.run(["bash", "-c", cmd], cwd=REPO, capture_output=True,
                              text=True, timeout=timeout)
        body, code = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        body = (e.stdout or "") + (e.stderr or "") + f"\n[timed out after {timeout}s]\n"
        code = -1
    elapsed = time.time() - t0

    header = (
        f"# {path.name}\n"
        f"# run       : {started.isoformat(timespec='seconds')}\n"
        f"# commit    : {git_commit()}\n"
        f"# command   : python {path.relative_to(REPO)}\n"
        f"# duration  : {elapsed:.1f}s\n"
        f"# exit      : {code}\n"
        f"{'-' * 72}\n"
    )
    log.write_text(header + body)
    status = "ok" if code == 0 else f"EXIT {code}"
    print(f"  {path.stem:<34} {elapsed:>7.1f}s  {status}  -> "
          f"{log.relative_to(REPO)}")
    return code


def main(argv=None) -> int:
    """Runs the selected scripts and reports a summary.

    Args:
        argv: argument list, or None for sys.argv.

    Returns:
        status: 0 if every script exited 0.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*", help="substrings matched against names")
    ap.add_argument("--cheap", action="store_true", help="only the fast scripts")
    ap.add_argument("--list", action="store_true", help="list and exit")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args(argv)

    chosen = scripts(args.patterns, args.cheap)
    if args.list:
        for p in chosen:
            print(f"{'cheap' if p.stem in CHEAP else 'slow ':<6} {p.stem}")
        return 0
    if not chosen:
        print("nothing matched")
        return 1

    print(f"running {len(chosen)} script(s), logging to "
          f"{LOGS.relative_to(REPO)}/")
    codes = [run_one(p, args.timeout) for p in chosen]
    bad = [p.stem for p, c in zip(chosen, codes) if c != 0]
    print(f"\n{len(chosen) - len(bad)}/{len(chosen)} ok" +
          (f"; failed: {', '.join(bad)}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
