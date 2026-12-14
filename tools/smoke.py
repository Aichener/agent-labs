#!/usr/bin/env python3
"""One-command smoke check for agent-labs.

Runs both projects' CLI demo, unit tests, and eval, then prints an
expected-vs-actual summary. No third-party dependencies required.

Usage:
    python -m tools.smoke
    python tools/smoke.py

Exit code: 0 if everything passed, 1 otherwise.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

STEPS = [
    # (label, cwd, args, expect)
    ("contract-agent CLI", "contract-agent", ["-m", "agent.cli", "--doc", "doc_a"], "exit 0"),
    ("contract-agent tests", "contract-agent", ["-m", "unittest", "discover", "-s", "tests", "-q"], "OK"),
    ("contract-agent eval", "contract-agent", ["eval/run_eval.py"], "exit 0"),
    ("doc-classify CLI", "doc-classify-agent", ["-m", "agent.cli", "--doc", "d7"], "exit 0"),
    ("doc-classify tests", "doc-classify-agent", ["-m", "unittest", "discover", "-s", "tests", "-q"], "OK"),
    ("doc-classify eval", "doc-classify-agent", ["eval/run_eval.py"], "exit 0"),
]


def run_step(label: str, cwd: str, args: list[str], expect: str) -> tuple[str, bool, str]:
    workdir = ROOT / cwd
    if not workdir.is_dir():
        return label, False, f"missing directory: {cwd}"
    try:
        proc = subprocess.run(
            [PY, *args],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return label, False, "timeout after 180s"

    out = (proc.stdout or "") + (proc.stderr or "")
    ok = proc.returncode == 0
    if expect == "OK":
        ok = ok and ("OK" in out)
    detail = "exit 0" if proc.returncode == 0 else f"exit {proc.returncode}"
    if not ok:
        tail = out.strip().splitlines()[-3:]
        detail += " | " + " / ".join(tail)[:300]
    return label, ok, detail


def main() -> int:
    print("agent-labs smoke check")
    print(f"python: {sys.version.split()[0]}  |  root: {ROOT}")
    if sys.version_info < (3, 10):
        print("[FAIL] Python 3.10+ is required")
        return 1
    print("-" * 68)

    results = [run_step(*s) for s in STEPS]
    for label, ok, detail in results:
        mark = "[ OK ]" if ok else "[FAIL]"
        print(f"{mark} {label:<24} {detail}")

    passed = sum(1 for _, ok, _ in results if ok)
    print("-" * 68)
    print(f"passed: {passed}/{len(results)}")
    print("expected: contract 60 tests OK, classify 60 tests OK;")
    print("          fusion 100% vs best single 88%, severe miss 0%")
    if passed != len(results):
        print("RESULT: FAILED")
        return 1
    print("RESULT: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
