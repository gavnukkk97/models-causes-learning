"""Прогоняет практики и сообщает, какие упали и сколько шли.

python scripts/run_practices.py            — все практики
python scripts/run_practices.py b1 c4      — только указанные уроки
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv):
    practices = sorted(ROOT.glob("course/tracks/*/practice/practice_*.py"))
    if len(argv) > 1:
        practices = [p for p in practices if p.stem.replace("practice_", "") in argv[1:]]
    failed = []
    for p in practices:
        t0 = time.time()
        r = subprocess.run([sys.executable, str(p)], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env={**__import__("os").environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
        dt = time.time() - t0
        status = "ok " if r.returncode == 0 else "ERR"
        print(f"{status} {p.stem:<16} {dt:6.1f} с")
        if r.returncode != 0:
            failed.append(p.stem)
            print(r.stderr[-2000:])
    print("упало:", failed or "ничего")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
