"""Run the whole chain: download -> check -> tables -> labels -> models -> metrics and figures.

    python analysis/run_all.py                    (downloads from the server into data/remote, then analyses it)
    python analysis/run_all.py --no-fetch         (analyse what is already in data/remote)
    python analysis/run_all.py --data data/sim    (another data folder; never downloads into it)
    python analysis/run_all.py --no-llm           (no language-model steps: no labels, no zero-shot baseline)

Each step is the script of the same name and can be run on its own. A step that fails stops the chain,
except the download (the analysis then uses the last downloaded copy) and the completeness check
(it only reports). Language-model steps are cached: a rerun only pays for new text.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def run(args, must=True):
    t = time.time()
    print(f"\n== {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=HERE)
    print(f"   ({time.time() - t:.0f} s, exit {r.returncode})", flush=True)
    if r.returncode and must:
        raise SystemExit(f"stopped: {args[0]} failed")
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--all", action="store_true", help="include test sessions (no participant ID)")
    a = ap.parse_args()
    remote = HERE / "data" / "remote"
    data = Path(a.data) if a.data else remote
    d = ["--data", str(data)]
    if not a.no_fetch and data.resolve() == remote.resolve():
        run(["fetch_data.py"], must=False)
    if not (data / "sessions").exists():
        print(f"No sessions in {data} yet.")
        return 0
    extra = ["--all"] if a.all else []
    run(["check_data.py", *d, *extra], must=False)
    run(["build_tables.py", *d, *extra])
    if not a.no_llm:
        run(["analysis/label_turns.py", *d])
    run(["analysis/eval_models.py", *d] + (["--no-llm"] if a.no_llm else []))
    run(["analysis/analyze.py", *d])
    print(f"\nDone: {data / 'analysis' / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
