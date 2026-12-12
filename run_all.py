"""Run the whole data-collection and modelling chain in one go.

Usage
-----
    python run_all.py                  # simulated 48-hour dataset (default)
    python run_all.py --mode hardware  # read the real sensors on a Raspberry Pi

Every step is executed with the repository root as the working directory, so
the relative ``data/``, ``figures/`` and ``results/`` paths resolve correctly.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# The analysis stack may also live in a local bundle next to the repository
# (../pylibs) when it has not been installed system-wide.
LOCAL_LIBS = ROOT.parent / "pylibs"


def python_for_step():
    return sys.executable


def build_env():
    env = os.environ.copy()
    extra = [str(ROOT / "src")]
    if LOCAL_LIBS.is_dir():
        extra.append(str(LOCAL_LIBS))
    existing = env.get("PYTHONPATH", "")
    if existing:
        extra.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(extra)
    env["MPLBACKEND"] = "Agg"
    return env


def run(cmd, env):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main():
    ap = argparse.ArgumentParser(description="Reproduce the soil-moisture prediction experiment.")
    ap.add_argument("--mode", choices=["simulate", "hardware"], default="simulate")
    ap.add_argument("--hours", type=int, default=48)
    ap.add_argument("--interval", type=int, default=30, help="sampling interval in minutes")
    ap.add_argument("--window", type=int, default=5, help="moving-average window size")
    args = ap.parse_args()

    python = python_for_step()
    env = build_env()

    steps = [
        [python, "src/collect_data.py", "--mode", args.mode,
         "--hours", str(args.hours), "--interval", str(args.interval)],
        [python, "src/preprocess.py", "--window", str(args.window)],
        [python, "src/analyze.py"],
        [python, "src/train_models.py"],
    ]

    print(f"Repository : {ROOT}")
    print(f"Mode       : {args.mode} ({args.hours} h @ {args.interval} min)")
    for step in steps:
        run(step, env)

    print("\nDone. Artefacts:")
    for folder in ("data/raw", "data/processed", "figures", "results"):
        files = sorted(p.name for p in (ROOT / folder).glob("*") if p.is_file())
        print(f"  {folder:<16} {len(files)} file(s): {', '.join(files)}")


if __name__ == "__main__":
    main()
