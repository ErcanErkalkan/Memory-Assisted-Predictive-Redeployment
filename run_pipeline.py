"""Unified code-only verification CLI for the PRR-NSGA-II GitHub repository."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def run_cmd(cmd):
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sep = ";" if os.name == "nt" else ":"
    env["PYTHONPATH"] = str(SRC) + (sep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        required=True,
        choices=("validate", "smoke", "all"),
        help="Verification stage to run on the unified codebase.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(tempfile.gettempdir()) / "prr_nsga2_verify",
        help="Output directory for generated verification artifacts (outside git working tree).",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage in {"validate", "all"}:
        run_cmd([sys.executable, "-m", "pytest", "-v", str(ROOT / "tests/test_core.py")])
        run_cmd([sys.executable, str(SRC / "validate_benchmarks.py"), str(args.out)])
    if args.stage in {"smoke", "all"}:
        run_cmd([sys.executable, str(SRC / "smoke_baselines.py"), str(args.out)])

    print(json.dumps({"stage": args.stage, "status": "passed", "output_dir": str(args.out)}))


if __name__ == "__main__":
    main()
