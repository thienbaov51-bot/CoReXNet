"""Run the 84 published CoReXNet configurations through the existing run.py CLI."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
DATASETS = ("Electricity", "PEMS03", "PEMS04", "PEMS07", "PEMS08", "Solar", "AEMO5")
HORIZONS = (96, 192, 336, 720)
SEEDS = (2026, 2027, 2028)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS,
                        default=list(HORIZONS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--repo-root", type=Path, default=HERE,
                        help="Repository containing run.py. Defaults to this script's directory.")
    parser.add_argument("--train-only", action="store_true",
                        help="Pass --train-only to run.py.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without importing PyTorch or running experiments.")
    args = parser.parse_args(argv)
    for name in ("datasets", "horizons", "seeds"):
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error(f"--{name} contains duplicate values")
    args.repo_root = args.repo_root.expanduser().resolve()
    if not (args.repo_root / "run.py").is_file():
        parser.error(f"run.py was not found in {args.repo_root}")
    args.data_root = (args.data_root or args.repo_root / "data" / "processed").expanduser().resolve()
    args.output_root = (args.output_root or args.repo_root / "runs").expanduser().resolve()
    return args


def commands(args):
    for dataset in args.datasets:
        for horizon in args.horizons:
            for seed in args.seeds:
                command = [sys.executable, str(args.repo_root / "run.py"),
                           "--dataset", dataset, "--horizon", str(horizon), "--seed", str(seed),
                           "--data-root", str(args.data_root), "--output-root", str(args.output_root)]
                if args.train_only:
                    command.append("--train-only")
                yield command


def main(argv=None):
    args = parse_args(argv)
    for command in commands(args):
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        try:
            subprocess.run(command, cwd=args.repo_root, check=True)
        except subprocess.CalledProcessError as error:
            print(f"CoReXNet command exited with code {error.returncode}", file=sys.stderr)
            return error.returncode if error.returncode > 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
