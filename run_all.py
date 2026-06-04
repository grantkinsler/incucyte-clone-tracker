"""
Run the full clone-tracking pipeline for one or all wells.

Usage:
    python run_all.py --config config.yaml --well A3
    python run_all.py --config config.yaml          # all wells in config
    python run_all.py --config config.yaml --steps 3 4  # only specific steps
"""

import argparse
import subprocess
import sys
from pathlib import Path


STEPS = {
    1: ("pipeline/01_fetch_and_segment.py", "Fetch annotations & build labels.zarr"),
    2: ("pipeline/02_track.py",             "Run ultrack ILP tracking"),
    3: ("pipeline/03_assign_clones.py",     "Proximity clone assignment"),
    4: ("pipeline/04_gallery.py",           "Generate gallery"),
}


def run_step(script, config, well, extra_args=()):
    cmd = [sys.executable, script, "--config", config, "--well", well, *extra_args]
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print('='*60)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nStep failed (exit {result.returncode}). Stopping.")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--well", default=None,
                        help="Single well to process (default: all wells in config)")
    parser.add_argument("--steps", nargs="+", type=int, default=list(STEPS.keys()),
                        help="Which steps to run (default: 1 2 3 4)")
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    wells = [args.well] if args.well else list(cfg["wells"].keys())

    print(f"Config: {args.config}")
    print(f"Wells:  {wells}")
    print(f"Steps:  {args.steps}")

    for well in wells:
        print(f"\n{'#'*60}")
        print(f"# Well: {well}")
        print(f"{'#'*60}")
        for step in args.steps:
            script, desc = STEPS[step]
            print(f"\n--- Step {step}: {desc} ---")
            run_step(script, args.config, well)

    print(f"\nAll done.")


if __name__ == "__main__":
    main()
