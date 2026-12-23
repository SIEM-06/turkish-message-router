"""Run the whole pipeline without make (works on Windows too).

Stages, all seeded (seed 42):
    1. build the CSVs from data/raw and write the near-duplicate report
    2. ablation of training data, preprocessing and classifier on the dev split
    3. train the selected configuration and pick the abstention threshold
    4. evaluate on the blind test split, write reports and figures

Usage:
    python scripts/run_all.py
"""

from __future__ import annotations

import subprocess
import sys

from message_router.cli import main as cli

STAGES: list[list[str]] = [
    ["ablation"],
    ["train", "--from-ablation", "reports/ablation.json"],
    ["evaluate"],
]


def main() -> int:
    subprocess.run([sys.executable, "scripts/build_dataset.py"], check=True)
    for stage in STAGES:
        print(f"\n== message-router {' '.join(stage)} ==", flush=True)
        code = cli(stage)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
