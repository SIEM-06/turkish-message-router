"""Compare calibration of the selected classifier with and without the sigmoid wrapper.

Writes reports/calibration.json. Only runs the comparison when the selected classifier
is logistic regression (a linear SVM has no probabilities without calibration).

Usage:
    python scripts/calibration_check.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from message_router.experiments import calibration_comparison, config_from_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    config = config_from_ablation(args.reports_dir / "ablation.json")
    if config.classifier != "logreg":
        payload = {
            "model": config.name,
            "skipped": "selected classifier is a linear SVM; it has no uncalibrated probabilities",
        }
    else:
        payload = {"model": config.name, "test_set": calibration_comparison(args.data_dir, config)}
    out = args.reports_dir / "calibration.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
