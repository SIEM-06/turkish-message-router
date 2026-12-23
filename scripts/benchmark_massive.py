"""Run the same recipe on real, human-written Turkish: the MASSIVE benchmark (tr-TR).

The project's own messages are synthetic, so this answers "does the method work on text that
people wrote?". MASSIVE (FitzGerald et al., 2022; CC BY 4.0) holds 16,521 Turkish voice-assistant
utterances in 60 intents, translated and checked by native speakers. The official
train / dev / test partitions are used unchanged: dev picks the threshold, test is scored once.

Usage:
    python scripts/benchmark_massive.py            # downloads 39 MB on first use
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from message_router.abstention import select_threshold, selective_point
from message_router.metrics import bootstrap_ci, macro_f1
from message_router.model import ModelConfig, RouterModel

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
MEMBER = "1.1/data/tr-TR.jsonl"
TARGET_RISK = 0.05


def download(path: Path) -> Path:
    """Fetch the archive once, verify it and keep only the Turkish file."""
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            blob = response.read()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != SHA256:
            raise SystemExit(f"checksum mismatch: {digest}")
        with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
            member = archive.extractfile(MEMBER)
            assert member is not None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(member.read())
    return path


def run(frame: pd.DataFrame, config: ModelConfig) -> dict:
    parts = {name: part for name, part in frame.groupby("partition")}
    model = RouterModel.train(
        parts["train"]["utt"].tolist(), parts["train"]["intent"].tolist(), config
    )
    scored = {}
    for name in ("dev", "test"):
        label, confidence = model.predict_with_confidence(parts[name]["utt"].tolist())
        scored[name] = (label, confidence, label == parts[name]["intent"].to_numpy())
    threshold = select_threshold(scored["dev"][1], scored["dev"][2], TARGET_RISK).threshold
    label, confidence, correct = scored["test"]
    gold = parts["test"]["intent"].to_numpy()
    point = selective_point(confidence, correct, threshold)
    low, high = bootstrap_ci(lambda i: float(correct[i].mean()), len(correct), 2000, 42)
    return {
        "config": config.name,
        "n": {name: len(part) for name, part in parts.items()},
        "n_intents": int(frame["intent"].nunique()),
        "test_accuracy": round(float(correct.mean()), 4),
        "test_accuracy_ci": [round(low, 4), round(high, 4)],
        "test_macro_f1": round(macro_f1(gold, label, sorted(set(gold))), 4),
        "threshold_from_dev": round(threshold, 4),
        "test_coverage": round(point.coverage, 4),
        "test_accuracy_on_answered": round(1 - point.risk, 4),
        "majority_class_accuracy": round(
            float(np.mean(gold == parts["train"]["intent"].mode()[0])), 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/external/massive_tr.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("reports/massive.json"))
    args = parser.parse_args()
    frame = pd.read_json(download(args.data), lines=True)
    rows = [run(frame, ModelConfig(features=f)) for f in ("word", "snowball+char")]  # type: ignore[arg-type]
    payload = {"dataset": "MASSIVE 1.1 tr-TR, CC BY 4.0", "url": URL, "results": rows}
    args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
