"""Assemble the hand-written raw message files into CSVs and check for near-duplicates.

Inputs (committed, see docs/DATA.md):
    data/raw/train/<label>.txt             messages that name the service
    data/raw/train_situations/<label>.txt  messages that describe a situation, plus out_of_scope
    data/raw/dev/<label>.txt               development set; a leading "!" marks mixed intent
    data/raw/out_of_scope.tsv              development set, subcategory <TAB> message
    data/raw/test_blind.tsv                blind test set, label <TAB> style <TAB> message

Outputs:
    data/train.csv, data/dev.csv, data/test.csv
    reports/data_quality.json

Training messages that nearly duplicate a dev or test message are dropped.

Usage:
    python scripts/build_dataset.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from message_router.labels import ALL_LABELS, LABELS, OUT_OF_SCOPE
from message_router.text import normalize, tokenize

NEAR_DUP_THRESHOLD = 85.0  # rapidfuzz token_sort_ratio on folded, lowercased text


def _canonical(text: str) -> str:
    return " ".join(tokenize(normalize(text, fold=True)))


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_frames(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(train, dev, test)``; ``out_of_scope`` is an ordinary label in all three."""
    train_rows, dev_rows = [], []
    for source, folder in (("service", "train"), ("situation", "train_situations")):
        for label in ALL_LABELS:
            path = raw_dir / folder / f"{label}.txt"
            for i, text in enumerate(read_lines(path) if path.exists() else []):
                row = {"id": f"tr-{source}-{label}-{i:03d}", "text": text, "label": label}
                train_rows.append({**row, "source": source})
    for label in LABELS:
        for i, line in enumerate(read_lines(raw_dir / "dev" / f"{label}.txt")):
            hard = line.startswith("!")
            text = line[1:].strip() if hard else line
            style = "mixed" if hard else "plain"
            dev_rows.append({"id": f"dev-{label}-{i:03d}", "text": text, "label": label,
                             "style": style})  # fmt: skip
    for i, line in enumerate(read_lines(raw_dir / "out_of_scope.tsv")):
        subcategory, text = line.split("\t", 1)
        dev_rows.append({"id": f"dev-oos-{i:03d}", "text": text.strip(), "label": OUT_OF_SCOPE,
                         "style": subcategory})  # fmt: skip
    test_rows = []
    for i, line in enumerate(read_lines(raw_dir / "test_blind.tsv")):
        label, style, text = line.split("\t", 2)
        test_rows.append({"id": f"te-{i:03d}", "text": text.strip(), "label": label,
                          "style": style})  # fmt: skip
    return pd.DataFrame(train_rows), pd.DataFrame(dev_rows), pd.DataFrame(test_rows)


def drop_leaks(train: pd.DataFrame, held_out: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """Remove training messages that nearly duplicate a held-out one."""
    canon = [_canonical(t) for t in train["text"]]
    scores = process.cdist(
        canon, [_canonical(t) for t in held_out], scorer=fuzz.token_sort_ratio, workers=-1
    )
    leak = scores.max(axis=1) >= NEAR_DUP_THRESHOLD
    empty = np.array([not c for c in canon])
    dropped = train.loc[leak & ~empty, ["id", "text"]].to_dict("records")
    return train.loc[~leak | empty].drop_duplicates("text").reset_index(drop=True), dropped


def near_duplicates(
    texts_a: list[str], texts_b: list[str] | None = None, threshold: float | None = None
) -> list[dict]:
    """Pairs scoring >= threshold. Within one list if ``texts_b`` is None, else across lists."""
    threshold = NEAR_DUP_THRESHOLD if threshold is None else threshold
    canon_a = [_canonical(t) for t in texts_a]
    canon_b = canon_a if texts_b is None else [_canonical(t) for t in texts_b]
    scores = process.cdist(canon_a, canon_b, scorer=fuzz.token_sort_ratio, workers=-1)
    scores[[i for i, c in enumerate(canon_a) if not c], :] = 0  # symbol-only noise
    pairs = []
    for i, j in zip(*np.where(scores >= threshold), strict=True):
        if texts_b is None and j <= i:
            continue
        b_text = texts_a[j] if texts_b is None else texts_b[j]
        pairs.append({"a": texts_a[i], "b": b_text, "score": round(float(scores[i, j]), 1)})
    return sorted(pairs, key=lambda p: -p["score"])


def ascii_only_share(texts: list[str]) -> float:
    """Share of messages whose lowercase form is unchanged by diacritic folding."""
    same = sum(normalize(t) == normalize(t, fold=True) for t in texts)
    return round(same / len(texts), 3)


def length_stats(texts: list[str]) -> dict[str, float]:
    lengths = np.array([len(tokenize(normalize(t))) for t in texts])
    return {
        "min": int(lengths.min()),
        "median": float(np.median(lengths)),
        "mean": round(float(lengths.mean()), 2),
        "max": int(lengths.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, default=Path("reports/data_quality.json"))
    args = parser.parse_args()

    train, dev, test = build_frames(args.raw_dir)
    dev, dropped_dev = drop_leaks(dev, test["text"].tolist())
    train, dropped = drop_leaks(train, dev["text"].tolist() + test["text"].tolist())
    frames = {"train": train, "dev": dev, "test": test}
    texts = {name: frame["text"].tolist() for name, frame in frames.items()}
    report = {
        "near_duplicate_detector": {
            "method": "rapidfuzz.fuzz.token_sort_ratio on lowercased, diacritic-folded tokens",
            "threshold": NEAR_DUP_THRESHOLD,
        },
        "counts": {
            name: frame["label"].value_counts().reindex(ALL_LABELS).to_dict()
            for name, frame in frames.items()
        },
        "totals": {name: len(frame) for name, frame in frames.items()},
        "length_tokens": {name: length_stats(t) for name, t in texts.items()},
        "ascii_only_share": {name: ascii_only_share(t) for name, t in texts.items()},
        "training_messages_dropped_as_near_duplicates_of_held_out": dropped,
        "dev_messages_dropped_as_near_duplicates_of_test": len(dropped_dev),
        "near_duplicates_train_vs_dev": near_duplicates(texts["train"], texts["dev"]),
        "near_duplicates_train_vs_test": near_duplicates(texts["train"], texts["test"]),
        "near_duplicates_dev_vs_test": near_duplicates(texts["dev"], texts["test"]),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(args.out_dir / f"{name}.csv", index=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(" ".join(f"{name}={len(frame)}" for name, frame in frames.items()))
    print(f"dropped {len(dropped)} training messages that nearly duplicate a held-out one")
    for key in ("train_vs_dev", "train_vs_test", "dev_vs_test"):
        print(f"near duplicates {key}: {len(report['near_duplicates_' + key])}")


if __name__ == "__main__":
    main()
