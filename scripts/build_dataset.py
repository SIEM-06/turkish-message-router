"""Assemble the hand-written raw message files into CSVs and check for near-duplicates.

Inputs (committed, see docs/DATA.md):
    data/raw/train/<intent>.txt   one message per line, training pool
    data/raw/test/<intent>.txt    one message per line, held-out test; a leading "!"
                                  marks a deliberately ambiguous / mixed-intent message
    data/raw/out_of_scope.tsv     subcategory <TAB> message

Outputs:
    data/train.csv, data/test.csv, data/out_of_scope.csv
    reports/data_quality.json     counts, length statistics and near-duplicate report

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
from sklearn.model_selection import train_test_split

from message_router.labels import LABELS
from message_router.text import normalize, tokenize

SEED = 42
NEAR_DUP_THRESHOLD = 85.0  # rapidfuzz token_sort_ratio on folded, lowercased text


def _canonical(text: str) -> str:
    return " ".join(tokenize(normalize(text, fold=True)))


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_frames(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_rows, test_rows = [], []
    for label in LABELS:
        for i, text in enumerate(read_lines(raw_dir / "train" / f"{label}.txt")):
            train_rows.append({"id": f"tr-{label}-{i:03d}", "text": text, "label": label})
        for i, line in enumerate(read_lines(raw_dir / "test" / f"{label}.txt")):
            hard = line.startswith("!")
            test_rows.append(
                {
                    "id": f"te-{label}-{i:03d}",
                    "text": line[1:].strip() if hard else line,
                    "label": label,
                    "hard": int(hard),
                }
            )
    oos_rows = []
    for i, line in enumerate(read_lines(raw_dir / "out_of_scope.tsv")):
        subcategory, text = line.split("\t", 1)
        oos_rows.append({"id": f"oos-{i:03d}", "text": text.strip(), "subcategory": subcategory})
    oos = pd.DataFrame(oos_rows)
    val_idx, _ = train_test_split(
        oos.index, test_size=0.5, random_state=SEED, stratify=oos["subcategory"]
    )
    oos["split"] = np.where(oos.index.isin(val_idx), "val", "test")
    return pd.DataFrame(train_rows), pd.DataFrame(test_rows), oos


def near_duplicates(
    texts_a: list[str], texts_b: list[str] | None = None, threshold: float | None = None
) -> list[dict]:
    """Pairs scoring >= threshold. Within one list if ``texts_b`` is None, else across lists."""
    threshold = NEAR_DUP_THRESHOLD if threshold is None else threshold
    canon_a = [_canonical(t) for t in texts_a]
    canon_b = canon_a if texts_b is None else [_canonical(t) for t in texts_b]
    scores = process.cdist(canon_a, canon_b, scorer=fuzz.token_sort_ratio, workers=-1)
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

    train, test, oos = build_frames(args.raw_dir)
    in_scope = pd.concat([train["text"], test["text"]]).tolist()

    canon = pd.Series([_canonical(t) for t in in_scope + oos["text"].tolist()])
    exact_dupes = int(canon[canon != ""].duplicated().sum())
    report = {
        "seed": SEED,
        "near_duplicate_detector": {
            "method": "rapidfuzz.fuzz.token_sort_ratio on lowercased, diacritic-folded tokens",
            "threshold": NEAR_DUP_THRESHOLD,
        },
        "counts": {
            "train": train["label"].value_counts().reindex(LABELS).to_dict(),
            "test": test["label"].value_counts().reindex(LABELS).to_dict(),
            "test_hard": test.groupby("label")["hard"].sum().reindex(LABELS).to_dict(),
            "out_of_scope": oos.groupby(["split", "subcategory"]).size().unstack(0).to_dict(),
            "total_train": len(train),
            "total_test": len(test),
            "total_out_of_scope": len(oos),
        },
        "length_tokens": {
            "train": length_stats(train["text"].tolist()),
            "test": length_stats(test["text"].tolist()),
            "out_of_scope": length_stats(oos["text"].tolist()),
        },
        "ascii_only_share": {
            "train": ascii_only_share(train["text"].tolist()),
            "test": ascii_only_share(test["text"].tolist()),
        },
        "exact_duplicates_after_normalisation": exact_dupes,
        "near_duplicates_within_train": near_duplicates(train["text"].tolist()),
        "near_duplicates_within_test": near_duplicates(test["text"].tolist()),
        "near_duplicates_train_vs_test": near_duplicates(
            train["text"].tolist(), test["text"].tolist()
        ),
        "near_duplicates_in_scope_vs_out_of_scope": near_duplicates(in_scope, oos["text"].tolist()),
        "most_similar_pairs_for_reference": {
            "within_train": near_duplicates(train["text"].tolist(), threshold=70.0)[:5],
            "train_vs_test": near_duplicates(
                train["text"].tolist(), test["text"].tolist(), threshold=60.0
            )[:5],
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.out_dir / "train.csv", index=False)
    test.to_csv(args.out_dir / "test.csv", index=False)
    oos.to_csv(args.out_dir / "out_of_scope.csv", index=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")

    print(f"train={len(train)} test={len(test)} out_of_scope={len(oos)}")
    for key in (
        "near_duplicates_within_train",
        "near_duplicates_within_test",
        "near_duplicates_train_vs_test",
        "near_duplicates_in_scope_vs_out_of_scope",
    ):
        print(f"{key}: {len(report[key])}")
        for pair in report[key][:15]:
            print(f"   {pair['score']:5.1f}  {pair['a']!r}  ~  {pair['b']!r}")
    print(f"exact duplicates: {exact_dupes}")


if __name__ == "__main__":
    main()
