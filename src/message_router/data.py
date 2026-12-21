"""Loading the dataset CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from message_router.labels import LABELS

DEFAULT_DATA_DIR = Path("data")
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
OOS_FILE = "out_of_scope.csv"


def _read(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/build_dataset.py` to create the CSV files."
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame


def _check_labels(frame: pd.DataFrame, path: Path) -> None:
    unknown = set(frame["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"{path} contains unknown labels: {sorted(unknown)}")


def load_train(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Training pool: columns ``id, text, label``."""
    path = Path(data_dir) / TRAIN_FILE
    frame = _read(path, {"id", "text", "label"})
    _check_labels(frame, path)
    return frame


def load_test(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Held-out test set: columns ``id, text, label, hard`` (``hard`` is a bool)."""
    path = Path(data_dir) / TEST_FILE
    frame = _read(path, {"id", "text", "label", "hard"})
    _check_labels(frame, path)
    frame["hard"] = frame["hard"] == "1"
    return frame


def load_out_of_scope(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Out-of-scope messages: columns ``id, text, subcategory, split`` (val or test)."""
    return _read(Path(data_dir) / OOS_FILE, {"id", "text", "subcategory", "split"})
