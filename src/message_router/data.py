"""Loading the dataset CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from message_router.labels import ALL_LABELS

DEFAULT_DATA_DIR = Path("data")


def load_split(name: str, data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Read ``train``, ``dev`` or ``test``: at least the columns ``id, text, label``.

    ``train`` also has ``source`` (service / situation) and the other two have ``style``.
    ``out_of_scope`` is an ordinary label value in every split.
    """
    path = Path(data_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/build_dataset.py` to create the CSV files."
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "text", "label", "source" if name == "train" else "style"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    unknown = set(frame["label"]) - set(ALL_LABELS)
    if unknown:
        raise ValueError(f"{path} contains unknown labels: {sorted(unknown)}")
    return frame


def load_feedback(path: Path | str) -> pd.DataFrame:
    """Read corrections collected by the service (JSON lines with ``text`` and ``label``)."""
    frame = pd.read_json(path, lines=True, dtype=str)
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing fields: {sorted(missing)}")
    unknown = set(frame["label"]) - set(ALL_LABELS)
    if unknown:
        raise ValueError(f"{path} contains unknown labels: {sorted(unknown)}")
    return frame[["text", "label"]].drop_duplicates("text", keep="last").reset_index(drop=True)
