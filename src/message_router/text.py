"""Turkish-aware text normalisation, tokenisation and stemming.

Python's ``str.lower`` is wrong for Turkish: ``"I".lower()`` gives ``"i"`` but the
Turkish lowercase of ``I`` is the dotless ``ı``, and ``"İ".lower()`` gives ``"i"``
followed by a combining dot. The helpers here handle that explicitly, and offer
optional *diacritic folding* so that ``"ogrenci"`` and ``"öğrenci"`` end up as the
same token (people often type Turkish on keyboards or phones without diacritics).

Everything in this module is a plain function or a small picklable class so that a
fitted scikit-learn pipeline using it can be saved with joblib.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Literal

import snowballstemmer

StemMode = Literal["none", "prefix5", "snowball"]

_FOLD_TABLE = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
        "â": "a",
        "î": "i",
        "û": "u",
    }
)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_COMBINING_DOT = "\u0307"


def tr_lower(text: str) -> str:
    """Lowercase ``text`` using Turkish casing rules (I -> ı, İ -> i)."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("İ", "i").replace("I", "ı")
    return text.lower().replace(_COMBINING_DOT, "")


def fold_diacritics(text: str) -> str:
    """Map Turkish-specific lowercase letters to their ASCII look-alikes.

    Expects lowercased input. ``"öğrenci belgesı"`` -> ``"ogrenci belgesi"``.
    """
    return text.translate(_FOLD_TABLE)


def normalize(text: str, fold: bool = False) -> str:
    """Lowercase (Turkish rules), collapse whitespace and optionally fold diacritics."""
    text = _WHITESPACE_RE.sub(" ", tr_lower(text)).strip()
    return fold_diacritics(text) if fold else text


def tokenize(text: str) -> list[str]:
    """Split already-normalised text into alphanumeric tokens (apostrophes split words)."""
    return _TOKEN_RE.findall(text)


@lru_cache(maxsize=1)
def _snowball() -> snowballstemmer.stemmer:
    return snowballstemmer.stemmer("turkish")


@lru_cache(maxsize=100_000)
def _snowball_stem(token: str) -> str:
    return _snowball().stemWord(token)


def stem(token: str, mode: StemMode) -> str:
    """Reduce one lowercased token with the chosen strategy.

    * ``none``: return the token unchanged.
    * ``prefix5``: keep the first five letters (the crude trick from the first version).
    * ``snowball``: the Snowball Turkish stemmer (suffix stripping for nominal forms).
    """
    if mode == "none":
        return token
    if mode == "prefix5":
        return token[:5]
    if mode == "snowball":
        return _snowball_stem(token)
    raise ValueError(f"unknown stem mode: {mode!r}")


class Preprocessor:
    """Callable used as the ``preprocessor`` of a scikit-learn vectoriser."""

    def __init__(self, fold: bool = False) -> None:
        self.fold = fold

    def __call__(self, text: str) -> str:
        return normalize(text, fold=self.fold)

    def __repr__(self) -> str:
        return f"Preprocessor(fold={self.fold})"


class StemTokenizer:
    """Callable used as the ``tokenizer`` of a word-level vectoriser.

    Order matters: tokens are stemmed *before* folding, because the Snowball
    stemmer's suffix rules rely on the real Turkish vowels.
    """

    def __init__(self, mode: StemMode = "none", fold: bool = False) -> None:
        self.mode = mode
        self.fold = fold

    def __call__(self, text: str) -> list[str]:
        tokens = (stem(tok, self.mode) for tok in tokenize(text))
        if self.fold:
            return [fold_diacritics(tok) for tok in tokens]
        return list(tokens)

    def __repr__(self) -> str:
        return f"StemTokenizer(mode={self.mode!r}, fold={self.fold})"
