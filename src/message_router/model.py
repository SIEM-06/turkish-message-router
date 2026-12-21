"""Model definition, training, prediction with abstention, and persistence."""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from message_router import __version__
from message_router.labels import AUTO, HUMAN_REVIEW, INTENT_BY_NAME
from message_router.text import Preprocessor, StemTokenizer, normalize, tokenize

FeatureKind = Literal["word", "prefix5", "snowball", "char", "snowball+char"]
ClassifierKind = Literal["logreg", "svm"]

SEED = 42
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class ModelConfig:
    """Everything needed to rebuild the pipeline."""

    features: FeatureKind = "snowball+char"
    fold: bool = True
    classifier: ClassifierKind = "svm"
    calibrate: bool = True
    seed: int = SEED

    @property
    def name(self) -> str:
        fold = "fold" if self.fold else "nofold"
        cal = "" if self.calibrate else "-uncal"
        return f"{self.features}-{fold}-{self.classifier}{cal}"


def _word_vectorizer(stem_mode: str, fold: bool) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=Preprocessor(fold=False),
        tokenizer=StemTokenizer(mode=stem_mode, fold=fold),  # type: ignore[arg-type]
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


def _char_vectorizer(fold: bool) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=Preprocessor(fold=fold),
        analyzer="char_wb",
        lowercase=False,
        ngram_range=(2, 5),
        sublinear_tf=True,
        min_df=2,
    )


def build_features(kind: FeatureKind, fold: bool) -> BaseEstimator:
    """Create the (unfitted) feature extractor for a feature kind."""
    if kind == "word":
        return _word_vectorizer("none", fold)
    if kind == "prefix5":
        return _word_vectorizer("prefix5", fold)
    if kind == "snowball":
        return _word_vectorizer("snowball", fold)
    if kind == "char":
        return _char_vectorizer(fold)
    if kind == "snowball+char":
        return FeatureUnion(
            [("word", _word_vectorizer("snowball", fold)), ("char", _char_vectorizer(fold))]
        )
    raise ValueError(f"unknown feature kind: {kind!r}")


def build_pipeline(config: ModelConfig) -> Pipeline:
    """Create the unfitted scikit-learn pipeline for a configuration."""
    base: BaseEstimator
    if config.classifier == "logreg":
        base = LogisticRegression(
            alpha=0.1, solver="newton-cg", max_iter=500, random_state=config.seed
        )
    elif config.classifier == "svm":
        base = LinearSVC(C=1.0, random_state=config.seed)
    else:
        raise ValueError(f"unknown classifier: {config.classifier!r}")

    if config.calibrate:
        clf: BaseEstimator = CalibratedClassifierCV(base, method="sigmoid", cv=5)
    elif config.classifier == "svm":
        raise ValueError("LinearSVC has no probabilities; it must be calibrated")
    else:
        clf = base
    return Pipeline([("features", build_features(config.features, config.fold)), ("clf", clf)])


def _linear_coefficients(clf: BaseEstimator) -> np.ndarray:
    """Per-class coefficient matrix of the underlying linear model.

    For a calibrated ensemble this is the mean of the fold models' coefficients, i.e.
    it explains the pre-calibration score rather than the final probability.
    """
    if isinstance(clf, CalibratedClassifierCV):
        return np.mean([cc.estimator.coef_ for cc in clf.calibrated_classifiers_], axis=0)
    return clf.coef_  # type: ignore[attr-defined]


@dataclass
class RouteResult:
    """Outcome of routing one message."""

    text: str
    label: str | None
    confidence: float
    decision: str
    threshold: float
    probabilities: dict[str, float]
    top_features: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        intent = INTENT_BY_NAME.get(self.label or "")
        payload["label_title"] = intent.title if intent else None
        payload["label_title_tr"] = intent.title_tr if intent else None
        payload["unit"] = intent.unit if intent and self.decision == AUTO else "Human review queue"
        return payload


class RouterModel:
    """A fitted pipeline plus the abstention threshold and metadata."""

    def __init__(
        self,
        pipeline: Pipeline,
        config: ModelConfig,
        threshold: float = DEFAULT_THRESHOLD,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config
        self.threshold = float(threshold)
        self.metadata = metadata or {}
        self._coef: np.ndarray | None = None
        self._feature_names: np.ndarray | None = None

    # ------------------------------------------------------------------ training
    @classmethod
    def train(
        cls,
        texts: list[str],
        labels: list[str],
        config: ModelConfig | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> RouterModel:
        """Fit a pipeline on the given messages."""
        config = config or ModelConfig()
        pipeline = build_pipeline(config)
        pipeline.fit(texts, labels)
        metadata = {
            "package_version": __version__,
            "sklearn_version": sklearn.__version__,
            "trained_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "n_train": len(texts),
            "config": asdict(config),
            "config_name": config.name,
        }
        return cls(pipeline, config, threshold, metadata)

    # ---------------------------------------------------------------- prediction
    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.pipeline.classes_]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Class probabilities, shape ``(n_texts, n_classes)``."""
        return self.pipeline.predict_proba(texts)

    def predict_with_confidence(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Top label and its confidence for each text.

        A message without a single letter or digit (empty, ``"."``, ``"???"``) carries no
        evidence, so its confidence is forced to 0 and it always goes to human review.
        """
        proba = self.predict_proba(texts)
        labels = np.array(self.classes)[proba.argmax(axis=1)]
        confidence = proba.max(axis=1)
        has_content = np.array([bool(tokenize(normalize(t))) for t in texts])
        return labels, np.where(has_content, confidence, 0.0)

    def explain(self, text: str, class_name: str, top_k: int = 8) -> list[dict[str, Any]]:
        """Top features pushing ``text`` towards ``class_name`` in the linear model.

        The weight of a feature is ``tfidf_value * coefficient`` for that class, so
        the list is an exact decomposition of the linear score (before calibration).
        ``kind`` says whether the feature is a (stemmed) word or a character n-gram;
        a ``\u2423`` in the feature text marks a space.
        """
        if self._coef is None:
            self._coef = _linear_coefficients(self.pipeline.named_steps["clf"])
            self._feature_names = self.pipeline.named_steps["features"].get_feature_names_out()
        assert self._feature_names is not None
        row = self.pipeline.named_steps["features"].transform([text])
        class_index = self.classes.index(class_name)
        coef = self._coef[class_index]
        contributions = row.multiply(coef).tocoo()
        order = np.argsort(-np.abs(contributions.data))[:top_k]
        default_kind = "char" if self.config.features == "char" else "word"
        features = []
        for i in order:
            name = str(self._feature_names[contributions.col[i]])
            kind = default_kind
            if "__" in name:  # FeatureUnion prefixes names with "word__" / "char__"
                kind, name = name.split("__", 1)
            features.append(
                {
                    "feature": name.replace(" ", "\u2423"),
                    "kind": kind,
                    "weight": round(float(contributions.data[i]), 4),
                }
            )
        return features

    def route(self, text: str, top_k: int = 8) -> RouteResult:
        """Route one message: label, confidence, auto/human decision, explanation."""
        if not tokenize(normalize(text)):
            return RouteResult(text, None, 0.0, HUMAN_REVIEW, self.threshold, {}, [])
        proba = self.predict_proba([text])[0]
        best = int(np.argmax(proba))
        label = self.classes[best]
        confidence = float(proba[best])
        decision = AUTO if confidence >= self.threshold else HUMAN_REVIEW
        probabilities = {c: round(float(p), 4) for c, p in zip(self.classes, proba, strict=True)}
        return RouteResult(
            text=text,
            label=label,
            confidence=round(confidence, 4),
            decision=decision,
            threshold=round(self.threshold, 4),
            probabilities=probabilities,
            top_features=self.explain(text, label, top_k=top_k),
        )

    # --------------------------------------------------------------- persistence
    def save(self, path: Path | str) -> Path:
        """Write the artefact with joblib and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "config": asdict(self.config),
            "threshold": self.threshold,
            "metadata": self.metadata,
        }
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> RouterModel:
        """Load an artefact written by :meth:`save`.

        joblib files are pickles: only load artefacts you created yourself.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"model artefact {path} not found. Run `message-router train` first."
            )
        payload = joblib.load(path)
        return cls(
            payload["pipeline"],
            ModelConfig(**payload["config"]),
            payload["threshold"],
            payload["metadata"],
        )
