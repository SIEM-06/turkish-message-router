"""Reproducible experiments: preprocessing/model ablation, training and evaluation.

Three stages, each writing files under ``reports/``:

1. :func:`run_ablation` cross-validates every feature/classifier combination on the
   training pool and records which one wins. The held-out test set plays no part in
   the choice.
2. :func:`train_router` fits the chosen configuration on the full training pool and
   picks the abstention threshold from out-of-fold predictions plus the validation
   half of the out-of-scope set.
3. :func:`evaluate_router` scores the saved model once on the held-out test set and
   the test half of the out-of-scope set.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from message_router.abstention import (
    area_under_risk_coverage,
    risk_coverage_curve,
    select_threshold,
    selective_point,
)
from message_router.data import load_out_of_scope, load_test, load_train
from message_router.labels import LABELS
from message_router.metrics import accuracy, bootstrap_ci, expected_calibration_error, macro_f1
from message_router.model import SEED, ModelConfig, RouterModel, build_pipeline
from message_router.text import normalize, tokenize

N_SPLITS = 5
N_BOOT = 2000
TARGET_RISK = 0.05

ABLATION_GRID: tuple[ModelConfig, ...] = tuple(
    ModelConfig(features=features, fold=fold, classifier=classifier)  # type: ignore[arg-type]
    for features in ("word", "prefix5", "snowball", "char", "snowball+char")
    for fold in (False, True)
    for classifier in ("logreg", "svm")
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def out_of_fold_proba(
    config: ModelConfig, texts: list[str], labels: np.ndarray
) -> tuple[np.ndarray, list[str], list[np.ndarray]]:
    """Stratified 5-fold out-of-fold probabilities, class order and test-fold indices."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=config.seed)
    folds = [test_idx for _, test_idx in cv.split(texts, labels)]
    proba = cross_val_predict(build_pipeline(config), texts, labels, cv=cv, method="predict_proba")
    return proba, sorted(set(labels)), folds


# --------------------------------------------------------------------------- ablation
def _ablate_one(config: ModelConfig, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    texts, labels = train["text"].tolist(), train["label"].to_numpy()
    started = time.perf_counter()
    proba, classes, folds = out_of_fold_proba(config, texts, labels)
    predicted = np.array(classes)[proba.argmax(axis=1)]
    fold_f1 = [macro_f1(labels[idx], predicted[idx], classes) for idx in folds]
    fold_acc = [accuracy(labels[idx], predicted[idx]) for idx in folds]

    model = RouterModel.train(texts, labels.tolist(), config)
    test_pred = np.array(model.classes)[model.predict_proba(test["text"].tolist()).argmax(axis=1)]
    return {
        "name": config.name,
        "config": asdict(config),
        "cv_macro_f1_mean": round(float(np.mean(fold_f1)), 4),
        "cv_macro_f1_std": round(float(np.std(fold_f1)), 4),
        "cv_accuracy_mean": round(float(np.mean(fold_acc)), 4),
        "cv_macro_f1_folds": [round(v, 4) for v in fold_f1],
        "test_macro_f1_not_used_for_selection": round(
            macro_f1(test["label"].to_numpy(), test_pred, classes), 4
        ),
        "seconds": round(time.perf_counter() - started, 1),
    }


def run_ablation(data_dir: Path, reports_dir: Path, n_jobs: int = -1) -> dict[str, Any]:
    """Cross-validate every configuration in :data:`ABLATION_GRID` and pick the best.

    Selection rule: highest mean cross-validated macro-F1 on the training pool.
    """
    train, test = load_train(data_dir), load_test(data_dir)
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_ablate_one)(config, train, test) for config in ABLATION_GRID
    )
    rows.sort(key=lambda r: -r["cv_macro_f1_mean"])
    payload = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "n_train": len(train),
        "selection_rule": "highest mean 5-fold cross-validated macro-F1 on the training pool",
        "selected": rows[0]["config"],
        "selected_name": rows[0]["name"],
        "results": rows,
    }
    _write_json(reports_dir / "ablation.json", payload)

    lines = [
        "# Preprocessing and model ablation",
        "",
        f"Stratified {N_SPLITS}-fold cross-validation on the {len(train)}-message training pool "
        f"(seed {SEED}). The configuration with the highest mean CV macro-F1 is selected. "
        "The last column is the held-out test score; it is shown for transparency and was "
        "**not** used to choose anything.",
        "",
        "| features | diacritic folding | classifier | CV macro-F1 (mean ± std) | CV accuracy "
        "| test macro-F1 (not used) |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        cfg = row["config"]
        marker = " **(selected)**" if row["name"] == payload["selected_name"] else ""
        lines.append(
            f"| {cfg['features']}{marker} | {'yes' if cfg['fold'] else 'no'} | "
            f"{cfg['classifier']} | {row['cv_macro_f1_mean']:.3f} ± {row['cv_macro_f1_std']:.3f} | "
            f"{row['cv_accuracy_mean']:.3f} | {row['test_macro_f1_not_used_for_selection']:.3f} |"
        )
    lines += [
        "",
        "Feature kinds: `word` = whole lowercased words; `prefix5` = first five letters of each "
        "word; `snowball` = Snowball Turkish stemmer; `char` = character n-grams (2-5) inside "
        "word boundaries; `snowball+char` = both concatenated. Word-level kinds use unigrams "
        "and bigrams. All classifiers are wrapped in 5-fold sigmoid calibration.",
        "",
    ]
    (reports_dir / "ablation.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


# --------------------------------------------------------------------------- training
def config_from_ablation(path: Path) -> ModelConfig:
    """Read the configuration selected by :func:`run_ablation`."""
    return ModelConfig(**json.loads(Path(path).read_text(encoding="utf-8"))["selected"])


def train_router(
    data_dir: Path,
    model_path: Path,
    reports_dir: Path | None,
    config: ModelConfig | None = None,
    target_risk: float = TARGET_RISK,
) -> RouterModel:
    """Fit on the full training pool, choose the abstention threshold, save the artefact.

    The threshold is the lowest confidence at which at most ``target_risk`` of the
    automatically answered *validation* messages are wrong. Validation data are the
    out-of-fold predictions for the training pool plus, if available, the validation
    half of the out-of-scope set (never correct when answered automatically).
    """
    config = config or ModelConfig()
    train = load_train(data_dir)
    texts, labels = train["text"].tolist(), train["label"].to_numpy()

    proba, classes, _ = out_of_fold_proba(config, texts, labels)
    confidence = proba.max(axis=1)
    correct = np.array(classes)[proba.argmax(axis=1)] == labels

    model = RouterModel.train(texts, labels.tolist(), config)

    n_oos_val = 0
    try:
        oos = load_out_of_scope(data_dir)
    except FileNotFoundError:
        oos = None
    val_confidence, val_correct = confidence, correct
    if oos is not None:
        oos_val = oos[oos["split"] == "val"]
        n_oos_val = len(oos_val)
        if n_oos_val:
            _, oos_confidence = model.predict_with_confidence(oos_val["text"].tolist())
            val_confidence = np.concatenate([confidence, oos_confidence])
            val_correct = np.concatenate([correct, np.zeros(n_oos_val, dtype=bool)])

    chosen = select_threshold(val_confidence, val_correct, target_risk)
    model.threshold = chosen.threshold
    in_scope_point = selective_point(confidence, correct, chosen.threshold)
    selection = {
        "rule": (
            f"lowest threshold with at most {target_risk:.0%} wrong among automatically "
            "answered validation messages (maximises coverage under that limit)"
        ),
        "target_risk": target_risk,
        "threshold": round(chosen.threshold, 4),
        "validation": {
            "n_in_scope_out_of_fold": len(confidence),
            "n_out_of_scope_val": n_oos_val,
            "coverage": round(chosen.coverage, 4),
            "risk": round(chosen.risk, 4),
            "out_of_scope_rejection_rate": round(
                float((val_confidence[len(confidence) :] < chosen.threshold).mean()), 4
            )
            if n_oos_val
            else None,
            "in_scope_coverage": round(in_scope_point.coverage, 4),
            "in_scope_selective_accuracy": round(1 - in_scope_point.risk, 4),
            "out_of_fold_accuracy": round(float(correct.mean()), 4),
            "out_of_fold_macro_f1": round(
                macro_f1(labels, np.array(classes)[proba.argmax(axis=1)], classes), 4
            ),
            "out_of_fold_ece": round(expected_calibration_error(confidence, correct), 4),
        },
    }
    model.metadata["threshold_selection"] = selection
    model.save(model_path)
    if reports_dir is not None:
        _write_json(Path(reports_dir) / "training.json", model.metadata)
    return model


# ------------------------------------------------------------------------- evaluation
def _ci(values: tuple[float, float]) -> list[float]:
    return [round(values[0], 4), round(values[1], 4)]


def _tags(text: str, hard: bool, vocabulary: set[str]) -> list[str]:
    tokens = tokenize(normalize(text, fold=True))
    tags = []
    if hard:
        tags.append("mixed-intent")
    if normalize(text) == normalize(text, fold=True):
        tags.append("ascii-only")
    if len(tokens) <= 5:
        tags.append("short")
    if tokens and sum(t not in vocabulary for t in tokens) / len(tokens) >= 0.5:
        tags.append("mostly-unseen-words")
    return tags


def evaluate_router(model: RouterModel, data_dir: Path, reports_dir: Path) -> dict[str, Any]:
    """Score ``model`` on the held-out test set and the out-of-scope test half."""
    reports_dir = Path(reports_dir)
    train, test = load_train(data_dir), load_test(data_dir)
    oos = load_out_of_scope(data_dir)
    oos_test = oos[oos["split"] == "test"].reset_index(drop=True)
    classes = model.classes
    threshold = model.threshold

    y_true = test["label"].to_numpy()
    hard = test["hard"].to_numpy()
    y_pred, confidence = model.predict_with_confidence(test["text"].tolist())
    correct = y_pred == y_true
    auto = confidence >= threshold

    oos_pred, oos_confidence = model.predict_with_confidence(oos_test["text"].tolist())
    oos_auto = oos_confidence >= threshold

    n, n_oos = len(test), len(oos_test)

    def boot(stat: Any, size: int = n) -> list[float]:
        return _ci(bootstrap_ci(stat, size, n_boot=N_BOOT, seed=SEED))

    def sel_acc(idx: np.ndarray) -> float:
        answered = auto[idx]
        return float(correct[idx][answered].mean()) if answered.any() else 1.0

    # Mixed stream: every test message plus every out-of-scope test message.
    mix_conf = np.concatenate([confidence, oos_confidence])
    mix_correct = np.concatenate([correct, np.zeros(n_oos, dtype=bool)])
    mix_auto = mix_conf >= threshold

    def mix_risk(idx: np.ndarray) -> float:
        answered = mix_auto[idx]
        return float((~mix_correct[idx][answered]).mean()) if answered.any() else 0.0

    metrics: dict[str, Any] = {
        "model": model.metadata.get("config_name"),
        "threshold": round(threshold, 4),
        "bootstrap": {"n_resamples": N_BOOT, "interval": "95% percentile", "seed": SEED},
        "n_test": n,
        "n_test_hard": int(hard.sum()),
        "n_out_of_scope_test": n_oos,
        "forced_choice": {
            "accuracy": round(accuracy(y_true, y_pred), 4),
            "accuracy_ci": boot(lambda i: accuracy(y_true[i], y_pred[i])),
            "macro_f1": round(macro_f1(y_true, y_pred, classes), 4),
            "macro_f1_ci": boot(lambda i: macro_f1(y_true[i], y_pred[i], classes)),
            "accuracy_plain": round(float(correct[~hard].mean()), 4),
            "accuracy_plain_ci": boot(
                lambda i: float(correct[~hard][i].mean()), int((~hard).sum())
            ),
            "accuracy_hard": round(float(correct[hard].mean()), 4),
            "accuracy_hard_ci": boot(lambda i: float(correct[hard][i].mean()), int(hard.sum())),
            "ece": round(expected_calibration_error(confidence, correct), 4),
        },
        "with_abstention": {
            "in_scope_coverage": round(float(auto.mean()), 4),
            "in_scope_coverage_ci": boot(lambda i: float(auto[i].mean())),
            "in_scope_selective_accuracy": round(float(correct[auto].mean()), 4),
            "in_scope_selective_accuracy_ci": boot(sel_acc),
            "in_scope_wrong_and_auto": int((auto & ~correct).sum()),
            "in_scope_sent_to_human": int((~auto).sum()),
            "errors_caught_by_abstention": int((~auto & ~correct).sum()),
            "correct_sent_to_human": int((~auto & correct).sum()),
            "out_of_scope_rejection_rate": round(float((~oos_auto).mean()), 4),
            "out_of_scope_rejection_rate_ci": boot(lambda i: float((~oos_auto[i]).mean()), n_oos),
            "mixed_stream_coverage": round(float(mix_auto.mean()), 4),
            "mixed_stream_risk": round(float((~mix_correct[mix_auto]).mean()), 4),
            "mixed_stream_risk_ci": boot(mix_risk, n + n_oos),
            "aurc_in_scope": round(area_under_risk_coverage(confidence, correct), 4),
            "auroc_in_scope_vs_out_of_scope": round(
                float(
                    roc_auc_score(
                        np.concatenate([np.ones(n), np.zeros(n_oos)]),
                        np.concatenate([confidence, oos_confidence]),
                    )
                ),
                4,
            ),
        },
        "out_of_scope_rejection_by_subcategory": {
            str(name): {
                "n": len(group),
                "rejected": int((~oos_auto[group.index]).sum()),
            }
            for name, group in oos_test.groupby("subcategory")
        },
        "per_class": classification_report(
            y_true, y_pred, labels=classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix": {
            "labels": classes,
            "matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        },
    }
    # What other thresholds would have done on the test data. Analysis only: the
    # operating threshold above was fixed on validation data before this was computed.
    sweep = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        t_auto, t_oos_auto, t_mix = confidence >= t, oos_confidence >= t, mix_conf >= t
        sweep.append(
            {
                "threshold": t,
                "in_scope_coverage": round(float(t_auto.mean()), 4),
                "in_scope_selective_accuracy": round(float(correct[t_auto].mean()), 4)
                if t_auto.any()
                else None,
                "out_of_scope_rejection_rate": round(float((~t_oos_auto).mean()), 4),
                "mixed_stream_risk": round(float((~mix_correct[t_mix]).mean()), 4)
                if t_mix.any()
                else None,
            }
        )
    metrics["threshold_sweep_analysis_only"] = sweep
    selection = model.metadata.get("threshold_selection")
    if selection:
        metrics["validation_reference"] = selection["validation"]
    _write_json(reports_dir / "metrics.json", metrics)

    # Arrays for plotting, kept small and separate from the headline metrics.
    thresholds, coverage, risk = risk_coverage_curve(confidence, correct)
    mix_thresholds, mix_coverage, mix_risk_curve = risk_coverage_curve(mix_conf, mix_correct)
    _write_json(
        reports_dir / "curves.json",
        {
            "in_scope": {
                "threshold": np.round(thresholds, 4).tolist(),
                "coverage": np.round(coverage, 4).tolist(),
                "risk": np.round(risk, 4).tolist(),
            },
            "mixed_stream": {
                "threshold": np.round(mix_thresholds, 4).tolist(),
                "coverage": np.round(mix_coverage, 4).tolist(),
                "risk": np.round(mix_risk_curve, 4).tolist(),
            },
            "confidence": {
                "in_scope_correct": np.round(confidence[correct], 4).tolist(),
                "in_scope_wrong": np.round(confidence[~correct], 4).tolist(),
                "out_of_scope": np.round(oos_confidence, 4).tolist(),
            },
        },
    )

    _write_classification_report(metrics, reports_dir / "classification_report.md")
    _write_error_analysis(
        model,
        train,
        test,
        y_pred,
        confidence,
        auto,
        oos_test,
        oos_pred,
        oos_confidence,
        reports_dir,
    )
    return metrics


def _write_classification_report(metrics: dict[str, Any], path: Path) -> None:
    fc, ab = metrics["forced_choice"], metrics["with_abstention"]
    lines = [
        "# Held-out test results",
        "",
        f"Model `{metrics['model']}`, abstention threshold {metrics['threshold']:.3f}. "
        f"{metrics['n_test']} in-scope test messages ({metrics['n_test_hard']} deliberately "
        f"mixed-intent) and {metrics['n_out_of_scope_test']} out-of-scope messages. "
        f"Intervals are 95% percentile bootstrap, {metrics['bootstrap']['n_resamples']} resamples.",
        "",
        "## Forced choice (every message gets a label)",
        "",
        "| metric | value | 95% CI |",
        "|---|---|---|",
        f"| accuracy | {fc['accuracy']:.3f} | {fc['accuracy_ci'][0]:.3f} - "
        f"{fc['accuracy_ci'][1]:.3f} |",
        f"| macro-F1 | {fc['macro_f1']:.3f} | {fc['macro_f1_ci'][0]:.3f} - "
        f"{fc['macro_f1_ci'][1]:.3f} |",
        f"| accuracy, plain messages | {fc['accuracy_plain']:.3f} | "
        f"{fc['accuracy_plain_ci'][0]:.3f} - {fc['accuracy_plain_ci'][1]:.3f} |",
        f"| accuracy, mixed-intent messages | {fc['accuracy_hard']:.3f} | "
        f"{fc['accuracy_hard_ci'][0]:.3f} - {fc['accuracy_hard_ci'][1]:.3f} |",
        f"| expected calibration error | {fc['ece']:.3f} | |",
        "",
        "## With abstention",
        "",
        "| metric | value | 95% CI |",
        "|---|---|---|",
        f"| in-scope coverage (answered automatically) | {ab['in_scope_coverage']:.3f} | "
        f"{ab['in_scope_coverage_ci'][0]:.3f} - {ab['in_scope_coverage_ci'][1]:.3f} |",
        f"| accuracy on answered in-scope messages | {ab['in_scope_selective_accuracy']:.3f} | "
        f"{ab['in_scope_selective_accuracy_ci'][0]:.3f} - "
        f"{ab['in_scope_selective_accuracy_ci'][1]:.3f} |",
        f"| out-of-scope messages sent to a human | {ab['out_of_scope_rejection_rate']:.3f} | "
        f"{ab['out_of_scope_rejection_rate_ci'][0]:.3f} - "
        f"{ab['out_of_scope_rejection_rate_ci'][1]:.3f} |",
        f"| wrong among auto-answered, mixed stream | {ab['mixed_stream_risk']:.3f} | "
        f"{ab['mixed_stream_risk_ci'][0]:.3f} - {ab['mixed_stream_risk_ci'][1]:.3f} |",
        "",
        f"Of {metrics['n_test']} in-scope messages, {ab['in_scope_sent_to_human']} went to a "
        f"human: {ab['errors_caught_by_abstention']} would have been wrong and "
        f"{ab['correct_sent_to_human']} would have been right. "
        f"{ab['in_scope_wrong_and_auto']} wrong answers were still sent automatically.",
        "",
        "## Per class (forced choice)",
        "",
        "| class | precision | recall | F1 | support |",
        "|---|---|---|---|---|",
    ]
    for label in metrics["confusion_matrix"]["labels"]:
        row = metrics["per_class"][label]
        lines.append(
            f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1-score']:.3f} | {int(row['support'])} |"
        )
    lines += [
        "",
        "## Out-of-scope rejection by subcategory",
        "",
        "| subcategory | sent to human |",
        "|---|---|",
    ]
    for name, row in metrics["out_of_scope_rejection_by_subcategory"].items():
        lines.append(f"| {name} | {row['rejected']} / {row['n']} |")
    reference = metrics.get("validation_reference")
    if reference:
        n_val_oos = reference["n_out_of_scope_val"]
        val_oos_share = n_val_oos / (n_val_oos + reference["n_in_scope_out_of_fold"])
        n_test_oos = metrics["n_out_of_scope_test"]
        test_oos_share = n_test_oos / (n_test_oos + metrics["n_test"])
        lines += [
            "",
            "## Validation versus test",
            "",
            "The threshold was chosen on validation data (out-of-fold predictions for the "
            "training pool plus the validation half of the out-of-scope set). The training "
            "pool and the test set were written in different phrasing styles, so this is a "
            "check of how well the choice transfers. Out-of-scope messages make up "
            f"{val_oos_share:.0%} of the validation mix and {test_oos_share:.0%} of the test "
            "mix, which by itself raises the last row.",
            "",
            "| | validation | held-out test |",
            "|---|---|---|",
            f"| forced-choice accuracy | {reference['out_of_fold_accuracy']:.3f} | "
            f"{fc['accuracy']:.3f} |",
            f"| in-scope coverage at the threshold | {reference['in_scope_coverage']:.3f} | "
            f"{ab['in_scope_coverage']:.3f} |",
            f"| accuracy on answered in-scope messages | "
            f"{reference['in_scope_selective_accuracy']:.3f} | "
            f"{ab['in_scope_selective_accuracy']:.3f} |",
            f"| out-of-scope messages sent to a human | "
            f"{reference['out_of_scope_rejection_rate']:.3f} | "
            f"{ab['out_of_scope_rejection_rate']:.3f} |",
            f"| wrong among auto-answered, incl. out-of-scope | {reference['risk']:.3f} | "
            f"{ab['mixed_stream_risk']:.3f} |",
        ]
    lines += [
        "",
        "## Other thresholds on the test data (analysis only)",
        "",
        "The operating threshold was fixed before looking at these rows. They show the "
        "trade-off a stricter or looser threshold would have given on this test set.",
        "",
        "| threshold | in-scope coverage | accuracy on answered | out-of-scope sent to human "
        "| wrong among auto-answered, mixed stream |",
        "|---|---|---|---|---|",
    ]
    for row in metrics["threshold_sweep_analysis_only"]:
        lines.append(
            f"| {row['threshold']:.1f} | {row['in_scope_coverage']:.3f} | "
            f"{row['in_scope_selective_accuracy']:.3f} | "
            f"{row['out_of_scope_rejection_rate']:.3f} | {row['mixed_stream_risk']:.3f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt_features(features: list[dict[str, Any]]) -> str:
    return ", ".join(f"`{f['feature']}` ({f['weight']:+.2f})" for f in features) or "none"


def _write_error_analysis(
    model: RouterModel,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    auto: np.ndarray,
    oos_test: pd.DataFrame,
    oos_pred: np.ndarray,
    oos_conf: np.ndarray,
    reports_dir: Path,
) -> None:
    vocabulary = {tok for text in train["text"] for tok in tokenize(normalize(text, fold=True))}
    y_true = test["label"].to_numpy()
    wrong = np.where(y_pred != y_true)[0]
    wrong = wrong[np.argsort(-confidence[wrong])]

    tag_all: dict[str, int] = {}
    tag_wrong: dict[str, int] = {}
    rows_tags = [_tags(t, h, vocabulary) for t, h in zip(test["text"], test["hard"], strict=True)]
    for i, tags in enumerate(rows_tags):
        for tag in tags:
            tag_all[tag] = tag_all.get(tag, 0) + 1
            if y_pred[i] != y_true[i]:
                tag_wrong[tag] = tag_wrong.get(tag, 0) + 1

    pair_counts = (
        pd.DataFrame({"gold": y_true[wrong], "predicted": y_pred[wrong]})
        .value_counts()
        .reset_index(name="n")
    )

    lines = [
        "# Error analysis (held-out test set)",
        "",
        f"Generated by `message-router evaluate`. Model `{model.metadata.get('config_name')}`, "
        f"threshold {model.threshold:.3f}. {len(wrong)} of {len(test)} in-scope test messages "
        f"are misclassified in forced-choice mode; {int((auto[wrong]).sum())} of those errors "
        "were still above the threshold and would have been routed automatically.",
        "",
        "Feature weights are `tf-idf value x coefficient` in the linear model for the named "
        "class (before calibration), for stemmed words and character n-grams alike. "
        "`␣` marks a space.",
        "",
        "## Error rate by message property",
        "",
        "Tags are assigned automatically; a message can have several. `mixed-intent` is the "
        "flag set when the test message was written; `ascii-only` means no Turkish-specific "
        "letters (typed without diacritics, or the words have none); `short` is five tokens "
        "or fewer; `mostly-unseen-words` means at least half of the words never occur in "
        "the training pool.",
        "",
        "| tag | messages | misclassified | error rate |",
        "|---|---|---|---|",
    ]
    for tag in sorted(tag_all, key=lambda t: -tag_wrong.get(t, 0) / tag_all[t]):
        bad = tag_wrong.get(tag, 0)
        lines.append(f"| {tag} | {tag_all[tag]} | {bad} | {bad / tag_all[tag]:.2f} |")
    overall = len(wrong) / len(test)
    lines += [
        f"| (all test messages) | {len(test)} | {len(wrong)} | {overall:.2f} |",
        "",
        "## Most frequent confusions",
        "",
        "| gold | predicted | count |",
        "|---|---|---|",
    ]
    for _, row in pair_counts.head(12).iterrows():
        lines.append(f"| {row['gold']} | {row['predicted']} | {row['n']} |")

    lines += [
        "",
        "## Every misclassified message",
        "",
        "Sorted by confidence, most confident mistakes first.",
        "",
    ]
    for i in wrong:
        text = test["text"].iloc[i]
        decision = "auto (error reaches the user)" if auto[i] else "human review (error caught)"
        lines += [
            f"### {test['id'].iloc[i]}",
            "",
            f"> {text}",
            "",
            f"- gold: `{y_true[i]}`, predicted: `{y_pred[i]}`, confidence {confidence[i]:.2f}, "
            f"decision: {decision}",
            f"- tags: {', '.join(rows_tags[i]) or 'none'}",
            f"- pushing towards `{y_pred[i]}`: "
            f"{_fmt_features(model.explain(text, str(y_pred[i]), top_k=5))}",
            f"- evidence for gold `{y_true[i]}`: "
            f"{_fmt_features(model.explain(text, str(y_true[i]), top_k=5))}",
            "",
        ]

    leaked = np.where(oos_conf >= model.threshold)[0]
    leaked = leaked[np.argsort(-oos_conf[leaked])]
    lines += [
        "## Out-of-scope messages that were answered automatically",
        "",
        f"{len(leaked)} of {len(oos_test)} out-of-scope test messages scored above the threshold.",
        "",
        "| subcategory | message | routed to | confidence |",
        "|---|---|---|---|",
    ]
    for i in leaked:
        label = oos_pred[i]
        text = oos_test["text"].iloc[i].replace("|", "\\|")
        lines.append(
            f"| {oos_test['subcategory'].iloc[i]} | {text} | {label} | {oos_conf[i]:.2f} |"
        )
    lines.append("")
    (reports_dir / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def calibration_comparison(data_dir: Path, config: ModelConfig) -> dict[str, float]:
    """ECE of the selected classifier with and without the calibration wrapper (test set).

    Only meaningful for logistic regression, which has native probabilities.
    """
    train, test = load_train(data_dir), load_test(data_dir)
    out: dict[str, float] = {}
    for calibrate in (True, False):
        cfg = ModelConfig(config.features, config.fold, config.classifier, calibrate, config.seed)
        model = RouterModel.train(train["text"].tolist(), train["label"].tolist(), cfg)
        proba = model.predict_proba(test["text"].tolist())
        correct = np.array(model.classes)[proba.argmax(axis=1)] == test["label"].to_numpy()
        key = "calibrated" if calibrate else "uncalibrated"
        out[f"ece_{key}"] = round(expected_calibration_error(proba.max(axis=1), correct), 4)
        out[f"mean_confidence_{key}"] = round(float(proba.max(axis=1).mean()), 4)
        out[f"accuracy_{key}"] = round(float(correct.mean()), 4)
    return out


__all__ = [
    "ABLATION_GRID",
    "LABELS",
    "calibration_comparison",
    "config_from_ablation",
    "evaluate_router",
    "out_of_fold_proba",
    "run_ablation",
    "train_router",
]
