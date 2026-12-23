"""Reproducible experiments: model selection, training and evaluation.

Three data splits, each with one job:

* ``train``  fits the candidate models;
* ``dev``    was written separately, in a different phrasing style. It selects the
             configuration and (through cross-fitting) the abstention threshold;
* ``test``   was written blind, by an author who saw neither of the other two. It is scored
             once, by :func:`evaluate_router`, and decides nothing.

Every function writes its result under ``reports/``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from message_router.abstention import (
    area_under_risk_coverage,
    risk_coverage_curve,
    select_threshold,
    selective_point,
)
from message_router.data import load_split
from message_router.labels import ALL_LABELS, LABELS, OUT_OF_SCOPE
from message_router.metrics import accuracy, bootstrap_ci, expected_calibration_error, macro_f1
from message_router.model import SEED, ModelConfig, RouterModel

N_SPLITS = 5
N_BOOT = 2000
TARGET_RISK = 0.05

ABLATION_GRID: tuple[ModelConfig, ...] = tuple(
    ModelConfig(features=features, fold=fold, classifier=classifier)  # type: ignore[arg-type]
    for features in ("word", "prefix5", "snowball", "char", "snowball+char")
    for fold in (False, True)
    for classifier in ("logreg", "svm")
)

DATA_STEPS: tuple[tuple[str, str], ...] = (
    ("service", "messages that name the service (v0.1)"),
    ("service+situation", "+ messages that describe a situation"),
    ("service+situation+oos", "+ an explicit out-of-scope class (v0.2)"),
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _r(value: float) -> float:
    return round(float(value), 4)


def score(model: RouterModel, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predictions for a split. Out-of-scope rows can never be ``correct``."""
    predicted, confidence = model.predict_with_confidence(frame["text"].tolist())
    gold = frame["label"].to_numpy()
    in_scope = gold != OUT_OF_SCOPE
    proba = model.predict_proba(frame["text"].tolist())
    top = np.array(model.classes)[proba.argmax(axis=1)]
    return {
        "gold": gold,
        "top": top,
        "predicted": predicted,
        "confidence": np.where(top == OUT_OF_SCOPE, 0.0, confidence),
        "raw_confidence": confidence,
        "in_scope": in_scope,
        "correct": in_scope & (predicted == gold),
    }


def _summary(s: dict[str, np.ndarray]) -> dict[str, float]:
    known = s["in_scope"]
    return {
        "selection_f1": _r(macro_f1(s["gold"], s["top"], list(ALL_LABELS))),
        "macro_f1": _r(macro_f1(s["gold"][known], s["predicted"][known], list(LABELS))),
        "accuracy": _r(s["correct"][known].mean()),
        "out_of_scope_auroc": _r(roc_auc_score(known, s["raw_confidence"])),
    }


def _data_step(train: pd.DataFrame, step: str) -> pd.DataFrame:
    keep = (train["source"] == "service") & (train["label"] != OUT_OF_SCOPE)
    if "situation" in step:
        keep |= train["label"] != OUT_OF_SCOPE
    if "oos" in step:
        keep |= train["label"] == OUT_OF_SCOPE
    return train[keep]


# --------------------------------------------------------------------------- ablation
def _fit_and_score(config: ModelConfig, train: pd.DataFrame, dev: pd.DataFrame) -> dict:
    model = RouterModel.train(train["text"].tolist(), train["label"].tolist(), config)
    return {"n_train": len(train), **_summary(score(model, dev))}


def run_ablation(data_dir: Path, reports_dir: Path, n_jobs: int = -1) -> dict[str, Any]:
    """Compare every configuration, then every training-data step, on the dev split.

    Selection rule: highest dev macro-F1 over the seven intents *and* out-of-scope, because the
    router has to get both right. The blind test split is not loaded here.
    """
    train, dev = load_split("train", data_dir), load_split("dev", data_dir)
    jobs = [(config, train) for config in ABLATION_GRID]
    results = Parallel(n_jobs=n_jobs)(delayed(_fit_and_score)(c, t, dev) for c, t in jobs)
    rows = [
        {"name": config.name, "config": asdict(config), **result}
        for config, result in zip(ABLATION_GRID, results, strict=True)
    ]
    rows.sort(key=lambda r: -r["selection_f1"])
    best = ModelConfig(**rows[0]["config"])
    steps = [
        {
            "step": key,
            "description": text,
            **_fit_and_score(best, _data_step(train, key), dev),
        }
        for key, text in DATA_STEPS
    ]
    payload = {
        "seed": SEED,
        "n_train": len(train),
        "n_dev": len(dev),
        "selection_rule": "highest 8-class macro-F1 (7 intents + out-of-scope) on the dev split",
        "selected": rows[0]["config"],
        "selected_name": rows[0]["name"],
        "results": rows,
        "training_data_steps": steps,
    }
    _write_json(reports_dir / "ablation.json", payload)
    lines = [
        "# Model and training-data ablation",
        "",
        f"Trained on {len(train)} messages, scored on the {len(dev)}-message dev split, which "
        "was written separately and in a different style. The blind test split plays no part.",
        "",
        "## What the training data contributes",
        "",
        f"Same model (`{rows[0]['name']}`), growing training set.",
        "",
        "| training data | messages | macro-F1 | out-of-scope AUROC |",
        "|---|---:|---:|---:|",
        *(
            f"| {s['description']} | {s['n_train']} | {s['macro_f1']:.3f} "
            f"| {s['out_of_scope_auroc']:.3f} |"
            for s in steps
        ),
        "",
        "## What the model contributes",
        "",
        "| features | diacritic folding | classifier | 8-class macro-F1 | 7-intent macro-F1 "
        "| out-of-scope AUROC |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        cfg = row["config"]
        marker = " **(selected)**" if row["name"] == payload["selected_name"] else ""
        lines.append(
            f"| {cfg['features']}{marker} | {'yes' if cfg['fold'] else 'no'} | "
            f"{cfg['classifier']} | {row['selection_f1']:.3f} | {row['macro_f1']:.3f} "
            f"| {row['out_of_scope_auroc']:.3f} |"
        )
    lines += [
        "",
        "`word` = whole words; `prefix5` = first five letters; `snowball` = Snowball Turkish "
        "stemmer; `char` = character 2-5 grams inside word boundaries; `snowball+char` = both.",
        "",
    ]
    (reports_dir / "ablation.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def config_from_ablation(path: Path) -> ModelConfig:
    """Read the configuration selected by :func:`run_ablation`."""
    return ModelConfig(**json.loads(Path(path).read_text(encoding="utf-8"))["selected"])


# --------------------------------------------------------------------------- training
def cross_fit_dev(
    train: pd.DataFrame, dev: pd.DataFrame, config: ModelConfig, n_jobs: int = -1
) -> dict[str, np.ndarray]:
    """Score every dev message with a model that never saw it.

    Each fold's model is trained on ``train`` plus the other dev folds, i.e. on almost exactly
    what the final model sees. The scores are therefore usable for choosing its threshold.
    """
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=config.seed)
    splits = [test for _, test in folds.split(dev["text"], dev["label"])]

    def one(held_out: np.ndarray) -> dict[str, np.ndarray]:
        rest = dev.drop(index=dev.index[held_out])
        fit = pd.concat([train[["text", "label"]], rest[["text", "label"]]])
        model = RouterModel.train(fit["text"].tolist(), fit["label"].tolist(), config)
        return score(model, dev.iloc[held_out])

    parts = Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in splits)
    order = np.argsort(np.concatenate(splits))
    return {key: np.concatenate([p[key] for p in parts])[order] for key in parts[0]}


def train_router(
    data_dir: Path,
    model_path: Path,
    reports_dir: Path | None,
    config: ModelConfig | None = None,
    target_risk: float = TARGET_RISK,
    feedback: pd.DataFrame | None = None,
) -> RouterModel:
    """Pick the threshold on cross-fitted dev scores, then fit on train + dev and save.

    The threshold is the lowest confidence at which at most ``target_risk`` of the
    automatically answered dev messages, out-of-scope ones included, are wrong.
    ``feedback`` holds corrections made by staff; they are added to the training messages.
    """
    config = config or ModelConfig()
    train, dev = load_split("train", data_dir), load_split("dev", data_dir)
    if feedback is not None and len(feedback):
        train = pd.concat([train, feedback], ignore_index=True)
    s = cross_fit_dev(train, dev, config)
    chosen = select_threshold(s["confidence"], s["correct"], target_risk)
    known = s["in_scope"]
    in_scope = selective_point(s["confidence"][known], s["correct"][known], chosen.threshold)

    everything = pd.concat([train[["text", "label"]], dev[["text", "label"]]])
    model = RouterModel.train(everything["text"].tolist(), everything["label"].tolist(), config)
    model.threshold = chosen.threshold
    model.metadata["n_feedback"] = 0 if feedback is None else len(feedback)
    model.metadata["threshold_selection"] = {
        "rule": (
            f"lowest threshold with at most {target_risk:.0%} wrong among automatically "
            "answered dev messages, scored by cross-fitting"
        ),
        "target_risk": target_risk,
        "threshold": _r(chosen.threshold),
        "dev": {
            "n_in_scope": int(known.sum()),
            "n_out_of_scope": int((~known).sum()),
            **_summary(s),
            "coverage": _r(chosen.coverage),
            "risk": _r(chosen.risk),
            "in_scope_coverage": _r(in_scope.coverage),
            "in_scope_selective_accuracy": _r(1 - in_scope.risk),
            "out_of_scope_rejection_rate": _r(
                (s["confidence"][~known] < chosen.threshold).mean() if (~known).any() else 1.0
            ),
        },
    }
    model.save(model_path)
    if reports_dir is not None:
        # The timestamp stays in the artefact but not in the report, so that rerunning the
        # pipeline leaves the committed report byte-identical.
        report = {k: v for k, v in model.metadata.items() if k != "trained_at"}
        _write_json(Path(reports_dir) / "training.json", report)
    return model


# ------------------------------------------------------------------------- evaluation
def evaluate_router(model: RouterModel, data_dir: Path, reports_dir: Path) -> dict[str, Any]:
    """Score ``model`` on the blind test split and write every report."""
    reports_dir = Path(reports_dir)
    test = load_split("test", data_dir)
    s = score(model, test)
    known, correct, confidence = s["in_scope"], s["correct"], s["confidence"]
    auto = confidence >= model.threshold
    n, n_known, n_oos = len(test), int(known.sum()), int((~known).sum())

    def ci(stat: Any, size: int) -> list[float]:
        return [_r(v) for v in bootstrap_ci(stat, size, n_boot=N_BOOT, seed=SEED)]

    def ratio(mask: np.ndarray, among: np.ndarray, empty: float) -> dict[str, Any]:
        """Share of ``mask`` among rows where ``among`` holds, resampling whole messages."""

        def stat(idx: np.ndarray) -> float:
            chosen = among[idx]
            return float(mask[idx][chosen].mean()) if chosen.any() else empty

        return {"value": _r(stat(np.arange(n))), "ci": ci(stat, n)}

    gold_k, pred_k = s["gold"][known], s["predicted"][known]
    f1 = {
        "value": _r(macro_f1(gold_k, pred_k, list(LABELS))),
        "ci": ci(lambda i: macro_f1(gold_k[i], pred_k[i], list(LABELS)), n_known),
    }
    metrics: dict[str, Any] = {
        "model": model.metadata.get("config_name"),
        "threshold": _r(model.threshold),
        "bootstrap": {"n_resamples": N_BOOT, "interval": "95% percentile", "seed": SEED},
        "n_in_scope": n_known,
        "n_out_of_scope": n_oos,
        "forced_choice": {
            "macro_f1": f1,
            "accuracy": {
                "value": _r(accuracy(gold_k, pred_k)),
                "ci": ci(lambda i: accuracy(gold_k[i], pred_k[i]), n_known),
            },
            "ece": _r(expected_calibration_error(s["raw_confidence"][known], correct[known])),
            "accuracy_by_style": {
                style: {"n": len(g), "accuracy": _r(correct[g.index].mean())}
                for style, g in test[known].groupby("style")
            },
        },
        "with_abstention": {
            "in_scope_coverage": ratio(auto, known, 0.0),
            "accuracy_on_answered": ratio(correct, known & auto, 1.0),
            "out_of_scope_sent_to_human": ratio(~auto, ~known, 1.0),
            "wrong_among_automatic": ratio(~correct, auto, 0.0),
            "errors_caught": int((known & ~auto & ~correct).sum()),
            "correct_sent_to_human": int((known & ~auto & correct).sum()),
            "wrong_and_automatic": int((known & auto & ~correct).sum()),
            "out_of_scope_and_automatic": int((~known & auto).sum()),
            "aurc_in_scope": _r(area_under_risk_coverage(confidence[known], correct[known])),
            "out_of_scope_auroc": _r(roc_auc_score(known, s["raw_confidence"])),
        },
        "per_class": classification_report(
            gold_k, pred_k, labels=list(LABELS), output_dict=True, zero_division=0
        ),
        "confusion_matrix": {
            "labels": list(LABELS),
            "matrix": confusion_matrix(gold_k, pred_k, labels=list(LABELS)).tolist(),
        },
    }
    selection = model.metadata.get("threshold_selection")
    if selection:
        metrics["dev_reference"] = selection["dev"]
    _write_json(reports_dir / "metrics.json", metrics)

    curves = {}
    for key, rows in (("in_scope", known), ("mixed_stream", np.ones(n, dtype=bool))):
        thresholds, coverage, risk = risk_coverage_curve(confidence[rows], correct[rows])
        curves[key] = {
            "threshold": np.round(thresholds, 4).tolist(),
            "coverage": np.round(coverage, 4).tolist(),
            "risk": np.round(risk, 4).tolist(),
        }
    curves["confidence"] = {
        "in_scope_correct": np.round(confidence[known & correct], 4).tolist(),
        "in_scope_wrong": np.round(confidence[known & ~correct], 4).tolist(),
        "out_of_scope": np.round(confidence[~known], 4).tolist(),
    }
    _write_json(reports_dir / "curves.json", curves)
    _write_report(metrics, reports_dir / "classification_report.md")
    _write_error_analysis(model, test, s, auto, reports_dir / "error_analysis.md")
    return metrics


def _write_report(metrics: dict[str, Any], path: Path) -> None:
    fc, ab = metrics["forced_choice"], metrics["with_abstention"]

    def row(name: str, m: dict[str, Any], dev: float | None) -> str:
        reference = "" if dev is None else f"{dev:.3f}"
        return f"| {name} | {m['value']:.3f} | {m['ci'][0]:.3f} - {m['ci'][1]:.3f} | {reference} |"

    dev = metrics.get("dev_reference", {})
    lines = [
        "# Blind test results",
        "",
        f"Model `{metrics['model']}`, threshold {metrics['threshold']:.3f}. "
        f"{metrics['n_in_scope']} in-scope and {metrics['n_out_of_scope']} out-of-scope messages. "
        f"95% percentile bootstrap, {metrics['bootstrap']['n_resamples']} resamples. The last "
        "column is the cross-fitted dev score the threshold was chosen on.",
        "",
        "| metric | test | 95% CI | dev |",
        "|---|---:|---|---:|",
        row("macro-F1, forced choice", fc["macro_f1"], dev.get("macro_f1")),
        row("accuracy, forced choice", fc["accuracy"], dev.get("accuracy")),
        row(
            "in-scope messages answered automatically",
            ab["in_scope_coverage"],
            dev.get("in_scope_coverage"),
        ),
        row(
            "accuracy on those",
            ab["accuracy_on_answered"],
            dev.get("in_scope_selective_accuracy"),
        ),
        row(
            "out-of-scope messages sent to a person",
            ab["out_of_scope_sent_to_human"],
            dev.get("out_of_scope_rejection_rate"),
        ),
        row("wrong among all automatic answers", ab["wrong_among_automatic"], dev.get("risk")),
        "",
        f"Abstention caught {ab['errors_caught']} wrong answers and sent "
        f"{ab['correct_sent_to_human']} right ones to a person; {ab['wrong_and_automatic']} wrong "
        f"answers and {ab['out_of_scope_and_automatic']} out-of-scope messages still went through.",
        "",
        "## By style",
        "",
        "| style | messages | accuracy |",
        "|---|---:|---:|",
        *(
            f"| {style} | {v['n']} | {v['accuracy']:.3f} |"
            for style, v in fc["accuracy_by_style"].items()
        ),
        "",
        "## Per class",
        "",
        "| class | precision | recall | F1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in metrics["confusion_matrix"]["labels"]:
        c = metrics["per_class"][label]
        lines.append(
            f"| {label} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1-score']:.3f} "
            f"| {int(c['support'])} |"
        )
    path.write_text("\n".join([*lines, ""]), encoding="utf-8")


def _write_error_analysis(
    model: RouterModel, test: pd.DataFrame, s: dict[str, np.ndarray], auto: np.ndarray, path: Path
) -> None:
    def features(text: str, label: str) -> str:
        found = model.explain(text, label, top_k=5)
        return ", ".join(f"`{f['feature']}` {f['weight']:+.2f}" for f in found) or "none"

    wrong = np.where(s["in_scope"] & ~s["correct"])[0]
    wrong = wrong[np.argsort(-s["confidence"][wrong])]
    lines = [
        "# Error analysis (blind test split)",
        "",
        f"All {len(wrong)} misrouted in-scope messages, most confident first. Weights are tf-idf "
        "value x coefficient before calibration; `␣` marks a space.",
        "",
    ]
    for i in wrong:
        text = test["text"].iloc[i]
        lines += [
            f"> {text}",
            "",
            f"- gold `{s['gold'][i]}`, predicted `{s['predicted'][i]}` "
            f"({s['raw_confidence'][i]:.2f}), style {test['style'].iloc[i]}: "
            + ("**sent automatically**" if auto[i] else "caught, went to a person"),
            f"- towards `{s['predicted'][i]}`: {features(text, s['predicted'][i])}",
            f"- towards `{s['gold'][i]}`: {features(text, s['gold'][i])}",
            "",
        ]
    leaked = np.where(~s["in_scope"] & auto)[0]
    lines += [
        "## Out-of-scope messages answered automatically",
        "",
        "| message | routed to | confidence |",
        "|---|---|---:|",
    ]
    for i in leaked[np.argsort(-s["confidence"][leaked])]:
        text = test["text"].iloc[i].replace("|", "\\|")
        lines.append(f"| {text} | {s['predicted'][i]} | {s['confidence'][i]:.2f} |")
    path.write_text("\n".join([*lines, ""]), encoding="utf-8")
