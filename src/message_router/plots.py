"""Figures for the reports. Reads the JSON files written by the experiments module."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#0b6e99"
WARN = "#c2410c"
GRID = "#e4e7eb"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_confusion_matrix(metrics: dict, path: Path) -> None:
    labels = metrics["confusion_matrix"]["labels"]
    matrix = np.array(metrics["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=160)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                colour = "white" if matrix[i, j] > matrix.max() * 0.55 else INK
                ax.text(j, i, matrix[i, j], ha="center", va="center", color=colour, fontsize=11)
    ax.set_xlabel("predicted", color=INK)
    ax.set_ylabel("gold label", color=INK)
    ax.set_title(
        f"Held-out test set, forced choice (n={metrics['n_test']}, "
        f"accuracy {metrics['forced_choice']['accuracy']:.2f})",
        color=INK,
        fontsize=12,
        loc="left",
    )
    ax.tick_params(colors=INK, labelsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_risk_coverage(metrics: dict, curves: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=160)
    _style(ax)
    for key, label, colour in (
        ("in_scope", "in-scope test messages", ACCENT),
        ("mixed_stream", "in-scope + out-of-scope messages", WARN),
    ):
        coverage = np.array(curves[key]["coverage"])
        risk = np.array(curves[key]["risk"])
        ax.plot(coverage, risk, color=colour, linewidth=2, label=label)
        thresholds = np.array(curves[key]["threshold"])
        answered = thresholds >= metrics["threshold"]
        if answered.any():
            i = int(np.where(answered)[0][-1])
            ax.scatter([coverage[i]], [risk[i]], color=colour, zorder=3, s=45)
            ax.annotate(
                f"threshold {metrics['threshold']:.2f}\ncoverage {coverage[i]:.2f}, "
                f"risk {risk[i]:.2f}",
                (coverage[i], risk[i]),
                textcoords="offset points",
                xytext=(10, -30) if key == "in_scope" else (-175, 22),
                fontsize=9,
                color=colour,
            )
    ax.set_xlabel("coverage (share of messages answered automatically)", color=INK)
    ax.set_ylabel("risk (share of automatic answers that are wrong)", color=INK)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, None)
    ax.set_title("Risk-coverage on held-out data", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confidence_histogram(metrics: dict, curves: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    _style(ax)
    bins = np.linspace(0, 1, 21)
    conf = curves["confidence"]
    ax.hist(
        [conf["in_scope_correct"], conf["in_scope_wrong"], conf["out_of_scope"]],
        bins=bins,
        stacked=False,
        color=[ACCENT, WARN, MUTED],
        label=["in scope, correct", "in scope, wrong", "out of scope"],
    )
    ax.axvline(metrics["threshold"], color=INK, linestyle="--", linewidth=1.2)
    ax.text(
        metrics["threshold"] + 0.01,
        ax.get_ylim()[1] * 0.92,
        f"threshold {metrics['threshold']:.2f}",
        fontsize=9,
        color=INK,
    )
    ax.set_xlabel("confidence of the top class", color=INK)
    ax.set_ylabel("messages", color=INK)
    ax.set_title("Confidence by outcome (held-out data)", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ablation(ablation: dict, path: Path) -> None:
    rows = sorted(ablation["results"], key=lambda r: r["cv_macro_f1_mean"])
    names = [r["name"] for r in rows]
    means = [r["cv_macro_f1_mean"] for r in rows]
    stds = [r["cv_macro_f1_std"] for r in rows]
    tests = [r["test_macro_f1_not_used_for_selection"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 6.6), dpi=160)
    _style(ax)
    y = np.arange(len(rows))
    colours = [WARN if n == ablation["selected_name"] else ACCENT for n in names]
    ax.barh(y, means, xerr=stds, color=colours, height=0.62, ecolor=MUTED, capsize=2)
    ax.scatter(tests, y, color=INK, marker="D", s=22, zorder=3, label="held-out test macro-F1")
    ax.set_yticks(y, names)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("macro-F1 (bars: 5-fold CV mean ± std on the training pool)", color=INK)
    ax.set_title(
        "Preprocessing and classifier ablation (orange = selected by CV)",
        color=INK,
        fontsize=12,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(reports_dir: Path) -> list[Path]:
    """Create every figure whose input JSON exists. Returns the written paths."""
    reports_dir = Path(reports_dir)
    figures = reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    written = []
    metrics_path, curves_path = reports_dir / "metrics.json", reports_dir / "curves.json"
    if metrics_path.exists() and curves_path.exists():
        metrics, curves = _load(metrics_path), _load(curves_path)
        plot_confusion_matrix(metrics, figures / "confusion_matrix.png")
        plot_risk_coverage(metrics, curves, figures / "risk_coverage.png")
        plot_confidence_histogram(metrics, curves, figures / "confidence_histogram.png")
        written += [
            figures / "confusion_matrix.png",
            figures / "risk_coverage.png",
            figures / "confidence_histogram.png",
        ]
    ablation_path = reports_dir / "ablation.json"
    if ablation_path.exists():
        plot_ablation(_load(ablation_path), figures / "ablation.png")
        written.append(figures / "ablation.png")
    return written
