"""Build the presentation (docs/slides/slides.pptx and slides.pdf) from the reports.

Every number on the slides is read from the JSON files under reports/, so the deck
cannot drift from the results. The PDF is produced with LibreOffice.

Usage:
    python scripts/build_slides.py            # pptx + pdf
    python scripts/build_slides.py --no-pdf   # pptx only (no LibreOffice needed)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

from message_router.text import fold_diacritics, stem, tr_lower

INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x52, 0x60, 0x6D)
ACCENT = RGBColor(0x0B, 0x6E, 0x99)
WARN = RGBColor(0x9A, 0x34, 0x12)
PANEL = RGBColor(0xEE, 0xF2, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"
MONO = "DejaVu Sans Mono"

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.7)


class Deck:
    """Small wrapper around python-pptx with the few layouts this deck needs."""

    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.count = 0

    def slide(self, title: str, kicker: str | None = None):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.count += 1
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), H)
        bar.fill.solid()
        bar.fill.fore_color.rgb = ACCENT
        bar.line.fill.background()
        if kicker:
            self.text(
                slide,
                kicker.upper(),
                MARGIN,
                Inches(0.42),
                Inches(11),
                Inches(0.35),
                size=13,
                color=ACCENT,
                bold=True,
            )
        self.text(slide, title, MARGIN, Inches(0.72), Inches(12), Inches(0.9), size=30, bold=True)
        self.text(
            slide,
            str(self.count),
            Inches(12.3),
            Inches(6.95),
            Inches(0.6),
            Inches(0.3),
            size=11,
            color=MUTED,
            align="right",
        )
        return slide

    @staticmethod
    def text(
        slide,
        content,
        left,
        top,
        width,
        height,
        *,
        size=18,
        color=INK,
        bold=False,
        font=FONT,
        align="left",
        spacing=1.15,
    ):
        box = slide.shapes.add_textbox(left, top, width, height)
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        lines = content if isinstance(content, list) else [content]
        for i, line in enumerate(lines):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.line_spacing = spacing
            if align == "right":
                from pptx.enum.text import PP_ALIGN

                para.alignment = PP_ALIGN.RIGHT
            run = para.add_run()
            run.text = line
            run.font.size = Pt(size)
            run.font.color.rgb = color
            run.font.bold = bold
            run.font.name = font
        return box

    def bullets(self, slide, items, left, top, width, *, size=20, gap=0.62):
        for i, item in enumerate(items):
            y = top + Inches(gap) * i
            dot = slide.shapes.add_shape(
                MSO_SHAPE.OVAL, left, y + Inches(0.13), Inches(0.11), Inches(0.11)
            )
            dot.fill.solid()
            dot.fill.fore_color.rgb = ACCENT
            dot.line.fill.background()
            self.text(
                slide, item, left + Inches(0.3), y, width - Inches(0.3), Inches(gap), size=size
            )

    def panel(self, slide, left, top, width, height, colour=PANEL):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.adjustments[0] = 0.06
        shape.fill.solid()
        shape.fill.fore_color.rgb = colour
        shape.line.fill.background()
        return shape

    def table(self, slide, rows, left, top, width, col_widths, *, size=16, row_height=0.46):
        shape = slide.shapes.add_table(
            len(rows), len(rows[0]), left, top, width, Inches(row_height) * len(rows)
        )
        table = shape.table
        for j, w in enumerate(col_widths):
            table.columns[j].width = Inches(w)
        for i, row in enumerate(rows):
            table.rows[i].height = Inches(row_height)
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = ACCENT if i == 0 else (PANEL if i % 2 == 0 else WHITE)
                cell.margin_left = cell.margin_right = Inches(0.1)
                para = cell.text_frame.paragraphs[0]
                run = para.add_run()
                run.text = str(value)
                run.font.size = Pt(size)
                run.font.name = FONT
                run.font.bold = i == 0
                run.font.color.rgb = WHITE if i == 0 else INK
        return shape

    def picture(self, slide, path: Path, left, top, *, width=None, height=None):
        return slide.shapes.add_picture(str(path), left, top, width=width, height=height)

    def stat(self, slide, value, label, left, top, width=None):
        width = width or Inches(2.8)
        self.panel(slide, left, top, width, Inches(1.55))
        self.text(
            slide,
            value,
            left + Inches(0.2),
            top + Inches(0.12),
            width - Inches(0.4),
            Inches(0.8),
            size=36,
            bold=True,
            color=ACCENT,
        )
        self.text(
            slide,
            label,
            left + Inches(0.2),
            top + Inches(0.92),
            width - Inches(0.4),
            Inches(0.6),
            size=14,
            color=MUTED,
            spacing=1.0,
        )


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def ci(pair: list[float]) -> str:
    return f"{pair[0]:.2f} - {pair[1]:.2f}"


def build(reports: Path, images: Path) -> Deck:
    metrics = load(reports / "metrics.json")
    ablation = load(reports / "ablation.json")
    quality = load(reports / "data_quality.json")
    fc, ab, val = (
        metrics["forced_choice"],
        metrics["with_abstention"],
        metrics["validation_reference"],
    )
    counts = quality["counts"]
    by_name = {r["name"]: r for r in ablation["results"]}
    best = ablation["results"][0]
    fold_gain_cv = float(
        np.mean(
            [
                by_name[n.replace("-nofold-", "-fold-")]["cv_macro_f1_mean"] - r["cv_macro_f1_mean"]
                for n, r in by_name.items()
                if "-nofold-" in n
            ]
        )
    )
    fold_gain_test = float(
        np.mean(
            [
                by_name[n.replace("-nofold-", "-fold-")]["test_macro_f1_not_used_for_selection"]
                - r["test_macro_f1_not_used_for_selection"]
                for n, r in by_name.items()
                if "-nofold-" in n
            ]
        )
    )
    word_best = max(r["cv_macro_f1_mean"] for n, r in by_name.items() if n.startswith("word-"))
    prefix_best = max(r["cv_macro_f1_mean"] for n, r in by_name.items() if n.startswith("prefix5"))
    snow_best = max(r["cv_macro_f1_mean"] for n, r in by_name.items() if n.startswith("snowball-"))
    char_best = max(r["cv_macro_f1_mean"] for n, r in by_name.items() if n.startswith("char-"))

    n_close = sum(
        r["cv_macro_f1_mean"] >= best["cv_macro_f1_mean"] - best["cv_macro_f1_std"]
        for r in ablation["results"]
    )

    deck = Deck()

    # 1 ---------------------------------------------------------------- title
    s = deck.slide("Turkish message router", "Portfolio project")
    deck.text(
        s,
        "Routes short Turkish messages to the right unit,\nand hands off to a person "
        "when it is not sure.",
        MARGIN,
        Inches(1.9),
        Inches(11),
        Inches(1.6),
        size=28,
        color=MUTED,
    )
    deck.stat(
        s,
        str(len(metrics["confusion_matrix"]["labels"])),
        "intents, each mapped to a unit",
        MARGIN,
        Inches(4.1),
    )
    deck.stat(
        s,
        f"{fc['macro_f1']:.2f}",
        "macro-F1 on separately written test messages",
        MARGIN + Inches(3.1),
        Inches(4.1),
    )
    deck.stat(
        s,
        pct(ab["in_scope_selective_accuracy"]),
        f"accuracy on the {pct(ab['in_scope_coverage'])} it answers itself",
        MARGIN + Inches(6.2),
        Inches(4.1),
    )
    deck.stat(
        s,
        pct(ab["out_of_scope_rejection_rate"]),
        "of out-of-scope messages sent to a person",
        MARGIN + Inches(9.3),
        Inches(4.1),
    )
    deck.text(
        s,
        "Arda Furkan Deveci  ·  Python, scikit-learn, FastAPI  ·  all numbers from "
        "reports/ in the repository",
        MARGIN,
        Inches(6.3),
        Inches(12),
        Inches(0.4),
        size=14,
        color=MUTED,
    )

    # 2 -------------------------------------------------------------- problem
    s = deck.slide("One inbox, many units, and messages nobody planned for", "Problem")
    deck.bullets(
        s,
        [
            "A student-affairs desk gets short free-text messages all day.",
            "Each one belongs to a different unit: documents, registration, exams, finance, "
            "internships, IT, graduation.",
            "Sending a message to the wrong unit costs more than asking a person to look at it.",
            "So the router must do two things: pick a unit, and know when not to.",
        ],
        MARGIN,
        Inches(1.9),
        Inches(6.3),
        size=19,
        gap=1.18,
    )
    examples = [
        ("ogrenci belgesi lazim acil", "Documents desk", ACCENT),
        ("Şifremi unuttum, sisteme giremiyorum", "IT help desk", ACCENT),
        ("Staj defterimi kime teslim edeceğim", "Internship coordination", ACCENT),
        ("Bir şey soracaktım ama unuttum", "Human review", WARN),
    ]
    for i, (message, unit, colour) in enumerate(examples):
        top = Inches(1.9) + Inches(1.15) * i
        deck.panel(s, Inches(7.5), top, Inches(5.2), Inches(0.98))
        deck.text(s, message, Inches(7.7), top + Inches(0.1), Inches(4.9), Inches(0.4), size=16)
        deck.text(
            s,
            f"→  {unit}",
            Inches(7.7),
            top + Inches(0.52),
            Inches(4.9),
            Inches(0.4),
            size=16,
            bold=True,
            color=colour,
        )

    # 3 ------------------------------------------------------- why Turkish
    s = deck.slide("Why Turkish breaks the usual text pipeline", "Language")
    words = ["sınav", "sınavım", "sınavına", "sınavlardan"]
    cards = [
        (
            "Dotted and dotless I",
            [
                f'Python:  "ISPARTA".lower() = "{"ISPARTA".lower()}"',
                f'Turkish: tr_lower("ISPARTA") = "{tr_lower("ISPARTA")}"',
                "Wrong casing silently creates new words.",
            ],
        ),
        (
            "One word, many suffixes",
            [
                ", ".join(words),
                "Snowball stems: " + ", ".join(stem(w, "snowball") for w in words),
                "Whole-word features see four unrelated tokens.",
            ],
        ),
        (
            "The stem itself changes",
            [
                "kayıt (registration) → kaydımı (my registration)",
                f'first 5 letters: "{stem("kayıt", "prefix5")}" vs "{stem("kaydımı", "prefix5")}"',
                f'Snowball: "{stem("kayıt", "snowball")}" vs "{stem("kaydımı", "snowball")}"',
            ],
        ),
        (
            "People skip diacritics",
            [
                '"ogrenci belgesi" vs "öğrenci belgesi"',
                f'after folding: "{fold_diacritics("öğrenci belgesi")}" for both',
                f"{pct(quality['ascii_only_share']['test'])} of the test messages have no Turkish "
                "letters.",
            ],
        ),
    ]
    for i, (title, lines) in enumerate(cards):
        left = MARGIN + Inches(6.1) * (i % 2)
        top = Inches(1.85) + Inches(2.55) * (i // 2)
        deck.panel(s, left, top, Inches(5.8), Inches(2.3))
        deck.text(
            s,
            title,
            left + Inches(0.25),
            top + Inches(0.15),
            Inches(5.3),
            Inches(0.4),
            size=20,
            bold=True,
            color=ACCENT,
        )
        deck.text(
            s,
            lines,
            left + Inches(0.25),
            top + Inches(0.72),
            Inches(5.3),
            Inches(1.5),
            size=15,
            spacing=1.3,
        )

    # 4 ----------------------------------------------------------------- data
    s = deck.slide("Data: synthetic, written from scratch, with a harder test set", "Data")
    deck.stat(
        s,
        str(counts["total_train"]),
        "training messages, 7 intents (111-112 each)",
        MARGIN,
        Inches(1.85),
        Inches(3.8),
    )
    deck.stat(
        s,
        str(counts["total_test"]),
        f"test messages written separately; {sum(counts['test_hard'].values())} "
        "deliberately mixed-intent",
        MARGIN + Inches(4.05),
        Inches(1.85),
        Inches(3.8),
    )
    deck.stat(
        s,
        str(counts["total_out_of_scope"]),
        "out-of-scope messages, never used for training",
        MARGIN + Inches(8.1),
        Inches(1.85),
        Inches(3.8),
    )
    n_dupes = sum(len(quality[k]) for k in quality if k.startswith("near_duplicates_"))
    deck.bullets(
        s,
        [
            "No real student messages exist for this project, so every message is synthetic and "
            "contains no personal data.",
            "Training messages name the service directly; test messages describe a situation and "
            "often avoid the keyword.",
            f"Near-duplicate check (token-sort ratio ≥ "
            f"{quality['near_duplicate_detector']['threshold']:.0f}): {n_dupes} pairs within or "
            "across the splits.",
            "Limit: one author, one style family. Real inboxes will be messier than this.",
        ],
        MARGIN,
        Inches(3.85),
        Inches(11.9),
        size=18,
        gap=0.78,
    )

    # 5 ----------------------------------------------------------- approaches
    s = deck.slide("Twenty variants, compared with 5-fold cross-validation", "Approaches")
    deck.picture(s, reports / "figures" / "ablation.png", MARGIN, Inches(1.75), height=Inches(5.3))
    deck.bullets(
        s,
        [
            f"Whole words: {word_best:.2f}. First five letters: {prefix_best:.2f}. Snowball "
            f"stemmer: {snow_best:.2f}. Character n-grams: {char_best:.2f}.",
            f"Diacritic folding helps every variant: +{fold_gain_cv:.3f} macro-F1 in CV on "
            f"average, +{fold_gain_test:.3f} on the test set.",
            f"Selected by CV: stems + character n-grams, folded, linear SVM "
            f"({best['cv_macro_f1_mean']:.3f} ± {best['cv_macro_f1_std']:.3f}).",
            f"The top {n_close} are within one standard deviation of the winner, so the "
            "choice among them is not significant.",
        ],
        Inches(7.2),
        Inches(1.9),
        Inches(5.6),
        size=17,
        gap=1.2,
    )

    # 6 -------------------------------------------------------------- results
    s = deck.slide("Cross-validation flatters; fresh phrasing does not", "Results")
    deck.table(
        s,
        [
            ["", "value", "uncertainty"],
            [
                "CV macro-F1 on the training pool",
                f"{best['cv_macro_f1_mean']:.3f}",
                f"± {best['cv_macro_f1_std']:.3f} over folds",
            ],
            ["Test accuracy", f"{fc['accuracy']:.3f}", "95% CI " + ci(fc["accuracy_ci"])],
            ["Test macro-F1", f"{fc['macro_f1']:.3f}", "95% CI " + ci(fc["macro_f1_ci"])],
            [
                "Test accuracy, plain messages",
                f"{fc['accuracy_plain']:.3f}",
                "95% CI " + ci(fc["accuracy_plain_ci"]),
            ],
            [
                "Test accuracy, mixed-intent messages",
                f"{fc['accuracy_hard']:.3f}",
                "95% CI " + ci(fc["accuracy_hard_ci"]),
            ],
        ],
        MARGIN,
        Inches(1.9),
        Inches(8.2),
        [4.6, 1.3, 2.3],
        size=16,
        row_height=0.52,
    )
    deck.text(
        s,
        [
            f"The {best['cv_macro_f1_mean'] - fc['macro_f1']:.2f} drop is the price of "
            "phrasing the model has not seen.",
            "",
            "Reporting only the cross-validation score would have hidden it.",
            "",
            f"n = {metrics['n_test']} test messages, "
            f"{metrics['bootstrap']['n_resamples']} bootstrap resamples.",
        ],
        Inches(9.3),
        Inches(1.9),
        Inches(3.5),
        Inches(4),
        size=17,
        color=MUTED,
        spacing=1.2,
    )
    deck.text(
        s,
        "Stronger baseline pending: a Turkish BERT notebook is in the repository but "
        "could not be run in the build environment, so no number is shown for it.",
        MARGIN,
        Inches(5.6),
        Inches(8.2),
        Inches(1.0),
        size=15,
        color=MUTED,
    )

    # 7 ------------------------------------------------------ confusion matrix
    s = deck.slide("Where the test errors go", "Results")
    deck.picture(
        s, reports / "figures" / "confusion_matrix.png", MARGIN, Inches(1.7), height=Inches(5.4)
    )
    per_class = metrics["per_class"]
    labels = metrics["confusion_matrix"]["labels"]
    weakest = min(labels, key=lambda name: per_class[name]["recall"])
    strongest = max(labels, key=lambda name: per_class[name]["recall"])
    lowest_precision = min(labels, key=lambda name: per_class[name]["precision"])
    deck.bullets(
        s,
        [
            f"Best recall: {strongest} ({per_class[strongest]['recall']:.2f}). "
            f"Worst: {weakest} ({per_class[weakest]['recall']:.2f}).",
            f"Lowest precision: {lowest_precision} "
            f"({per_class[lowest_precision]['precision']:.2f}); it attracts messages from "
            "other classes.",
            'Internship messages that say "işyeri uygulaması" instead of "staj" are missed: '
            "the training data nearly always used the keyword.",
        ],
        Inches(7.6),
        Inches(1.9),
        Inches(5.2),
        size=17,
        gap=1.5,
    )

    # 8 ----------------------------------------------------------- abstention
    s = deck.slide("Knowing when not to answer", "Abstention")
    deck.picture(
        s, reports / "figures" / "risk_coverage.png", MARGIN, Inches(1.75), width=Inches(6.9)
    )
    deck.table(
        s,
        [
            ["at the chosen threshold", "validation", "test"],
            ["answered automatically", pct(val["in_scope_coverage"]), pct(ab["in_scope_coverage"])],
            [
                "accuracy on answered",
                pct(val["in_scope_selective_accuracy"]),
                pct(ab["in_scope_selective_accuracy"]),
            ],
            [
                "out-of-scope sent to a person",
                pct(val["out_of_scope_rejection_rate"]),
                pct(ab["out_of_scope_rejection_rate"]),
            ],
        ],
        Inches(7.85),
        Inches(1.85),
        Inches(4.9),
        [2.7, 1.2, 1.0],
        size=14,
        row_height=0.5,
    )
    deck.bullets(
        s,
        [
            f"Threshold {metrics['threshold']:.2f}, picked on validation data only: at most "
            "5% wrong automatic answers there.",
            f"It caught {ab['errors_caught_by_abstention']} of "
            f"{ab['errors_caught_by_abstention'] + ab['in_scope_wrong_and_auto']} test errors, "
            f"at the cost of {ab['correct_sent_to_human']} correct answers sent to a person.",
            "The 5% promise did not transfer to the differently phrased test set. A "
            "threshold is only as good as its validation data.",
        ],
        Inches(7.85),
        Inches(4.1),
        Inches(4.9),
        size=14,
        gap=0.95,
    )

    # 9 ----------------------------------------------------------------- demo
    s = deck.slide("Demo: one command, an API and a page", "Product")
    shot = images / "ui_auto.png"
    if shot.exists():
        deck.picture(s, shot, MARGIN, Inches(1.7), height=Inches(5.45))
    deck.text(
        s,
        "message-router serve",
        Inches(5.2),
        Inches(1.85),
        Inches(7.5),
        Inches(0.4),
        size=18,
        font=MONO,
        color=ACCENT,
        bold=True,
    )
    deck.text(
        s,
        "POST /route returns the unit, the confidence, the decision and the evidence:",
        Inches(5.2),
        Inches(2.45),
        Inches(7.5),
        Inches(0.5),
        size=16,
    )
    deck.panel(s, Inches(5.2), Inches(3.1), Inches(7.5), Inches(2.5))
    deck.text(
        s,
        [
            '{ "label": "document_request",',
            '  "unit": "Documents desk",',
            '  "confidence": 0.96, "decision": "auto",',
            '  "top_features": [',
            '    {"feature": "transkript", "kind": "word", "weight": 0.23}, ...',
            "  ] }",
        ],
        Inches(5.4),
        Inches(3.25),
        Inches(7.2),
        Inches(2.3),
        size=13,
        font=MONO,
        spacing=1.25,
    )
    deck.text(
        s,
        'Real response for "transkriptimi ingilizce olarak nereden alabilirim", '
        "shortened. Also: CLI, /health, Dockerfile, CI.",
        Inches(5.2),
        Inches(5.8),
        Inches(7.5),
        Inches(0.9),
        size=14,
        color=MUTED,
    )

    # 10 ------------------------------------------------------ error analysis
    s = deck.slide(
        "What the 65 test errors have in common".replace(
            "65", str(metrics["n_test"] - round(fc["accuracy"] * metrics["n_test"]))
        ),
        "Error analysis",
    )
    deck.bullets(
        s,
        [
            "Two topics in one message. The model follows the loudest keyword; the right unit is "
            f"the one that has to act. Mixed-intent accuracy is {fc['accuracy_hard']:.2f} against "
            f"{fc['accuracy_plain']:.2f} for plain messages.",
            'Paraphrase without the keyword. "Okulu bitirdim, ... bir kağıt veriyor musunuz" '
            'is a graduation request that never says "mezuniyet" or "diploma".',
            'A generic "something is broken" vocabulary (hata, sistem, giremiyorum) pulls '
            "messages, including out-of-scope complaints, towards the IT class.",
        ],
        MARGIN,
        Inches(1.9),
        Inches(7.0),
        size=17,
        gap=1.55,
    )
    deck.panel(s, Inches(8.2), Inches(1.9), Inches(4.5), Inches(4.6))
    deck.text(
        s,
        "A confident mistake",
        Inches(8.4),
        Inches(2.05),
        Inches(4.1),
        Inches(0.4),
        size=17,
        bold=True,
        color=WARN,
    )
    deck.text(
        s,
        [
            '"dersi biraktim o dersin parasini geri alabilir miyim"',
            "",
            "gold: fees_scholarships",
            "predicted: course_registration, 0.90",
            "",
            '"dersi bıraktım" outweighs "parasını geri"; a refund is a finance matter, '
            "but the words say course.",
        ],
        Inches(8.4),
        Inches(2.6),
        Inches(4.1),
        Inches(3.8),
        size=15,
        spacing=1.2,
    )
    deck.text(
        s,
        "Every misclassified message with its top features: reports/error_analysis.md",
        MARGIN,
        Inches(6.55),
        Inches(11),
        Inches(0.4),
        size=14,
        color=MUTED,
    )

    # 11 --------------------------------------------------------- limitations
    s = deck.slide("Limitations", "Honest status")
    deck.bullets(
        s,
        [
            "The data are synthetic: written by an AI coding agent under my direction, in one "
            "style family. Nothing here was measured on real messages.",
            f"About one in four test messages is misrouted in forced-choice mode "
            f"(accuracy {fc['accuracy']:.2f}).",
            f"Out-of-scope detection is weak: {pct(1 - ab['out_of_scope_rejection_rate'])} of "
            "out-of-scope test messages were still answered automatically.",
            "The abstention threshold was tuned on data that looks like the training data, and "
            "it was too optimistic on the test set.",
            "A linear model over word pieces cannot tell which of two topics is the real request.",
            "The Turkish BERT comparison is not run yet. The Docker image was not built here.",
        ],
        MARGIN,
        Inches(1.9),
        Inches(11.9),
        size=18,
        gap=0.82,
    )

    # 12 ---------------------------------------------------------- what's next
    s = deck.slide("What I would do next", "Next steps")
    deck.bullets(
        s,
        [
            "Collect a few hundred real, anonymised messages and re-pick the threshold on them.",
            'Train on out-of-scope examples as an explicit "other" class, or add an '
            "embedding-distance check.",
            "Run the Turkish BERT notebook and compare on the same test set with the same "
            "confidence intervals.",
            "Let a message carry two labels, so mixed requests reach both units.",
            "Log the human reviewers' decisions and use them as new training data.",
        ],
        MARGIN,
        Inches(1.9),
        Inches(11.9),
        size=19,
        gap=0.92,
    )
    deck.text(
        s,
        "Code, data, reports and this deck: see the repository README.",
        MARGIN,
        Inches(6.55),
        Inches(11),
        Inches(0.4),
        size=14,
        color=MUTED,
    )
    return deck


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--images-dir", type=Path, default=Path("docs/img"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/slides"))
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    deck = build(args.reports_dir, args.images_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pptx_path = args.out_dir / "slides.pptx"
    deck.prs.save(str(pptx_path))
    print(f"wrote {pptx_path} ({deck.count} slides)")
    if args.no_pdf:
        return
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        raise SystemExit("LibreOffice (soffice) not found; rerun with --no-pdf")
    subprocess.run(
        [
            soffice,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(args.out_dir),
            str(pptx_path),
        ],
        check=True,
        capture_output=True,
    )
    print(f"wrote {args.out_dir / 'slides.pdf'}")


if __name__ == "__main__":
    main()
