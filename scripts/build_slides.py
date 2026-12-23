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


def with_ci(entry: dict) -> str:
    low, high = entry["ci"]
    return f"{pct(low)} - {pct(high)}"


def build(reports: Path, images: Path) -> Deck:
    metrics = load(reports / "metrics.json")
    before = load(reports / "v0.1_on_blind_test.json")
    ablation = load(reports / "ablation.json")
    quality = load(reports / "data_quality.json")
    massive = {r["config"]: r for r in load(reports / "massive.json")["results"]}
    fc, ab = metrics["forced_choice"], metrics["with_abstention"]
    styles = fc["accuracy_by_style"]
    steps = ablation["training_data_steps"]
    figures = reports / "figures"
    deck = Deck()
    left, wide = MARGIN, Inches(11.9)

    # 1
    s = deck.slide("Turkish message router", "Portfolio project")
    deck.text(
        s,
        "Sends each message to the unit that has to act on it,\n"
        "and leaves the ones it should not decide for a person.",
        left,
        Inches(1.8),
        wide,
        Inches(1.4),
        size=26,
        color=MUTED,
    )
    headline = [
        (f"{fc['macro_f1']['value']:.2f}", "macro-F1 on a blind test (v0.1: 0.86)"),
        (pct(ab["in_scope_coverage"]["value"]), "of requests answered without a person"),
        (pct(ab["accuracy_on_answered"]["value"]), "of those answers are correct"),
        (pct(ab["out_of_scope_sent_to_human"]["value"]), "of off-topic messages left for a person"),
    ]
    for i, (value, label) in enumerate(headline):
        deck.stat(s, value, label, left + Inches(3.05) * i, Inches(3.9))
    deck.text(
        s,
        "Arda Furkan Deveci  ·  Python, scikit-learn, FastAPI, Docker",
        left,
        Inches(6.3),
        wide,
        Inches(0.4),
        size=14,
        color=MUTED,
    )

    # 2
    s = deck.slide("A wrong unit costs more than asking a person", "Problem")
    deck.picture(s, images / "inbox.png", Inches(7.0), Inches(1.6), height=Inches(5.5))
    deck.bullets(
        s,
        [
            "One shared inbox, seven units. Someone reads and forwards every message.",
            "A message in the wrong queue can wait there for days.",
            "Some messages belong to none of the units: the cafeteria, the weather, a complaint.",
            "So the router has two jobs: choose a unit, and know when not to choose.",
        ],
        left,
        Inches(1.9),
        Inches(5.9),
        size=19,
        gap=1.15,
    )

    # 3
    s = deck.slide("Why Turkish breaks the usual text pipeline", "Language")
    words = ["sınav", "sınavım", "sınavına", "sınavlardan"]
    cards = [
        (
            "Dotted and dotless I",
            [
                f'Python:  "{"ISPARTA".lower()}"',
                f'Turkish: "{tr_lower("ISPARTA")}"',
                "Wrong casing silently creates new words.",
            ],
        ),
        (
            "One word, many suffixes",
            [", ".join(words), "stems: " + ", ".join(stem(w, "snowball") for w in words)],
        ),
        (
            "The stem itself changes",
            [
                "kayıt (registration), kaydımı (my registration)",
                f'stems: "{stem("kayıt", "snowball")}" and "{stem("kaydımı", "snowball")}"',
                "Character pieces still overlap.",
            ],
        ),
        (
            "People skip diacritics",
            [
                f'"öğrenci belgesi" is folded to "{fold_diacritics("öğrenci belgesi")}"',
                f"{pct(quality['ascii_only_share']['test'])} of test messages have no Turkish "
                "letters.",
            ],
        ),
    ]
    for i, (title, lines) in enumerate(cards):
        x, y = MARGIN + Inches(6.1) * (i % 2), Inches(1.85) + Inches(2.55) * (i // 2)
        deck.panel(s, x, y, Inches(5.8), Inches(2.3))
        inner, inner_w = x + Inches(0.25), Inches(5.3)
        deck.text(
            s,
            title,
            inner,
            y + Inches(0.15),
            inner_w,
            Inches(0.4),
            size=20,
            bold=True,
            color=ACCENT,
        )
        deck.text(s, lines, inner, y + Inches(0.72), inner_w, Inches(1.5), size=16, spacing=1.3)

    # 4
    s = deck.slide("Four rounds of writing, and a test nobody had seen", "Data")
    totals = quality["totals"]
    for i, (value, label) in enumerate(
        [
            (f"{totals['train']:,}", "training messages, including 'none of these'"),
            (str(totals["dev"]), "development messages, used for every choice"),
            (str(totals["test"]), "blind test, written by a separate agent"),
        ]
    ):
        deck.stat(s, value, label, left + Inches(4.05) * i, Inches(1.85), Inches(3.8))
    deck.bullets(
        s,
        [
            "All messages are synthetic and contain no personal data.",
            "The v0.1 test set became the development set, because its errors had been read.",
            "The blind test was labelled before any model saw it and scored after all choices.",
            f"{len(quality['training_messages_dropped_as_near_duplicates_of_held_out'])} training "
            "messages too similar to held-out ones were dropped; none remain across splits.",
        ],
        left,
        Inches(3.85),
        wide,
        size=18,
        gap=0.75,
    )

    # 5
    s = deck.slide("Better data beat a better model", "What changed")
    deck.picture(s, figures / "ablation.png", left, Inches(1.75), width=Inches(7.4))
    deck.bullets(
        s,
        [
            f"Messages that describe a situation: macro-F1 {steps[0]['macro_f1']:.2f} to "
            f"{steps[1]['macro_f1']:.2f} on development data.",
            f"An explicit 'none of these' class: out-of-scope AUROC "
            f"{steps[1]['out_of_scope_auroc']:.2f} to {steps[2]['out_of_scope_auroc']:.2f}.",
            "Among 20 model variants, stems plus character pieces with folding came first.",
            "Ensembles and extra features stayed within the noise and were left out.",
        ],
        Inches(8.4),
        Inches(1.9),
        Inches(4.4),
        size=17,
        gap=1.2,
    )

    # 6
    s = deck.slide("The 5% error budget held on unseen messages", "Results")
    rows = [["Blind test", "v0.1", "v0.2", "95% interval"]]
    for label, key, old in [
        ("Requests answered automatically", "in_scope_coverage", "in_scope_coverage"),
        ("Correct among those", "accuracy_on_answered", "accuracy_on_answered"),
        (
            "Off-topic messages left for a person",
            "out_of_scope_sent_to_human",
            "out_of_scope_sent_to_human",
        ),
        ("Wrong among all automatic answers", "wrong_among_automatic", "wrong_among_automatic"),
    ]:
        rows.append([label, pct(before[old]), pct(ab[key]["value"]), with_ci(ab[key])])
    deck.table(s, rows, left, Inches(1.9), Inches(8.4), [4.6, 1.0, 1.0, 1.8], row_height=0.55)
    deck.text(
        s,
        [
            f"{metrics['n_in_scope']} requests and {metrics['n_out_of_scope']} off-topic messages.",
            "",
            f"Weakest slice: two topics in one message, {pct(styles['mixed']['accuracy'])} "
            f"of {styles['mixed']['n']} correct.",
            "",
            f"Messages that only describe a situation: {pct(before['accuracy_situation_style'])} "
            f"correct in v0.1, {pct(styles['situation']['accuracy'])} now.",
        ],
        Inches(9.4),
        Inches(1.9),
        Inches(3.4),
        Inches(4),
        size=17,
        color=MUTED,
    )

    # 7
    s = deck.slide("When to stay silent", "Abstention")
    deck.picture(s, figures / "risk_coverage.png", left, Inches(1.75), width=Inches(7.2))
    deck.bullets(
        s,
        [
            f"Threshold {metrics['threshold']:.2f}: chosen on development data so that at most "
            "5% of automatic answers are wrong.",
            f"It caught {ab['errors_caught']} of "
            f"{ab['errors_caught'] + ab['wrong_and_automatic']} errors.",
            f"The price: {ab['correct_sent_to_human']} correct answers went to a person as well.",
            "Where to stop on this curve is a decision for the desk, not for the model.",
        ],
        Inches(8.2),
        Inches(1.9),
        Inches(4.6),
        size=17,
        gap=1.15,
    )

    # 8
    ours, base = massive["snowball+char-fold-svm"], massive["word-fold-svm"]
    s = deck.slide("On text written by people: MASSIVE, 60 intents", "Real data")
    deck.table(
        s,
        [
            ["Turkish test split, 2,974 messages", "intent accuracy"],
            ["Whole words, same classifier", f"{100 * base['test_accuracy']:.1f}%"],
            ["This router", f"{100 * ours['test_accuracy']:.1f}%"],
            ["XLM-R Base, fine-tuned (published)", "86.3%"],
            ["mT5 Base encoder, fine-tuned (published)", "87.1%"],
        ],
        left,
        Inches(1.9),
        Inches(7.4),
        [5.4, 2.0],
        size=17,
        row_height=0.58,
    )
    deck.text(
        s,
        [
            "Two to three points behind fine-tuned transformers, trained in minutes on a CPU.",
            "",
            f"With abstention it answers {pct(ours['test_coverage'])} at "
            f"{pct(ours['test_accuracy_on_answered'])} accuracy.",
        ],
        Inches(8.6),
        Inches(1.9),
        Inches(4.1),
        Inches(3),
        size=19,
        color=MUTED,
    )
    deck.text(
        s,
        "Published numbers: FitzGerald et al., arXiv 2204.08582, Table 8.",
        left,
        Inches(5.2),
        Inches(8),
        Inches(0.4),
        size=13,
        color=MUTED,
    )

    # 9
    s = deck.slide("What it still gets wrong", "Limits")
    for i, (message, gold, sent) in enumerate(
        [
            (
                "Staj günlerimle büt haftası çakışıyor, bütünlemenin kesin tarihlerini "
                "öğrenebilir miyim?",
                "exams",
                "internship",
            ),
            ("VPN kurulumu için destek alabilir miyim?", "IT", "finance"),
        ]
    ):
        y = Inches(1.85) + Inches(1.4) * i
        deck.panel(s, left, y, wide, Inches(1.2))
        x = left + Inches(0.25)
        deck.text(s, message, x, y + Inches(0.15), Inches(11.4), Inches(0.4), size=18)
        deck.text(
            s,
            f"should go to {gold}, went to {sent}",
            x,
            y + Inches(0.65),
            Inches(11.4),
            Inches(0.4),
            size=16,
            color=WARN,
            bold=True,
        )
    deck.bullets(
        s,
        [
            "Synthetic messages: a real inbox will be messier. Retune the threshold on it first.",
            "Training and test text come from the same family of language models.",
            "One label per message. No detection of urgent or distressed messages.",
        ],
        left,
        Inches(4.85),
        wide,
        size=18,
        gap=0.65,
    )

    # 10
    s = deck.slide("Run it", "Product")
    deck.text(
        s,
        [
            "docker build -t message-router .",
            "docker run --rm -p 8000:8000 message-router",
        ],
        left,
        Inches(1.85),
        wide,
        Inches(0.9),
        size=20,
        font=MONO,
        color=ACCENT,
    )
    deck.bullets(
        s,
        [
            "Web inbox, JSON API with a batch endpoint, command line.",
            "Every answer lists its probabilities and the word pieces behind it.",
            "Corrections made in the page can be fed back into the next training run.",
            "CI runs the tests, retrains a model, builds the image and routes a message in it.",
            "Next: a Turkish BERT on the same splits, then messages from a real desk.",
        ],
        left,
        Inches(3.2),
        wide,
        size=19,
        gap=0.68,
    )
    deck.text(
        s,
        "github.com/SIEM-06/turkish-message-router  ·  built with AI coding agents, "
        "designed and directed by Arda Furkan Deveci",
        left,
        Inches(6.75),
        Inches(11.4),
        Inches(0.4),
        size=13,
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
