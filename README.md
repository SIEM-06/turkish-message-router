# turkish-message-router

Routes short Turkish messages to the unit that should handle them, and hands the message to a
person when the model is not confident enough.

The running example is a university student-affairs desk with seven kinds of request
(documents, course registration, exams, fees and scholarships, internships, IT access,
graduation). The same code works for any organisation that can supply labelled messages.

![Web UI: a message routed automatically, with confidence and the evidence behind it](docs/img/ui_auto.png)

## Try it in 30 seconds

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
message-router train --from-ablation reports/ablation.json   # under a minute on a 4-core CPU
message-router predict "ogrenci belgesi lazim acil" "Yarın hava nasıl olacak?"
message-router serve                                          # http://127.0.0.1:8000
```

Real output of the `predict` line above:

```text
'ogrenci belgesi lazim acil'
  -> Documents desk  (best guess: document_request, confidence 0.97, threshold 0.54)
  why: ogrenci␣belges +0.28, belges +0.13, ogrenci +0.11, laz +0.07, ␣belg +0.06, belg +0.06
'Yarın hava nasıl olacak?'
  -> HUMAN REVIEW  (best guess: exams, confidence 0.37, threshold 0.54)
  why: av +0.08, na +0.04, nasil -0.03, ava␣ +0.02, va␣ +0.02, ava +0.02
```

And the API (response shortened, `probabilities` and three more features removed):

```bash
curl -s -X POST localhost:8000/route -H 'Content-Type: application/json' \
     -d '{"text":"transkriptimi ingilizce olarak nereden alabilirim"}'
```

```json
{"label": "document_request", "label_title": "Document request", "label_title_tr": "Belge talebi",
 "unit": "Documents desk", "confidence": 0.9601, "decision": "auto", "threshold": 0.5449,
 "top_features": [{"feature": "transkript", "kind": "word", "weight": 0.2275},
                  {"feature": "alabilir", "kind": "word", "weight": 0.0872},
                  {"feature": "ingiliz", "kind": "word", "weight": 0.0603}]}
```

## What problem it solves

A shared inbox gets free-text messages that belong to different units. Reading and forwarding
them by hand is slow; forwarding them automatically to the wrong unit is worse. So the router
has two jobs: pick a unit, and recognise when it should not pick one. Every answer comes with a
calibrated confidence, an `auto` / `human_review` decision, and the text features that drove it.

Turkish makes the text side harder than it looks:

| Issue | Example | What the code does |
|---|---|---|
| Dotted / dotless I | `"ISPARTA".lower()` is `"isparta"` in Python, but Turkish needs `"ısparta"` | `tr_lower` applies Turkish casing |
| Suffix chains | `sınav`, `sınavım`, `sınavına`, `sınavlardan` | Snowball Turkish stemmer and character n-grams |
| The stem itself changes | `kayıt` becomes `kaydımı`; "first five letters" gives `kayıt` vs `kaydı` | character n-grams still overlap |
| Missing diacritics | people type `ogrenci belgesi` for `öğrenci belgesi` | optional diacritic folding maps both to one form |

## Architecture

```mermaid
flowchart LR
    M[Message] --> N["Normalise<br/>Turkish lowercase,<br/>fold diacritics"]
    N --> W["Snowball stems<br/>TF-IDF 1-2 grams"]
    N --> C["Character n-grams<br/>TF-IDF 2-5, word-bounded"]
    W --> S["Linear SVM<br/>+ sigmoid calibration"]
    C --> S
    S --> P{"confidence >=<br/>threshold?"}
    P -- yes --> A["auto: route to unit<br/>+ top features"]
    P -- no --> H["human_review queue<br/>+ best guess"]
```

More detail, including the training and evaluation flow: [docs/architecture.md](docs/architecture.md).

## Results

All numbers below are produced by `make all` and stored under [`reports/`](reports/).
The test set was written separately from the training messages, in a different phrasing style
(see [docs/DATA.md](docs/DATA.md)); 98 of its 294 messages deliberately mix two topics.

**Headline: cross-validation says 0.96, separately written messages say 0.78.** I report both
because the gap is the most useful thing this project measured.

| Selected model (`snowball+char`, folded, linear SVM) | Value | Uncertainty |
|---|---|---|
| 5-fold CV macro-F1, training pool (778 messages) | 0.956 | ± 0.011 over folds |
| Test accuracy (294 messages) | 0.779 | 95% CI 0.731 - 0.827 |
| Test macro-F1 | 0.776 | 95% CI 0.726 - 0.822 |
| Test accuracy, plain messages (196) | 0.821 | 95% CI 0.765 - 0.872 |
| Test accuracy, mixed-intent messages (98) | 0.694 | 95% CI 0.602 - 0.776 |
| Turkish BERT (`dbmdz/bert-base-turkish-cased`) on the same split | pending | notebook not run yet, see Status |

Confidence intervals are percentile bootstrap with 2000 resamples
([reports/metrics.json](reports/metrics.json), [reports/classification_report.md](reports/classification_report.md)).

### Preprocessing ablation (5-fold CV macro-F1, best classifier per row)

| Features | Without folding | With diacritic folding |
|---|---|---|
| Whole words | 0.850 | 0.867 |
| First five letters (the original trick) | 0.926 | 0.937 |
| Snowball Turkish stemmer | 0.933 | 0.944 |
| Character n-grams | 0.942 | 0.955 |
| Stems + character n-grams | 0.947 | **0.956** |

Folding diacritics helped every one of the ten pairs: +0.010 macro-F1 on average in
cross-validation and +0.032 on the test set. The top five of the twenty variants are within one
standard deviation of the winner, so the ranking among them is not significant. Full table:
[reports/ablation.md](reports/ablation.md).

![Ablation](reports/figures/ablation.png)

### Abstention: knowing when not to answer

The threshold (0.545) was chosen on validation data only: the lowest confidence at which at
most 5% of automatically answered validation messages were wrong. Validation data are
out-of-fold predictions for the training pool plus half of the out-of-scope set.

| At the chosen threshold | Validation | Held-out test (95% CI) |
|---|---|---|
| In-scope messages answered automatically | 94.0% | 75.5% (70.8 - 80.3) |
| Accuracy on those answers | 97.8% | 84.2% (79.4 - 88.7) |
| Out-of-scope messages sent to a person | 72.0% | 70.7% (60.0 - 80.0) |
| Wrong among automatic answers, in-scope and out-of-scope mixed | 4.9% | 23.4% (18.2 - 28.9) |

On the test set, abstention caught 30 of the 65 errors and sent 42 correct answers to a person;
35 wrong answers were still routed automatically. The 5% limit that held on validation did not
transfer to differently phrased messages (the last row is also inflated because out-of-scope
messages are 9% of the validation mix and 20% of the test mix). Looking at the test curve after
the fact, a threshold of 0.8 would have given 94.6% accuracy on 37.4% coverage and rejected
93.3% of out-of-scope messages. I did not move the threshold, because choosing it on the test
set would make the reported number meaningless.

![Risk-coverage curve](reports/figures/risk_coverage.png)

What a low-confidence message looks like in the UI:

![Web UI: a message sent to human review](docs/img/ui_human.png)

### Error analysis

[reports/error_analysis.md](reports/error_analysis.md) lists all 65 misclassified test messages
with the features that pushed the model towards the wrong class. Reading them, three patterns
cover most of the list:

1. **Two topics in one message** (30 of the 65). "dersi biraktim o dersin parasini geri
   alabilir miyim" is a refund question, so it belongs to finance, but the model follows
   "dersi bıraktım" to course registration with confidence 0.90.
2. **Paraphrase without the keyword.** "Okulu bitirdim, asıl belgem çıkana kadar işe
   sunabileceğim bir kağıt veriyor musunuz" never says "mezuniyet" or "diploma" and is routed to
   the documents desk. Internship recall is the lowest of all classes (0.64) because the training
   messages nearly always say "staj" and the test messages often say "işyeri uygulaması".
3. **A generic "something is broken" vocabulary** ("hata", "sistem", "giremiyorum") pulls
   messages towards IT. The same effect sends out-of-scope complaints ("Sınıflar çok soğuk,
   kalorifer yanmıyor.") to IT with confidence 0.86.

![Confusion matrix](reports/figures/confusion_matrix.png)

## What makes it more than a notebook

- An installable package with a CLI (`train`, `predict`, `evaluate`, `ablation`, `serve`), a
  FastAPI service (`/health`, `/route`, `/intents`) and a one-page web UI served by the API.
- One command (`make all`, or `python scripts/run_all.py` without make) rebuilds the dataset
  CSVs, runs the ablation, trains, evaluates and regenerates every file under `reports/`.
  Run from a fresh clone, it reproduced the committed metrics exactly.
- The test set is never used for a decision: the model variant is chosen by cross-validation and
  the threshold on validation data.
- 63 tests (text handling, abstention maths, model, API, CLI) that run offline on a small
  fixture dataset, ruff, and a GitHub Actions workflow.
- A [model card](docs/MODEL_CARD.md), a [data sheet](docs/DATA.md), [slides](docs/slides/slides.pdf)
  and a Colab notebook for the transformer comparison.

## Limitations

- **Synthetic data.** All 1,222 messages were written for this project; none comes from a real
  inbox. The numbers describe how the method behaves on this dataset, not how it would behave in
  production.
- About one in four differently phrased messages is misrouted in forced-choice mode.
- Out-of-scope detection is weak: 29% of out-of-scope test messages were answered
  automatically. The model was never shown out-of-scope examples during training, by design,
  and maximum probability alone is a poor novelty signal.
- The threshold was tuned on validation data that resembles the training data and was too
  optimistic on the test set.
- A linear model over stems and character pieces cannot tell which of two topics is the request.
- One label per message; Turkish only; seven intents.

## Status / what is and isn't verified

| Item | Status |
|---|---|
| `pip install -e ".[dev]"`, `ruff check .`, `pytest -q` (63 tests) | run, passing (Python 3.13, Linux) |
| `make all` from a fresh clone | run; metrics identical to the committed reports |
| API and web UI | started locally, `/health`, `/route` and `/` exercised; screenshots in `docs/img/` are real |
| Turkish BERT comparison | **not run.** Hugging Face was unreachable from the build environment. [`notebooks/colab_transformer_baseline.ipynb`](notebooks/colab_transformer_baseline.ipynb) was syntax-checked only; no number from it appears anywhere |
| Docker image | **Dockerfile not built in CI-less environment** (no Docker daemon available); it may need fixes on first build |
| GitHub Actions workflow | written, never executed (the repository had not been pushed when this was written); the action versions (`checkout@v4`, `setup-python@v5`) could not be checked against the latest releases |
| Python 3.11 / 3.12, Windows, macOS | not tested |
| Real messages | never evaluated |

## Repository layout

```text
src/message_router/   text.py (Turkish normalisation, stemming), model.py, abstention.py,
                      metrics.py, experiments.py, plots.py, api.py, cli.py, static/index.html
app/main.py           uvicorn entry point for the demo
scripts/              build_dataset.py, run_all.py, build_slides.py
data/                 raw message files and the generated CSVs (synthetic, MIT)
reports/              metrics, ablation, error analysis, figures (all generated)
docs/                 architecture, model card, data sheet, slides, Turkish explainer
notebooks/            Colab notebook for the Turkish BERT baseline
tests/                pytest suite
```

## How this was built

Started as a university course project; rebuilt from scratch as a standalone tool.
Designed and directed by me; implemented with AI coding agents (Claude Code) orchestrated
through my own skill library (https://github.com/SIEM-06/claude-profession-skills).
The dataset was also written by the AI agent under my direction, which is one reason I treat
the results as a test of the method rather than of real-world accuracy.

## Licence

Code and data: MIT, Copyright (c) 2026 Arda Furkan Deveci. See [LICENSE](LICENSE).
