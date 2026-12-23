# turkish-message-router

Reads short Turkish messages, sends each one to the unit that has to act on it, and leaves the
ones it should not decide for a person.

[![CI](https://github.com/SIEM-06/turkish-message-router/actions/workflows/ci.yml/badge.svg)](https://github.com/SIEM-06/turkish-message-router/actions/workflows/ci.yml)

![Fourteen messages sorted into seven units, four of them left for a person](docs/img/inbox.png)

The example is a university student-affairs desk with seven kinds of request: documents, course
registration, exams, fees and scholarships, internships, IT access, graduation. Nothing in the
code is specific to universities. Give it labelled messages from another shared inbox and
retrain.

## How well it works

Measured on a blind test: 360 messages written by a separate agent that never saw the training
data or the model, and scored after every choice had been made.

| | v0.1 | **v0.2** | 95% interval |
|---|---:|---:|---|
| Macro-F1 over the seven intents | 0.857 | **0.964** | 0.939 – 0.984 |
| Requests answered automatically | 79.6% | **86.4%** | 82.2 – 90.4 |
| Correct among those | 93.3% | **98.8%** | 97.2 – 100 |
| Messages for none of the units, left for a person | 53.8% | **90.0%** | 82.9 – 96.0 |
| Wrong among everything answered automatically | 20.0% | **4.4%** | 2.0 – 7.0 |

The router is allowed to be wrong in 5% of its automatic answers. That limit is set on
development data, and it held on the blind test.

All of these messages are synthetic. To check the method on text written by people, the same
pipeline is also trained on the Turkish part of [MASSIVE](https://github.com/alexa/massive), a
public dataset of assistant commands with 60 intents and official splits:

| MASSIVE tr-TR, 2,974 test messages | Intent accuracy |
|---|---:|
| This router (linear model, trains on a CPU in minutes) | **84.2%** (82.9 – 85.5) |
| Whole-word baseline, same classifier | 79.6% |
| XLM-R Base, fine-tuned ([paper](https://arxiv.org/abs/2204.08582), Table 8) | 86.3% |
| mT5 Base encoder, fine-tuned (same table) | 87.1% |

A sparse linear model lands two to three points behind fine-tuned multilingual transformers.
With abstention it answers 74% of the MASSIVE test messages at 95.2% accuracy.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12 or newer
pip install -e .
message-router train --from-ablation reports/ablation.json
message-router serve                                   # http://127.0.0.1:8000
```

or with Docker, which trains the model while building:

```bash
docker build -t message-router . && docker run --rm -p 8000:8000 message-router
```

From the command line:

```text
$ message-router predict "ogrenci belgesi lazim acil" "Sınıflar çok soğuk, kalorifer yanmıyor."
'ogrenci belgesi lazim acil'
  -> Documents desk  (best guess: document_request, confidence 0.98, threshold 0.64)
  why: ogrenci␣belges +0.30, belges +0.13, ogrenci +0.13, elg +0.05, elge +0.05, lge +0.05
'Sınıflar çok soğuk, kalorifer yanmıyor.'
  -> HUMAN REVIEW  (best guess: document_request, confidence 0.01, threshold 0.64, out_of_scope)
  why: sinif +0.03, sini +0.02, ok +0.02, ini +0.02, lar␣ -0.01, miyo -0.01
```

Over HTTP (interactive docs at `/docs`):

```bash
curl -s localhost:8000/route -H 'Content-Type: application/json' \
     -d '{"text":"transkriptimi ingilizce olarak nereden alabilirim"}'
```

```json
{"label": "document_request", "unit": "Documents desk", "confidence": 0.9744,
 "decision": "auto", "threshold": 0.6436, "...": "probabilities and top_features omitted"}
```

`POST /route/batch` takes up to 200 messages at once and is what the web page uses.

## How it works

```mermaid
flowchart LR
    M[Message] --> N["Turkish lowercase<br/>fold ç ğ ı ö ş ü"]
    N --> W["Snowball stems<br/>1-2 word TF-IDF"]
    N --> C["2-5 character<br/>TF-IDF"]
    W --> S["Linear SVM,<br/>calibrated"]
    C --> S
    S --> O{"out of<br/>scope?"}
    O -- yes --> H["for a person"]
    O -- no --> P{"confidence ≥<br/>threshold?"}
    P -- yes --> A["unit + reasons"]
    P -- no --> H
```

Turkish is why there are two feature branches:

| Problem | Example | Answer |
|---|---|---|
| Dotted and dotless i | `"ISPARTA".lower()` gives `isparta`; Turkish needs `ısparta` | own casing function |
| Long suffix chains | `sınav`, `sınavım`, `sınavına`, `sınavlardan` | stemmer |
| The stem changes too | `kayıt` becomes `kaydımı` | character n-grams still overlap |
| People skip diacritics | `ogrenci belgesi` | fold both spellings to one |

### What made the difference between v0.1 and v0.2

The model did not change. The training data did.

![Effect of training data and of model variants](reports/figures/ablation.png)

- v0.1 had only seen messages that name the service ("öğrenci belgesi istiyorum"). It failed on
  messages that describe a situation ("ev sahibi okuduğumu kanıtlayan bir kağıt istiyor"): 60%
  correct on the blind test. Adding 700 situation messages brought that to 97%.
- v0.1 relied on low confidence to spot messages for nobody. Giving the model an explicit
  "none of these" class raised that AUROC from 0.73 to 0.97.
- Bigger ensembles and extra features stayed inside the noise on development data, so they were
  left out. The twenty variants tried are in [reports/ablation.md](reports/ablation.md).

### Learning from corrections

Each message in the web page has a "Wrong unit?" control. Start the server with
`MESSAGE_ROUTER_FEEDBACK_FILE=data/feedback.csv` and corrections are appended to that file;
`message-router train --feedback data/feedback.csv` includes them in the next model. It is off
by default because it stores message text.

## Where it still fails

[reports/error_analysis.md](reports/error_analysis.md) lists every error. Ten of 280 requests
were misrouted, three of them without a person seeing them. Eight of 80 off-topic messages got
through.

- **Two topics in one message** is the weakest slice (86% correct, 35 messages). "Staj
  günlerimle büt haftası çakışıyor…" asks about an exam date and goes to internships.
- **One strong word can win.** "VPN kurulumu için destek alabilir miyim?" goes to finance,
  because *destek* mostly appeared next to scholarships.
- **Confidence is too modest** on the blind test (calibration error 0.14). The router sends 31
  correct answers to a person that it could have kept.
- **Synthetic messages.** Training and blind test were written by the same family of language
  models. A real inbox will be messier; retune the threshold on a few hundred of your own
  messages before relying on the 5% limit.
- One label per message, Turkish only, no detection of urgent or distressed messages.

## Reproduce

```bash
pip install -e ".[dev]"
make all        # dataset, ablation, training, evaluation; or: python scripts/run_all.py
make massive    # MASSIVE benchmark, downloads 40 MB
make test lint
```

Every number above comes from a file in [`reports/`](reports/). Splits: 1,652 training, 441
development, 360 blind test messages, no near-duplicates across them
([docs/DATA.md](docs/DATA.md)).

The Docker image and the web page are built and exercised in CI on every push.
[`notebooks/colab_transformer_baseline.ipynb`](notebooks/colab_transformer_baseline.ipynb)
fine-tunes a Turkish BERT on the same splits; it needs a GPU and **has not been run yet**, so no
result is claimed for it.

More: [model card](docs/MODEL_CARD.md) · [data sheet](docs/DATA.md) ·
[architecture](docs/architecture.md) · [slides](docs/slides/slides.pdf) ·
[Türkçe anlatım](docs/tr/ANLATIM.md)

## How this was built

Started as a university course project and rebuilt from scratch. Designed and directed by me;
implemented with AI coding agents (Claude Code) working through my own
[skill library](https://github.com/SIEM-06/claude-profession-skills). The messages were written
by AI agents under my direction too.

MIT licence, © 2026 Arda Furkan Deveci.
