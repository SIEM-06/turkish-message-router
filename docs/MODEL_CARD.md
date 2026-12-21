# Model card: turkish-message-router v0.1.0

## Overview

| | |
|---|---|
| Task | Single-label intent classification of short Turkish messages, with abstention |
| Model | TF-IDF over Snowball-stemmed word 1-2 grams and character 2-5 grams (diacritics folded), linear SVM, sigmoid calibration (5 folds) |
| Selected by | Highest mean 5-fold cross-validated macro-F1 among 20 variants |
| Output | Intent label, calibrated confidence, `auto` / `human_review` decision, top contributing features |
| Abstention threshold | 0.545, chosen on validation data for at most 5% wrong automatic answers |
| Training data | 778 synthetic Turkish messages, 7 intents (see [DATA.md](DATA.md)) |
| Artefact | Built locally with `message-router train`; not distributed |
| Author | Arda Furkan Deveci |
| Licence | MIT |

## Intended use

- A demonstration of how to build and evaluate a message router for Turkish with an explicit
  "send to a person" path.
- A starting point for an organisation that has its own labelled messages: replace the CSV
  files, rerun `make all`, and read the reports before trusting it.
- A first-pass triage step where every automatic decision can be reviewed or undone and where
  a wrong route costs a delay, not harm.

## Not intended for

- Use on real student or customer messages **as shipped**. The model has only seen synthetic
  messages and seven intents of an imagined student-affairs desk.
- Decisions that affect someone's rights, money, grades or access without a person in the loop.
- Detecting urgent, distressed or abusive messages. It has no such class, and a message of that
  kind may be routed to an ordinary unit with high confidence.
- Languages other than Turkish, long documents, or multi-turn conversations.

## Evaluation data

- 294 held-out in-scope messages written separately from the training pool in a different
  phrasing style; 98 are deliberately mixed-intent.
- 75 out-of-scope messages (the test half of the out-of-scope set).
- Both are synthetic.

## Metrics

All from `reports/metrics.json`, produced by `message-router evaluate`. Intervals are 95%
percentile bootstrap, 2000 resamples, seed 42.

| Forced choice | Value | 95% CI |
|---|---|---|
| Accuracy | 0.779 | 0.731 - 0.827 |
| Macro-F1 | 0.776 | 0.726 - 0.822 |
| Accuracy, plain messages | 0.821 | 0.765 - 0.872 |
| Accuracy, mixed-intent messages | 0.694 | 0.602 - 0.776 |
| Expected calibration error | 0.105 | |

| With abstention (threshold 0.545) | Value | 95% CI |
|---|---|---|
| In-scope coverage | 0.755 | 0.708 - 0.803 |
| Accuracy on answered in-scope messages | 0.842 | 0.794 - 0.887 |
| Out-of-scope messages sent to a person | 0.707 | 0.600 - 0.800 |
| Wrong among automatic answers, in-scope + out-of-scope | 0.234 | 0.182 - 0.289 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| course_registration | 0.732 | 0.976 | 0.837 |
| document_request | 0.762 | 0.762 | 0.762 |
| exams | 0.804 | 0.881 | 0.841 |
| fees_scholarships | 0.806 | 0.690 | 0.744 |
| graduation | 0.806 | 0.690 | 0.744 |
| internship | 0.900 | 0.643 | 0.750 |
| it_access | 0.708 | 0.810 | 0.756 |

For comparison, 5-fold cross-validation on the training pool gives macro-F1 0.956 ± 0.011. The
difference between that and the test score is the effect of phrasing the model has not seen.

Out-of-scope messages sent to a person, by subcategory (test half): campus_life 11/15,
chitchat 9/10, complaint 2/8, everyday 9/12, foreign 4/5, homework 6/10, noise 5/8,
prospective 7/7.

## Limitations and known failure modes

1. **Synthetic data only.** No claim is made about accuracy on real messages.
2. **Mixed-intent messages.** The model follows the most distinctive keyword; when the unit
   that must act is the other topic, it is wrong, often confidently.
3. **Paraphrase.** Requests that avoid the usual keyword ("işyeri uygulaması" for "staj",
   "okulu bitirdim" for "mezuniyet") are frequently missed. Internship recall is 0.64.
4. **Out-of-scope messages.** 29% of out-of-scope test messages pass the threshold. Complaints
   are the worst subcategory (2 of 8 rejected); many are routed to IT because they share
   "not working" vocabulary.
5. **Threshold transfer.** The threshold met its 5% target on validation data and missed it
   on the test set (15.8% wrong among answered in-scope messages). It must be re-chosen on data
   from the real inbox before any use.
6. **Calibration.** The expected calibration error is about 0.1; treat confidence as a ranking
   signal.
7. **Explanations** describe the linear score before calibration and list word pieces, which
   can be hard to read for character n-grams.

## Ethical and privacy notes

- The dataset contains no personal data. A real deployment would process personal messages and
  needs a legal basis, retention rules and access control; none of that is implemented here.
- The service does not log or store message text.
- The artefact is a pickle (joblib). Only load artefacts you built yourself.
- Automatic routing can hide messages in the wrong queue. A deployment should give every unit a
  one-click "not ours" action that returns the message to human review.

## How to reproduce

```bash
pip install -e ".[dev]"
make all          # or: python scripts/run_all.py
```

## Not yet verified

- A transformer baseline (`notebooks/colab_transformer_baseline.ipynb`) has not been run.
- No evaluation on real messages, no user study, no load or latency measurement.
