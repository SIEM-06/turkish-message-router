# Model card: turkish-message-router v0.2.0

| | |
|---|---|
| Task | One intent per short Turkish message, or "none of these", with abstention |
| Model | TF-IDF of Snowball-stemmed words (1-2 grams) and characters (2-5 grams), diacritics folded; linear SVM with sigmoid calibration |
| Classes | 7 request types plus `out_of_scope` |
| Chosen by | Macro-F1 over all 8 classes on the development split, among 20 variants |
| Threshold | 0.644: the lowest one with at most 5% wrong automatic answers on cross-fitted development predictions |
| Fitted on | 2,093 synthetic messages (training + development splits) |
| Artefact | Built locally by `message-router train`; not distributed |
| Author, licence | Arda Furkan Deveci, MIT |

## Use it for

First-pass sorting of a shared inbox where a wrong route costs a delay and can be undone, after
retraining on your own labelled messages. It is also a worked example of measuring a text
classifier that is allowed to say "I don't know".

## Do not use it for

- Real messages as shipped. The model has only seen synthetic ones.
- Decisions about someone's rights, money, grades or access with no person involved.
- Spotting urgent, distressed or abusive messages. There is no class for them, and such a
  message can be routed like any other.
- Other languages, long documents, or conversations.

## Results on the blind test

280 in-scope and 80 out-of-scope messages. Source: `reports/metrics.json`; intervals are 95%
percentile bootstrap with 2,000 resamples.

| | Value | 95% interval |
|---|---:|---|
| Macro-F1, forced choice | 0.964 | 0.939 – 0.984 |
| Accuracy, forced choice | 0.964 | 0.939 – 0.982 |
| In-scope messages answered automatically | 0.864 | 0.822 – 0.904 |
| Accuracy on those | 0.988 | 0.972 – 1.000 |
| Out-of-scope messages left for a person | 0.900 | 0.829 – 0.960 |
| Wrong among all automatic answers | 0.044 | 0.020 – 0.070 |
| Out-of-scope AUROC | 0.970 | |
| Expected calibration error | 0.137 | |

| Style | Messages | Accuracy |
|---|---:|---:|
| Plain request | 84 | 0.976 |
| Describes a situation, no keyword | 70 | 0.971 |
| Typos, slang, no diacritics | 56 | 1.000 |
| Long, several sentences | 35 | 0.971 |
| Mentions two topics | 35 | 0.857 |

On the development split, which is written in a harder style, cross-fitted macro-F1 is 0.859 and
in-scope coverage 0.708. Expect a new inbox to land somewhere between the two or below.

## Results on real text

The same pipeline trained on MASSIVE tr-TR (11,514 training messages, 60 intents) reaches 84.2%
test accuracy (82.9 – 85.5) and macro-F1 0.823. With a threshold from its dev split it answers
74.2% of the test messages at 95.2% accuracy. MASSIVE utterances were localised by paid human
translators. Source: `reports/massive.json`.

## Known failure modes

1. Two topics in one message: the stronger keyword wins, not the actual request.
2. One word seen mostly in one class can decide alone (*destek* means finance to this model).
3. Confidence is lower than accuracy on the blind test, so some correct answers go to a person.
4. 10% of out-of-scope messages still get a unit, mostly requests that sound administrative.
5. The explanation lists parts of the linear score before calibration, not of the probability.

## Privacy and safety

- The dataset holds no personal data. A real deployment processes personal messages and needs a
  legal basis, retention rules and access control, none of which is implemented here.
- Message text is not logged or stored, unless `MESSAGE_ROUTER_FEEDBACK_FILE` is set; then
  corrected messages are written to that file.
- Artefacts are joblib pickles. Load only ones you built.
- There is no authentication on the API. Do not expose it to the internet as it is.

## Not tested

The Turkish BERT notebook has not been run. There has been no evaluation on a real shared inbox,
no user study and no load test.
