# Architecture

## Answering a message

```mermaid
flowchart TD
    client["Web page, curl, CLI"] -->|"POST /route or /route/batch"| api["message_router.api"]
    api --> guard{"any letter or digit?"}
    guard -- no --> none["human_review<br/>reason: no_text"]
    guard -- yes --> word["stem words, fold<br/>TF-IDF 1-2 grams"]
    guard -- yes --> char["fold<br/>TF-IDF char 2-5 grams"]
    word --> svm["5 calibrated linear SVMs,<br/>averaged"]
    char --> svm
    svm --> top{"most likely class<br/>is out_of_scope?"}
    top -- yes --> oos["human_review<br/>reason: out_of_scope"]
    top -- no --> thr{"confidence ≥ threshold?"}
    thr -- no --> low["human_review + best guess<br/>reason: low_confidence"]
    thr -- yes --> auto["auto: unit, confidence,<br/>top features"]
```

The model file `models/router.joblib` holds the pipeline, its configuration, the threshold and
training metadata, and is loaded once at start-up. Without it the service still starts, `/health`
says `model_loaded: false` and `/route` returns 503.

## Building the model

```mermaid
flowchart LR
    raw["data/raw/"] --> build["build_dataset.py<br/>drops near-duplicates"]
    build --> train[(train 1,652)]
    build --> dev[(dev 441)]
    build --> test[(blind test 360)]
    train --> abl["ablation<br/>20 variants"]
    dev --> abl
    abl --> cfg["selected config"]
    train --> cf["cross-fit:<br/>score dev without<br/>training on it"]
    dev --> cf
    cfg --> cf
    cf --> t["threshold with<br/>≤ 5% wrong"]
    cfg --> fit["fit on train + dev"]
    t --> model[("router.joblib")]
    fit --> model
    model --> ev["evaluate"]
    test --> ev
    ev --> rep["reports/"]
```

| Module | Does |
|---|---|
| `text.py` | Turkish casing, folding, tokenising, stemming |
| `labels.py` | the intents and their units |
| `data.py` | loads and validates splits and the corrections file |
| `model.py` | `RouterModel`: train, route, explain, save, load |
| `abstention.py`, `metrics.py` | risk and coverage, threshold choice, bootstrap, calibration error |
| `experiments.py`, `plots.py` | ablation, training, evaluation, figures |
| `api.py`, `cli.py`, `static/` | service, command line, web page |

## Decisions

**A linear model.** It trains in under a minute without a GPU, explains itself feature by
feature, and on MASSIVE it is within three points of fine-tuned transformers. On this dataset
the training data was the limit, not the model.

**An out-of-scope class and a threshold.** They catch different things. The class recognises
messages that look like the off-topic ones it was shown; the threshold catches messages between
two units.

**The threshold comes from cross-fitting.** The final model is fitted on training and
development data together. To choose the threshold on development messages honestly, each one is
scored by a model that did not train on it.

**Stem first, fold second.** The Snowball rules depend on Turkish vowels, so words are stemmed
before diacritics are folded.

**Corrections are opt-in.** They contain message text, so nothing is written unless the operator
sets `MESSAGE_ROUTER_FEEDBACK_FILE`.

## When something is wrong

| Situation | What happens |
|---|---|
| Empty text, more than 1,000 characters, wrong type | 422 |
| More than 200 messages in a batch | 422 |
| `"???"` | `human_review`, no label |
| Model file missing | service runs, `/route` returns 503 |
| Corrections switched off | `/feedback` returns an error saying how to turn it on |
| Off-topic message that sounds administrative | may be routed; see the README's failure list |
