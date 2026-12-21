# Architecture

## Serving path

```mermaid
flowchart TD
    client["Client<br/>(web UI, curl, CLI)"] -->|"POST /route {text}"| api["FastAPI app<br/>message_router.api"]
    api --> guard{"any letter<br/>or digit?"}
    guard -- no --> human["decision: human_review<br/>label: null"]
    guard -- yes --> norm["text.normalize<br/>Turkish lowercase, whitespace"]
    norm --> word["Word branch<br/>tokenise, Snowball stem, fold diacritics<br/>TF-IDF unigrams + bigrams"]
    norm --> char["Character branch<br/>fold diacritics<br/>TF-IDF char n-grams 2-5 (char_wb)"]
    word --> union["FeatureUnion (sparse)"]
    char --> union
    union --> svm["LinearSVC x5 folds<br/>sigmoid calibration (CalibratedClassifierCV)"]
    svm --> proba["class probabilities"]
    proba --> decide{"max probability<br/>>= threshold?"}
    decide -- yes --> auto["decision: auto<br/>unit of the top intent"]
    decide -- no --> human2["decision: human_review<br/>best guess attached"]
    svm --> explain["explain(): tf-idf value x mean coefficient<br/>top features for the top intent"]
    auto --> resp["JSON response"]
    human2 --> resp
    human --> resp
    explain --> resp
```

The model artefact (`models/router.joblib`) holds the fitted scikit-learn pipeline, the
configuration, the threshold and training metadata. It is loaded once when the service starts.
If the file is missing the service still starts, `/health` reports `model_loaded: false` and
`/route` answers 503.

## Training and evaluation path

```mermaid
flowchart LR
    raw["data/raw/*.txt<br/>hand-written messages"] --> build["scripts/build_dataset.py<br/>CSV + near-duplicate report"]
    build --> train[("train.csv<br/>778")]
    build --> test[("test.csv<br/>294, separately written")]
    build --> oos[("out_of_scope.csv<br/>75 val + 75 test")]
    train --> abl["message-router ablation<br/>20 variants x 5-fold CV"]
    abl --> sel["reports/ablation.json<br/>selected config"]
    sel --> fit["message-router train<br/>fit on all 778"]
    train --> fit
    train --> oof["5-fold out-of-fold<br/>probabilities"]
    oos -- "val half" --> thr["select_threshold<br/>risk <= 5% on validation"]
    oof --> thr
    fit --> model[("models/router.joblib")]
    thr --> model
    model --> eval["message-router evaluate<br/>run once"]
    test --> eval
    oos -- "test half" --> eval
    eval --> rep["reports/<br/>metrics.json, classification_report.md,<br/>error_analysis.md, figures/"]
```

## Modules

| Module | Responsibility |
|---|---|
| `text.py` | `tr_lower`, `fold_diacritics`, `normalize`, `tokenize`, `stem` (none / prefix5 / snowball), picklable `Preprocessor` and `StemTokenizer` |
| `labels.py` | The seven intents and the unit each maps to |
| `data.py` | CSV loading with column and label validation |
| `model.py` | `ModelConfig`, `build_pipeline`, `RouterModel` (train, route, explain, save, load) |
| `abstention.py` | `selective_point`, `risk_coverage_curve`, `select_threshold`, AURC |
| `metrics.py` | macro-F1, accuracy, expected calibration error, percentile bootstrap |
| `experiments.py` | `run_ablation`, `train_router`, `evaluate_router` and the report writers |
| `plots.py` | Figures built from the report JSON files |
| `api.py` | FastAPI app factory, request/response schemas, UI route |
| `cli.py` | `message-router` command |

## Design decisions

**Why a linear model.** The dataset has 778 training messages. A sparse linear model trains in
seconds, can be explained feature by feature, and is the baseline any heavier model has to
beat. The transformer comparison is prepared (see the notebook) but not yet run.

**Why two feature branches.** Stemming gives readable features ("transkript", "staj") and
handles regular suffixes; character n-grams survive typos, missing diacritics and stem changes
such as kayıt / kaydı that defeat both the five-letter prefix and the stemmer. The ablation
shows the union is marginally the best, though not significantly better than character n-grams
alone.

**Why fold after stemming.** The Snowball stemmer's suffix rules depend on Turkish vowels, so
the word branch stems first and folds second. The character branch folds first.

**Why calibration.** A linear SVM outputs margins, not probabilities. Sigmoid calibration with
five internal folds turns them into probabilities that a threshold can be applied to. The
expected calibration error on the test set is 0.105, so the probabilities are usable for
ranking but should not be read as exact.

**Why the threshold comes from out-of-fold predictions.** Using 5-fold out-of-fold predictions
as validation data means no training message is lost to a validation split. The cost, measured
on the test set, is that validation data share the training style and the threshold is
optimistic for new phrasing.

**Explanations.** `explain()` multiplies each active TF-IDF feature by the mean coefficient of
the five calibrated SVMs for the chosen class. That is an exact decomposition of the averaged
linear score before calibration, not of the final probability.

**What is not logged.** The service does not write message text to logs or disk.

## Failure handling

| Situation | Behaviour |
|---|---|
| Empty text, over 1000 characters, wrong type | 422 from request validation |
| Text with no letter or digit (`"."`, `"???"`) | `human_review`, label `null`, confidence 0 |
| Confidence below the threshold | `human_review` with the best guess and probabilities |
| Model artefact missing | service starts; `/health` says so; `/route` returns 503 |
| Out-of-scope message with high confidence | **not caught**; see Limitations in the README |
