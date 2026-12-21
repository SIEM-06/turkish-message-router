# Data sheet

## Summary

| File | Rows | Purpose |
|---|---|---|
| `data/train.csv` | 778 | Training pool, 7 intents, 111-112 messages each |
| `data/test.csv` | 294 | Held-out test set, 42 per intent, 14 per intent flagged as mixed-intent |
| `data/out_of_scope.csv` | 150 | Messages that belong to none of the intents; 75 for validation, 75 for testing |
| `data/raw/` | | The hand-edited source files the CSVs are built from |

Licence: MIT (see `data/LICENSE`), same as the code. No download is needed; the data are small
text files committed to the repository. `python scripts/build_dataset.py` rebuilds the CSVs from
`data/raw/` and rewrites `reports/data_quality.json`.

## The data are synthetic

No real messages were available for this project, so **every message was written for it**.
Specifically: the messages were written by an AI model (Claude, used as a coding agent) under
my direction, directly as text files, one message per line. They were not produced by filling
templates with slot values and not by paraphrasing an existing dataset. No message comes from a
real person, and the files contain no names, student numbers, phone numbers or other personal
data.

This has consequences that I want to state plainly:

- The vocabulary and the kinds of request reflect what the author imagined a student-affairs
  inbox to contain, not what one actually contains.
- Both the training pool and the test set come from the same author. They differ in style (see
  below) but not as much as messages from thousands of different people would.
- Results on this dataset say how the method behaves, not how accurate it would be in
  production.

## Intents

| Label | Covers | Unit |
|---|---|---|
| `document_request` | student certificate, transcript, military deferral letter, ID card, approved course contents | Documents desk |
| `course_registration` | course selection, add/drop, quota, advisor approval, section change, leave of absence | Registration and advising |
| `exams` | exam dates, make-up and resit exams, grade objections, exam rules | Exams office |
| `fees_scholarships` | tuition, payments, refunds, scholarships, exemptions | Student finance and scholarships |
| `internship` | applications, insurance, logbook, evaluation, internship committee | Internship coordination |
| `it_access` | passwords, accounts, e-mail, Wi-Fi, portal errors | IT help desk |
| `graduation` | diploma, graduation ceremony, clearance, temporary graduation certificate | Graduation desk |

Out-of-scope subcategories: `campus_life` (cafeteria, library, dormitory, transport),
`chitchat`, `homework` (requests for subject help), `everyday` (unrelated daily life),
`prospective` (applicants and admissions), `foreign` (not Turkish), `noise` (gibberish and spam),
`complaint` (complaints about people or facilities).

### Labelling rule for mixed messages

A message gets exactly one label: **the unit that has to act first.** "My scholarship was cut
because a grade is missing" is `fees_scholarships`; "I cannot select courses because my password
does not work" is `it_access`. This rule is a simplification. Several of the mixed test messages
could reasonably be argued the other way, which puts a ceiling on achievable accuracy for that
slice. The labels were not double-annotated, so there is no agreement score.

## How the training and test messages differ

The test set was written in a separate pass, after the training pool, under different
instructions:

| | Training pool | Test set |
|---|---|---|
| Starting point | the service ("öğrenci belgesi almak istiyorum") | a situation ("ev sahibi okuduğumu kanıtlayan bir kağıt istiyor") |
| Keywords | usually names the service or document | often avoids the keyword or uses a synonym |
| Length (median tokens) | 7 | 10 |
| No Turkish-specific letters | 11.6% of messages | 21.1% of messages |
| Mixed intent | occasional | one third, flagged with a leading `!` in the raw file |

The effect is visible in the results: 5-fold cross-validation on the training pool gives
macro-F1 0.956, the test set gives 0.776.

## Variation deliberately included

Formal petitions ("Sayın yetkili, ... arz ederim"), casual chat ("slm transkript almak icin ne
yapmam lazim"), messages typed without diacritics, common misspellings and merged words
("gerekiyomu"), very short and longer messages, and questions about price, timing, process and
status for each intent.

## Quality checks

`scripts/build_dataset.py` runs a near-duplicate detector: `rapidfuzz.fuzz.token_sort_ratio` on
lowercased, diacritic-folded tokens, flagging pairs that score 85 or higher. Result of the run
stored in `reports/data_quality.json`:

| Check | Pairs at or above 85 |
|---|---|
| Within the training pool | 0 |
| Within the test set | 0 |
| Training pool vs test set (leakage) | 0 |
| In-scope vs out-of-scope | 0 |
| Exact duplicates after normalisation | 0 |

For reference the report also lists the most similar pairs below the threshold. The closest
pair inside the training pool scores 83.1 ("ogrenci belgesi icin sıra almam gerekiyomu" /
"Öğrenci belgesi almak için randevu gerekiyor mu?"); the closest training/test pair scores 70.8.

## Splits and seeds

- Training pool: used whole, with stratified 5-fold cross-validation (seed 42) for model
  selection and for the out-of-fold predictions that the threshold is chosen on.
- Test set: fixed by construction (its own raw files), never used for a decision.
- Out-of-scope: split 50/50 into validation and test, stratified by subcategory, seed 42.
  Out-of-scope messages are never used to fit the classifier.

## Known limits

- Synthetic, single author, single institution type.
- 111 messages per intent is small; rare request types are missing.
- No real spelling-error distribution, no emoji, no code-switching, no multi-message threads.
- The mixed-intent labelling rule is debatable and was applied by one annotator.
- Out-of-scope coverage is thin (150 messages, 8 subcategories).
