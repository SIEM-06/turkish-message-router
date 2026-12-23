# Data sheet

| File | Messages | Used for |
|---|---:|---|
| `data/train.csv` | 1,652 | training (`source`: `service`, `situation`, `out_of_scope`) |
| `data/dev.csv` | 441 | every choice: variant, threshold. 294 in-scope, 147 out-of-scope |
| `data/test.csv` | 360 | blind test, scored after the choices. 280 in-scope (40 per intent), 80 out-of-scope |

The CSVs are built from `data/raw/` by `scripts/build_dataset.py`. Licence MIT. No download is
needed. `scripts/benchmark_massive.py` additionally downloads MASSIVE 1.1 (CC BY 4.0) into
`data/external/`, which is not committed.

## Every message is synthetic

They were written by AI agents under my direction, one message per line, without templates and
without paraphrasing an existing dataset. No message comes from a real person and none contains
a name, student number or phone number. So:

- The requests are what the authors imagined a student-affairs inbox to hold.
- All splits come from the same family of language models. The blind test was written by a
  separate agent that had not seen the training data, the model or its errors, but it may still
  share habits with the training text.
- Results describe the method on this dataset. The MASSIVE benchmark is there because of this.

## Four rounds of writing

1. **Service style** (training, v0.1): the message names the service. "öğrenci belgesi almak
   istiyorum".
2. **Development set** (the test set of v0.1): a different phrasing, a third of it with two
   topics. Its errors were read while improving the model, so it can no longer count as a test
   and is now used for choices only.
3. **Situation style and out-of-scope** (training, new in v0.2): 900 messages that describe what
   happened and leave the service for the reader to infer, plus messages that belong to nobody
   (cafeteria, dormitory, homework, chat, complaints, spam).
4. **Blind test** (new in v0.2): five styles, labelled by its author before any model saw it.

| Blind test style | Messages |
|---|---:|
| `plain` | 84 |
| `situation` | 70 |
| `typo` | 56 |
| `mixed` (two topics) | 35 |
| `long` | 35 |
| out of scope | 80 |

## Labels

| Label | Covers |
|---|---|
| `document_request` | student certificate, transcript, military deferral letter, ID card, course contents |
| `course_registration` | course selection, add/drop, quotas, advisor approval, leave of absence |
| `exams` | dates, make-up and resit exams, grade objections, rules |
| `fees_scholarships` | tuition, payments, refunds, scholarships, exemptions |
| `internship` | applications, insurance, logbook, evaluation |
| `it_access` | passwords, accounts, e-mail, Wi-Fi, portal errors |
| `graduation` | diploma, ceremony, clearance, temporary certificate |
| `out_of_scope` | anything these units do not handle |

A message with two topics gets the label of **the unit that has to act first**. "My scholarship
was cut because a grade is missing" is `fees_scholarships`. Some of these can be argued the
other way. Labels were not double-annotated, so there is no agreement score, and borderline
blind-test labels were kept as their author wrote them.

## Leakage checks

`build_dataset.py` compares every pair with `rapidfuzz.token_sort_ratio` on lowercased,
diacritic-folded text and treats 85 or more as a near-duplicate. It dropped 26 training messages
that were too close to a held-out message and 3 development messages too close to the blind test.
No near-duplicate across splits remains (`reports/data_quality.json`).

## Known gaps

One type of institution, about 200 messages per intent, no emoji, no code-switching, no threads,
and no real distribution of spelling errors or of how often each request occurs.
