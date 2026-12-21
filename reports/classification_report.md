# Held-out test results

Model `snowball+char-fold-svm`, abstention threshold 0.545. 294 in-scope test messages (98 deliberately mixed-intent) and 75 out-of-scope messages. Intervals are 95% percentile bootstrap, 2000 resamples.

## Forced choice (every message gets a label)

| metric | value | 95% CI |
|---|---|---|
| accuracy | 0.779 | 0.731 - 0.827 |
| macro-F1 | 0.776 | 0.726 - 0.822 |
| accuracy, plain messages | 0.821 | 0.765 - 0.872 |
| accuracy, mixed-intent messages | 0.694 | 0.602 - 0.775 |
| expected calibration error | 0.105 | |

## With abstention

| metric | value | 95% CI |
|---|---|---|
| in-scope coverage (answered automatically) | 0.755 | 0.708 - 0.803 |
| accuracy on answered in-scope messages | 0.842 | 0.794 - 0.887 |
| out-of-scope messages sent to a human | 0.707 | 0.600 - 0.800 |
| wrong among auto-answered, mixed stream | 0.234 | 0.182 - 0.289 |

Of 294 in-scope messages, 72 went to a human: 30 would have been wrong and 42 would have been right. 35 wrong answers were still sent automatically.

## Per class (forced choice)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| course_registration | 0.732 | 0.976 | 0.837 | 42 |
| document_request | 0.762 | 0.762 | 0.762 | 42 |
| exams | 0.804 | 0.881 | 0.841 | 42 |
| fees_scholarships | 0.806 | 0.690 | 0.744 | 42 |
| graduation | 0.806 | 0.690 | 0.744 | 42 |
| internship | 0.900 | 0.643 | 0.750 | 42 |
| it_access | 0.708 | 0.810 | 0.756 | 42 |

## Out-of-scope rejection by subcategory

| subcategory | sent to human |
|---|---|
| campus_life | 11 / 15 |
| chitchat | 9 / 10 |
| complaint | 2 / 8 |
| everyday | 9 / 12 |
| foreign | 4 / 5 |
| homework | 6 / 10 |
| noise | 5 / 8 |
| prospective | 7 / 7 |

## Validation versus test

The threshold was chosen on validation data (out-of-fold predictions for the training pool plus the validation half of the out-of-scope set). The training pool and the test set were written in different phrasing styles, so this is a check of how well the choice transfers. Out-of-scope messages make up 9% of the validation mix and 20% of the test mix, which by itself raises the last row.

| | validation | held-out test |
|---|---|---|
| forced-choice accuracy | 0.956 | 0.779 |
| in-scope coverage at the threshold | 0.940 | 0.755 |
| accuracy on answered in-scope messages | 0.978 | 0.842 |
| out-of-scope messages sent to a human | 0.720 | 0.707 |
| wrong among auto-answered, incl. out-of-scope | 0.049 | 0.234 |

## Other thresholds on the test data (analysis only)

The operating threshold was fixed before looking at these rows. They show the trade-off a stricter or looser threshold would have given on this test set.

| threshold | in-scope coverage | accuracy on answered | out-of-scope sent to human | wrong among auto-answered, mixed stream |
|---|---|---|---|---|
| 0.5 | 0.837 | 0.825 | 0.653 | 0.254 |
| 0.6 | 0.660 | 0.856 | 0.733 | 0.224 |
| 0.7 | 0.520 | 0.869 | 0.867 | 0.184 |
| 0.8 | 0.374 | 0.946 | 0.933 | 0.096 |
| 0.9 | 0.201 | 0.983 | 1.000 | 0.017 |
