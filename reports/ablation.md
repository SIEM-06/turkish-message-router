# Preprocessing and model ablation

Stratified 5-fold cross-validation on the 778-message training pool (seed 42). The configuration with the highest mean CV macro-F1 is selected. The last column is the held-out test score; it is shown for transparency and was **not** used to choose anything.

| features | diacritic folding | classifier | CV macro-F1 (mean ± std) | CV accuracy | test macro-F1 (not used) |
|---|---|---|---|---|---|
| snowball+char **(selected)** | yes | svm | 0.956 ± 0.011 | 0.956 | 0.776 |
| char | yes | svm | 0.955 ± 0.015 | 0.955 | 0.748 |
| snowball+char | yes | logreg | 0.951 ± 0.020 | 0.951 | 0.787 |
| snowball+char | no | svm | 0.947 ± 0.015 | 0.947 | 0.746 |
| char | yes | logreg | 0.945 ± 0.015 | 0.946 | 0.759 |
| snowball+char | no | logreg | 0.945 ± 0.017 | 0.945 | 0.728 |
| snowball | yes | svm | 0.944 ± 0.010 | 0.944 | 0.754 |
| char | no | svm | 0.942 ± 0.012 | 0.942 | 0.722 |
| char | no | logreg | 0.942 ± 0.016 | 0.942 | 0.719 |
| prefix5 | yes | svm | 0.937 ± 0.009 | 0.937 | 0.764 |
| snowball | yes | logreg | 0.934 ± 0.016 | 0.934 | 0.746 |
| snowball | no | svm | 0.933 ± 0.014 | 0.933 | 0.729 |
| snowball | no | logreg | 0.928 ± 0.014 | 0.928 | 0.729 |
| prefix5 | no | svm | 0.926 ± 0.021 | 0.925 | 0.736 |
| prefix5 | yes | logreg | 0.924 ± 0.018 | 0.924 | 0.754 |
| prefix5 | no | logreg | 0.918 ± 0.023 | 0.918 | 0.733 |
| word | yes | svm | 0.867 ± 0.025 | 0.866 | 0.713 |
| word | yes | logreg | 0.858 ± 0.026 | 0.857 | 0.716 |
| word | no | svm | 0.850 ± 0.022 | 0.850 | 0.683 |
| word | no | logreg | 0.840 ± 0.022 | 0.839 | 0.676 |

Feature kinds: `word` = whole lowercased words; `prefix5` = first five letters of each word; `snowball` = Snowball Turkish stemmer; `char` = character n-grams (2-5) inside word boundaries; `snowball+char` = both concatenated. Word-level kinds use unigrams and bigrams. All classifiers are wrapped in 5-fold sigmoid calibration.
