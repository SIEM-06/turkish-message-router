# Model and training-data ablation

Trained on 1652 messages, scored on the 441-message dev split, which was written separately and in a different style. The blind test split plays no part.

## What the training data contributes

Same model (`snowball+char-fold-svm`), growing training set.

| training data | messages | macro-F1 | out-of-scope AUROC |
|---|---:|---:|---:|
| messages that name the service (v0.1) | 765 | 0.776 | 0.808 |
| + messages that describe a situation | 1462 | 0.880 | 0.877 |
| + an explicit out-of-scope class (v0.2) | 1652 | 0.877 | 0.978 |

## What the model contributes

| features | diacritic folding | classifier | 8-class macro-F1 | 7-intent macro-F1 | out-of-scope AUROC |
|---|---|---|---:|---:|---:|
| snowball+char **(selected)** | yes | svm | 0.859 | 0.877 | 0.978 |
| snowball+char | yes | logreg | 0.848 | 0.863 | 0.983 |
| char | yes | svm | 0.842 | 0.867 | 0.974 |
| char | no | logreg | 0.841 | 0.860 | 0.975 |
| char | yes | logreg | 0.839 | 0.860 | 0.981 |
| snowball+char | no | logreg | 0.836 | 0.856 | 0.977 |
| snowball+char | no | svm | 0.836 | 0.866 | 0.973 |
| prefix5 | yes | svm | 0.829 | 0.874 | 0.954 |
| char | no | svm | 0.825 | 0.846 | 0.971 |
| prefix5 | yes | logreg | 0.824 | 0.874 | 0.967 |
| snowball | yes | svm | 0.822 | 0.877 | 0.954 |
| snowball | yes | logreg | 0.816 | 0.870 | 0.956 |
| prefix5 | no | logreg | 0.808 | 0.846 | 0.967 |
| prefix5 | no | svm | 0.804 | 0.840 | 0.956 |
| snowball | no | svm | 0.803 | 0.860 | 0.946 |
| snowball | no | logreg | 0.800 | 0.859 | 0.953 |
| word | yes | svm | 0.793 | 0.844 | 0.936 |
| word | yes | logreg | 0.785 | 0.837 | 0.947 |
| word | no | svm | 0.776 | 0.827 | 0.929 |
| word | no | logreg | 0.761 | 0.813 | 0.940 |

`word` = whole words; `prefix5` = first five letters; `snowball` = Snowball Turkish stemmer; `char` = character 2-5 grams inside word boundaries; `snowball+char` = both.
