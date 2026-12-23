# Blind test results

Model `snowball+char-fold-svm`, threshold 0.644. 280 in-scope and 80 out-of-scope messages. 95% percentile bootstrap, 2000 resamples. The last column is the cross-fitted dev score the threshold was chosen on.

| metric | test | 95% CI | dev |
|---|---:|---|---:|
| macro-F1, forced choice | 0.964 | 0.939 - 0.984 | 0.859 |
| accuracy, forced choice | 0.964 | 0.939 - 0.982 | 0.861 |
| in-scope messages answered automatically | 0.864 | 0.822 - 0.904 | 0.708 |
| accuracy on those | 0.988 | 0.972 - 1.000 | 0.966 |
| out-of-scope messages sent to a person | 0.900 | 0.829 - 0.960 | 0.980 |
| wrong among all automatic answers | 0.044 | 0.020 - 0.070 | 0.047 |

Abstention caught 7 wrong answers and sent 31 right ones to a person; 3 wrong answers and 8 out-of-scope messages still went through.

## By style

| style | messages | accuracy |
|---|---:|---:|
| long | 35 | 0.971 |
| mixed | 35 | 0.857 |
| plain | 84 | 0.976 |
| situation | 70 | 0.971 |
| typo | 56 | 1.000 |

## Per class

| class | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| document_request | 1.000 | 0.975 | 0.987 | 40 |
| course_registration | 0.950 | 0.950 | 0.950 | 40 |
| exams | 0.974 | 0.925 | 0.949 | 40 |
| fees_scholarships | 0.975 | 0.975 | 0.975 | 40 |
| internship | 0.930 | 1.000 | 0.964 | 40 |
| it_access | 0.974 | 0.950 | 0.962 | 40 |
| graduation | 0.951 | 0.975 | 0.963 | 40 |
