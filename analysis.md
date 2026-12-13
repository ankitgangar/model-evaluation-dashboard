# Model evaluation analysis

Reference results from the fixed 80/20 split (seed 42):

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9756 | 0.9524 | 0.9639 | 0.9954 |
| Random Forest | 1.0000 | 0.9286 | 0.9630 | 0.9965 |

Logistic Regression is preferred for this screening-oriented educational example because it missed two malignant cases compared with three for Random Forest. Random Forest produced no false positives, compared with one for Logistic Regression, and had slightly higher ROC-AUC. Both have similar F1-scores. The choice depends on the cost of missed cases versus false alarms. Recall is prioritized here because missing a malignant case may be more consequential. These results are from one small held-out test set, not evidence of clinical suitability. Results can vary with library versions; the dashboard computes its analysis from the actual run.
