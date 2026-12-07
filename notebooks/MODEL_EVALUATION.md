# Model Evaluation Notes

## Dataset and target

The project dataset contains 1,000 synthetic delivery records. The binary target is `Delivery_Delay` (0 = on time, 1 = delayed). The sample is imbalanced: 785 delayed (78.5%) and 215 on-time (21.5%) records.

## Validation design

- A stratified 80/20 split is used for the primary final-model evaluation.
- Candidate model comparison uses stratified 5-fold cross-validation on the 80% training partition only.
- Historical risk monitoring uses stratified 5-fold out-of-fold predictions across the full labelled dataset. This avoids scoring each historical row with a model trained on that same row.
- The final Random Forest used by the interactive predictor is fit only on the 80% training partition, so the held-out test set remains untouched for evaluation.

## Recorded held-out results

The current reproducible run (random state 42) produced:

| Metric | Result |
|---|---:|
| Accuracy | 0.8650 |
| Balanced accuracy | 0.7958 |
| Precision | 0.9114 |
| Recall | 0.9172 |
| F1-score | 0.9143 |
| ROC-AUC | 0.9216 |
| PR-AUC | 0.9767 |

The high PR-AUC should be interpreted in the context of the dataset's 78.5% delayed class prevalence. Always compare against a baseline and do not infer real-world performance from this synthetic sample.

## Candidate comparison

Mean scores from 5-fold stratified CV on the training partition:

| Model | F1 | ROC-AUC | Recall | Precision |
|---|---:|---:|---:|---:|
| Random Forest | 0.9217 | 0.9156 | 0.9236 | 0.9208 |
| Extra Trees | 0.9173 | 0.9121 | 0.9140 | 0.9216 |
| Logistic Regression | 0.8995 | 0.9315 | 0.8456 | 0.9621 |
| Dummy baseline | 0.8795 | 0.5000 | 1.0000 | 0.7850 |

The Random Forest has the highest cross-validated F1 in this run. Logistic Regression has a higher mean ROC-AUC and precision, showing that model selection depends on the operational cost of false positives versus false negatives. The Random Forest is retained as the current demo model for its F1/recall balance, not because it dominates every metric.

## Interpretation and limitations

- Balanced accuracy is important because the target classes are unevenly represented.
- PR-AUC is useful for the positive (delayed) class, but its baseline depends on class prevalence.
- Permutation importance reflects changes in held-out F1 when a feature is shuffled; it is not causal evidence.
- The fixed 0.60 and 0.80 risk thresholds are demonstration decision rules, not empirically optimized or calibrated business thresholds.
- All records are synthetic. Evaluation must be repeated on representative real data with a time-based holdout before any operational use.
