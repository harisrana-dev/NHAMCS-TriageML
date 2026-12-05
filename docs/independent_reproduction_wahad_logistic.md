# Independent Reproduction: Wahad's Regularized Logistic Regression

## Reference
Commit: 10bb652
Experiment: Nested Ridge, Lasso, and Elastic Net Logistic Regression.

## Environment
- Python: 3.14.2
- NumPy: 2.5.5
- scikit-learn: 1.9.1
- pandas: 2.3.3

## Reproduction
Command:
python -m scripts.run_logistic_nested

Protocol: 5 outer folds, 3 inner folds, StratifiedGroupKFold, seed 42, hospital-grouped splits, full feature condition.

## Reproduced fold metrics

| Model | Macro-F1 mean | Macro-F1 SD |
|---|---:|---:|
| Ridge | 0.348532 | 0.018312 |
| Lasso | 0.348666 | 0.018398 |
| Elastic Net | 0.348945 | 0.018491 |

## Reproduced pooled metrics

| Model | Macro-F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Ridge | 0.3490653677 | 0.5774468502 | 0.3293424014 |
| Lasso | 0.3491793098 | 0.5781326541 | 0.3295499533 |
| Elastic Net | 0.3494762663 | 0.5782306260 | 0.3297086634 |

## OOF validation
- Total predictions: 30,621
- Predictions per model: 10,207
- Unique visits per model: 10,207
- Duplicate model/visit pairs: 0

## Conclusion
The independent reproduction successfully matched Wahad's published fold and pooled metrics to four decimal places for all three regularized Logistic Regression models.
