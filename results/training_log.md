# Training log

Generated at: 2026-12-05T19:50:21+00:00
Seed: 42
Selection metric: validation MAE (lower is better)

## Rows

| split | rows |
|---|---|
| train | 53699 |
| val | 26919 |
| train+val (refit) | 80618 |
| test (excluded) | 29338 |

## Models

| model | best params | validation MAE | refit rows | refit seconds | artifact |
|---|---|---|---|---|---|
| baseline | {} | 1.090690 | 80618 | 0.02 | baseline.joblib |
| linear | {} | 1.090205 | 80618 | 0.33 | linear.joblib |
| tree | {"max_depth": 6} | 1.021262 | 80618 | 0.56 | tree.joblib |
| forest | {"max_depth": 8} | 1.018284 | 80618 | 21.19 | forest.joblib |
| hgb | {"learning_rate": 0.05, "max_depth": 4} | 0.998148 | 80618 | 2.43 | hgb.joblib |

Total wall time (tuning + refit + artifact saves): **67.71s**

Test rows were not used for tuning, scoring or refitting. Missing history values are handled by the model pipelines (median imputation with missing indicators, or native NaN handling for HGB); they are not filled with 0 in the data.
