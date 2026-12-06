# FPL Player Points Predictor

A reproducible student machine-learning project that predicts a Fantasy Premier
League (FPL) player's points in a target Gameweek using only information known
before that Gameweek starts. It builds leakage-safe features from public
historical data, compares four regressors against a recent-form baseline,
evaluates them chronologically, and serves the results in an offline Streamlit
backtest viewer.

**Status:** complete for the course project. Historical backtest mode works;
prospective/live mode and squad optimisation are optional future work.

- Full specification: [PROJECT_PLAN.md](PROJECT_PLAN.md)
- Phase-by-phase execution record: [EXECUTION_PLAN.md](EXECUTION_PLAN.md)

## Problem and objectives

FPL managers must choose a squad and a captain before each Gameweek. Player
points are noisy, so the practical question is not "can points be predicted
exactly?" but "does a model rank players better than recent form, and by how
much?" This project answers that question honestly.

Objectives:

1. Document a reproducible public data source and a pinned snapshot.
2. Build one row per player per Gameweek from fixture-level history.
3. Compute features using only rows before the target Gameweek.
4. Compare a form baseline with linear, tree, random-forest and gradient-boosting
   regressors.
5. Evaluate with a chronological train/validation/test split, never a random
   row split.
6. Report MAE, RMSE, R² and Gameweek-level ranking metrics.
7. Provide a Streamlit backtest viewer with filters and player detail charts.
8. Keep the whole pipeline reproducible from a fresh clone.

## Architecture

```text
fpl-player-points-predictor/
  app.py                     Streamlit app (historical backtest by default)
  src/
    config.py                Seasons, pinned data SHA, paths, split, seed
    download_data.py         Download pinned raw files + MANIFEST.json
    audit_data.py            Audit raw files -> results/data_audit.md
    prepare_data.py          Clean and aggregate to player-Gameweek rows
    features.py              Leakage-safe features -> model_table.csv
    baseline.py              Recent-form baseline estimator
    train_models.py          Tune on validation, refit on train+val, save models
    evaluate_models.py       Metrics, ranking metrics, error diagnostics, figures
    predict_players.py       Load models and rank players for one GW
  tests/                     pytest suite
  results/                   Committed metric tables and figures
  docs/screenshots/          Student screenshot placeholders
  data/raw/                  Downloaded FPL data (git-ignored)
  data/processed/            Generated CSVs (git-ignored)
  models/                    Generated joblib artifacts (git-ignored)
  requirements.txt           Pinned top-level dependencies
  LICENSE                    MIT for this code
```

One-way pipeline:

```text
download_data -> prepare_data -> features -> train_models -> evaluate_models
                                                              |-> results/*.csv
                                                              |-> results/figures/*.png
app.py / predict_players.py  <-  processed data + saved models + metrics
```

## Data provenance

- Source repository: <https://github.com/vaastav/Fantasy-Premier-League>
- Dataset owner/author: Vaastav Anand
- Pinned commit SHA:
  `7ca01d3821a68ced454cd1f2195be40ed697629b`
- Pinned on: `2026-12-05`
- Files downloaded per season:
  - `gws/merged_gw.csv` — fixture-level player stats
  - `players_raw.csv` — player metadata, including the stable `code`
  - `fixtures.csv` — fixture difficulty ratings
  - `teams.csv` — team metadata
- Seasons: `2022-23`, `2023-24`, `2024-25`, `2025-26`

`python -m src.download_data` downloads from the pinned commit, not `master`,
and writes `data/raw/MANIFEST.json` with the source URL, commit SHA, download
time, row count, encoding and SHA-256 checksum for every file. Raw data is
**not committed** to this repository. The committed
[`results/data_audit.md`](results/data_audit.md) records what the downloaded
snapshot contained. Re-create it with `python -m src.audit_data`.

### Licence and attribution

This repository's **code** is MIT licensed; see [LICENSE](LICENSE).

The raw FPL data is **not redistributed here**. It remains the property of
fantasy.premierleague.com and understat.com as stated by the dataset owner.
If you use the data, attribute the source and cite the dataset using the
BibTeX supplied by its README:

```bibtex
@misc{anand2016fantasypremierleague,
  title = {{FPL Historical Dataset}},
  author = {Anand, Vaastav},
  year = {2022},
  howpublished = {Retrieved August 2022 from \url{https://github.com/vaastav/Fantasy-Premier-League/}}
}
```

## Quick start (Windows 11 / PowerShell)

These are the exact commands used for the fresh-clone check. Replace
`<your-repo-url>` with this repository's URL (or use the local folder if you
already have it).

```powershell
git clone <your-repo-url> fpl-player-points-predictor
cd fpl-player-points-predictor

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.download_data
python -m src.prepare_data
python -m src.features
python -m src.train_models
python -m src.evaluate_models

streamlit run app.py
pytest -q
```

`streamlit run app.py` keeps the terminal open. Leave it running and open
<http://localhost:8501>, or stop it with `Ctrl+C` and then run `pytest -q`.

If PowerShell blocks the activation script, allow it for the current session
only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

The pipeline is also reproducible without the app:

```powershell
python -m src.download_data
python -m src.prepare_data
python -m src.features
python -m src.train_models
python -m src.evaluate_models
pytest -q
```

`python -m src.audit_data` is optional; it regenerates the committed data audit.

## Features

All features are computed from rows strictly before the target Gameweek.
Points, minutes and starts are summed over both fixtures in a Double Gameweek
before rolling windows are applied.

| Feature | Definition |
|---|---|
| `prev_pts` | Points in the player's previous player-Gameweek row. |
| `pts_roll3` | Mean points over the previous 3 player-Gameweek rows. |
| `pts_roll5` | Mean points over the previous 5 player-Gameweek rows. |
| `min_roll5` | Mean minutes over the previous 5 player-Gameweek rows. |
| `starts_roll5` | Sum of starts over the previous 5 player-Gameweek rows. |
| `price_prev` | Previous row's FPL `value` divided by 10, in £m. |
| `n_prior_gws` | Count of earlier player-Gameweek rows for that player. |
| `home_share` | Share of target-GW fixtures played at home (0, 0.5 or 1). |
| `n_fixtures` | Number of target-GW fixtures (1 normally, 2 for a DGW). |
| `opp_difficulty` | Mean FDR of the target-GW opponent(s), averaged over a DGW. |
| `position_GK` | One-hot indicator for goalkeeper. |
| `position_DEF` | One-hot indicator for defender. |
| `position_MID` | One-hot indicator for midfielder. |
| `position_FWD` | One-hot indicator for forward. |

Missing history is left as `NaN`; it is never silently filled with zero.
`n_prior_gws=0` identifies a new player. Linear, tree and forest pipelines use
median imputation with missing indicators fitted only on training rows;
HistGradientBoosting handles missing values natively.

Excluded from the model on purpose: `xP` (potential post-match leakage), all
same-Gameweek stats (`minutes`, `bonus`, `bps`, `ict_index`, `expected_*`,
goals, assists, clean sheets), the target `total_points`, and any end-of-season
totals.

## Models

Hyperparameters were selected only on the validation season (2024-25) by MAE,
then each winning configuration was refit on train+validation. The test season
was never used for tuning or model selection.

| Model | Role | Actual configuration used |
|---|---|---|
| `baseline` | Recent-form reference | Predict `pts_roll3`; fall back to the training-set position mean, then the global mean. |
| `linear` | Interpretable linear reference | Median imputation with missing indicators + `StandardScaler` + `LinearRegression` (defaults). |
| `tree` | Interpretable non-linear rules | `DecisionTreeRegressor(max_depth=6, min_samples_leaf=50, random_state=42)`. |
| `forest` | Variance reduction | `RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=20, random_state=42, n_jobs=-1)`. |
| `hgb` | Strong tabular model | `HistGradientBoostingRegressor(learning_rate=0.05, max_depth=4, max_iter=300, early_stopping=False, random_state=42)`. |

Validation grids were deliberately small: tree `max_depth ∈ {4, 6, 8}`,
forest `max_depth ∈ {8, 12}`, and HGB
`learning_rate ∈ {0.05, 0.1} × max_depth ∈ {4, 6}`. Selected parameters and
validation MAE are recorded in [`results/best_params.json`](results/best_params.json)
and [`results/tuning_log.csv`](results/tuning_log.csv).

## Evaluation methodology

### Chronological split

The split is defined in `src/config.py`. Season windows below show the actual
first and last fixture dates in the downloaded snapshot, with the Gameweek
ranges confirmed by the generated metrics tables.

| Split | Seasons | Fixture window | Gameweeks | Rows |
|---|---|---|---|---|
| train | 2022-23, 2023-24 | 2022-08-05 to 2023-05-28; 2023-08-11 to 2024-05-19 | R1–R38 each | 53,699 |
| validation | 2024-25 | 2024-08-16 to 2025-05-25 | R1–R38 | 26,919 |
| test | 2025-26 | 2025-08-15 to 2026-05-24 | R1–R38 | 29,338 |

No random row splitting is used. Train rows are entirely before validation
rows, and validation rows are entirely before test rows. Because the saved
models were refit on train+validation, the validation metrics below are
optimistic and are reported separately from the test metrics.

### Regression metrics

- **MAE** — mean absolute error in FPL points; lower is better.
- **RMSE** — root mean squared error; penalises large misses more than MAE.
- **R²** — share of variance explained relative to predicting the mean; higher
  is better, but football points are noisy, so low values are expected.

Metrics are reported overall and by position in
[`results/metrics_by_position.csv`](results/metrics_by_position.csv).

### Ranking / selection metrics

For every validation and test Gameweek, players are ranked by predicted points.

- **Eligibility rule:** `n_prior_gws >= 1` and `min_roll5 > 0`, so players with
  no history or no recent minutes are excluded. Results are also reported
  without the filter (`unfiltered`).
- **Top-10 mean:** mean actual points of the 10 highest-predicted players.
- **Captain mean:** actual points of the single highest-predicted player.
- **Spearman mean:** rank correlation between predictions and actual points
  among eligible players.
- **Paired differences:** per-Gameweek top-10 difference versus the baseline,
  averaged with its across-Gameweek standard deviation.
- **References:** `random` (random eligible players) and `oracle` (the true
  top-10 actual scorers, an unattainable hindsight upper bound).

## Results

### Verbatim `results/metrics.csv`

```csv
model,split,n_rows,eval_start,eval_end,MAE,RMSE,R2
baseline,val,26919,2024-25 R1,2024-25 R38,1.090653,2.190928,0.132858
linear,val,26919,2024-25 R1,2024-25 R38,1.077127,1.966531,0.301389
tree,val,26919,2024-25 R1,2024-25 R38,1.008296,1.942846,0.318116
forest,val,26919,2024-25 R1,2024-25 R38,0.985514,1.892401,0.353066
hgb,val,26919,2024-25 R1,2024-25 R38,0.983629,1.880663,0.361066
baseline,test,29338,2025-26 R1,2025-26 R38,1.074848,2.201519,0.147432
linear,test,29338,2025-26 R1,2025-26 R38,1.080505,1.994593,0.300169
tree,test,29338,2025-26 R1,2025-26 R38,0.997835,1.983287,0.30808
forest,test,29338,2025-26 R1,2025-26 R38,0.99214,1.95607,0.326941
hgb,test,29338,2025-26 R1,2025-26 R38,0.9842,1.952694,0.329262
```

### Verbatim `results/selection_metrics.csv`

```csv
split,rule,strategy,n_gws,top10_mean,top10_std,captain_mean,spearman_mean,diff_vs_baseline_mean,diff_vs_baseline_std
val,eligible,baseline,38,4.278947,1.226764,7.184211,0.468188,0.0,0.0
val,eligible,linear,38,5.681579,1.694483,9.789474,0.516875,1.402632,1.73119
val,eligible,tree,38,5.813158,1.905351,9.684211,0.524129,1.534211,1.980892
val,eligible,forest,38,6.357895,2.194789,11.394737,0.566538,2.078947,2.324274
val,eligible,hgb,38,6.721053,1.858822,11.684211,0.563571,2.442105,1.883302
val,eligible,random,38,2.084211,0.9149,,,-2.194737,1.592202
val,eligible,oracle,38,12.739474,1.509347,,,8.460526,1.830159
val,unfiltered,baseline,38,4.278947,1.226764,7.184211,0.468188,0.0,0.0
val,unfiltered,linear,38,5.681579,1.694483,9.789474,0.516875,1.402632,1.73119
val,unfiltered,tree,38,5.813158,1.905351,9.684211,0.524129,1.534211,1.980892
val,unfiltered,forest,38,6.357895,2.194789,11.394737,0.566538,2.078947,2.324274
val,unfiltered,hgb,38,6.721053,1.858822,11.684211,0.563571,2.442105,1.883302
val,unfiltered,random,38,1.036842,0.740862,,,-3.242105,1.251298
val,unfiltered,oracle,38,12.744737,1.506687,,,8.465789,1.829677
test,eligible,baseline,38,3.868421,1.241208,4.263158,0.443789,0.0,0.0
test,eligible,linear,38,4.552632,1.181327,6.473684,0.486358,0.684211,1.19651
test,eligible,tree,38,4.586842,1.251415,5.342105,0.488558,0.718421,1.401708
test,eligible,forest,38,4.752632,1.190216,5.657895,0.520204,0.884211,1.30395
test,eligible,hgb,38,4.910526,1.436172,5.315789,0.52492,1.042105,1.433505
test,eligible,random,38,2.310526,0.93398,,,-1.557895,1.419104
test,eligible,oracle,38,12.881579,1.143455,,,9.013158,1.643854
test,unfiltered,baseline,38,3.868421,1.241208,4.263158,0.443789,0.0,0.0
test,unfiltered,linear,38,4.552632,1.181327,6.473684,0.486358,0.684211,1.19651
test,unfiltered,tree,38,4.586842,1.251415,5.342105,0.488558,0.718421,1.401708
test,unfiltered,forest,38,4.752632,1.190216,5.657895,0.520204,0.884211,1.30395
test,unfiltered,hgb,38,4.910526,1.436172,5.315789,0.52492,1.042105,1.433505
test,unfiltered,random,38,1.126316,0.895842,,,-2.742105,1.463175
test,unfiltered,oracle,38,12.913158,1.131412,,,9.044737,1.663227
```

### What the results show

- On the held-out 2025-26 test season, **HGB had the lowest MAE (0.9842)**,
  followed by forest (0.9921), tree (0.9978), baseline (1.0748) and linear
  (1.0805). Differences among the three tree-based models are small.
- Test R² is about **0.33**, so the models explain roughly one third of point
  variance. This is a noisy target; the result is useful for ranking, not for
  exact point forecasts.
- The error tail explains the large individual misses: HGB's test median
  absolute error is **0.27**, 84.8% of predictions are within 2 points, and
  only 3.7% miss by more than 5 points, but those rare hauls can dominate a
  single player's result (see `results/error_analysis.csv`).
- The baseline is competitive on MAE but clearly worse on RMSE and R², and it
  is far behind the fitted models on the ranking metrics.
- On the test eligible rule, top-10 mean actual points were **4.9105 for HGB**
  versus **3.8684 for the baseline** (paired difference **+1.0421** per
  Gameweek). The hindsight oracle was **12.8816**, showing how much headroom
  remains.
- Validation numbers are lower/better than test numbers partly because the
  final models were refit on train+validation. They must not be read as
  unbiased test performance.
- Eligible and unfiltered top-10 results are identical for the fitted models
  because their highest-ranked players already satisfy the eligibility rule;
  the random reference differs, which is why both rules are reported.

### Error distribution and calibration

MAE is a useful summary but hides the error tail. `results/error_analysis.csv`
reports the absolute-error distribution for every model and split, and
`results/figures/error_distribution.png` shows it graphically.

For HGB on the 2025-26 test season:

| Statistic | Value |
|---|---|
| Mean absolute error | 0.984 |
| Median absolute error | 0.270 |
| 90th percentile absolute error | 2.714 |
| Within 1 point | 70.9% |
| Within 2 points | 84.8% |
| Within 3 points | 91.5% |
| Errors greater than 5 points | 3.7% |

Most predictions are close, but a small tail of rare hauls creates large
individual misses. At the decile level the calibration curve tracks the y = x
line closely, so the model is not systematically biased; the limitation is that
a conditional-mean regressor predicts an average and cannot forecast a rare
individual explosion. HGB's highest prediction decile averages about 3.94
predicted points and 3.87 actual points, while the 99th percentile of actual
test points is 11 and the maximum is 24. This is a documented limitation rather
than a hidden failure.

### Verbatim `results/error_analysis.csv`

```csv
model,split,n_rows,mean_AE,median_AE,p90_AE,p99_AE,max_AE,share_within_1,share_within_2,share_within_3,share_within_5,share_within_8
baseline,val,26919,1.090653,0.333333,3.333333,8.666667,24.666667,0.729782,0.831383,0.887329,0.949812,0.988038
linear,val,26919,1.077127,0.461744,2.710722,8.261787,22.237034,0.689179,0.84784,0.914633,0.962331,0.98919
tree,val,26919,1.008296,0.388811,2.672979,8.227892,21.231017,0.710428,0.846651,0.91493,0.963446,0.989524
forest,val,26919,0.985514,0.380968,2.635478,7.929429,20.689603,0.708979,0.851703,0.918273,0.964969,0.990193
hgb,val,26919,0.983629,0.371263,2.632322,7.8712,20.730904,0.707976,0.853301,0.919128,0.965712,0.990527
baseline,test,29338,1.074848,0.0,3.666667,8.666667,24.0,0.729191,0.824835,0.884723,0.951735,0.986741
linear,test,29338,1.080505,0.448507,2.741444,8.512829,23.22248,0.688084,0.844093,0.914105,0.962131,0.987763
tree,test,29338,0.997835,0.231017,2.737045,8.487333,23.540849,0.718283,0.840139,0.913287,0.961586,0.988104
forest,test,29338,0.99214,0.269417,2.718716,8.280516,23.538733,0.707649,0.845627,0.914445,0.962847,0.98865
hgb,test,29338,0.9842,0.269538,2.713502,8.315126,23.50118,0.709455,0.84774,0.915161,0.962949,0.988854
```

### Figures

![Test predictions versus actual points for the lowest-MAE model](results/figures/predicted_vs_actual.png)

![Test MAE and RMSE by model](results/figures/model_comparison.png)

![Eligible top-10 actual points per test Gameweek: models versus oracle](results/figures/top10_points_per_gw.png)

![Test MAE by position](results/figures/error_by_position.png)

![Test absolute-error distribution for all models and calibration for the best model](results/figures/error_distribution.png)

## Streamlit app

Run from the repository root:

```powershell
streamlit run app.py
```

Default mode is **historical backtest**, with a permanent banner:
"Historical backtest — actual points are known and shown only for evaluation".
The sidebar controls season, Gameweek, model, positions, price range and
top-N. The main page shows a ranked table, predicted-vs-actual bars, headline
test metrics, an error-distribution/calibration expander, and a player-detail
panel with recent points/minutes charts. Actual points are shown only in
backtest mode.

Prospective mode appears only if a `data/processed/prospective_*.csv` file
exists. No such file is committed, so the app shows an unavailable message and
does not fabricate prospective predictions. No live FPL API call is made, and
there is no squad optimiser.

The app always displays:
> Predictions are statistical estimates, not guaranteed points.

## Tests

```powershell
pytest -q
```

The suite covers data preparation and Double Gameweek aggregation, leakage-safe
features, the baseline fallback, model training guards against test leakage,
hand-computed metric and error-summary values, calibration helpers,
ranking/filter edge cases, missing model files, config chronology, evaluation
reproducibility, and a Streamlit `AppTest` smoke test. Data-dependent tests skip
automatically if the generated artifacts are absent.

## Limitations

- **Noisy target:** FPL points depend on rare events (goals, assists, bonus,
  clean sheets, cards). Low R² is expected. HGB's test median absolute error is
  0.27 and 84.8% of predictions are within 2 points, but 3.7% miss by more than
  5 points; see `results/error_analysis.csv` and
  `results/figures/error_distribution.png`.
- **No injury, suspension, rotation or lineup news:** a player may be injured or
  benched after the features are built.
- **2025-26 defensive-contribution rule change:** defenders and midfielders can
  earn points in a new way, creating distribution shift exactly in the test
  season.
- **Crude fixture difficulty:** FDR is a coarse 1–5 rating from the target
  fixtures and does not fully capture team strength, tactics or home advantage.
- **Double Gameweeks and blanks:** DGW points/minutes/starts are summed before
  rolling features; blanks produce no row. This is consistent but can make
  recent-form windows uneven.
- **Cross-season staleness:** history continues across the summer break, so
  early-season features may describe last season's form and role.
- **New players:** missing history is kept as missing, not zero, but the models
  still have little information about them.
- **Price and budget:** the app filters by price but does not enforce an FPL
  squad budget, formation or club limits.
- **Ranking is not squad optimisation:** top-10 and captain metrics are
  descriptive backtest measures, not a claim of a winning FPL strategy.
- **Small hyperparameter grids:** tuning was deliberately limited; no test-based
  tuning or selection was performed.

## Optional future work

- Prospective mode using the public FPL API and a documented pre-deadline
  snapshot.
- Squad optimisation with budget, formation, club-limit and transfer rules.
- Richer features: expected goals/assists, injuries, press-conference news,
  lineup probabilities, rest days and team strength.
- Probability calibration or quantile forecasts instead of point estimates.
- More seasons and a rolling-origin time-series evaluation.
- Model explanation (for example permutation importance or SHAP) for the
  student presentation.

## Screenshots (student to add)

Screenshots are intentionally **not** included as generated files. Add them to
[`docs/screenshots/`](docs/screenshots/) using the placeholder names below, then
replace this list with image links if desired.

1. `01-app-backtest.png` — the app in backtest mode: banner, sidebar filters
   (2025-26, GW 10, MID, £6–9m) and ranked table.
2. `02-player-detail.png` — a selected player's detail panel with predicted vs
   actual points and the last-10-GW points/minutes charts.
3. `03-metrics-and-figures.png` — the headline test-metrics expander, the
   error-distribution/calibration expander, and `results/figures/model_comparison.png`
   (or the README results section).

## Reproducibility notes

- Random seed: `42`.
- Data snapshot: pinned commit `7ca01d3821a68ced454cd1f2195be40ed697629b`.
- The evaluation script produces byte-identical CSV and figure outputs on
  repeated runs, including `results/error_analysis.csv` and
  `results/figures/error_distribution.png`; this is covered by a test.
- Top-level dependency versions are pinned in `requirements.txt` from the
  environment that actually ran the pipeline.
- Raw data, processed data and model artifacts are git-ignored; the committed
  `results/` files document the run.

## Licence

Code: MIT — see [LICENSE](LICENSE).
Data: not redistributed; property of fantasy.premierleague.com and
understat.com, distributed by Vaastav Anand. See the citation above.
