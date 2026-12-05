# PROJECT_PLAN.md — Predicting FPL Player Points with Machine Learning

> Status: DRAFT v1 for student approval. Items marked **[VERIFIED]** were read from the source during planning. Items marked **[TO VERIFY]** are assumptions that Phase 2 (data inspection) must confirm with real files before any modelling. No results exist yet; none may be written into reports until produced by executed code.

## 1. Problem and objectives

**Core research task:** supervised regression — predict a player's total FPL points in a target Gameweek (GW) using only information available before that GW starts.
**Primary application:** rank players by predicted points (backtest mode, plus an optional prospective mode).
**Working title:** *Predicting Fantasy Premier League Player Points Using Machine Learning for Gameweek Selection*
**Recommended title (needs approval):** *Predicting Fantasy Premier League Player Points per Gameweek: A Chronological Comparison of Four Regression Models*
Reason: "Gameweek Selection" implies decision-support quality we cannot demonstrate in 2–4 weeks; the recommended title states exactly what is tested.

Objectives: (1) documented public data; (2) one row per player per GW; (3) leakage-safe features; (4) four regressors + baseline; (5) chronological train/validation/test; (6) MAE/RMSE/R² plus a ranking metric; (7) Streamlit demo; (8) reproducible public GitHub repo.

## 2. Scope and exclusions

In scope: offline CSV pipeline, 4 models + baseline, evaluation, Streamlit backtest viewer, tests, README, GitHub publication.
Optional (only after core passes all acceptance tests): prospective mode via live public FPL API; squad optimiser (budget/squad rules).
Out of scope: databases, Docker, cloud hosting, paid services, deep learning, hyperparameter searches beyond tiny grids, claims of novelty.

## 3. Dataset strategy

Source: https://github.com/vaastav/Fantasy-Premier-League

| Fact | Status |
|---|---|
| Layout: `data/<season>/gws/merged_gw.csv` (GW-by-GW stats, all players), `data/<season>/cleaned_players.csv`, per-GW `gws/gw_N.csv`, per-player folders | **[VERIFIED]** (README) |
| Raw-URL pattern, e.g. `.../master/data/2023-24/gws/merged_gw.csv` | **[VERIFIED]** (README example) |
| Weekly updates stopped after 2024-25; now 3 updates per season (start, end of Jan window, end of season) | **[VERIFIED]** (README) → the repo's *current* season is NOT updated weekly, so live "next GW" data must come from the public FPL API (optional). |
| `xP` column may be post-match (lookahead). README advises `shift(1)` per player or dropping it. | **[VERIFIED]** → **we drop `xP` entirely.** |
| README errata: GW35 `xP` all zeros | **[VERIFIED]** (irrelevant once `xP` dropped) |
| Columns in GW files: `name, position, team, element, fixture, round, opponent_team, was_home, kickoff_time, team_h_score, team_a_score, total_points, minutes, starts, value, …` | **[VERIFIED]** (DATA_DICTIONARY.md) |
| `value` = price in £0.1m at that GW | **[VERIFIED]** definition; **[TO VERIFY]** whether it is the pre-deadline price → safe default: use previous GW's `value` as the model feature |
| `fixtures.csv` has `team_h_difficulty`, `team_a_difficulty` (1–5) | **[VERIFIED]** column exists; **[TO VERIFY]** per season and that it is a pre-GW rating |
| Cross-season player identity: `element` is the per-season FPL id; `code` (in `players_raw.csv`) is the internal player code | **[VERIFIED]** columns documented; **[TO VERIFY]** that `players_raw.csv` exists for each chosen season and that `element → code` maps 1-to-1 |
| Seasons 2022-23 … 2025-26 all present with complete `merged_gw.csv` | **[TO VERIFY]** — the GitHub tree page could not be browsed automatically. A third-party project reports using this repo's data for 2025-26 GW8–38, which suggests 2025-26 is complete, but treat as unconfirmed. |
| Licence: code MIT; data "property of fantasy.premierleague.com and understat.com; I don't own any of the data" | **[VERIFIED]** (LICENSE) |
| Rule change: 2025-26 introduced defensive-contribution points, changing how DEF/MID points are earned | **[VERIFIED]** (Premier League news) → distribution shift to be discussed |

Reproducibility: `src/download_data.py` downloads only the needed files from a **pinned commit SHA** (not `master`, which changes), stores them in `data/raw/` (git-ignored), and writes `data/raw/MANIFEST.json` with URL, commit SHA, download date and SHA-256 per file. No API key is needed. Fallback if GitHub is unreachable: instructor places the files manually (README documents it), or uses the small committed processed file if Decision D3 = yes.

Licensing consequence: our repo is MIT for **our code**. Raw FPL data is not redistributed by default; README carries attribution (FPL, Understat, Vaastav Anand) and the BibTeX citation the source provides.

## 4. Data model and leakage rules

1. Load per-fixture rows; keep real players only (positions GK/DEF/MID/FWD; drop any manager/other rows — **[TO VERIFY]** how managers appear in 2024-25+).
2. Map each row to a stable `player_code` (via `players_raw.csv`) — **never** join players across seasons by name.
3. **Aggregate to one row per `(player_code, season, round)`**: target `total_points` = SUM over fixtures (handles Double Gameweeks); `minutes`, `starts` = SUM; `n_fixtures` = count. Blank GWs simply have no row.
4. Order each player's rows by `(season_order, round)`. All rolling statistics are computed at this GW level with `shift(1)` **before** rolling, so GW *t* only sees GWs < *t*. (Computing per fixture would leak the first match of a DGW into the second.)
5. Cross-season carry: a player's history continues across seasons, so GW1 of a new season uses last season's final games. Documented limitation: a long summer gap makes it staler.
6. Never use as features: `xP`; any same-GW stat (`minutes`, `bps`, `ict_index`, `expected_*`, `bonus`, goals…); any end-of-season total from `players_raw.csv`/`cleaned_players.csv` (these contain the future).

## 5. Features (all known before the target GW)

| Feature | Definition |
|---|---|
| `prev_pts` | points in the player's previous GW row |
| `pts_roll3`, `pts_roll5` | mean points over previous 3 / 5 GW rows |
| `min_roll5` | mean minutes over previous 5 GW rows |
| `starts_roll5` | sum of starts over previous 5 GW rows |
| `n_prior_gws` | count of prior GW rows (experience; flags new players) |
| `price_prev` | `value` from the previous GW row (£m) — safe default (see §3) |
| `position` | one-hot GK/DEF/MID/FWD |
| `home_share` | share of target-GW fixtures that are home (1/0/0.5 in a DGW) |
| `n_fixtures` | fixtures in target GW (0 rows for blanks; 2 for DGW) — known from the schedule |
| `opp_difficulty` | mean FDR of the target GW opponent(s) from `fixtures.csv` **if verified pre-GW**, else dropped and documented |

Handling rules:
- **New players / no history:** features stay missing (never silently 0). `n_prior_gws=0` is kept as a signal. Tree-based HistGradientBoosting uses NaN natively; other models use median imputation *fit on training data only* with missing-indicator columns. New players stay in training and evaluation.
- **Not played recently:** rolling means include their zeros (a 0-minute row is real information); `min_roll5` captures it.
- **Club transfers:** history keyed by `player_code`, not team; opponent features come from the target row, so a transfer is handled.
- **Promoted clubs / no FDR:** `opp_difficulty` missing → handled like any missing value.

## 6. Models and baseline

| # | Model | Why | Key settings (defaults, may tune on validation only) |
|---|---|---|---|
| B | Baseline: `pts_roll3` (fallback: training-set position mean) | the "recent form" bar any model must beat | none |
| 1 | LinearRegression | interpretable, fast reference | median impute + scale + one-hot |
| 2 | DecisionTreeRegressor | interpretable non-linear rules | `max_depth` ∈ {4,6,8}, `min_samples_leaf`=50 |
| 3 | RandomForestRegressor | variance reduction, robust | `n_estimators`=200, `max_depth` ∈ {8,12}, `min_samples_leaf`=20, `random_state`=42, `n_jobs`=-1 |
| 4 | HistGradientBoostingRegressor | strong tabular model, native NaN, CPU-fast | `learning_rate` ∈ {0.05,0.1}, `max_iter`=300, `max_depth` ∈ {4,6}, early stopping off (we use a chronological validation set instead) |

Tuning = tiny grids above, scored by validation MAE; chosen values recorded in `results/best_params.json`. Same features and same rows for all models. Expected qualitative behaviour (to be *tested*, not assumed): FPL points are noisy and skewed, so R² will probably be low and gaps between models small.

## 7. Evaluation design

**Proposed split (Decision D2):** train = 2022-23 + 2023-24; validation = 2024-25; test = 2025-26. After selecting hyper-parameters on validation, refit on train+validation and score once on test. Final split is confirmed after Phase 2 shows what data actually exists. No random row splitting.
**Regression metrics:** MAE, RMSE, R² — overall, and by position.
**Selection metrics (per test GW, then averaged):**
- *Eligibility rule:* player has ≥1 prior GW row and `min_roll5 > 0` (so injured/non-squad players are not ranked); results are also reported with no filter.
- *Top-10 actual points:* mean actual points of the 10 highest-predicted eligible players. Compared with the same number for the baseline, a "random eligible" reference, and the hindsight oracle (top-10 actual).
- *Captain-pick points:* actual points of the single top-predicted player.
- *Spearman rank correlation* between predicted and actual among eligible players.
- Paired per-GW differences vs baseline (mean and spread across GWs) — no significance claims beyond what the data supports.
**Figures:** predicted-vs-actual scatter (best model), model-comparison bar chart (MAE/RMSE), top-10 points per GW line chart, error by position.
**Discussion must cover:** noise in football, DGW/blank effects, 2025-26 rule change (defensive-contribution points) as distribution shift, new players, no injury/news/lineup data, FDR crudeness.
Everything in the report is copied from `results/metrics.csv` produced by code.

## 8. Architecture and repository

```
fpl-player-points-predictor/
  data/raw/            (git-ignored; created by download_data.py)
  data/processed/      (git-ignored unless D3=yes)
  notebooks/exploration.ipynb
  src/
    config.py          seasons, pinned SHA, paths, split definition, seeds
    download_data.py   [added vs. brief: keeps download separate & auditable]
    prepare_data.py    clean, map ids, aggregate to player-GW
    features.py        [added: single place for leakage-safe feature code]
    train_models.py
    evaluate_models.py
    predict_players.py
  models/              (git-ignored; reproducible by train_models.py)
  results/metrics.csv, results/figures/
  tests/
  app.py  requirements.txt  .gitignore  README.md  LICENSE
  PROJECT_PLAN.md  EXECUTION_PLAN.md
```
Added files justified: `config.py` keeps split/seed in one place; `features.py` makes leakage tests easy; `download_data.py` isolates network access.
One-command pipeline (README): `python -m src.download_data; python -m src.prepare_data; python -m src.train_models; python -m src.evaluate_models; streamlit run app.py`.

## 9. Streamlit app (offline-first)

Mode banner is always visible: **"Historical backtest — actual points known"** vs **"Prospective — actual points unknown"**. Core = backtest. Prospective mode appears only if a prospective file exists, otherwise a clear message. Sidebar: mode, season/GW (validation/test only), model, position, price range, top-N. Main: ranked table (name, team, position, price, predicted points, actual points in backtest, recent 5 GW points/minutes), player detail chart, disclaimer "estimates, not guaranteed points", graceful empty-filter and missing-file handling.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| A season's files missing/different columns | Phase 2 audit report; drop the season and document; fewer seasons still valid |
| `players_raw.csv` missing → no cross-season id | fall back to normalised name + birth date if present, else treat as new player each season; document |
| Leakage | features only in `features.py`; automated perturbation test |
| 2025-26 rule change hurts test scores | report honestly; per-position analysis; optional sensitivity run training on 2025-26 early GWs (labelled as such) |
| Low R² | expected; judged against baseline, not against 1.0 |
| Instructor machine differs | pinned requirements, relative paths, no secrets, fresh-clone test |
| Time overrun | squad optimiser and live API are optional and last |

## 11. Timeline (4 weeks)

- **Week 1:** setup (Phase 1), data download/audit/prepare (Phase 2). Checkpoint A.
- **Week 2:** features + leakage tests (Phase 3), training (Phase 4). Checkpoint B.
- **Week 3:** evaluation + figures (Phase 5), Streamlit (Phase 6). Checkpoint C.
- **Week 4:** tests/bug-fix (Phase 7), docs + GitHub (Phase 8), fresh-clone test, rehearse demo. Checkpoint D. Buffer inside each week; optional extras only if D is passed early.
(If only 2 weeks: merge weeks 1–2 and 3–4, skip tuning grids and the notebook.)

## 12. Decisions needing approval (defaults in bold)

D1 title (**recommended**), D2 split (**train 22-23/23-24, val 24-25, test 25-26**), D3 commit small processed CSV as offline fallback (**no**, unless size < ~25 MB and instructor needs it), D4 prospective live-API mode (**post-core optional**), D5 licence (**MIT for code + data attribution**), D6 ranking rule (**eligible-only, K=10, plus unfiltered**), D7 DGW handling (**sum points, aggregate before features**), D8 pin data to commit SHA (**yes**).
