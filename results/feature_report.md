# Feature report

Generated at: 2026-12-05T19:42:17+00:00
Source table: `data/processed/player_gw.csv`
Output table: `data/processed/model_table.csv`
Target: `total_points`
Seasons: 2022-23, 2023-24, 2024-25, 2025-26
Split (from `src/config.py`): train = 2022-23, 2023-24; val = 2024-25; test = 2025-26

- model-table rows: **109956**
- unique `(player_code, season, round)` keys: **yes**
- feature columns (14): `prev_pts`, `pts_roll3`, `pts_roll5`, `min_roll5`, `starts_roll5`, `price_prev`, `n_prior_gws`, `home_share`, `n_fixtures`, `opp_difficulty`, `position_GK`, `position_DEF`, `position_MID`, `position_FWD`

## Row counts and split boundaries

| split | seasons | rows | share of rows | first (season, round) | last (season, round) | new-player rows | new-player share |
|---|---|---|---|---|---|---|---|
| train | 2022-23, 2023-24 | 53699 | 48.84% | 2022-23 R1 | 2023-24 R38 | 1117 | 2.08% |
| val | 2024-25 | 26919 | 24.48% | 2024-25 R1 | 2024-25 R38 | 209 | 0.78% |
| test | 2025-26 | 29338 | 26.68% | 2025-26 R1 | 2025-26 R38 | 247 | 0.84% |
| total | 2022-23, 2023-24, 2024-25, 2025-26 | 109956 | 100.00% | - | - | 1573 | 1.43% |

Splits are chronological. `train` is entirely before `val`, and `val` is entirely before `test`.

## Missing-value rate per feature per split

Rates are the share of rows where the feature is NaN. Missing history is left as NaN (never imputed here); `n_prior_gws=0` identifies new players.

| feature | train | val | test | overall |
|---|---|---|---|---|
| prev_pts | 2.08% | 0.78% | 0.84% | 1.43% |
| pts_roll3 | 2.08% | 0.78% | 0.84% | 1.43% |
| pts_roll5 | 2.08% | 0.78% | 0.84% | 1.43% |
| min_roll5 | 2.08% | 0.78% | 0.84% | 1.43% |
| starts_roll5 | 2.08% | 0.78% | 0.84% | 1.43% |
| price_prev | 2.08% | 0.78% | 0.84% | 1.43% |
| n_prior_gws | 0.00% | 0.00% | 0.00% | 0.00% |
| home_share | 0.00% | 0.00% | 0.00% | 0.00% |
| n_fixtures | 0.00% | 0.00% | 0.00% | 0.00% |
| opp_difficulty | 0.00% | 0.00% | 0.00% | 0.00% |
| position_GK | 0.00% | 0.00% | 0.00% | 0.00% |
| position_DEF | 0.00% | 0.00% | 0.00% | 0.00% |
| position_MID | 0.00% | 0.00% | 0.00% | 0.00% |
| position_FWD | 0.00% | 0.00% | 0.00% | 0.00% |

## New-player rows

A new-player row has `n_prior_gws == 0`: no earlier player-GW row exists for that `player_code` in the available seasons. Its history features are NaN by design, not 0. New players stay in the table.

| split | new-player rows | rows | share of split |
|---|---|---|---|
| train | 1117 | 53699 | 2.08% |
| val | 209 | 26919 | 0.78% |
| test | 247 | 29338 | 0.84% |
| total | 1573 | 109956 | 1.43% |

## Feature decisions

- **History features** (`prev_pts`, `pts_roll3`, `pts_roll5`, `min_roll5`, `starts_roll5`, `price_prev`, `n_prior_gws`) are built on the aggregated player-GW row with `shift(1)` before every rolling window. Row *t* therefore uses only rows < *t*.
- **Cross-season continuity:** a player's history continues across seasons, sorted by the season order in `src/config.py` and then `round`. Documented limitation: the summer gap makes older form staler.
- **Double Gameweeks:** Phase 2 already summed points/minutes/starts into one player-GW row. Both fixtures of a DGW are therefore in the same target row and cannot leak into one another.
- **`opp_difficulty` is included.** `player_gw.csv` has **0** missing values and range **1–5**. The Phase 2 audit confirmed it is derived from `fixtures.csv` team difficulty for the target fixtures (known before the GW) and averaged across a DGW.
- **`price_prev`** is the previous player-GW row's `value` divided by 10, so it is in £m. The current row's price is not a feature.
- **`home_share` and `n_fixtures`** describe the target GW's schedule (0.5 home share for a two-fixture DGW) and are known before kick-off.
- **Position** is one-hot encoded as `position_GK`, `position_DEF`, `position_MID`, `position_FWD`; there is no ordinal position feature.
- **Excluded as features:** `xP`; same-GW `minutes`, `bonus`, `bps`, `ict_index`, `expected_*`, `goals_scored`, `assists`, `clean_sheets`; the target `total_points`; any end-of-season totals.

