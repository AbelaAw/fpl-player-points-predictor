# Data audit

Generated at: 2026-12-05T19:33:28+00:00
Source: https://github.com/vaastav/Fantasy-Premier-League
Pinned commit: `7ca01d3821a68ced454cd1f2195be40ed697629b` (pinned 2026-12-05)
Seasons requested: 2022-23, 2023-24, 2024-25, 2025-26

**Usable seasons: 2022-23, 2023-24, 2024-25, 2025-26**

## Summary

| season | usable | merged_gw rows | rounds | code | element→code | non-player rows | duplicate extra rows | DGW player-GWs |
|---|---|---|---|---|---|---|---|---|
| 2022-23 | YES | 26505 | 1–38 | yes | 1:1 mapping | 0 | 0 | 1548 |
| 2023-24 | YES | 29725 | 1–38 | yes | 1:1 mapping | 0 | 0 | 983 |
| 2024-25 | YES | 27605 | 1–38 | yes | 1:1 mapping | 322 | 0 | 364 |
| 2025-26 | YES | 29757 | 1–38 | yes | 1:1 mapping | 0 | 10 | 409 |

## Proposed split

| split | seasons | usable |
|---|---|---|
| train | 2022-23, 2023-24 | 2022-23: YES, 2023-24: YES |
| val | 2024-25 | 2024-25: YES |
| test | 2025-26 | 2025-26: YES |

## 2022-23

| file | present | rows | bytes | encoding |
|---|---|---|---|---|
| merged_gw | yes | 26505 | 4638801 | utf-8 |
| players_raw | yes | 778 | 280362 | utf-8 |
| fixtures | yes | 380 | 696260 | utf-8 |
| teams | yes | 20 | 1711 | utf-8 |

- merged_gw rows: **26505**
- round range: **1–38**
- missing required columns: none
- missing expected columns: none
- banned/post-match columns present: `xP`
- extra columns (not required): `xP`, `assists`, `bonus`, `bps`, `clean_sheets`, `creativity`, `expected_assists`, `expected_goal_involvements`, `expected_goals`, `expected_goals_conceded`, `goals_conceded`, `goals_scored`, `ict_index`, `influence`, `own_goals`, `penalties_missed`, `penalties_saved`, `red_cards`, `saves`, `selected`, `threat`, `transfers_balance`, `transfers_in`, `transfers_out`, `yellow_cards`, `GW`

- exact duplicate rows: **0**
- duplicate (element, fixture): **0** extra rows, **0** rows in duplicate groups

Null counts (key columns):

| column | nulls |
|---|---|
| name | 0 |
| position | 0 |
| team | 0 |
| element | 0 |
| fixture | 0 |
| round | 0 |
| opponent_team | 0 |
| was_home | 0 |
| kickoff_time | 0 |
| total_points | 0 |
| minutes | 0 |
| starts | 0 |
| value | 0 |

- positions present: DEF, FWD, GK, MID
- non-player / missing position rows: **0**

- player-GW groups with more than one fixture (DGWs), after removing exact duplicates and non-player rows: **1548** (maximum fixtures in one player-GW: 2)
- rounds with zero player rows: **1** (rounds: [7])
- schedule-side team-GW blanks: **42**; double team-GWs: **42** (teams: 20, events: 1–38, max fixtures per team-GW: 2)
- blank player-GW note: a blank player-GW has no row, so it cannot be counted directly from merged_gw; the schedule-side team-GW blanks above are the observable cause.

- players_raw: code column present
- element -> code mapping: 1:1 mapping; duplicate ids: 0, duplicate codes: 0, elements missing from players_raw: 0

- player-GWs where value changes within the GW: **0**

**Usable: YES** — merged_gw.csv is present with all required columns; rounds with no player rows (blanks): [7]

## 2023-24

| file | present | rows | bytes | encoding |
|---|---|---|---|---|
| merged_gw | yes | 29725 | 4997188 | utf-8 |
| players_raw | yes | 865 | 310197 | utf-8 |
| fixtures | yes | 380 | 712532 | utf-8 |
| teams | yes | 20 | 1715 | utf-8 |

- merged_gw rows: **29725**
- round range: **1–38**
- missing required columns: none
- missing expected columns: none
- banned/post-match columns present: `xP`
- extra columns (not required): `xP`, `assists`, `bonus`, `bps`, `clean_sheets`, `creativity`, `expected_assists`, `expected_goal_involvements`, `expected_goals`, `expected_goals_conceded`, `goals_conceded`, `goals_scored`, `ict_index`, `influence`, `own_goals`, `penalties_missed`, `penalties_saved`, `red_cards`, `saves`, `selected`, `threat`, `transfers_balance`, `transfers_in`, `transfers_out`, `yellow_cards`, `GW`

- exact duplicate rows: **0**
- duplicate (element, fixture): **0** extra rows, **0** rows in duplicate groups

Null counts (key columns):

| column | nulls |
|---|---|
| name | 0 |
| position | 0 |
| team | 0 |
| element | 0 |
| fixture | 0 |
| round | 0 |
| opponent_team | 0 |
| was_home | 0 |
| kickoff_time | 0 |
| total_points | 0 |
| minutes | 0 |
| starts | 0 |
| value | 0 |

- positions present: DEF, FWD, GK, MID
- non-player / missing position rows: **0**

- player-GW groups with more than one fixture (DGWs), after removing exact duplicates and non-player rows: **983** (maximum fixtures in one player-GW: 2)
- rounds with zero player rows: **0**
- schedule-side team-GW blanks: **23**; double team-GWs: **23** (teams: 20, events: 1–38, max fixtures per team-GW: 2)
- blank player-GW note: a blank player-GW has no row, so it cannot be counted directly from merged_gw; the schedule-side team-GW blanks above are the observable cause.

- players_raw: code column present
- element -> code mapping: 1:1 mapping; duplicate ids: 0, duplicate codes: 0, elements missing from players_raw: 0

- player-GWs where value changes within the GW: **0**

**Usable: YES** — merged_gw.csv is present with all required columns

## 2024-25

| file | present | rows | bytes | encoding |
|---|---|---|---|---|
| merged_gw | yes | 27605 | 5125595 | utf-8 |
| players_raw | yes | 804 | 342122 | utf-8 |
| fixtures | yes | 380 | 751413 | utf-8 |
| teams | yes | 20 | 1717 | utf-8 |

- merged_gw rows: **27605**
- round range: **1–38**
- missing required columns: none
- missing expected columns: none
- banned/post-match columns present: `xP`
- extra columns (not required): `xP`, `assists`, `bonus`, `bps`, `clean_sheets`, `creativity`, `expected_assists`, `expected_goal_involvements`, `expected_goals`, `expected_goals_conceded`, `goals_conceded`, `goals_scored`, `ict_index`, `influence`, `mng_clean_sheets`, `mng_draw`, `mng_goals_scored`, `mng_loss`, `mng_underdog_draw`, `mng_underdog_win`, `mng_win`, `modified`, `own_goals`, `penalties_missed`, `penalties_saved`, `red_cards`, `saves`, `selected`, `threat`, `transfers_balance`, `transfers_in`, `transfers_out`, `yellow_cards`, `GW`

- exact duplicate rows: **0**
- duplicate (element, fixture): **0** extra rows, **0** rows in duplicate groups

Null counts (key columns):

| column | nulls |
|---|---|
| name | 0 |
| position | 0 |
| team | 0 |
| element | 0 |
| fixture | 0 |
| round | 0 |
| opponent_team | 0 |
| was_home | 0 |
| kickoff_time | 0 |
| total_points | 0 |
| minutes | 0 |
| starts | 0 |
| value | 0 |

- positions present: AM, DEF, FWD, GK, MID
- non-player / missing position rows: **322** (values: AM)

- player-GW groups with more than one fixture (DGWs), after removing exact duplicates and non-player rows: **364** (maximum fixtures in one player-GW: 2)
- raw DGW count before cleaning (includes duplicates and non-player rows): 374
- rounds with zero player rows: **0**
- schedule-side team-GW blanks: **10**; double team-GWs: **10** (teams: 20, events: 1–38, max fixtures per team-GW: 2)
- blank player-GW note: a blank player-GW has no row, so it cannot be counted directly from merged_gw; the schedule-side team-GW blanks above are the observable cause.

- players_raw: code column present
- element -> code mapping: 1:1 mapping; duplicate ids: 0, duplicate codes: 0, elements missing from players_raw: 0

- player-GWs where value changes within the GW: **0**

**Usable: YES** — merged_gw.csv is present with all required columns; 322 non-player rows will be dropped

## 2025-26

| file | present | rows | bytes | encoding |
|---|---|---|---|---|
| merged_gw | yes | 29757 | 5445456 | utf-8 |
| players_raw | yes | 841 | 380363 | utf-8 |
| fixtures | yes | 380 | 1014129 | utf-8 |
| teams | yes | 20 | 1744 | utf-8 |

- merged_gw rows: **29757**
- round range: **1–38**
- missing required columns: none
- missing expected columns: none
- banned/post-match columns present: `xP`
- extra columns (not required): `xP`, `assists`, `bonus`, `bps`, `clean_sheets`, `creativity`, `expected_assists`, `expected_goal_involvements`, `expected_goals`, `expected_goals_conceded`, `goals_conceded`, `goals_scored`, `ict_index`, `influence`, `modified`, `own_goals`, `penalties_missed`, `penalties_saved`, `red_cards`, `saves`, `selected`, `threat`, `transfers_balance`, `transfers_in`, `transfers_out`, `yellow_cards`, `clearances_blocks_interceptions`, `defensive_contribution`, `recoveries`, `tackles`, `GW`

- exact duplicate rows: **10**
- duplicate (element, fixture): **10** extra rows, **20** rows in duplicate groups

Null counts (key columns):

| column | nulls |
|---|---|
| name | 0 |
| position | 0 |
| team | 0 |
| element | 0 |
| fixture | 0 |
| round | 0 |
| opponent_team | 0 |
| was_home | 0 |
| kickoff_time | 0 |
| total_points | 0 |
| minutes | 0 |
| starts | 0 |
| value | 0 |

- positions present: DEF, FWD, GK, MID
- non-player / missing position rows: **0**

- player-GW groups with more than one fixture (DGWs), after removing exact duplicates and non-player rows: **409** (maximum fixtures in one player-GW: 2)
- raw DGW count before cleaning (includes duplicates and non-player rows): 419
- rounds with zero player rows: **0**
- schedule-side team-GW blanks: **10**; double team-GWs: **10** (teams: 20, events: 1–38, max fixtures per team-GW: 2)
- blank player-GW note: a blank player-GW has no row, so it cannot be counted directly from merged_gw; the schedule-side team-GW blanks above are the observable cause.

- players_raw: code column present
- element -> code mapping: 1:1 mapping; duplicate ids: 0, duplicate codes: 0, elements missing from players_raw: 0

- player-GWs where value changes within the GW: **0**

**Usable: YES** — merged_gw.csv is present with all required columns; 10 duplicate (element, fixture) extra rows will be dropped

