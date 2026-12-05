"""Leakage and correctness tests for the feature builder."""

from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.features import (
    BANNED_FEATURES,
    FEATURE_COLUMNS,
    HISTORY_VALUE_FEATURES,
    SEASON_ORDER,
    TARGET_COLUMN,
    build_model_table,
)

MODEL_TABLE_PATH = Path("data/processed/model_table.csv")
KEY_COLUMNS = ["player_code", "season", "round"]


def make_base_frame() -> pd.DataFrame:
    """Two players with several GW rows in one season."""
    rows = [
        {
            "player_code": "1001",
            "season": "2022-23",
            "round": 1,
            "name": "Player A",
            "position": "MID",
            "team": "Team X",
            "total_points": 2,
            "minutes": 60,
            "starts": 1,
            "n_fixtures": 1,
            "home_share": 1.0,
            "value": 50,
            "opp_difficulty": 3.0,
        },
        {
            "player_code": "1001",
            "season": "2022-23",
            "round": 2,
            "name": "Player A",
            "position": "MID",
            "team": "Team X",
            "total_points": 5,
            "minutes": 90,
            "starts": 1,
            "n_fixtures": 1,
            "home_share": 0.0,
            "value": 51,
            "opp_difficulty": 2.0,
        },
        {
            "player_code": "1001",
            "season": "2022-23",
            "round": 3,
            "name": "Player A",
            "position": "MID",
            "team": "Team X",
            "total_points": 8,
            "minutes": 75,
            "starts": 1,
            "n_fixtures": 1,
            "home_share": 1.0,
            "value": 52,
            "opp_difficulty": 4.0,
        },
        {
            "player_code": "1001",
            "season": "2022-23",
            "round": 4,
            "name": "Player A",
            "position": "MID",
            "team": "Team X",
            "total_points": 1,
            "minutes": 20,
            "starts": 0,
            "n_fixtures": 1,
            "home_share": 0.0,
            "value": 52,
            "opp_difficulty": 5.0,
        },
        {
            "player_code": "1002",
            "season": "2022-23",
            "round": 1,
            "name": "Player B",
            "position": "DEF",
            "team": "Team Y",
            "total_points": 6,
            "minutes": 90,
            "starts": 1,
            "n_fixtures": 1,
            "home_share": 1.0,
            "value": 45,
            "opp_difficulty": 2.0,
        },
        {
            "player_code": "1002",
            "season": "2022-23",
            "round": 2,
            "name": "Player B",
            "position": "DEF",
            "team": "Team Y",
            "total_points": 0,
            "minutes": 0,
            "starts": 0,
            "n_fixtures": 1,
            "home_share": 0.0,
            "value": 45,
            "opp_difficulty": 3.0,
        },
        {
            "player_code": "1002",
            "season": "2022-23",
            "round": 3,
            "name": "Player B",
            "position": "DEF",
            "team": "Team Y",
            "total_points": 2,
            "minutes": 90,
            "starts": 1,
            "n_fixtures": 1,
            "home_share": 1.0,
            "value": 46,
            "opp_difficulty": 2.0,
        },
    ]
    return pd.DataFrame(rows)


def pick_row(table: pd.DataFrame, player_code: str, round_number: int) -> pd.Series:
    mask = (
        (table["player_code"] == player_code)
        & (table["season"] == "2022-23")
        & (table["round"] == round_number)
    )
    return table.loc[mask].iloc[0]


def test_a_target_gw_stats_do_not_change_its_own_features():
    original = make_base_frame()
    mutated = original.copy()
    target_mask = (mutated["player_code"] == "1001") & (mutated["round"] == 3)
    mutated.loc[target_mask, "total_points"] = 99
    mutated.loc[target_mask, "minutes"] = 1

    before = build_model_table(original)
    after = build_model_table(mutated)

    target_before = pick_row(before, "1001", 3)[FEATURE_COLUMNS]
    target_after = pick_row(after, "1001", 3)[FEATURE_COLUMNS]
    pd.testing.assert_series_equal(target_after, target_before)

    # The mutation must still affect *later* rows: that is legitimate history.
    assert pick_row(before, "1001", 4)["prev_pts"] == 8
    assert pick_row(after, "1001", 4)["prev_pts"] == 99


def test_b_first_row_has_nan_history_and_zero_prior_gws():
    table = build_model_table(make_base_frame())
    ordered = table.assign(
        season_order=table["season"].map(SEASON_ORDER)
    ).sort_values(["player_code", "season_order", "round"], kind="mergesort")
    first_rows = ordered.groupby("player_code", sort=False).head(1)

    assert (first_rows["n_prior_gws"] == 0).all()
    assert first_rows[HISTORY_VALUE_FEATURES].isna().all().all()


def test_c_dgw_row_uses_only_previous_gameweeks():
    frame = pd.DataFrame(
        [
            {
                "player_code": "2001",
                "season": "2022-23",
                "round": 1,
                "name": "DGW Player",
                "position": "FWD",
                "team": "Team Z",
                "total_points": 4,
                "minutes": 90,
                "starts": 1,
                "n_fixtures": 1,
                "home_share": 1.0,
                "value": 50,
                "opp_difficulty": 2.0,
            },
            {
                "player_code": "2001",
                "season": "2022-23",
                "round": 2,
                # Aggregated Double Gameweek: two fixtures already summed.
                "name": "DGW Player",
                "position": "FWD",
                "team": "Team Z",
                "total_points": 13,
                "minutes": 180,
                "starts": 2,
                "n_fixtures": 2,
                "home_share": 0.5,
                "value": 50,
                "opp_difficulty": 3.0,
            },
            {
                "player_code": "2001",
                "season": "2022-23",
                "round": 3,
                "name": "DGW Player",
                "position": "FWD",
                "team": "Team Z",
                "total_points": 2,
                "minutes": 45,
                "starts": 0,
                "n_fixtures": 1,
                "home_share": 0.0,
                "value": 51,
                "opp_difficulty": 4.0,
            },
        ]
    )
    table = build_model_table(frame)
    dgw = pick_row(table, "2001", 2)

    assert dgw["prev_pts"] == 4
    assert dgw["pts_roll3"] == 4
    assert dgw["pts_roll5"] == 4
    assert dgw["min_roll5"] == 90
    assert dgw["starts_roll5"] == 1
    assert dgw["price_prev"] == 5.0
    assert dgw["n_prior_gws"] == 1
    assert dgw["n_fixtures"] == 2
    assert dgw["home_share"] == 0.5

    # The next GW sees the DGW as one aggregated row, not as two fixtures.
    following = pick_row(table, "2001", 3)
    assert following["prev_pts"] == 13
    assert following["pts_roll3"] == pytest.approx((4 + 13) / 2)
    assert following["min_roll5"] == pytest.approx((90 + 180) / 2)
    assert following["starts_roll5"] == 3


def test_d_train_is_before_val_and_val_is_before_test():
    rows = []
    for season in config.SEASONS:
        for round_number in (1, 38):
            rows.append(
                {
                    "player_code": "3001",
                    "season": season,
                    "round": round_number,
                    "name": "Split Player",
                    "position": "MID",
                    "team": "Team S",
                    "total_points": 4,
                    "minutes": 90,
                    "starts": 1,
                    "n_fixtures": 1,
                    "home_share": 1.0,
                    "value": 50,
                    "opp_difficulty": 3.0,
                }
            )
    table = build_model_table(pd.DataFrame(rows))
    ordered = table.assign(
        season_order=table["season"].map(SEASON_ORDER)
    ).sort_values(["season_order", "round"], kind="mergesort")

    def first_key(split: str) -> tuple[int, int]:
        subset = ordered[ordered["split"] == split]
        first_season = int(subset["season_order"].min())
        first_round = int(
            subset.loc[subset["season_order"] == first_season, "round"].min()
        )
        return first_season, first_round

    def last_key(split: str) -> tuple[int, int]:
        subset = ordered[ordered["split"] == split]
        last_season = int(subset["season_order"].max())
        last_round = int(
            subset.loc[subset["season_order"] == last_season, "round"].max()
        )
        return last_season, last_round

    assert last_key("train") < first_key("val")
    assert last_key("val") < first_key("test")
    assert (table["split"] == table["season"].map(config.SEASON_TO_SPLIT)).all()

    # History continues across the season boundary for the same player_code.
    # This synthetic frame has two rows per season (round 1 and round 38).
    first_val_row = ordered[ordered["split"] == "val"].iloc[0]
    assert first_val_row["n_prior_gws"] == 2 * len(config.SPLITS["train"])
    assert first_val_row["prev_pts"] == 4


def test_e_feature_columns_contain_no_banned_columns():
    assert not set(FEATURE_COLUMNS).intersection(BANNED_FEATURES)
    assert not any(column.startswith("expected_") for column in FEATURE_COLUMNS)
    assert TARGET_COLUMN not in FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))
    for banned in ("xP", "minutes", "bonus", "bps", "ict_index", "total_points"):
        assert banned not in FEATURE_COLUMNS


@pytest.mark.skipif(
    not MODEL_TABLE_PATH.exists(),
    reason="run python -m src.features first",
)
def test_generated_model_table_is_unique_and_uses_safe_features():
    table = pd.read_csv(MODEL_TABLE_PATH, dtype={"player_code": "string"})
    assert not table.duplicated(KEY_COLUMNS).any()
    assert set(FEATURE_COLUMNS).issubset(table.columns)
    assert not set(FEATURE_COLUMNS).intersection(BANNED_FEATURES)
    assert set(table["split"]) == set(config.SPLITS)
    assert table["split"].notna().all()
    assert table[TARGET_COLUMN].notna().all()
