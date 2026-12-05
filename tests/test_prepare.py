"""Tests for the player-Gameweek preparation logic."""

from pathlib import Path

import pandas as pd
import pytest

from src.prepare_data import aggregate_player_gw

PROCESSED_PATH = Path("data/processed/player_gw.csv")


def make_raw_frame() -> pd.DataFrame:
    """Two players; player 1 has a Double Gameweek."""
    return pd.DataFrame(
        {
            "name": ["Player A", "Player A", "Player B"],
            "position": ["MID", "MID", "DEF"],
            "team": ["Team X", "Team X", "Team Y"],
            "element": [1, 1, 2],
            "fixture": [10, 11, 12],
            "round": [1, 1, 1],
            "opponent_team": [2, 3, 4],
            "was_home": [True, False, True],
            "kickoff_time": [
                "2022-08-06T14:00:00Z",
                "2022-08-09T18:45:00Z",
                "2022-08-06T14:00:00Z",
            ],
            "total_points": [2, 5, 1],
            "minutes": [60, 30, 90],
            "starts": [1, 1, 1],
            "value": [50, 50, 45],
            "xP": [1.2, 2.3, 0.9],
        }
    )


def make_players() -> pd.DataFrame:
    return pd.DataFrame({"id": [1, 2], "code": [1001, 1002]})


def test_dgw_sums_points_minutes_and_starts():
    result = aggregate_player_gw(
        make_raw_frame(), season="2022-23", players=make_players()
    )
    row = result.loc[result["player_code"] == "1001"].iloc[0]

    assert row["total_points"] == 7
    assert row["minutes"] == 90
    assert row["starts"] == 2
    assert row["n_fixtures"] == 2
    assert row["home_share"] == 0.5


def test_player_gw_key_is_unique():
    result = aggregate_player_gw(
        make_raw_frame(), season="2022-23", players=make_players()
    )
    assert not result.duplicated(["player_code", "season", "round"]).any()


def test_xp_is_not_in_output():
    result = aggregate_player_gw(
        make_raw_frame(), season="2022-23", players=make_players()
    )
    assert "xP" not in result.columns


@pytest.mark.skipif(
    not PROCESSED_PATH.exists(),
    reason="run python -m src.prepare_data first",
)
def test_processed_file_key_unique_and_no_xp():
    frame = pd.read_csv(PROCESSED_PATH)
    assert not frame.duplicated(["player_code", "season", "round"]).any()
    assert "xP" not in frame.columns
