"""Tests for the Phase 6 ranking function and model loading."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.predict_players import RANKED_COLUMNS, load_model, ranked_players

PLAYER_CODES = ["1001", "1002", "1003", "1004", "1005", "1006"]
POSITIONS = ["GK", "DEF", "MID", "FWD", "MID", "FWD"]
PRICE_TENTHS = [50, 55, 60, 65, 70, 75]
TARGET_ROUND = 10


class ConstantModel:
    """Estimator double that returns the same prediction for every row."""

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), 4.2, dtype=float)


def make_rank_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Six players in one target GW, each with five prior GWs of history."""
    table_rows = []
    player_rows = []

    for index, (code, position, price) in enumerate(
        zip(PLAYER_CODES, POSITIONS, PRICE_TENTHS)
    ):
        target_points = float(index + 1)
        row = {column: 1.0 for column in FEATURE_COLUMNS}
        row.update(
            {
                "player_code": code,
                "season": "2025-26",
                "round": TARGET_ROUND,
                "name": f"Player {index + 1}",
                "team": f"Team {index + 1}",
                "position": position,
                "price_prev": price / 10.0,
                "pts_roll3": float(index),
                "min_roll5": 60.0,
                TARGET_COLUMN: target_points,
                "split": "test",
            }
        )
        for candidate in config.POSITIONS:
            row[f"position_{candidate}"] = (
                1.0 if candidate == position else 0.0
            )
        table_rows.append(row)

        for round_number in range(5, TARGET_ROUND):
            player_rows.append(
                {
                    "player_code": code,
                    "season": "2025-26",
                    "round": round_number,
                    "name": f"Player {index + 1}",
                    "team": f"Team {index + 1}",
                    "position": position,
                    TARGET_COLUMN: float(round_number - 4 + index),
                    "minutes": 90.0,
                    "value": price,
                }
            )
        player_rows.append(
            {
                "player_code": code,
                "season": "2025-26",
                "round": TARGET_ROUND,
                "name": f"Player {index + 1}",
                "team": f"Team {index + 1}",
                "position": position,
                TARGET_COLUMN: target_points,
                "minutes": 90.0,
                "value": price,
            }
        )

    return pd.DataFrame(table_rows), pd.DataFrame(player_rows)


def call_ranked(**overrides) -> pd.DataFrame:
    table, player_gw = make_rank_frames()
    arguments = {
        "season": "2025-26",
        "round": TARGET_ROUND,
        "model_name": "hgb",
        "positions": None,
        "price_min": None,
        "price_max": None,
        "top_n": 10,
    }
    arguments.update(overrides)
    return ranked_players(
        **arguments,
        table=table,
        player_gw=player_gw,
        model=ConstantModel(),
    )


def test_ties_are_broken_by_player_code_and_top_n_is_respected():
    ranked = call_ranked(top_n=3)

    assert len(ranked) == 3
    assert ranked["player_code"].tolist() == ["1001", "1002", "1003"]
    assert ranked["predicted_points"].nunique() == 1


def test_fewer_than_k_players_returns_all_players():
    ranked = call_ranked(top_n=50)

    assert len(ranked) == len(PLAYER_CODES)
    assert set(ranked["player_code"]) == set(PLAYER_CODES)


def test_position_and_price_filters_apply():
    ranked = call_ranked(
        positions=["MID"], price_min=5.5, price_max=6.5, top_n=10
    )

    assert set(ranked["position"]) == {"MID"}
    assert ranked["price"].between(5.5, 6.5).all()
    assert set(ranked["player_code"]) == {"1003"}


def test_empty_positions_returns_an_empty_ranked_frame():
    ranked = call_ranked(positions=[])

    assert ranked.empty
    assert list(ranked.columns) == RANKED_COLUMNS


def test_empty_price_filter_returns_an_empty_ranked_frame():
    ranked = call_ranked(price_min=100.0, price_max=200.0)

    assert ranked.empty
    assert list(ranked.columns) == RANKED_COLUMNS


def test_inverted_price_range_raises_a_clear_error():
    with pytest.raises(ValueError, match="Minimum price cannot be greater"):
        call_ranked(price_min=9.0, price_max=6.0)


def test_actual_points_and_last_five_points_are_returned():
    ranked = call_ranked(top_n=1)
    row = ranked.iloc[0]

    assert row["actual_points"] == 1.0
    assert row["last5_points"] == "1, 2, 3, 4, 5"


def test_unknown_gameweek_raises_a_clear_error():
    with pytest.raises(ValueError, match="No rows found for 2025-26 GW 99"):
        call_ranked(round=99)


def test_load_model_reports_the_training_command_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.train_models"):
        load_model("hgb", model_dir=tmp_path)


def test_load_model_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="Unknown model"):
        load_model("not-a-model")
