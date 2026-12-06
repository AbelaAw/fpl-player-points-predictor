"""Tests for the Phase 5 evaluation metrics and reproducibility."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluate_models import (
    calibration_curve,
    error_summary,
    evaluate_all,
    gameweek_groups,
    mean_actual_of_top_k,
    regression_metrics,
    top_k_frame,
)
from src.features import FEATURE_COLUMNS, TARGET_COLUMN


def test_regression_metrics_match_hand_computed_values():
    # Classic four-row example: residuals are 0.5, -0.5, 0.0 and -1.0.
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])

    metrics = regression_metrics(y_true, y_pred)

    # MAE = (0.5 + 0.5 + 0 + 1) / 4
    assert metrics["MAE"] == pytest.approx(0.5)
    # MSE = (0.25 + 0.25 + 0 + 1) / 4 = 0.375, RMSE = sqrt(0.375)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(0.375))
    # SS_res = 1.5, SS_tot = 29.1875, R2 = 1 - 1.5 / 29.1875
    assert metrics["R2"] == pytest.approx(0.9486081370449679)


def test_error_summary_matches_hand_computed_values():
    # Absolute errors are 0, 0.5, 2 and 3.5.
    y_true = np.array([1.0, 1.0, 1.0, 1.0])
    y_pred = np.array([1.0, 0.5, -1.0, -2.5])

    summary = error_summary(y_true, y_pred)

    assert summary["n_rows"] == 4
    assert summary["mean_AE"] == pytest.approx(1.5)
    assert summary["median_AE"] == pytest.approx(1.25)
    assert summary["share_within_1"] == pytest.approx(0.5)
    assert summary["share_within_2"] == pytest.approx(0.75)
    assert summary["share_within_3"] == pytest.approx(0.75)
    assert summary["share_within_5"] == pytest.approx(1.0)


def test_calibration_curve_handles_constant_predictions():
    y_true = np.array([0.0, 1.0, 2.0, 3.0])
    y_pred = np.full(4, 1.5)

    curve = calibration_curve(y_true, y_pred, n_bins=5)

    assert len(curve) == 1
    assert curve["mean_predicted"].iloc[0] == pytest.approx(1.5)
    assert curve["mean_actual"].iloc[0] == pytest.approx(1.5)
    assert int(curve["n_rows"].iloc[0]) == 4


def test_top_10_function_on_a_synthetic_gameweek():
    frame = pd.DataFrame(
        {
            "player_code": [f"p{index:02d}" for index in range(12)],
            # The predicted order (12, 11, ..., 1) is the reverse of the codes.
            "prediction": [1.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
            TARGET_COLUMN: [1.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
        }
    )

    picked = top_k_frame(frame, "prediction", 10)
    assert len(picked) == 10
    assert "p00" not in set(picked["player_code"])
    assert "p11" not in set(picked["player_code"])
    # Mean of actual points 12, 11, ..., 3.
    assert mean_actual_of_top_k(frame, "prediction", 10) == pytest.approx(7.5)


def test_per_gameweek_grouping_is_chronological_and_complete():
    table = make_model_table()
    shuffled = table.sample(frac=1.0, random_state=config.SEED)

    groups = list(gameweek_groups(shuffled))
    labels = [(season, round_number) for season, round_number, _ in groups]

    assert labels == [
        ("2024-25", 1),
        ("2024-25", 2),
        ("2025-26", 1),
        ("2025-26", 2),
    ]
    assert sum(len(group) for _, _, group in groups) == len(table)
    for season, round_number, group in groups:
        assert set(group["season"]) == {season}
        assert set(group["round"]) == {round_number}


def make_model_table() -> pd.DataFrame:
    """Synthetic validation and test rows covering two Gameweeks each."""
    rows = []
    for split, season in (("val", "2024-25"), ("test", "2025-26")):
        for round_number in (1, 2):
            for index in range(6):
                position = config.POSITIONS[index % len(config.POSITIONS)]
                row = {column: float(index) for column in FEATURE_COLUMNS}
                row.update(
                    {
                        "player_code": f"{split}-{round_number}-{index}",
                        "season": season,
                        "round": round_number,
                        "position": position,
                        "n_prior_gws": float(index),
                        "min_roll5": 0.0 if index == 0 else 1.0,
                        TARGET_COLUMN: float((index * 2 + round_number) % 7),
                        "split": split,
                    }
                )
                for candidate in config.POSITIONS:
                    row[f"position_{candidate}"] = (
                        1.0 if candidate == position else 0.0
                    )
                rows.append(row)
    return pd.DataFrame(rows)


class ConstantModel:
    """Minimal estimator double with deterministic predictions."""

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.value, dtype=float)


def test_evaluate_all_writes_byte_identical_files_on_two_runs(tmp_path):
    table = make_model_table()
    models = {
        "baseline": ConstantModel(1.0),
        "linear": ConstantModel(1.5),
        "tree": ConstantModel(2.0),
        "forest": ConstantModel(2.5),
        "hgb": ConstantModel(3.0),
    }

    runs = [tmp_path / "run1", tmp_path / "run2"]
    for run in runs:
        evaluate_all(
            table,
            models,
            results_dir=run / "results",
            figures_dir=run / "figures",
        )

    def relative_files(root: Path) -> list[Path]:
        return sorted(path.relative_to(root) for path in root.rglob("*") if path.is_file())

    first_files = relative_files(runs[0])
    second_files = relative_files(runs[1])

    assert first_files == second_files
    assert {path.name for path in first_files} >= {
        "metrics.csv",
        "metrics_by_position.csv",
        "error_analysis.csv",
        "selection_metrics.csv",
        "selection_per_gw.csv",
        "predicted_vs_actual.png",
        "model_comparison.png",
        "top10_points_per_gw.png",
        "error_by_position.png",
        "error_distribution.png",
    }
    for relative_path in first_files:
        assert (runs[0] / relative_path).read_bytes() == (
            runs[1] / relative_path
        ).read_bytes(), f"{relative_path.as_posix()} differs between runs"
