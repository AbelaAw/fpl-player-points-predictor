"""Tests for the Phase 4 training workflow."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.train_models import (
    BASELINE_INPUT_COLUMNS,
    MODEL_NAMES,
    BaselineRegressor,
    split_train_val,
    train_models,
)

ARTIFACT_PATHS = [Path(config.MODELS_DIR) / f"{name}.joblib" for name in MODEL_NAMES]


def test_baseline_uses_pts_roll3_then_position_mean_fallback():
    train = pd.DataFrame(
        {
            "position": ["MID", "MID", "DEF", "DEF", "GK", "GK", "FWD", "FWD"],
            "pts_roll3": [2.0, np.nan, 4.0, np.nan, 1.0, np.nan, 3.0, np.nan],
        }
    )
    target = np.array([2.0, 4.0, 4.0, 6.0, 1.0, 3.0, 3.0, 5.0])
    baseline = BaselineRegressor().fit(train, target)

    assert baseline.position_means_ == {
        "MID": 3.0,
        "DEF": 5.0,
        "GK": 2.0,
        "FWD": 4.0,
    }

    frame = pd.DataFrame(
        {
            "position": ["MID", "DEF", "GK", "FWD", "MID", "UNKNOWN"],
            "pts_roll3": [7.0, np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )
    predictions = baseline.predict(frame)

    assert predictions.shape == (len(frame),)
    assert predictions[0] == pytest.approx(7.0)  # pts_roll3 is used when present
    assert predictions[1] == pytest.approx(5.0)  # DEF training mean
    assert predictions[2] == pytest.approx(2.0)  # GK training mean
    assert predictions[3] == pytest.approx(4.0)  # FWD training mean
    assert predictions[4] == pytest.approx(3.0)  # MID training mean
    assert predictions[5] == pytest.approx(float(target.mean()))  # global mean


def make_model_table() -> pd.DataFrame:
    """Small table with all three splits and the required model columns."""
    positions = ["GK", "DEF", "MID", "FWD"]
    rows = []
    for split, seasons in config.SPLITS.items():
        for season in seasons:
            for index in range(12):
                position = positions[index % len(positions)]
                row = {column: 0.0 for column in FEATURE_COLUMNS}
                row.update(
                    {
                        "player_code": f"{split}-{season}-{index}",
                        "season": season,
                        "round": index + 1,
                        "name": "Synthetic Player",
                        "position": position,
                        "team": "Synthetic Team",
                        TARGET_COLUMN: float(index % 6),
                        "split": split,
                        "pts_roll3": np.nan if index == 0 else float(index % 5),
                    }
                )
                for candidate in config.POSITIONS:
                    row[f"position_{candidate}"] = (
                        1.0 if candidate == position else 0.0
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def test_split_train_val_excludes_test_rows():
    table = make_model_table()
    train, val = split_train_val(table)

    assert set(train["split"]) == {"train"}
    assert set(val["split"]) == {"val"}
    assert len(train) + len(val) < len(table)


def test_train_models_rejects_test_rows_in_train_frame(tmp_path):
    table = make_model_table()
    test_rows = table[table["split"] == "test"]
    val_rows = table[table["split"] == "val"]

    with pytest.raises(ValueError, match="Test rows must never reach training"):
        train_models(
            test_rows,
            val_rows,
            model_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
        )


def test_train_models_rejects_test_rows_in_validation_frame(tmp_path):
    table = make_model_table()
    train_rows = table[table["split"] == "train"]
    test_rows = table[table["split"] == "test"]

    with pytest.raises(ValueError, match="Test rows must never reach training"):
        train_models(
            train_rows,
            test_rows,
            model_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
        )


@pytest.mark.skipif(
    not all(path.exists() for path in ARTIFACT_PATHS),
    reason="run python -m src.train_models first",
)
def test_saved_models_reload_and_predict():
    table = pd.read_csv(
        config.MODEL_TABLE_PATH, dtype={"player_code": "string"}, low_memory=False
    )
    sample = table[table["split"] == "test"].head(25).copy()
    assert len(sample) == 25

    for model_name in MODEL_NAMES:
        model = joblib.load(Path(config.MODELS_DIR) / f"{model_name}.joblib")
        if model_name == "baseline":
            predictions = model.predict(sample[BASELINE_INPUT_COLUMNS])
        else:
            predictions = model.predict(sample[FEATURE_COLUMNS])
        predictions = np.asarray(predictions)

        assert predictions.shape == (len(sample),)
        assert np.isfinite(predictions).all()
