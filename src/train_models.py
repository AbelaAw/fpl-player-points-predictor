"""Train the baseline and four scikit-learn regression models.

Tuning fits each candidate on the training split and scores it on the
validation split. The best configuration per model is then refit on
``train + val``. Test rows are never passed to the fitting or scoring code.

Usage (from the repository root):
    python -m src.train_models
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import config
from src.baseline import BASELINE_INPUT_COLUMNS, BaselineRegressor
from src.features import FEATURE_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)

MODEL_NAMES = ["baseline", "linear", "tree", "forest", "hgb"]
REQUIRED_COLUMNS = set(FEATURE_COLUMNS) | {
    TARGET_COLUMN,
    "split",
    *BASELINE_INPUT_COLUMNS,
}

GRIDS: dict[str, list[dict]] = {
    "linear": [{}],
    "tree": [{"max_depth": depth} for depth in (4, 6, 8)],
    "forest": [{"max_depth": depth} for depth in (8, 12)],
    "hgb": [
        {"learning_rate": rate, "max_depth": depth}
        for rate in (0.05, 0.1)
        for depth in (4, 6)
    ],
}


def make_estimator(model_name: str, params: dict) -> Pipeline:
    """Build a fresh pipeline for one model/config combination."""
    params = dict(params)

    if model_name == "linear":
        if params:
            raise ValueError("LinearRegression has no tuning parameters here")
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        )

    if model_name == "tree":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    DecisionTreeRegressor(
                        max_depth=params["max_depth"],
                        min_samples_leaf=50,
                        random_state=config.SEED,
                    ),
                ),
            ]
        )

    if model_name == "forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=params["max_depth"],
                        min_samples_leaf=20,
                        random_state=config.SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    if model_name == "hgb":
        # HistGradientBoosting handles NaN natively, so there is no imputer.
        return Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingRegressor(
                        learning_rate=params["learning_rate"],
                        max_depth=params["max_depth"],
                        max_iter=300,
                        early_stopping=False,
                        random_state=config.SEED,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown model: {model_name}")


def _check_required_columns(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            "Training frame is missing required columns: " + ", ".join(sorted(missing))
        )


def split_train_val(model_table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return train and validation rows, explicitly excluding test rows."""
    _check_required_columns(model_table)
    unknown_splits = set(model_table["split"].dropna().unique()) - set(config.SPLITS)
    if unknown_splits:
        raise ValueError(f"Unknown split labels: {sorted(unknown_splits)}")

    train = model_table.loc[model_table["split"] == "train"].copy()
    val = model_table.loc[model_table["split"] == "val"].copy()
    if train.empty or val.empty:
        raise ValueError("Both train and validation rows are required")
    return train, val


def validate_train_val_frames(
    train_frame: pd.DataFrame, val_frame: pd.DataFrame
) -> None:
    """Reject anything that is not purely train or purely validation rows."""
    for name, frame, expected in (
        ("train", train_frame, "train"),
        ("validation", val_frame, "val"),
    ):
        if frame.empty:
            raise ValueError(f"The {name} frame is empty")
        _check_required_columns(frame)
        found = set(frame["split"].dropna().unique())
        if found != {expected}:
            raise ValueError(
                f"The {name} frame must contain only split={expected!r}; "
                f"found {sorted(found)}. Test rows must never reach training."
            )
        if frame[TARGET_COLUMN].isna().any():
            raise ValueError(f"The {name} frame has missing {TARGET_COLUMN} values")


def fit_and_score(
    model_name: str,
    params: dict,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> tuple[object, float, float]:
    """Fit one candidate on train and return (estimator, validation MAE, seconds)."""
    started = time.perf_counter()
    y_train = train_frame[TARGET_COLUMN].to_numpy(dtype=float)
    y_val = val_frame[TARGET_COLUMN].to_numpy(dtype=float)

    if model_name == "baseline":
        estimator = BaselineRegressor().fit(
            train_frame[BASELINE_INPUT_COLUMNS], y_train
        )
        predictions = estimator.predict(val_frame[BASELINE_INPUT_COLUMNS])
    else:
        estimator = make_estimator(model_name, params)
        estimator.fit(train_frame[FEATURE_COLUMNS], y_train)
        predictions = estimator.predict(val_frame[FEATURE_COLUMNS])

    seconds = time.perf_counter() - started
    mae = float(mean_absolute_error(y_val, predictions))
    return estimator, mae, seconds


def train_models(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    model_dir: Path | str = config.MODELS_DIR,
    results_dir: Path | str = config.RESULTS_DIR,
    test_rows_excluded: int | None = None,
) -> dict:
    """Tune, refit on train+val, save artifacts and write logs.

    Returns a dictionary keyed by model name with the winning parameters and
    validation MAE.
    """
    validate_train_val_frames(train_frame, val_frame)

    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    tuning_rows: list[dict] = []
    best: dict[str, dict] = {}
    started = time.perf_counter()

    # Baseline: one configuration, scored on validation exactly like the others.
    logger.info("Scoring baseline")
    _, baseline_mae, baseline_seconds = fit_and_score(
        "baseline", {}, train_frame, val_frame
    )
    best["baseline"] = {
        "params": {},
        "val_mae": baseline_mae,
        "config_index": 1,
    }
    tuning_rows.append(
        {
            "model": "baseline",
            "config_index": 1,
            "params": json.dumps({}, sort_keys=True),
            "val_mae": baseline_mae,
            "train_rows": len(train_frame),
            "val_rows": len(val_frame),
            "fit_seconds": baseline_seconds,
        }
    )

    for model_name in ("linear", "tree", "forest", "hgb"):
        best_mae = None
        best_params = None
        best_index = None
        for config_index, params in enumerate(GRIDS[model_name], start=1):
            logger.info(
                "Scoring %s config %d/%d: %s",
                model_name,
                config_index,
                len(GRIDS[model_name]),
                params,
            )
            _, mae, seconds = fit_and_score(
                model_name, params, train_frame, val_frame
            )
            tuning_rows.append(
                {
                    "model": model_name,
                    "config_index": config_index,
                    "params": json.dumps(params, sort_keys=True),
                    "val_mae": mae,
                    "train_rows": len(train_frame),
                    "val_rows": len(val_frame),
                    "fit_seconds": seconds,
                }
            )
            if best_mae is None or mae < best_mae:
                best_mae = mae
                best_params = dict(params)
                best_index = config_index

        best[model_name] = {
            "params": best_params,
            "val_mae": float(best_mae),
            "config_index": int(best_index),
        }
        logger.info(
            "%s selected: %s val_mae=%.6f",
            model_name,
            best_params,
            best_mae,
        )

    for row in tuning_rows:
        row["is_best"] = int(row["config_index"] == best[row["model"]]["config_index"])

    tuning_frame = pd.DataFrame(tuning_rows)[
        [
            "model",
            "config_index",
            "params",
            "val_mae",
            "is_best",
            "train_rows",
            "val_rows",
            "fit_seconds",
        ]
    ]
    tuning_frame.to_csv(results_dir / config.TUNING_LOG_PATH.name, index=False)

    # Refit every winning configuration, including the baseline, on train+val.
    train_val = pd.concat([train_frame, val_frame], ignore_index=True)
    y_train_val = train_val[TARGET_COLUMN].to_numpy(dtype=float)
    refit_seconds: dict[str, float] = {}

    for model_name in MODEL_NAMES:
        logger.info("Refitting %s on train+val", model_name)
        refit_started = time.perf_counter()
        if model_name == "baseline":
            final_model = BaselineRegressor().fit(
                train_val[BASELINE_INPUT_COLUMNS], y_train_val
            )
        else:
            final_model = make_estimator(model_name, best[model_name]["params"])
            final_model.fit(train_val[FEATURE_COLUMNS], y_train_val)
        refit_seconds[model_name] = time.perf_counter() - refit_started
        joblib.dump(final_model, model_dir / f"{model_name}.joblib")

    wall_seconds = time.perf_counter() - started
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    payload = {
        "generated_at": generated_at,
        "seed": config.SEED,
        "selection_metric": "validation_mae",
        "train_rows": len(train_frame),
        "val_rows": len(val_frame),
        "refit_rows": len(train_val),
        "test_rows_excluded": test_rows_excluded,
        "models": {
            model_name: {
                "best_params": best[model_name]["params"],
                "val_mae": best[model_name]["val_mae"],
                "refit_on": "train+val",
                "refit_seconds": refit_seconds[model_name],
                "artifact": (model_dir / f"{model_name}.joblib").as_posix(),
            }
            for model_name in MODEL_NAMES
        },
    }
    (results_dir / config.BEST_PARAMS_PATH.name).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    model_rows = []
    for model_name in MODEL_NAMES:
        model_rows.append(
            [
                model_name,
                json.dumps(best[model_name]["params"], sort_keys=True),
                f"{best[model_name]['val_mae']:.6f}",
                len(train_val),
                f"{refit_seconds[model_name]:.2f}",
                f"{model_name}.joblib",
            ]
        )

    test_text = "not provided" if test_rows_excluded is None else str(test_rows_excluded)
    training_log = "\n".join(
        [
            "# Training log",
            "",
            f"Generated at: {generated_at}",
            f"Seed: {config.SEED}",
            "Selection metric: validation MAE (lower is better)",
            "",
            "## Rows",
            "",
            "| split | rows |",
            "|---|---|",
            f"| train | {len(train_frame)} |",
            f"| val | {len(val_frame)} |",
            f"| train+val (refit) | {len(train_val)} |",
            f"| test (excluded) | {test_text} |",
            "",
            "## Models",
            "",
            "| model | best params | validation MAE | refit rows | refit seconds | artifact |",
            "|---|---|---|---|---|---|",
            *[
                "| " + " | ".join(str(cell) for cell in row) + " |"
                for row in model_rows
            ],
            "",
            f"Total wall time (tuning + refit + artifact saves): **{wall_seconds:.2f}s**",
            "",
            "Test rows were not used for tuning, scoring or refitting. Missing "
            "history values are handled by the model pipelines (median imputation "
            "with missing indicators, or native NaN handling for HGB); they are "
            "not filled with 0 in the data.",
            "",
        ]
    )
    (results_dir / config.TRAINING_LOG_PATH.name).write_text(
        training_log, encoding="utf-8"
    )

    return best


def main() -> None:
    """Run the full Phase 4 training workflow."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not config.MODEL_TABLE_PATH.exists():
        raise SystemExit(
            f"{config.MODEL_TABLE_PATH.as_posix()} is missing. "
            "Run python -m src.features first."
        )

    model_table = pd.read_csv(
        config.MODEL_TABLE_PATH, dtype={"player_code": "string"}, low_memory=False
    )
    train_frame, val_frame = split_train_val(model_table)
    test_rows_excluded = int((model_table["split"] == "test").sum())

    logger.info(
        "Training rows=%d, validation rows=%d, test rows excluded=%d",
        len(train_frame),
        len(val_frame),
        test_rows_excluded,
    )

    best = train_models(
        train_frame,
        val_frame,
        test_rows_excluded=test_rows_excluded,
    )

    print("\nBest config per model (selected on validation MAE; refit on train+val):")
    for model_name in MODEL_NAMES:
        params = json.dumps(best[model_name]["params"], sort_keys=True)
        print(
            f"{model_name}: params={params} "
            f"val_mae={best[model_name]['val_mae']:.6f}"
        )
    print(f"\nArtifacts: {config.MODELS_DIR.as_posix()}/")
    print(f"Tuning log: {config.TUNING_LOG_PATH.as_posix()}")
    print(f"Best params: {config.BEST_PARAMS_PATH.as_posix()}")
    print(f"Training log: {config.TRAINING_LOG_PATH.as_posix()}")


if __name__ == "__main__":
    main()
