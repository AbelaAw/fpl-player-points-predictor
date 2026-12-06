"""Evaluate the saved models on the validation and test splits.

The saved artifacts were refit on ``train + val`` in Phase 4, so validation
metrics here are optimistic and are reported separately from the test metrics.
No hyper-parameter tuning or model selection is performed on the test split.

Usage (from the repository root):
    python -m src.evaluate_models
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.baseline import BASELINE_INPUT_COLUMNS
from src.features import FEATURE_COLUMNS, SEASON_ORDER, TARGET_COLUMN
from src.train_models import MODEL_NAMES

logger = logging.getLogger(__name__)

EVAL_SPLITS = ["val", "test"]
SELECTION_RULES = ["eligible", "unfiltered"]
REFERENCE_STRATEGIES = ["random", "oracle"]
SELECTION_STRATEGIES = MODEL_NAMES + REFERENCE_STRATEGIES
TOP_K = 10
PREDICTION_PREFIX = "pred_"
ERROR_THRESHOLDS = (1, 2, 3, 5, 8)
CALIBRATION_BINS = 10

MODEL_COLORS = {
    "baseline": "#222222",
    "linear": "#1f77b4",
    "tree": "#ff7f0e",
    "forest": "#2ca02c",
    "hgb": "#9467bd",
}
ORACLE_COLOR = "#d62728"


def load_models(model_dir: Path | str = config.MODELS_DIR) -> dict[str, object]:
    """Load the five saved model artifacts."""
    model_dir = Path(model_dir)
    missing = [
        model_name
        for model_name in MODEL_NAMES
        if not (model_dir / f"{model_name}.joblib").exists()
    ]
    if missing:
        raise SystemExit(
            "Missing model artifacts: "
            + ", ".join(missing)
            + ". Run python -m src.train_models first."
        )
    return {
        model_name: joblib.load(model_dir / f"{model_name}.joblib")
        for model_name in MODEL_NAMES
    }


def predict_models(frame: pd.DataFrame, models: dict[str, object]) -> pd.DataFrame:
    """Return a copy of the frame with one prediction column per model."""
    predicted = frame.copy()
    for model_name in MODEL_NAMES:
        model = models[model_name]
        if model_name == "baseline":
            predicted[f"{PREDICTION_PREFIX}{model_name}"] = model.predict(
                predicted[BASELINE_INPUT_COLUMNS]
            )
        else:
            predicted[f"{PREDICTION_PREFIX}{model_name}"] = model.predict(
                predicted[FEATURE_COLUMNS]
            )
    return predicted


def split_bounds(frame: pd.DataFrame) -> tuple[str, str]:
    """Return first and last (season, round) labels for a split."""
    ordered = frame.assign(
        _season_order=frame["season"].map(SEASON_ORDER)
    ).sort_values(["_season_order", "round"], kind="mergesort")
    if ordered.empty:
        raise ValueError("Cannot describe an empty split")
    first = ordered.iloc[0]
    last = ordered.iloc[-1]
    return (
        f"{first['season']} R{int(first['round'])}",
        f"{last['season']} R{int(last['round'])}",
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE and R2 for one set of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def error_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Summarise the absolute-error distribution for one model and split."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    absolute_error = np.abs(y_true - y_pred)
    summary = {
        "n_rows": int(absolute_error.size),
        "mean_AE": float(absolute_error.mean()),
        "median_AE": float(np.median(absolute_error)),
        "p90_AE": float(np.percentile(absolute_error, 90)),
        "p99_AE": float(np.percentile(absolute_error, 99)),
        "max_AE": float(absolute_error.max()),
    }
    for threshold in ERROR_THRESHOLDS:
        summary[f"share_within_{threshold}"] = float(
            (absolute_error <= threshold).mean()
        )
    return summary


def compute_error_analysis(
    predictions_by_split: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Absolute-error distribution and calibration-tail shares per model/split."""
    rows = []
    for split in EVAL_SPLITS:
        frame = predictions_by_split[split]
        for model_name in MODEL_NAMES:
            summary = error_summary(
                frame[TARGET_COLUMN],
                frame[f"{PREDICTION_PREFIX}{model_name}"],
            )
            rows.append({"model": model_name, "split": split, **summary})

    analysis = pd.DataFrame(rows)
    split_order = {split: index for index, split in enumerate(EVAL_SPLITS)}
    model_order = {model: index for index, model in enumerate(MODEL_NAMES)}
    analysis = analysis.assign(
        _split=analysis["split"].map(split_order),
        _model=analysis["model"].map(model_order),
    ).sort_values(["_split", "_model"], kind="mergesort")
    analysis = analysis.drop(columns=["_split", "_model"]).reset_index(drop=True)

    share_columns = [
        f"share_within_{threshold}" for threshold in ERROR_THRESHOLDS
    ]
    value_columns = [
        "mean_AE",
        "median_AE",
        "p90_AE",
        "p99_AE",
        "max_AE",
        *share_columns,
    ]
    for column in value_columns:
        analysis[column] = analysis[column].round(6)

    return analysis[
        [
            "model",
            "split",
            "n_rows",
            "mean_AE",
            "median_AE",
            "p90_AE",
            "p99_AE",
            "max_AE",
            *share_columns,
        ]
    ]


def compute_regression_metrics(
    predictions_by_split: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the overall and per-position metric tables."""
    overall_rows = []
    position_rows = []

    for split in EVAL_SPLITS:
        frame = predictions_by_split[split]
        eval_start, eval_end = split_bounds(frame)
        for model_name in MODEL_NAMES:
            prediction_column = f"{PREDICTION_PREFIX}{model_name}"
            y_true = frame[TARGET_COLUMN].to_numpy(dtype=float)
            y_pred = frame[prediction_column].to_numpy(dtype=float)
            metrics = regression_metrics(y_true, y_pred)
            overall_rows.append(
                {
                    "model": model_name,
                    "split": split,
                    "n_rows": len(frame),
                    "eval_start": eval_start,
                    "eval_end": eval_end,
                    **metrics,
                }
            )

            for position in config.POSITIONS:
                subset = frame[frame["position"] == position]
                if len(subset) >= 2:
                    position_metrics = regression_metrics(
                        subset[TARGET_COLUMN], subset[prediction_column]
                    )
                else:
                    position_metrics = {
                        "MAE": np.nan,
                        "RMSE": np.nan,
                        "R2": np.nan,
                    }
                position_rows.append(
                    {
                        "model": model_name,
                        "split": split,
                        "position": position,
                        "n_rows": len(subset),
                        "eval_start": eval_start,
                        "eval_end": eval_end,
                        **position_metrics,
                    }
                )

    overall = pd.DataFrame(overall_rows)
    by_position = pd.DataFrame(position_rows)

    split_order = {split: index for index, split in enumerate(EVAL_SPLITS)}
    model_order = {model: index for index, model in enumerate(MODEL_NAMES)}
    position_order = {
        position: index for index, position in enumerate(config.POSITIONS)
    }

    overall = overall.assign(
        _split=overall["split"].map(split_order),
        _model=overall["model"].map(model_order),
    ).sort_values(["_split", "_model"], kind="mergesort")
    overall = overall.drop(columns=["_split", "_model"]).reset_index(drop=True)

    by_position = by_position.assign(
        _split=by_position["split"].map(split_order),
        _model=by_position["model"].map(model_order),
        _position=by_position["position"].map(position_order),
    ).sort_values(
        ["_split", "_model", "_position"], kind="mergesort"
    )
    by_position = by_position.drop(
        columns=["_split", "_model", "_position"]
    ).reset_index(drop=True)

    for column in ("MAE", "RMSE", "R2"):
        overall[column] = overall[column].round(6)
        by_position[column] = by_position[column].round(6)

    overall = overall[
        ["model", "split", "n_rows", "eval_start", "eval_end", "MAE", "RMSE", "R2"]
    ]
    by_position = by_position[
        [
            "model",
            "split",
            "position",
            "n_rows",
            "eval_start",
            "eval_end",
            "MAE",
            "RMSE",
            "R2",
        ]
    ]
    return overall, by_position


def eligible_mask(frame: pd.DataFrame) -> pd.Series:
    """Project eligibility rule from PROJECT_PLAN section 7."""
    return (frame["n_prior_gws"] >= 1) & (frame["min_roll5"] > 0)


def gameweek_groups(frame: pd.DataFrame):
    """Yield (season, round, group) in chronological order."""
    ordered = frame.assign(
        _season_order=frame["season"].map(SEASON_ORDER)
    ).sort_values(
        ["_season_order", "round", "player_code"], kind="mergesort"
    )
    if ordered["_season_order"].isna().any():
        raise ValueError("Unknown season in evaluation frame")
    for (season, round_number), group in ordered.groupby(
        ["season", "round"], sort=False
    ):
        yield season, int(round_number), group


def top_k_frame(frame: pd.DataFrame, score_column: str, k: int) -> pd.DataFrame:
    """Return the top-k rows by score, with a deterministic player-code tie-break."""
    if frame.empty or k <= 0:
        return frame.head(0)
    ordered = frame.sort_values(
        [score_column, "player_code"],
        ascending=[False, True],
        kind="mergesort",
        na_position="last",
    )
    return ordered.head(min(k, len(ordered)))


def mean_actual_of_top_k(
    frame: pd.DataFrame,
    score_column: str,
    k: int,
    target_column: str = TARGET_COLUMN,
) -> float:
    """Mean actual target of the k highest-scoring rows."""
    picked = top_k_frame(frame, score_column, k)
    if picked.empty:
        return float("nan")
    return float(picked[target_column].mean())


def random_mean_actual(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    k: int,
    target_column: str = TARGET_COLUMN,
) -> float:
    """Mean actual target of k randomly sampled rows."""
    if frame.empty or k <= 0:
        return float("nan")
    sample_size = min(k, len(frame))
    indices = rng.choice(len(frame), size=sample_size, replace=False)
    return float(frame.iloc[indices][target_column].mean())


def spearman_corr(
    frame: pd.DataFrame,
    prediction_column: str,
    target_column: str = TARGET_COLUMN,
) -> float:
    """Spearman rank correlation, computed without scipy."""
    if len(frame) < 2:
        return float("nan")
    predicted = pd.to_numeric(frame[prediction_column], errors="coerce")
    actual = pd.to_numeric(frame[target_column], errors="coerce")
    valid = predicted.notna() & actual.notna()
    if int(valid.sum()) < 2:
        return float("nan")
    predicted_rank = predicted[valid].rank(method="average")
    actual_rank = actual[valid].rank(method="average")
    if predicted_rank.nunique() < 2 or actual_rank.nunique() < 2:
        return float("nan")
    correlation = predicted_rank.corr(actual_rank)
    return float(correlation) if pd.notna(correlation) else float("nan")


def _difference(value: float, baseline: float) -> float:
    if pd.isna(value) or pd.isna(baseline):
        return float("nan")
    return float(value - baseline)


def compute_selection_per_gw(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Compute every selection metric for every Gameweek, rule and strategy."""
    rows = []

    for rule_index, rule in enumerate(SELECTION_RULES):
        rng = np.random.default_rng(config.SEED + rule_index)
        for season, round_number, group in gameweek_groups(frame):
            eligible = group[eligible_mask(group)]
            candidates = eligible if rule == "eligible" else group
            baseline_top10 = mean_actual_of_top_k(
                candidates, f"{PREDICTION_PREFIX}baseline", TOP_K
            )
            n_top_picked = min(TOP_K, len(candidates))

            base_row = {
                "split": split,
                "rule": rule,
                "season": season,
                "round": round_number,
                "n_players": len(group),
                "n_eligible": len(eligible),
                "n_ranked": len(candidates),
                "n_top_picked": n_top_picked,
                "baseline_top10_points": baseline_top10,
            }

            for model_name in MODEL_NAMES:
                prediction_column = f"{PREDICTION_PREFIX}{model_name}"
                top10_points = mean_actual_of_top_k(
                    candidates, prediction_column, TOP_K
                )
                rows.append(
                    {
                        **base_row,
                        "strategy": model_name,
                        "top10_points": top10_points,
                        "captain_points": mean_actual_of_top_k(
                            candidates, prediction_column, 1
                        ),
                        "spearman": spearman_corr(eligible, prediction_column),
                        "top10_diff_vs_baseline": _difference(
                            top10_points, baseline_top10
                        ),
                    }
                )

            random_top10 = random_mean_actual(candidates, rng, TOP_K)
            rows.append(
                {
                    **base_row,
                    "strategy": "random",
                    "top10_points": random_top10,
                    "captain_points": float("nan"),
                    "spearman": float("nan"),
                    "top10_diff_vs_baseline": _difference(
                        random_top10, baseline_top10
                    ),
                }
            )

            oracle_top10 = mean_actual_of_top_k(candidates, TARGET_COLUMN, TOP_K)
            rows.append(
                {
                    **base_row,
                    "strategy": "oracle",
                    "top10_points": oracle_top10,
                    "captain_points": float("nan"),
                    "spearman": float("nan"),
                    "top10_diff_vs_baseline": _difference(
                        oracle_top10, baseline_top10
                    ),
                }
            )

    return pd.DataFrame(rows)


def sort_selection_per_gw(per_gw: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row order for the per-GW selection table."""
    ordered = per_gw.copy()
    ordered["_split_order"] = ordered["split"].map(
        {split: index for index, split in enumerate(EVAL_SPLITS)}
    )
    ordered["_rule_order"] = ordered["rule"].map(
        {rule: index for index, rule in enumerate(SELECTION_RULES)}
    )
    ordered["_strategy_order"] = ordered["strategy"].map(
        {strategy: index for index, strategy in enumerate(SELECTION_STRATEGIES)}
    )
    ordered["_season_order"] = ordered["season"].map(SEASON_ORDER)
    ordered = ordered.sort_values(
        [
            "_split_order",
            "_rule_order",
            "_season_order",
            "round",
            "_strategy_order",
        ],
        kind="mergesort",
    ).drop(
        columns=["_split_order", "_rule_order", "_strategy_order", "_season_order"]
    )
    return ordered.reset_index(drop=True)


def summarize_selection(per_gw: pd.DataFrame) -> pd.DataFrame:
    """Average the per-GW selection metrics and add paired baseline differences."""
    rows = []
    for (split, rule, strategy), group in per_gw.groupby(
        ["split", "rule", "strategy"], sort=False
    ):
        rows.append(
            {
                "split": split,
                "rule": rule,
                "strategy": strategy,
                "n_gws": int(group["top10_points"].notna().sum()),
                "top10_mean": group["top10_points"].mean(),
                "top10_std": group["top10_points"].std(ddof=1),
                "captain_mean": group["captain_points"].mean(),
                "spearman_mean": group["spearman"].mean(),
                "diff_vs_baseline_mean": group["top10_diff_vs_baseline"].mean(),
                "diff_vs_baseline_std": group["top10_diff_vs_baseline"].std(ddof=1),
            }
        )

    summary = pd.DataFrame(rows)
    for column in (
        "top10_mean",
        "top10_std",
        "captain_mean",
        "spearman_mean",
        "diff_vs_baseline_mean",
        "diff_vs_baseline_std",
    ):
        summary[column] = summary[column].round(6)

    summary["_split_order"] = summary["split"].map(
        {split: index for index, split in enumerate(EVAL_SPLITS)}
    )
    summary["_rule_order"] = summary["rule"].map(
        {rule: index for index, rule in enumerate(SELECTION_RULES)}
    )
    summary["_strategy_order"] = summary["strategy"].map(
        {strategy: index for index, strategy in enumerate(SELECTION_STRATEGIES)}
    )
    summary = summary.sort_values(
        ["_split_order", "_rule_order", "_strategy_order"], kind="mergesort"
    ).drop(columns=["_split_order", "_rule_order", "_strategy_order"])
    return summary.reset_index(drop=True)[
        [
            "split",
            "rule",
            "strategy",
            "n_gws",
            "top10_mean",
            "top10_std",
            "captain_mean",
            "spearman_mean",
            "diff_vs_baseline_mean",
            "diff_vs_baseline_std",
        ]
    ]


def _save_figure(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path,
        dpi=140,
        bbox_inches="tight",
        metadata={"Software": "fpl-player-points-predictor"},
    )
    plt.close(figure)


def plot_predicted_vs_actual(
    frame: pd.DataFrame, model_name: str, path: Path
) -> None:
    """Scatter of actual vs predicted test points for one model."""
    actual = frame[TARGET_COLUMN].to_numpy(dtype=float)
    predicted = frame[f"{PREDICTION_PREFIX}{model_name}"].to_numpy(dtype=float)

    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(
        actual,
        predicted,
        s=8,
        alpha=0.25,
        color=MODEL_COLORS.get(model_name, "#1f77b4"),
        edgecolors="none",
    )
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    axis.plot(
        [low, high],
        [low, high],
        color="#444444",
        linestyle="--",
        linewidth=1.2,
        label="y = x",
    )
    axis.set_xlabel("Actual total points")
    axis.set_ylabel("Predicted total points")
    axis.set_title(
        f"Test predictions vs actual: {model_name}\n"
        "(lowest test MAE among saved models; descriptive only)"
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left")
    figure.tight_layout()
    _save_figure(figure, path)


def plot_model_comparison(metrics: pd.DataFrame, path: Path) -> None:
    """Grouped MAE and RMSE bars for the test split."""
    test = metrics[metrics["split"] == "test"].set_index("model").loc[MODEL_NAMES]
    positions = np.arange(len(MODEL_NAMES))
    width = 0.38

    figure, axis = plt.subplots(figsize=(9, 5))
    mae_bars = axis.bar(
        positions - width / 2,
        test["MAE"].to_numpy(dtype=float),
        width,
        label="MAE",
        color="#4c72b0",
    )
    rmse_bars = axis.bar(
        positions + width / 2,
        test["RMSE"].to_numpy(dtype=float),
        width,
        label="RMSE",
        color="#dd8452",
    )

    for bars in (mae_bars, rmse_bars):
        for bar in bars:
            height = bar.get_height()
            axis.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    axis.set_xticks(positions, MODEL_NAMES)
    axis.set_ylabel("Error (lower is better)")
    axis.set_title("Test regression metrics by model")
    axis.set_ylim(0, float(max(test["RMSE"].max(), test["MAE"].max())) * 1.18)
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, path)


def plot_top10_per_gw(per_gw: pd.DataFrame, path: Path) -> None:
    """Eligible top-10 actual points per test Gameweek."""
    subset = per_gw[
        (per_gw["split"] == "test") & (per_gw["rule"] == "eligible")
    ].copy()
    gameweeks = (
        subset.assign(_season_order=subset["season"].map(SEASON_ORDER))
        .sort_values(["_season_order", "round"], kind="mergesort")[
            ["season", "round"]
        ]
        .drop_duplicates()
    )

    figure, axis = plt.subplots(figsize=(11, 5.5))
    strategies = MODEL_NAMES + ["oracle"]
    for strategy in strategies:
        lookup = {
            (row.season, int(row.round)): row.top10_points
            for row in subset[subset["strategy"] == strategy].itertuples()
        }
        values = [
            lookup.get((season, int(round_number)), np.nan)
            for season, round_number in gameweeks.itertuples(index=False)
        ]
        if strategy == "oracle":
            axis.plot(
                range(len(gameweeks)),
                values,
                label="oracle (top-10 actual)",
                color=ORACLE_COLOR,
                linestyle="--",
                linewidth=1.8,
            )
        else:
            axis.plot(
                range(len(gameweeks)),
                values,
                label=strategy,
                color=MODEL_COLORS[strategy],
                linewidth=1.4,
            )

    axis.set_xticks(
        range(len(gameweeks)),
        [f"R{int(round_number)}" for _, round_number in gameweeks.itertuples(index=False)],
        fontsize=8,
    )
    axis.set_xlabel("Gameweek (test season)")
    axis.set_ylabel("Mean actual points of top 10")
    axis.set_title("Eligible top-10 actual points per Gameweek: models vs oracle")
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.2)
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    _save_figure(figure, path)


def plot_error_by_position(metrics_by_position: pd.DataFrame, path: Path) -> None:
    """Test MAE by position for every model."""
    test = metrics_by_position[metrics_by_position["split"] == "test"]
    positions = list(config.POSITIONS)
    x_positions = np.arange(len(positions))
    width = 0.8 / len(MODEL_NAMES)

    figure, axis = plt.subplots(figsize=(10, 5))
    for model_index, model_name in enumerate(MODEL_NAMES):
        lookup = {
            row.position: row.MAE
            for row in test[test["model"] == model_name].itertuples()
        }
        values = [lookup.get(position, np.nan) for position in positions]
        axis.bar(
            x_positions - 0.4 + width / 2 + model_index * width,
            values,
            width,
            label=model_name,
            color=MODEL_COLORS[model_name],
        )

    axis.set_xticks(x_positions, positions)
    axis.set_xlabel("Position")
    axis.set_ylabel("MAE (lower is better)")
    axis.set_title("Test MAE by position")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(ncol=len(MODEL_NAMES), fontsize=8)
    figure.tight_layout()
    _save_figure(figure, path)


def calibration_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> pd.DataFrame:
    """Mean actual vs mean predicted by prediction-quantile bin."""
    frame = pd.DataFrame(
        {
            "actual": np.asarray(y_true, dtype=float),
            "predicted": np.asarray(y_pred, dtype=float),
        }
    )
    edges = (
        frame["predicted"]
        .quantile(np.linspace(0.0, 1.0, n_bins + 1))
        .drop_duplicates()
        .to_numpy()
    )
    if edges.size < 2:
        frame["bin"] = 0
    else:
        frame["bin"] = pd.cut(
            frame["predicted"], bins=edges, include_lowest=True
        )
    curve = (
        frame.groupby("bin", observed=True)
        .agg(
            mean_predicted=("predicted", "mean"),
            mean_actual=("actual", "mean"),
            n_rows=("actual", "size"),
        )
        .reset_index(drop=True)
    )
    return curve


def plot_error_diagnostics(
    test_frame: pd.DataFrame, best_model: str, path: Path
) -> None:
    """Absolute-error ECDF for every model and calibration for the best model."""
    actual = test_frame[TARGET_COLUMN].to_numpy(dtype=float)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for model_name in MODEL_NAMES:
        predicted = test_frame[
            f"{PREDICTION_PREFIX}{model_name}"
        ].to_numpy(dtype=float)
        absolute_error = np.sort(np.abs(actual - predicted))
        share = np.arange(1, absolute_error.size + 1) / absolute_error.size
        axes[0].plot(
            absolute_error,
            share,
            color=MODEL_COLORS[model_name],
            linewidth=1.6,
            label=model_name,
        )
    for threshold in (1, 2, 3):
        axes[0].axvline(
            threshold, color="#888888", linestyle=":", linewidth=1.0
        )
    axes[0].set_xlim(0, 8)
    axes[0].set_ylim(0.4, 1.01)
    axes[0].set_xlabel("Absolute error (points)")
    axes[0].set_ylabel("Share of test player-Gameweeks with error \u2264 x")
    axes[0].set_title("Absolute-error cumulative distribution")
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8)

    best_predicted = test_frame[
        f"{PREDICTION_PREFIX}{best_model}"
    ].to_numpy(dtype=float)
    summary = error_summary(actual, best_predicted)
    annotation = (
        f"{best_model} on test:\n"
        f"median |error|: {summary['median_AE']:.2f}\n"
        f"within 1 pt: {summary['share_within_1'] * 100:.1f}%\n"
        f"within 2 pts: {summary['share_within_2'] * 100:.1f}%\n"
        f"within 3 pts: {summary['share_within_3'] * 100:.1f}%\n"
        f"errors > 5 pts: {(1 - summary['share_within_5']) * 100:.1f}%"
    )
    axes[0].text(
        0.97,
        0.05,
        annotation,
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#cccccc",
            "alpha": 0.9,
        },
    )

    curve = calibration_curve(actual, best_predicted)
    high = float(
        max(
            np.percentile(actual, 99),
            np.percentile(best_predicted, 99),
            5.0,
        )
    )
    axes[1].plot(
        [0.0, high],
        [0.0, high],
        color="#444444",
        linestyle="--",
        linewidth=1.2,
        label="perfect calibration",
    )
    axes[1].plot(
        curve["mean_predicted"],
        curve["mean_actual"],
        color=MODEL_COLORS.get(best_model, "#1f77b4"),
        marker="o",
        linewidth=1.8,
        label=f"{best_model} deciles",
    )
    axes[1].set_xlim(0, high)
    axes[1].set_ylim(0, high)
    axes[1].set_xlabel("Mean predicted points (prediction decile)")
    axes[1].set_ylabel("Mean actual points")
    axes[1].set_title("Calibration of the best test model")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8)
    axes[1].text(
        0.03,
        0.95,
        "Decile means track y = x closely,\n"
        "but the model predicts a conditional\n"
        "mean; rare individual hauls\n"
        "(e.g. 13 pts) remain large misses.",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#cccccc",
            "alpha": 0.9,
        },
    )

    figure.suptitle(
        "Test error diagnostics \u2014 left: all models; "
        f"right: best test model ({best_model}); descriptive only",
        fontsize=11,
    )
    figure.tight_layout()
    _save_figure(figure, path)


def evaluate_all(
    model_table: pd.DataFrame,
    models: dict[str, object],
    results_dir: Path | str = config.RESULTS_DIR,
    figures_dir: Path | str = config.FIGURES_DIR,
) -> dict[str, object]:
    """Score validation and test, write tables and figures, return the tables."""
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    predictions_by_split = {}
    for split in EVAL_SPLITS:
        frame = model_table[model_table["split"] == split].copy()
        if frame.empty:
            raise ValueError(f"No rows found for split={split!r}")
        predictions_by_split[split] = predict_models(frame, models)

    metrics, metrics_by_position = compute_regression_metrics(
        predictions_by_split
    )
    error_analysis = compute_error_analysis(predictions_by_split)

    per_gw = pd.concat(
        [
            compute_selection_per_gw(predictions_by_split[split], split)
            for split in EVAL_SPLITS
        ],
        ignore_index=True,
    )
    per_gw = sort_selection_per_gw(per_gw)
    selection_metrics = summarize_selection(per_gw)

    metrics.to_csv(results_dir / config.METRICS_PATH.name, index=False)
    metrics_by_position.to_csv(
        results_dir / config.METRICS_BY_POSITION_PATH.name, index=False
    )
    error_analysis.to_csv(
        results_dir / config.ERROR_ANALYSIS_PATH.name, index=False
    )
    selection_metrics.to_csv(
        results_dir / config.SELECTION_METRICS_PATH.name, index=False
    )
    per_gw.to_csv(results_dir / config.SELECTION_PER_GW_PATH.name, index=False)

    best_model = (
        metrics[metrics["split"] == "test"]
        .sort_values(["MAE", "model"], kind="mergesort")
        .iloc[0]["model"]
    )
    plot_predicted_vs_actual(
        predictions_by_split["test"],
        str(best_model),
        figures_dir / "predicted_vs_actual.png",
    )
    plot_model_comparison(metrics, figures_dir / "model_comparison.png")
    plot_top10_per_gw(per_gw, figures_dir / "top10_points_per_gw.png")
    plot_error_by_position(
        metrics_by_position, figures_dir / "error_by_position.png"
    )
    plot_error_diagnostics(
        predictions_by_split["test"],
        str(best_model),
        figures_dir / "error_distribution.png",
    )

    return {
        "metrics": metrics,
        "metrics_by_position": metrics_by_position,
        "error_analysis": error_analysis,
        "selection_metrics": selection_metrics,
        "selection_per_gw": per_gw,
        "best_model": best_model,
    }


def _print_table(title: str, frame: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(frame.to_string(index=False, float_format="%.6f"))


def main() -> None:
    """Run Phase 5 evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not config.MODEL_TABLE_PATH.exists():
        raise SystemExit(
            f"{config.MODEL_TABLE_PATH.as_posix()} is missing. "
            "Run python -m src.features first."
        )

    model_table = pd.read_csv(
        config.MODEL_TABLE_PATH, dtype={"player_code": "string"}, low_memory=False
    )
    models = load_models()
    result = evaluate_all(model_table, models)

    metrics = result["metrics"]
    selection_metrics = result["selection_metrics"]

    test_metrics = metrics[metrics["split"] == "test"].sort_values(
        ["MAE", "model"], kind="mergesort"
    )
    _print_table(
        "Overall regression metrics (test split, sorted by MAE):",
        test_metrics[
            ["model", "n_rows", "eval_start", "eval_end", "MAE", "RMSE", "R2"]
        ],
    )

    validation_metrics = metrics[metrics["split"] == "val"]
    _print_table(
        "Validation split (reported separately; validation was included in the "
        "final refit, so these numbers are optimistic):",
        validation_metrics[
            ["model", "n_rows", "eval_start", "eval_end", "MAE", "RMSE", "R2"]
        ],
    )

    error_analysis = result["error_analysis"]
    test_errors = error_analysis[error_analysis["split"] == "test"].sort_values(
        ["mean_AE", "model"], kind="mergesort"
    )
    _print_table(
        "Test absolute-error distribution (descriptive only):",
        test_errors[
            [
                "model",
                "n_rows",
                "mean_AE",
                "median_AE",
                "p90_AE",
                "share_within_1",
                "share_within_2",
                "share_within_3",
                "share_within_5",
            ]
        ],
    )

    for rule in SELECTION_RULES:
        selected = selection_metrics[
            (selection_metrics["split"] == "test")
            & (selection_metrics["rule"] == rule)
        ]
        _print_table(
            f"Selection metrics (test, {rule} rule):",
            selected[
                [
                    "strategy",
                    "n_gws",
                    "top10_mean",
                    "top10_std",
                    "captain_mean",
                    "spearman_mean",
                    "diff_vs_baseline_mean",
                    "diff_vs_baseline_std",
                ]
            ],
        )

    print(
        "\nLowest test MAE: "
        f"{result['best_model']} (descriptive only; no test-based tuning or selection)."
    )
    print(f"Metrics: {config.METRICS_PATH.as_posix()}")
    print(f"Per-position metrics: {config.METRICS_BY_POSITION_PATH.as_posix()}")
    print(f"Error distribution: {config.ERROR_ANALYSIS_PATH.as_posix()}")
    print(f"Selection metrics: {config.SELECTION_METRICS_PATH.as_posix()}")
    print(f"Per-GW selection: {config.SELECTION_PER_GW_PATH.as_posix()}")
    print(f"Figures: {config.FIGURES_DIR.as_posix()}/")


if __name__ == "__main__":
    main()
