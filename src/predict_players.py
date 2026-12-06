"""Load saved models and rank players for a historical Gameweek.

The app uses this module for backtest rankings. ``actual_points`` in the
returned frame is the known target-GW points, so it must only be shown in
backtest mode. Prospective data is intentionally out of scope for this phase.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from src import config
from src.baseline import BASELINE_INPUT_COLUMNS
from src.features import FEATURE_COLUMNS, SEASON_ORDER, TARGET_COLUMN
from src.train_models import MODEL_NAMES

BACKTEST_SPLITS = ("val", "test")
BACKTEST_SEASONS = tuple(
    season for split in BACKTEST_SPLITS for season in config.SPLITS[split]
)
RANKED_COLUMNS = [
    "name",
    "team",
    "position",
    "price",
    "predicted_points",
    "actual_points",
    "pts_roll3",
    "min_roll5",
    "last5_points",
    "player_code",
]
KEY_COLUMNS = ["player_code", "season", "round"]
PROSPECTIVE_GLOB = "prospective_*.csv"


def _missing_file_error(path: Path | str, command: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"{Path(path).as_posix()} is missing. Run `{command}` first."
    )


def load_model(
    name: str, model_dir: Path | str = config.MODELS_DIR
) -> object:
    """Load one saved model, with a setup hint when the artifact is missing."""
    if name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model {name!r}. Choose one of: {', '.join(MODEL_NAMES)}."
        )
    path = Path(model_dir) / f"{name}.joblib"
    if not path.exists():
        raise _missing_file_error(path, "python -m src.train_models")
    return joblib.load(path)


def load_model_table(
    path: Path | str = config.MODEL_TABLE_PATH,
) -> pd.DataFrame:
    """Load the feature table used for historical ranking."""
    path = Path(path)
    if not path.exists():
        raise _missing_file_error(
            path,
            "python -m src.features "
            "(after python -m src.prepare_data)",
        )
    return pd.read_csv(
        path, dtype={"player_code": "string"}, low_memory=False
    )


def load_player_gw(
    path: Path | str = config.PLAYER_GW_PATH,
) -> pd.DataFrame:
    """Load prepared player-Gameweek rows for prices, minutes and history."""
    path = Path(path)
    if not path.exists():
        raise _missing_file_error(path, "python -m src.prepare_data")
    return pd.read_csv(
        path, dtype={"player_code": "string"}, low_memory=False
    )


def load_metrics(
    path: Path | str = config.METRICS_PATH,
) -> pd.DataFrame | None:
    """Load Phase 5 metrics if they exist; otherwise return None."""
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_error_analysis(
    path: Path | str = config.ERROR_ANALYSIS_PATH,
) -> pd.DataFrame | None:
    """Load the per-model absolute-error summary if it exists."""
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def prospective_files(
    processed_dir: Path | str = config.PROCESSED_DIR,
) -> list[Path]:
    """Return any prospective CSV files, sorted for deterministic display."""
    return sorted(Path(processed_dir).glob(PROSPECTIVE_GLOB))


def available_backtest_seasons(
    table: pd.DataFrame | None = None,
) -> list[str]:
    """Validation and test seasons that actually have rows in the table."""
    if table is None:
        table = load_model_table()
    present = set(table["season"].dropna())
    return [season for season in BACKTEST_SEASONS if season in present]


def available_gameweeks(
    season: str, table: pd.DataFrame | None = None
) -> list[int]:
    """Sorted Gameweeks present for a season."""
    if table is None:
        table = load_model_table()
    rounds = table.loc[table["season"] == season, "round"].dropna().unique()
    return sorted(int(round_number) for round_number in rounds)


def _attach_player_details(
    frame: pd.DataFrame, player_gw: pd.DataFrame
) -> pd.DataFrame:
    """Add current price and minutes from prepared player-GW rows."""
    extras = player_gw[KEY_COLUMNS + ["value", "minutes"]].copy()
    extras["price"] = pd.to_numeric(extras["value"], errors="coerce") / 10.0
    extras = extras.drop(columns=["value"])
    merged = frame.merge(
        extras, on=KEY_COLUMNS, how="left", validate="one_to_one", sort=False
    )
    merged["price"] = pd.to_numeric(merged["price"], errors="coerce")
    if "price_prev" in merged.columns:
        merged["price"] = merged["price"].fillna(
            pd.to_numeric(merged["price_prev"], errors="coerce")
        )
    return merged


def _format_points(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "—"
    formatted = []
    for value in values:
        if pd.isna(value):
            formatted.append("?")
        elif float(value).is_integer():
            formatted.append(str(int(value)))
        else:
            formatted.append(f"{float(value):g}")
    return ", ".join(formatted)


def _recent_points(
    frame: pd.DataFrame,
    season: str,
    round_number: int,
    player_gw: pd.DataFrame,
    window: int = 5,
) -> pd.Series:
    """Format each player's actual points from the five preceding GWs."""
    if frame.empty:
        return pd.Series(dtype="object", index=frame.index)

    target_order = SEASON_ORDER[season]
    history = player_gw[
        player_gw["player_code"].astype(str).isin(
            set(frame["player_code"].astype(str))
        )
    ].copy()
    history["_season_order"] = history["season"].map(SEASON_ORDER)
    prior = history[
        (history["_season_order"] < target_order)
        | (
            (history["_season_order"] == target_order)
            & (history["round"] < round_number)
        )
    ].sort_values(
        ["player_code", "_season_order", "round"], kind="mergesort"
    )
    recent = prior.groupby("player_code", sort=False)[TARGET_COLUMN].apply(
        lambda values: list(values.tail(window))
    )
    return (
        frame["player_code"]
        .astype(str)
        .map(recent)
        .map(_format_points)
        .astype(object)
    )


def ranked_players(
    season: str,
    round: int,
    model_name: str,
    positions: Sequence[str] | None,
    price_min: float | None,
    price_max: float | None,
    top_n: int,
    *,
    table: pd.DataFrame | None = None,
    player_gw: pd.DataFrame | None = None,
    model: object | None = None,
) -> pd.DataFrame:
    """Return the ranked players for one historical Gameweek.

    Parameters are the app filters: season, Gameweek ``round``, model name,
    position list, inclusive price range and the number of rows to return.
    An empty position list yields an empty result rather than all positions.
    """
    if season not in SEASON_ORDER:
        raise ValueError(
            f"Unknown season {season!r}. Available seasons: "
            f"{', '.join(config.SEASONS)}."
        )
    try:
        round_number = int(round)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid Gameweek {round!r}.") from error
    if round_number < 1:
        raise ValueError(f"Invalid Gameweek {round_number}. Gameweeks start at 1.")

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model {model_name!r}. Choose one of: "
            f"{', '.join(MODEL_NAMES)}."
        )
    if price_min is not None and price_max is not None:
        if float(price_min) > float(price_max):
            raise ValueError(
                "Minimum price cannot be greater than maximum price "
                f"(£{float(price_min):.1f}m > £{float(price_max):.1f}m)."
            )
    if top_n is None:
        top_n = len(table) if table is not None else 20
    try:
        top_n = int(top_n)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid top-N value {top_n!r}.") from error
    if top_n < 1:
        raise ValueError("Top-N must be at least 1.")

    if positions is None:
        selected_positions = None
    elif isinstance(positions, str):
        selected_positions = [positions]
    else:
        selected_positions = list(dict.fromkeys(positions))
    if selected_positions:
        unknown_positions = set(selected_positions) - set(config.POSITIONS)
        if unknown_positions:
            raise ValueError(
                "Unknown position(s): "
                + ", ".join(sorted(unknown_positions))
                + f". Choose from: {', '.join(config.POSITIONS)}."
            )

    if table is None:
        table = load_model_table()
    if player_gw is None:
        player_gw = load_player_gw()
    if model is None:
        model = load_model(model_name)

    gameweek = table[
        (table["season"] == season) & (table["round"] == round_number)
    ].copy()
    if gameweek.empty:
        rounds = available_gameweeks(season, table)
        available = ", ".join(str(value) for value in rounds) or "none"
        raise ValueError(
            f"No rows found for {season} GW {round_number}. "
            f"Available Gameweeks: {available}."
        )

    gameweek = _attach_player_details(gameweek, player_gw)

    if selected_positions is not None:
        if not selected_positions:
            gameweek = gameweek.iloc[0:0]
        else:
            gameweek = gameweek[
                gameweek["position"].isin(selected_positions)
            ]

    if price_min is not None:
        gameweek = gameweek[gameweek["price"] >= float(price_min)]
    if price_max is not None:
        gameweek = gameweek[gameweek["price"] <= float(price_max)]

    if gameweek.empty:
        return pd.DataFrame(columns=RANKED_COLUMNS)

    if model_name == "baseline":
        predictions = model.predict(gameweek[BASELINE_INPUT_COLUMNS])
    else:
        predictions = model.predict(gameweek[FEATURE_COLUMNS])

    gameweek["predicted_points"] = np.asarray(predictions, dtype=float)
    gameweek["actual_points"] = gameweek[TARGET_COLUMN]
    gameweek["last5_points"] = _recent_points(
        gameweek, season, round_number, player_gw
    )
    gameweek = gameweek.sort_values(
        ["predicted_points", "player_code"],
        ascending=[False, True],
        kind="mergesort",
        na_position="last",
    ).head(top_n)
    return (
        gameweek[RANKED_COLUMNS]
        .reset_index(drop=True)
        .astype({"player_code": "string"})
    )


def player_history(
    player_code: str,
    season: str,
    round: int,
    n: int = 10,
    include_current: bool = True,
    player_gw: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return one player's recent Gameweek points and minutes."""
    if season not in SEASON_ORDER:
        raise ValueError(
            f"Unknown season {season!r}. Available seasons: "
            f"{', '.join(config.SEASONS)}."
        )
    if player_gw is None:
        player_gw = load_player_gw()

    target_order = SEASON_ORDER[season]
    round_number = int(round)
    history = player_gw[
        player_gw["player_code"].astype(str) == str(player_code)
    ].copy()
    history["_season_order"] = history["season"].map(SEASON_ORDER)
    if include_current:
        mask = (history["_season_order"] < target_order) | (
            (history["_season_order"] == target_order)
            & (history["round"] <= round_number)
        )
    else:
        mask = (history["_season_order"] < target_order) | (
            (history["_season_order"] == target_order)
            & (history["round"] < round_number)
        )
    history = history[mask].sort_values(
        ["_season_order", "round"], kind="mergesort"
    ).tail(int(n))
    history["gameweek"] = (
        history["season"].astype(str)
        + " R"
        + history["round"].astype(int).astype(str)
    )
    return history[
        ["season", "round", "gameweek", TARGET_COLUMN, "minutes"]
    ].rename(columns={TARGET_COLUMN: "points"}).reset_index(drop=True)
