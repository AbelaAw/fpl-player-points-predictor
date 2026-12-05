"""Clean raw FPL files and build data/processed/player_gw.csv.

One row = one player in one Gameweek. Double Gameweek points/minutes/starts are
summed. No missing values are imputed here; that belongs in the feature step.

Usage (from the repository root):
    python -m src.prepare_data
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

KEY_COLUMNS = ["player_code", "season", "round"]
OUTPUT_COLUMNS = [
    "player_code",
    "season",
    "round",
    "name",
    "position",
    "team",
    "total_points",
    "minutes",
    "starts",
    "n_fixtures",
    "home_share",
    "value",
    "opp_difficulty",
]


def read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    """Read a CSV as UTF-8, falling back to Latin-1 if needed."""
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False), encoding
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not read {path} as UTF-8 or Latin-1")


def to_home_flag(series: pd.Series) -> pd.Series:
    """Convert booleans or true/false text to 1/0, preserving missing values."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("Int64")
    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype(str).str.strip().str.lower()
    mapped = text.map({"true": 1, "false": 0})
    return numeric.fillna(mapped).astype("Int64")


def player_code_map(players: pd.DataFrame | None) -> pd.DataFrame | None:
    """Return id -> player_code, or None when players_raw/code is unavailable."""
    if players is None or not {"id", "code"}.issubset(players.columns):
        return None

    mapping = players[["id", "code"]].copy()
    mapping["id"] = pd.to_numeric(mapping["id"], errors="coerce")
    mapping["code"] = pd.to_numeric(mapping["code"], errors="coerce")
    mapping = mapping.dropna(subset=["id", "code"])

    before = len(mapping)
    mapping = mapping.drop_duplicates(subset=["id"], keep="first")
    if len(mapping) != before:
        logger.warning(
            "players_raw has %d duplicate id rows; kept the first",
            before - len(mapping),
        )

    mapping["player_code"] = mapping["code"].astype("int64").astype(str)
    if mapping["player_code"].duplicated().any():
        logger.warning("players_raw code is not unique within this season")
    return mapping[["id", "player_code"]]


def add_opponent_difficulty(
    frame: pd.DataFrame, fixtures: pd.DataFrame | None
) -> tuple[pd.DataFrame, bool]:
    """Add the FDR faced by the player's team, averaged later per GW."""
    frame["opp_difficulty"] = np.nan
    if fixtures is None or fixtures.empty:
        return frame, False
    if not {"id", "team_h_difficulty", "team_a_difficulty"}.issubset(
        fixtures.columns
    ):
        return frame, False
    if "fixture" not in frame.columns or "was_home" not in frame.columns:
        return frame, False

    fdr = fixtures[["id", "team_h_difficulty", "team_a_difficulty"]].copy()
    fdr["id"] = pd.to_numeric(fdr["id"], errors="coerce")
    fdr["team_h_difficulty"] = pd.to_numeric(
        fdr["team_h_difficulty"], errors="coerce"
    )
    fdr["team_a_difficulty"] = pd.to_numeric(
        fdr["team_a_difficulty"], errors="coerce"
    )
    fdr = fdr.dropna(subset=["id"]).drop_duplicates(subset=["id"], keep="first")
    fdr = fdr.rename(columns={"id": "fixture"})

    frame["fixture"] = pd.to_numeric(frame["fixture"], errors="coerce")
    frame = frame.merge(fdr, on="fixture", how="left")

    # FPL difficulty is from each team's perspective: home players use the
    # home rating, away players use the away rating.
    home = frame["was_home"].fillna(0).astype(int).eq(1)
    frame["opp_difficulty"] = np.where(
        home, frame["team_h_difficulty"], frame["team_a_difficulty"]
    )
    frame.loc[frame["was_home"].isna(), "opp_difficulty"] = np.nan
    return frame, True


def aggregate_player_gw(
    gw: pd.DataFrame,
    season: str,
    players: pd.DataFrame | None = None,
    fixtures: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean one season's player-fixture rows and aggregate to player-Gameweek."""
    frame = gw.copy()

    # Exact duplicate rows are removed before anything else.
    before = len(frame)
    frame = frame.drop_duplicates()
    logger.info("%s: removed %d exact duplicate rows", season, before - len(frame))

    # xP is post-match information and must never reach the model table.
    if "xP" in frame.columns:
        frame = frame.drop(columns=["xP"])
        logger.info("%s: dropped xP column", season)

    for column in ("element", "round"):
        if column not in frame.columns:
            raise ValueError(f"{season}: required column '{column}' is missing")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    missing_key = frame[["element", "round"]].isna().any(axis=1)
    if missing_key.any():
        logger.warning(
            "%s: dropping %d rows with missing element or round",
            season,
            int(missing_key.sum()),
        )
        frame = frame.loc[~missing_key].copy()
    frame["round"] = frame["round"].astype(int)

    if "position" not in frame.columns:
        raise ValueError(f"{season}: required column 'position' is missing")
    frame["position"] = frame["position"].astype(str).str.strip().str.upper()

    before = len(frame)
    frame = frame[frame["position"].isin(config.POSITIONS)].copy()
    logger.info(
        "%s: dropped %d rows with non-player positions",
        season,
        before - len(frame),
    )

    for column in ("total_points", "minutes", "starts", "value"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "was_home" in frame.columns:
        frame["was_home"] = to_home_flag(frame["was_home"])

    # Map every element to the cross-season player code.
    mapping = player_code_map(players)
    if mapping is None:
        frame["player_code"] = frame["element"].map(
            lambda value: f"{season}:{int(value)}"
        )
        logger.warning(
            "%s: players_raw/code unavailable; using season:element fallback",
            season,
        )
    else:
        frame["element"] = pd.to_numeric(frame["element"], errors="coerce")
        mapping["id"] = pd.to_numeric(mapping["id"], errors="coerce")
        frame = frame.merge(mapping, left_on="element", right_on="id", how="left")
        missing_code = frame["player_code"].isna()
        if missing_code.any():
            logger.warning(
                "%s: %d elements missing from players_raw; using season:element fallback",
                season,
                int(missing_code.sum()),
            )
            frame.loc[missing_code, "player_code"] = frame.loc[
                missing_code, "element"
            ].map(lambda value: f"{season}:{int(value)}")
    frame["player_code"] = frame["player_code"].astype(str)
    frame["season"] = season

    frame, fdr_added = add_opponent_difficulty(frame, fixtures)
    if not fdr_added:
        logger.warning(
            "%s: fixtures.csv unavailable/incomplete; opp_difficulty left missing",
            season,
        )

    # Sort so that 'last' means the last fixture of the Gameweek.
    sort_columns = ["player_code", "round"]
    if "kickoff_time" in frame.columns:
        frame["kickoff_time"] = pd.to_datetime(
            frame["kickoff_time"], errors="coerce", utc=True
        )
        sort_columns.append("kickoff_time")
    if "fixture" in frame.columns:
        sort_columns.append("fixture")
    frame = frame.sort_values(sort_columns, kind="mergesort")

    grouped = (
        frame.groupby(KEY_COLUMNS, as_index=False, sort=False)
        .agg(
            name=("name", "last"),
            position=("position", "last"),
            team=("team", "last"),
            total_points=("total_points", lambda values: values.sum(min_count=1)),
            minutes=("minutes", lambda values: values.sum(min_count=1)),
            starts=("starts", lambda values: values.sum(min_count=1)),
            n_fixtures=("fixture", "size"),
            home_share=("was_home", "mean"),
            value=("value", "last"),
            opp_difficulty=("opp_difficulty", "mean"),
        )
        .reset_index(drop=True)
    )
    return grouped[OUTPUT_COLUMNS]


def main() -> None:
    """Build the player-GW table for every available season."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    frames = []
    for season in config.SEASONS:
        base = config.RAW_DIR / season
        gw_path = base / "gws" / "merged_gw.csv"
        players_path = base / "players_raw.csv"
        fixtures_path = base / "fixtures.csv"

        if not gw_path.exists():
            logger.warning("Skipping %s: %s is missing", season, gw_path.as_posix())
            continue

        gw, _ = read_csv_with_fallback(gw_path)
        players = (
            read_csv_with_fallback(players_path)[0]
            if players_path.exists()
            else None
        )
        fixtures = (
            read_csv_with_fallback(fixtures_path)[0]
            if fixtures_path.exists()
            else None
        )

        aggregated = aggregate_player_gw(gw, season, players, fixtures)
        logger.info("%s: %d player-GW rows", season, len(aggregated))
        frames.append(aggregated)

    if not frames:
        raise SystemExit("No usable seasons found. Run python -m src.download_data first.")

    result = pd.concat(frames, ignore_index=True)
    if "xP" in result.columns:  # defensive: it must never be present
        result = result.drop(columns=["xP"])

    duplicate_keys = int(result.duplicated(KEY_COLUMNS).sum())
    if duplicate_keys:
        raise ValueError(f"Processed data has {duplicate_keys} duplicate player-GW keys")

    result = result.sort_values(
        ["season", "round", "player_code"], kind="mergesort"
    ).reset_index(drop=True)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(config.PLAYER_GW_PATH, index=False)

    print(
        f"Wrote {config.PLAYER_GW_PATH.as_posix()}: "
        f"{len(result)} player-GW rows from {result['season'].nunique()} seasons"
    )
    print("Rows per season:")
    print(result.groupby("season").size().to_string())


if __name__ == "__main__":
    main()
