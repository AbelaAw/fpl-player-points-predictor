"""Build the leakage-safe player-Gameweek model table.

One output row = one ``(player_code, season, round)``. Every history feature is
computed from rows strictly before the target row:

* rows are sorted by the season order in ``src.config`` and then ``round``;
* history continues across seasons for the same ``player_code``;
* ``shift(1)`` is applied *before* any rolling window, so a row never sees
  itself or later rows.

History missing values are left as NaN. They are never filled with 0, because a
new player is genuinely different from a player who scored 0.

Usage (from the repository root):
    python -m src.features
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

KEY_COLUMNS = ["player_code", "season", "round"]
META_COLUMNS = ["name", "position", "team"]
TARGET_COLUMN = "total_points"

SEASON_ORDER = {season: order for order, season in enumerate(config.SEASONS)}
SPLIT_ORDER = ["train", "val", "test"]

# Previous-GW values. These are NaN for a player's first available row.
HISTORY_VALUE_FEATURES = [
    "prev_pts",
    "pts_roll3",
    "pts_roll5",
    "min_roll5",
    "starts_roll5",
    "price_prev",
]
# n_prior_gws is never missing: it is 0 for a player's first row.
HISTORY_FEATURES = HISTORY_VALUE_FEATURES + ["n_prior_gws"]

# Target-GW context. These come from the target row's schedule, not from play.
CONTEXT_FEATURES = ["home_share", "n_fixtures", "opp_difficulty"]
POSITION_FEATURES = [f"position_{position}" for position in config.POSITIONS]

FEATURE_COLUMNS = HISTORY_FEATURES + CONTEXT_FEATURES + POSITION_FEATURES

# Columns that must never be model inputs (see PROJECT_PLAN sections 4 and 5).
BANNED_FEATURES = (
    "xP",
    "minutes",
    "bonus",
    "bps",
    "ict_index",
    "goals_scored",
    "assists",
    "clean_sheets",
    TARGET_COLUMN,
)
BANNED_PREFIXES = ("expected_",)

REQUIRED_INPUT_COLUMNS = {
    "player_code",
    "season",
    "round",
    "name",
    "position",
    "team",
    "total_points",
    "minutes",
    "starts",
    "value",
    "home_share",
    "n_fixtures",
    "opp_difficulty",
}

OUTPUT_COLUMNS = (
    KEY_COLUMNS + META_COLUMNS + [TARGET_COLUMN] + FEATURE_COLUMNS + ["split"]
)


def banned_feature_columns(columns: list[str]) -> list[str]:
    """Return any column that is banned from the feature list."""
    banned = []
    for column in columns:
        if column in BANNED_FEATURES or column.startswith(BANNED_PREFIXES):
            banned.append(column)
    return banned


_banned = banned_feature_columns(FEATURE_COLUMNS)
if _banned:
    raise RuntimeError(f"Banned columns in FEATURE_COLUMNS: {_banned}")


def _shift_then_roll(series: pd.Series, window: int, how: str) -> pd.Series:
    """Shift one GW back, then roll, so the current row is never included."""
    shifted = series.shift(1)
    rolling = shifted.rolling(window=window, min_periods=1)
    return rolling.mean() if how == "mean" else rolling.sum()


def add_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add history features to a frame already sorted by player and time."""
    grouped = frame.groupby("player_code", sort=False)

    frame["prev_pts"] = grouped[TARGET_COLUMN].shift(1)
    frame["pts_roll3"] = grouped[TARGET_COLUMN].transform(
        lambda values: _shift_then_roll(values, 3, "mean")
    )
    frame["pts_roll5"] = grouped[TARGET_COLUMN].transform(
        lambda values: _shift_then_roll(values, 5, "mean")
    )
    frame["min_roll5"] = grouped["minutes"].transform(
        lambda values: _shift_then_roll(values, 5, "mean")
    )
    frame["starts_roll5"] = grouped["starts"].transform(
        lambda values: _shift_then_roll(values, 5, "sum")
    )
    frame["n_prior_gws"] = grouped.cumcount()

    # 'value' is in £0.1m in the raw FPL files; the feature is in £m.
    frame["price_prev"] = grouped["value"].shift(1) / 10.0
    return frame


def build_model_table(player_gw: pd.DataFrame) -> pd.DataFrame:
    """Turn the prepared player-GW table into the model table.

    Parameters
    ----------
    player_gw:
        Output of ``src.prepare_data`` with one row per
        ``(player_code, season, round)``.

    Returns
    -------
    pandas.DataFrame
        One row per player-GW with history features, target-GW context,
        the target ``total_points`` and the chronological split label.
    """
    missing = REQUIRED_INPUT_COLUMNS - set(player_gw.columns)
    if missing:
        raise ValueError(
            "player_gw is missing required columns: " + ", ".join(sorted(missing))
        )

    frame = player_gw.copy()
    frame["player_code"] = frame["player_code"].astype(str)
    frame["season_order"] = frame["season"].map(SEASON_ORDER)
    if frame["season_order"].isna().any():
        unknown = sorted(frame.loc[frame["season_order"].isna(), "season"].unique())
        raise ValueError(f"Unknown seasons (not in config.SEASONS): {unknown}")

    frame["round"] = pd.to_numeric(frame["round"], errors="coerce")
    if frame["round"].isna().any():
        raise ValueError("round has missing or non-numeric values")
    frame["round"] = frame["round"].astype(int)

    frame = frame.sort_values(
        ["player_code", "season_order", "round"], kind="mergesort"
    ).reset_index(drop=True)

    frame = add_history_features(frame)

    for position in config.POSITIONS:
        frame[f"position_{position}"] = (
            frame["position"].astype(str).str.upper() == position
        ).astype("int8")

    frame["split"] = frame["season"].map(config.SEASON_TO_SPLIT)
    if frame["split"].isna().any():
        unknown = sorted(frame.loc[frame["split"].isna(), "season"].unique())
        raise ValueError(f"Seasons without a split in config.SPLITS: {unknown}")

    # Chronological output order; feature values were computed before this sort.
    frame = frame.sort_values(
        ["season_order", "round", "player_code"], kind="mergesort"
    ).reset_index(drop=True)

    duplicate_keys = int(frame.duplicated(KEY_COLUMNS).sum())
    if duplicate_keys:
        raise ValueError(f"model table has {duplicate_keys} duplicate player-GW keys")

    return frame[OUTPUT_COLUMNS].copy()


def _split_boundaries(frame: pd.DataFrame) -> dict[str, tuple[tuple[str, int], tuple[str, int]]]:
    """Return first/last (season, round) for each split in chronological order."""
    ordered = frame.assign(
        season_order=frame["season"].map(SEASON_ORDER)
    ).sort_values(["season_order", "round"], kind="mergesort")

    boundaries = {}
    for split in SPLIT_ORDER:
        subset = ordered[ordered["split"] == split]
        if subset.empty:
            continue
        first = subset.iloc[0]
        last = subset.iloc[-1]
        boundaries[split] = (
            (first["season"], int(first["round"])),
            (last["season"], int(last["round"])),
        )
    return boundaries


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def build_feature_report(model_table: pd.DataFrame) -> str:
    """Build the Markdown report from the generated model table."""
    total_rows = len(model_table)
    boundaries = _split_boundaries(model_table)
    new_player_mask = model_table["n_prior_gws"] == 0

    row_table = []
    for split in SPLIT_ORDER:
        subset = model_table[model_table["split"] == split]
        split_new = int((subset["n_prior_gws"] == 0).sum())
        share = len(subset) / total_rows if total_rows else 0.0
        new_share = split_new / len(subset) if len(subset) else 0.0
        first, last = boundaries.get(split, (("-", 0), ("-", 0)))
        row_table.append(
            [
                split,
                ", ".join(config.SPLITS[split]),
                len(subset),
                f"{share * 100:.2f}%",
                f"{first[0]} R{first[1]}",
                f"{last[0]} R{last[1]}",
                split_new,
                f"{new_share * 100:.2f}%",
            ]
        )

    overall_new = int(new_player_mask.sum())
    overall_new_share = overall_new / total_rows if total_rows else 0.0
    row_table.append(
        [
            "total",
            ", ".join(config.SEASONS),
            total_rows,
            "100.00%",
            "-",
            "-",
            overall_new,
            f"{overall_new_share * 100:.2f}%",
        ]
    )

    missing_rows = []
    for feature in FEATURE_COLUMNS:
        row = [feature]
        for split in SPLIT_ORDER:
            subset = model_table[model_table["split"] == split]
            rate = subset[feature].isna().mean() if len(subset) else float("nan")
            row.append(f"{rate * 100:.2f}%")
        overall = model_table[feature].isna().mean() if total_rows else float("nan")
        row.append(f"{overall * 100:.2f}%")
        missing_rows.append(row)

    new_rows = []
    for split in SPLIT_ORDER:
        subset = model_table[model_table["split"] == split]
        count = int((subset["n_prior_gws"] == 0).sum())
        share = count / len(subset) if len(subset) else 0.0
        new_rows.append([split, count, len(subset), f"{share * 100:.2f}%"])
    new_rows.append(["total", overall_new, total_rows, f"{overall_new_share * 100:.2f}%"])

    opp_missing = int(model_table["opp_difficulty"].isna().sum())
    opp_min = model_table["opp_difficulty"].min()
    opp_max = model_table["opp_difficulty"].max()
    duplicate_keys = int(model_table.duplicated(KEY_COLUMNS).sum())

    lines = [
        "# Feature report",
        "",
        f"Generated at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Source table: `{config.PLAYER_GW_PATH.as_posix()}`",
        f"Output table: `{config.MODEL_TABLE_PATH.as_posix()}`",
        f"Target: `{TARGET_COLUMN}`",
        f"Seasons: {', '.join(config.SEASONS)}",
        "Split (from `src/config.py`): "
        + "; ".join(f"{split} = {', '.join(seasons)}" for split, seasons in config.SPLITS.items()),
        "",
        f"- model-table rows: **{total_rows}**",
        f"- unique `(player_code, season, round)` keys: **{'yes' if duplicate_keys == 0 else 'NO'}**",
        f"- feature columns ({len(FEATURE_COLUMNS)}): {', '.join(f'`{c}`' for c in FEATURE_COLUMNS)}",
        "",
        "## Row counts and split boundaries",
        "",
        _markdown_table(
            [
                "split",
                "seasons",
                "rows",
                "share of rows",
                "first (season, round)",
                "last (season, round)",
                "new-player rows",
                "new-player share",
            ],
            row_table,
        ),
        "",
        "Splits are chronological. `train` is entirely before `val`, and `val` is "
        "entirely before `test`.",
        "",
        "## Missing-value rate per feature per split",
        "",
        "Rates are the share of rows where the feature is NaN. Missing history is "
        "left as NaN (never imputed here); `n_prior_gws=0` identifies new players.",
        "",
        _markdown_table(
            ["feature", *SPLIT_ORDER, "overall"],
            missing_rows,
        ),
        "",
        "## New-player rows",
        "",
        "A new-player row has `n_prior_gws == 0`: no earlier player-GW row exists "
        "for that `player_code` in the available seasons. Its history features are "
        "NaN by design, not 0. New players stay in the table.",
        "",
        _markdown_table(
            ["split", "new-player rows", "rows", "share of split"],
            new_rows,
        ),
        "",
        "## Feature decisions",
        "",
        "- **History features** (`prev_pts`, `pts_roll3`, `pts_roll5`, "
        "`min_roll5`, `starts_roll5`, `price_prev`, `n_prior_gws`) are built on "
        "the aggregated player-GW row with `shift(1)` before every rolling window. "
        "Row *t* therefore uses only rows < *t*.",
        "- **Cross-season continuity:** a player's history continues across "
        "seasons, sorted by the season order in `src/config.py` and then `round`. "
        "Documented limitation: the summer gap makes older form staler.",
        "- **Double Gameweeks:** Phase 2 already summed points/minutes/starts into "
        "one player-GW row. Both fixtures of a DGW are therefore in the same "
        "target row and cannot leak into one another.",
        f"- **`opp_difficulty` is included.** `player_gw.csv` has "
        f"**{opp_missing}** missing values and range "
        f"**{opp_min:g}–{opp_max:g}**. The Phase 2 audit confirmed it is derived "
        "from `fixtures.csv` team difficulty for the target fixtures (known before "
        "the GW) and averaged across a DGW.",
        "- **`price_prev`** is the previous player-GW row's `value` divided by 10, "
        "so it is in £m. The current row's price is not a feature.",
        "- **`home_share` and `n_fixtures`** describe the target GW's schedule "
        "(0.5 home share for a two-fixture DGW) and are known before kick-off.",
        "- **Position** is one-hot encoded as `position_GK`, `position_DEF`, "
        "`position_MID`, `position_FWD`; there is no ordinal position feature.",
        f"- **Excluded as features:** `xP`; same-GW `minutes`, `bonus`, `bps`, "
        "`ict_index`, `expected_*`, `goals_scored`, `assists`, `clean_sheets`; the "
        f"target `{TARGET_COLUMN}`; any end-of-season totals.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Build ``model_table.csv`` and ``results/feature_report.md``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not config.PLAYER_GW_PATH.exists():
        raise SystemExit(
            f"{config.PLAYER_GW_PATH.as_posix()} is missing. "
            "Run python -m src.prepare_data first."
        )

    player_gw = pd.read_csv(
        config.PLAYER_GW_PATH, dtype={"player_code": "string"}, low_memory=False
    )
    model_table = build_model_table(player_gw)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model_table.to_csv(config.MODEL_TABLE_PATH, index=False)

    report = build_feature_report(model_table)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FEATURE_REPORT_PATH.write_text(report + "\n", encoding="utf-8")

    print(f"Wrote {config.MODEL_TABLE_PATH.as_posix()}: {len(model_table)} rows")
    print(f"Wrote {config.FEATURE_REPORT_PATH.as_posix()}")
    print(model_table.groupby("split", sort=False).size().to_string())


if __name__ == "__main__":
    main()
