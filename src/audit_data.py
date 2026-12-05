"""Audit the downloaded raw FPL files and write results/data_audit.md.

Every number in the generated report is computed from the files on disk.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# Columns named in the project plan / DATA_DICTIONARY for GW files.
EXPECTED_GW_COLUMNS = [
    "name",
    "position",
    "team",
    "element",
    "fixture",
    "round",
    "opponent_team",
    "was_home",
    "kickoff_time",
    "team_h_score",
    "team_a_score",
    "total_points",
    "minutes",
    "starts",
    "value",
]

# Columns prepare_data.py cannot work without.
REQUIRED_GW_COLUMNS = [
    "position",
    "element",
    "fixture",
    "round",
    "was_home",
    "total_points",
    "minutes",
    "starts",
    "value",
]

KEY_NULL_COLUMNS = [
    "name",
    "position",
    "team",
    "element",
    "fixture",
    "round",
    "opponent_team",
    "was_home",
    "kickoff_time",
    "total_points",
    "minutes",
    "starts",
    "value",
]

BANNED_COLUMNS = ["xP"]


def read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    """Read a CSV as UTF-8, falling back to Latin-1 if needed."""
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False), encoding
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not read {path} as UTF-8 or Latin-1")


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    """Build a simple Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def load_season(season: str) -> dict[str, dict]:
    """Load all configured files for one season and record basic file facts."""
    files: dict[str, dict] = {}
    for label, relative_file in config.SEASON_FILES.items():
        path = config.RAW_DIR / season / relative_file
        info: dict = {
            "path": path,
            "exists": path.exists(),
            "size": None,
            "rows": None,
            "encoding": None,
            "frame": None,
            "error": None,
        }
        if path.exists():
            info["size"] = path.stat().st_size
            try:
                frame, encoding = read_csv_with_fallback(path)
                info["frame"] = frame
                info["rows"] = int(len(frame))
                info["encoding"] = encoding
            except Exception as exc:  # report instead of crashing the whole audit
                info["error"] = str(exc)
                logger.exception("Could not read %s", path)
        files[label] = info
    return files


def mapping_stats(gw: pd.DataFrame, players: pd.DataFrame | None) -> dict:
    """Check players_raw.code and the element -> code mapping."""
    result = {
        "players_present": players is not None,
        "has_id": False,
        "has_code": False,
        "duplicate_ids": None,
        "duplicate_codes": None,
        "one_to_one": None,
        "missing_elements": None,
    }
    if players is None:
        return result

    result["has_id"] = "id" in players.columns
    result["has_code"] = "code" in players.columns
    if not (result["has_id"] and result["has_code"]):
        return result

    mapping = players[["id", "code"]].copy()
    mapping["id"] = pd.to_numeric(mapping["id"], errors="coerce")
    mapping["code"] = pd.to_numeric(mapping["code"], errors="coerce")

    result["duplicate_ids"] = int(mapping["id"].duplicated().sum())
    result["duplicate_codes"] = int(mapping["code"].duplicated().sum())

    clean = mapping.dropna(subset=["id", "code"]).copy()
    per_id = clean.groupby("id")["code"].nunique()
    per_code = clean.groupby("code")["id"].nunique()
    result["one_to_one"] = bool(
        len(clean) > 0 and per_id.max() == 1 and per_code.max() == 1
    )

    if "element" in gw.columns:
        elements = pd.to_numeric(gw["element"], errors="coerce").dropna()
        known_ids = set(clean["id"].astype("int64"))
        result["missing_elements"] = int(
            len(set(elements.astype("int64")) - known_ids)
        )
    return result


def schedule_stats(fixtures: pd.DataFrame | None) -> dict | None:
    """Count schedule-side team-GW doubles and blanks from fixtures.csv."""
    if fixtures is None:
        return None
    needed = {"event", "team_h", "team_a"}
    if not needed.issubset(fixtures.columns):
        return None

    rows = fixtures.dropna(subset=["event", "team_h", "team_a"]).copy()
    if rows.empty:
        return None
    rows["event"] = pd.to_numeric(rows["event"], errors="coerce")
    rows = rows.dropna(subset=["event"])
    if rows.empty:
        return None
    rows["event"] = rows["event"].astype(int)

    counts: dict[tuple[int, int], int] = {}
    for side in ("team_h", "team_a"):
        for (team, event), number in rows.groupby([side, "event"]).size().items():
            key = (int(team), int(event))
            counts[key] = counts.get(key, 0) + int(number)

    teams = pd.unique(pd.concat([rows["team_h"], rows["team_a"]], ignore_index=True))
    max_event = int(rows["event"].max())
    total_combinations = len(teams) * max_event
    played_combinations = len(counts)
    return {
        "teams": int(len(teams)),
        "max_event": max_event,
        "team_gw_combinations": int(total_combinations),
        "team_gw_with_fixtures": int(played_combinations),
        "team_gw_blank": int(total_combinations - played_combinations),
        "team_gw_double": int(sum(1 for value in counts.values() if value > 1)),
        "max_fixtures_per_team_gw": int(max(counts.values())),
    }


def audit_season(season: str) -> tuple[dict, list[str], bool]:
    """Audit one season and return (summary row, detail lines, usable flag)."""
    files = load_season(season)
    gw_info = files["merged_gw"]
    gw = gw_info["frame"]

    details: list[str] = [f"## {season}", ""]

    file_rows = []
    for label, info in files.items():
        file_rows.append(
            [
                label,
                "yes" if info["exists"] else "NO",
                info["rows"] if info["rows"] is not None else "-",
                info["size"] if info["size"] is not None else "-",
                info["encoding"] if info["encoding"] else "-",
            ]
        )
    details.append(markdown_table(
        ["file", "present", "rows", "bytes", "encoding"], file_rows
    ))
    details.append("")

    if gw is None:
        details.append("**Usable: NO** — merged_gw.csv is missing or unreadable.")
        details.append("")
        summary = {
            "season": season,
            "usable": "NO",
            "gw_rows": 0,
            "rounds": "-",
            "code": "n/a",
            "mapping": "n/a",
            "non_player_rows": "-",
            "duplicate_extra": "-",
            "dgw_player_gws": "-",
        }
        return summary, details, False

    if "round" in gw.columns:
        rounds = pd.to_numeric(gw["round"], errors="coerce").dropna()
        round_range = (
            f"{int(rounds.min())}–{int(rounds.max())}" if len(rounds) else "n/a"
        )
    else:
        round_range = "n/a"

    missing_required = [c for c in REQUIRED_GW_COLUMNS if c not in gw.columns]
    missing_expected = [c for c in EXPECTED_GW_COLUMNS if c not in gw.columns]
    extra_columns = [c for c in gw.columns if c not in EXPECTED_GW_COLUMNS]
    banned_present = [c for c in BANNED_COLUMNS if c in gw.columns]

    details.append(f"- merged_gw rows: **{len(gw)}**")
    details.append(f"- round range: **{round_range}**")
    details.append(
        "- missing required columns: "
        + (", ".join(f"`{c}`" for c in missing_required) if missing_required else "none")
    )
    details.append(
        "- missing expected columns: "
        + (", ".join(f"`{c}`" for c in missing_expected) if missing_expected else "none")
    )
    details.append(
        "- banned/post-match columns present: "
        + (", ".join(f"`{c}`" for c in banned_present) if banned_present else "none")
    )
    details.append(
        "- extra columns (not required): "
        + (", ".join(f"`{c}`" for c in extra_columns) if extra_columns else "none")
    )
    details.append("")

    # Duplicate checks.
    exact_duplicates = int(gw.duplicated().sum())
    duplicate_extra = None
    duplicate_rows = None
    if {"element", "fixture"}.issubset(gw.columns):
        duplicate_extra = int(gw.duplicated(subset=["element", "fixture"]).sum())
        duplicate_rows = int(
            gw.duplicated(subset=["element", "fixture"], keep=False).sum()
        )
    details.append(f"- exact duplicate rows: **{exact_duplicates}**")
    details.append(
        "- duplicate (element, fixture): "
        f"**{duplicate_extra if duplicate_extra is not None else 'n/a'}** extra rows, "
        f"**{duplicate_rows if duplicate_rows is not None else 'n/a'}** rows in duplicate groups"
    )
    details.append("")

    # Null counts for key columns.
    null_rows = []
    for column in KEY_NULL_COLUMNS:
        if column in gw.columns:
            null_rows.append([column, int(gw[column].isna().sum())])
    details.append("Null counts (key columns):")
    details.append("")
    details.append(markdown_table(["column", "nulls"], null_rows))
    details.append("")

    # Positions.
    if "position" in gw.columns:
        positions = sorted(gw["position"].dropna().astype(str).unique().tolist())
        non_player_mask = ~gw["position"].isin(config.POSITIONS)
        non_player_rows = int(non_player_mask.sum())
        bad_positions = sorted(
            gw.loc[non_player_mask, "position"].dropna().astype(str).unique().tolist()
        )
        details.append(f"- positions present: {', '.join(positions) if positions else 'none'}")
        details.append(
            f"- non-player / missing position rows: **{non_player_rows}**"
            + (f" (values: {', '.join(bad_positions)})" if bad_positions else "")
        )
    else:
        non_player_rows = None
        details.append("- positions: column missing")
    details.append("")

    # Use cleaned real-player rows for player-GW counts.
    clean_gw = gw.drop_duplicates()
    if "position" in clean_gw.columns:
        real_gw = clean_gw[clean_gw["position"].isin(config.POSITIONS)].copy()
    else:
        real_gw = clean_gw

    # Double gameweeks at player-GW level.
    raw_dgw = None
    if {"element", "round"}.issubset(gw.columns):
        raw_sizes = gw.groupby(["element", "round"]).size()
        raw_dgw = int((raw_sizes > 1).sum())

    dgw_player_gws = None
    max_fixtures = None
    if {"element", "round"}.issubset(real_gw.columns):
        sizes = real_gw.groupby(["element", "round"]).size()
        dgw_player_gws = int((sizes > 1).sum())
        max_fixtures = int(sizes.max()) if len(sizes) else 0
        details.append(
            "- player-GW groups with more than one fixture (DGWs), after removing "
            f"exact duplicates and non-player rows: **{dgw_player_gws}**"
            f" (maximum fixtures in one player-GW: {max_fixtures})"
        )
        if raw_dgw is not None and raw_dgw != dgw_player_gws:
            details.append(
                "- raw DGW count before cleaning (includes duplicates and "
                f"non-player rows): {raw_dgw}"
            )
    else:
        details.append("- DGW count: cannot compute (element/round missing)")

    # Blank gameweeks.
    league_blank_rounds = []
    if "round" in real_gw.columns:
        rounds_present = set(
            pd.to_numeric(real_gw["round"], errors="coerce").dropna().astype(int)
        )
        if rounds_present:
            all_rounds = set(range(1, max(rounds_present) + 1))
            league_blank_rounds = sorted(all_rounds - rounds_present)
    details.append(
        f"- rounds with zero player rows: **{len(league_blank_rounds)}**"
        + (f" (rounds: {league_blank_rounds})" if league_blank_rounds else "")
    )

    schedule = schedule_stats(files["fixtures"]["frame"])
    if schedule is None:
        details.append(
            "- blank/double team-GWs from fixtures.csv: **not computable** "
            "(file or event/team columns missing)"
        )
    else:
        details.append(
            "- schedule-side team-GW blanks: **{}**; double team-GWs: **{}** "
            "(teams: {}, events: 1–{}, max fixtures per team-GW: {})".format(
                schedule["team_gw_blank"],
                schedule["team_gw_double"],
                schedule["teams"],
                schedule["max_event"],
                schedule["max_fixtures_per_team_gw"],
            )
        )
    details.append(
        "- blank player-GW note: a blank player-GW has no row, so it cannot be "
        "counted directly from merged_gw; the schedule-side team-GW blanks above "
        "are the observable cause."
    )
    details.append("")

    # players_raw code mapping.
    mapping = mapping_stats(gw, files["players_raw"]["frame"])
    if not mapping["players_present"]:
        code_text = "players_raw.csv missing"
        mapping_text = "fallback to season:element"
    elif not mapping["has_code"]:
        code_text = "code column missing"
        mapping_text = "fallback to season:element"
    elif not mapping["has_id"]:
        code_text = "code present, id column missing"
        mapping_text = "fallback to season:element"
    else:
        code_text = "code column present"
        mapping_text = (
            "1:1 mapping"
            if mapping["one_to_one"]
            else "NOT 1:1 (see duplicate/missing counts)"
        )
    details.append(f"- players_raw: {code_text}")
    details.append(
        f"- element -> code mapping: {mapping_text}; "
        f"duplicate ids: {mapping['duplicate_ids'] if mapping['duplicate_ids'] is not None else 'n/a'}, "
        f"duplicate codes: {mapping['duplicate_codes'] if mapping['duplicate_codes'] is not None else 'n/a'}, "
        f"elements missing from players_raw: {mapping['missing_elements'] if mapping['missing_elements'] is not None else 'n/a'}"
    )
    details.append("")

    # Value changes within a GW (after the same cleaning used above).
    value_changes = None
    if {"element", "round", "value"}.issubset(real_gw.columns):
        changes = real_gw.groupby(["element", "round"])["value"].nunique(
            dropna=False
        )
        value_changes = int((changes > 1).sum())
        details.append(
            f"- player-GWs where value changes within the GW: **{value_changes}**"
        )
    else:
        details.append("- value changes within a GW: cannot compute")
    details.append("")

    # Usability decision.
    usable = not missing_required and len(gw) > 0
    reasons = []
    if missing_required:
        reasons.append("required columns missing: " + ", ".join(missing_required))
    if len(gw) == 0:
        reasons.append("no rows")
    if usable:
        reasons.append("merged_gw.csv is present with all required columns")
        if code_text != "code column present":
            reasons.append("player_code fallback must be used")
        elif not mapping["one_to_one"] or mapping["missing_elements"]:
            reasons.append("player_code mapping has issues; fallback covers gaps")
        if non_player_rows:
            reasons.append(f"{non_player_rows} non-player rows will be dropped")
        if duplicate_extra:
            reasons.append(f"{duplicate_extra} duplicate (element, fixture) extra rows will be dropped")
        if league_blank_rounds:
            reasons.append(
                f"rounds with no player rows (blanks): {league_blank_rounds}"
            )
        if value_changes:
            reasons.append(f"{value_changes} player-GWs have changing value; last value will be used")
        if files["fixtures"]["frame"] is None:
            reasons.append("fixtures.csv unavailable; opp_difficulty will be missing")
    details.append("**Usable: {}** — {}".format(
        "YES" if usable else "NO", "; ".join(reasons) if reasons else "no reason recorded"
    ))
    details.append("")

    summary = {
        "season": season,
        "usable": "YES" if usable else "NO",
        "gw_rows": len(gw),
        "rounds": round_range,
        "code": "yes" if mapping["has_code"] else "no",
        "mapping": mapping_text,
        "non_player_rows": non_player_rows if non_player_rows is not None else "-",
        "duplicate_extra": duplicate_extra if duplicate_extra is not None else "-",
        "dgw_player_gws": dgw_player_gws if dgw_player_gws is not None else "-",
    }
    return summary, details, usable


def main() -> None:
    """Run the audit for every configured season and write the Markdown report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    summaries = []
    sections = []
    usable_seasons = []
    for season in config.SEASONS:
        summary, details, usable = audit_season(season)
        summaries.append(summary)
        sections.extend(details)
        if usable:
            usable_seasons.append(season)

    header = [
        "# Data audit",
        "",
        f"Generated at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Source: {config.DATA_REPO_URL}",
        f"Pinned commit: `{config.DATA_COMMIT_SHA}` (pinned {config.DATA_COMMIT_DATE})",
        f"Seasons requested: {', '.join(config.SEASONS)}",
        "",
        f"**Usable seasons: {', '.join(usable_seasons) if usable_seasons else 'none'}**",
        "",
        "## Summary",
        "",
        markdown_table(
            [
                "season",
                "usable",
                "merged_gw rows",
                "rounds",
                "code",
                "element→code",
                "non-player rows",
                "duplicate extra rows",
                "DGW player-GWs",
            ],
            [
                [
                    row["season"],
                    row["usable"],
                    row["gw_rows"],
                    row["rounds"],
                    row["code"],
                    row["mapping"],
                    row["non_player_rows"],
                    row["duplicate_extra"],
                    row["dgw_player_gws"],
                ]
                for row in summaries
            ],
        ),
        "",
        "## Proposed split",
        "",
    ]
    split_rows = []
    for split, seasons in config.SPLITS.items():
        split_rows.append(
            [
                split,
                ", ".join(seasons),
                ", ".join(
                    f"{season}: {next(row['usable'] for row in summaries if row['season'] == season)}"
                    for season in seasons
                ),
            ]
        )
    header.append(markdown_table(["split", "seasons", "usable"], split_rows))
    header.append("")

    report = "\n".join(header + sections)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.AUDIT_PATH.write_text(report + "\n", encoding="utf-8")
    print(f"Wrote {config.AUDIT_PATH.as_posix()}")
    print(f"Usable seasons: {', '.join(usable_seasons) if usable_seasons else 'none'}")


if __name__ == "__main__":
    main()
