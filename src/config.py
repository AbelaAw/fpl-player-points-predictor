"""Project configuration: seasons, pinned data commit, split and relative paths."""

from pathlib import Path

# Seasons planned for the project.
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]

# Reproducibility seed used from the training phase onward.
SEED = 42

# Pinned from:
#   git ls-remote https://github.com/vaastav/Fantasy-Premier-League HEAD
# on 2026-12-05. Pinning prevents the source files changing under the project.
DATA_COMMIT_SHA = "7ca01d3821a68ced454cd1f2195be40ed697629b"
DATA_COMMIT_DATE = "2026-12-05"

DATA_REPO = "vaastav/Fantasy-Premier-League"
DATA_REPO_URL = f"https://github.com/{DATA_REPO}"
RAW_BASE_URL = f"https://raw.githubusercontent.com/{DATA_REPO}/{DATA_COMMIT_SHA}/data"

# Proposed chronological split. Phase 2 confirms it after the data audit.
SPLITS = {
    "train": ["2022-23", "2023-24"],
    "val": ["2024-25"],
    "test": ["2025-26"],
}
SEASON_TO_SPLIT = {
    season: split for split, seasons in SPLITS.items() for season in seasons
}

# All project paths are relative to the repository root.
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = Path("results")

PLAYER_GW_PATH = PROCESSED_DIR / "player_gw.csv"
MODEL_TABLE_PATH = PROCESSED_DIR / "model_table.csv"
MANIFEST_PATH = RAW_DIR / "MANIFEST.json"
AUDIT_PATH = RESULTS_DIR / "data_audit.md"
FEATURE_REPORT_PATH = RESULTS_DIR / "feature_report.md"
MODELS_DIR = Path("models")
TUNING_LOG_PATH = RESULTS_DIR / "tuning_log.csv"
BEST_PARAMS_PATH = RESULTS_DIR / "best_params.json"
TRAINING_LOG_PATH = RESULTS_DIR / "training_log.md"
METRICS_PATH = RESULTS_DIR / "metrics.csv"
METRICS_BY_POSITION_PATH = RESULTS_DIR / "metrics_by_position.csv"
ERROR_ANALYSIS_PATH = RESULTS_DIR / "error_analysis.csv"
SELECTION_METRICS_PATH = RESULTS_DIR / "selection_metrics.csv"
SELECTION_PER_GW_PATH = RESULTS_DIR / "selection_per_gw.csv"
FIGURES_DIR = RESULTS_DIR / "figures"

# Files downloaded for each season, relative to data/<season>/.
SEASON_FILES = {
    "merged_gw": "gws/merged_gw.csv",
    "players_raw": "players_raw.csv",
    "fixtures": "fixtures.csv",
    "teams": "teams.csv",
}

# Real FPL player positions. Anything else (for example manager rows) is dropped.
POSITIONS = ("GK", "DEF", "MID", "FWD")
