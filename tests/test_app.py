"""Smoke test for the Streamlit app using Streamlit's AppTest harness."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import config

pytest.importorskip("streamlit")

BACKTEST_BANNER = (
    "Historical backtest — actual points are known and shown only for evaluation"
)

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
REQUIRED_FILES = [
    config.MODEL_TABLE_PATH,
    config.PLAYER_GW_PATH,
    config.MODELS_DIR / "hgb.joblib",
]


@pytest.mark.skipif(
    not all(Path(path).exists() for path in REQUIRED_FILES),
    reason="Phase 6 data/model artifacts are not present",
)
def test_app_renders_backtest_rankings_without_exceptions():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_PATH, default_timeout=180)
    app.run()

    assert not app.exception, [str(error) for error in app.exception]
    assert any(block.value == BACKTEST_BANNER for block in app.success)

    ranked_frames = [
        frame.value
        for frame in app.dataframe
        if "Player" in getattr(frame.value, "columns", [])
    ]
    assert ranked_frames, "the ranked player table did not render"
    assert not ranked_frames[0].empty
