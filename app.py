"""Streamlit player-ranking app (historical backtest by default).

Run from the repository root:
    streamlit run app.py

The app never writes model predictions back to disk and does not call a live
FPL API. Prospective mode is only offered when a prospective CSV exists.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src import config
from src.predict_players import (
    BACKTEST_SEASONS,
    MODEL_NAMES,
    available_backtest_seasons,
    available_gameweeks,
    load_error_analysis,
    load_metrics,
    load_model,
    load_model_table,
    load_player_gw,
    player_history,
    prospective_files,
    ranked_players,
)

BACKTEST_BANNER = (
    "Historical backtest — actual points are known and shown only for evaluation"
)
PROSPECTIVE_BANNER = "Prospective — actual points unknown"
DISCLAIMER = "Predictions are statistical estimates, not guaranteed points."

st.set_page_config(
    page_title="FPL Player Points Predictor",
    page_icon="⚽",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def cached_model(model_name: str) -> object:
    return load_model(model_name)


@st.cache_data(show_spinner=False)
def cached_model_table() -> pd.DataFrame:
    return load_model_table()


@st.cache_data(show_spinner=False)
def cached_player_gw() -> pd.DataFrame:
    return load_player_gw()


@st.cache_data(show_spinner=False)
def cached_metrics() -> pd.DataFrame | None:
    return load_metrics()


@st.cache_data(show_spinner=False)
def cached_error_analysis() -> pd.DataFrame | None:
    return load_error_analysis()


def _price_bounds(player_gw: pd.DataFrame) -> tuple[float, float]:
    subset = player_gw[player_gw["season"].isin(BACKTEST_SEASONS)]
    prices = (pd.to_numeric(subset["value"], errors="coerce") / 10.0).dropna()
    if prices.empty:
        return 3.5, 16.0
    low = math.floor(float(prices.min()) * 10.0) / 10.0
    high = math.ceil(float(prices.max()) * 10.0) / 10.0
    if high <= low:
        high = low + 0.1
    return float(low), float(high)


def _show_headline_metrics(
    metrics: pd.DataFrame | None, selected_model: str
) -> None:
    if metrics is None:
        st.caption(
            "Headline test metrics unavailable. "
            "Run `python -m src.evaluate_models` to create results/metrics.csv."
        )
        return

    test = metrics[metrics["split"] == "test"].copy()
    if test.empty:
        st.caption("results/metrics.csv has no test rows yet.")
        return

    selected = test[test["model"] == selected_model]
    if not selected.empty:
        row = selected.iloc[0]
        columns = st.columns(3)
        columns[0].metric("Test MAE", f"{row['MAE']:.3f}", help="Lower is better.")
        columns[1].metric(
            "Test RMSE", f"{row['RMSE']:.3f}", help="Lower is better."
        )
        columns[2].metric("Test R²", f"{row['R2']:.3f}", help="Higher is better.")

    with st.expander("Headline test metrics from results/metrics.csv"):
        display = test.sort_values(["MAE", "model"], kind="mergesort")[
            ["model", "n_rows", "eval_start", "eval_end", "MAE", "RMSE", "R2"]
        ]
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(
            "These are the saved Phase 5 test metrics for all five models. "
            "No model selection or tuning is done in this app."
        )


def _show_ranked_table(ranked: pd.DataFrame, model_name: str) -> None:
    display = ranked.drop(columns=["player_code"]).rename(
        columns={
            "name": "Player",
            "team": "Team",
            "position": "Pos",
            "price": "Price (£m)",
            "predicted_points": "Predicted",
            "actual_points": "Actual (backtest)",
            "pts_roll3": "Pts roll3",
            "min_roll5": "Min roll5",
            "last5_points": "Last 5 pts (before GW)",
        }
    )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Price (£m)": st.column_config.NumberColumn(format="%.1f"),
            "Predicted": st.column_config.NumberColumn(format="%.2f"),
            "Actual (backtest)": st.column_config.NumberColumn(format="%.0f"),
            "Pts roll3": st.column_config.NumberColumn(format="%.2f"),
            "Min roll5": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        f"Model: **{model_name}**. Price is the selected Gameweek's FPL price "
        "converted from tenths of a million. Last 5 pts excludes the selected GW."
    )


def _show_bar_chart(ranked: pd.DataFrame) -> None:
    chart = ranked.copy()
    chart["player"] = (
        chart["name"].astype(str)
        + " ("
        + chart["team"].astype(str)
        + ")"
    )
    chart = chart.set_index("player")[
        ["predicted_points", "actual_points"]
    ].rename(
        columns={
            "predicted_points": "Predicted",
            "actual_points": "Actual (backtest)",
        }
    )
    st.bar_chart(chart, width="stretch")
    st.caption(
        "Predicted vs actual points for the filtered top-N players. "
        "Actual points are shown because this is historical backtest mode."
    )


def _show_error_diagnostics(
    error_analysis: pd.DataFrame | None, selected_model: str
) -> None:
    """Surface the test absolute-error distribution and calibration figure."""
    with st.expander(
        "Why individual predictions can be far off — test error distribution"
    ):
        if error_analysis is None:
            st.caption(
                "Error diagnostics unavailable. "
                "Run `python -m src.evaluate_models` to create "
                "results/error_analysis.csv."
            )
            return

        test = error_analysis[error_analysis["split"] == "test"].copy()
        if test.empty:
            st.caption("results/error_analysis.csv has no test rows yet.")
            return

        selected = test[test["model"] == selected_model]
        if not selected.empty:
            row = selected.iloc[0]
            columns = st.columns(4)
            columns[0].metric(
                "Within 1 point",
                f"{row['share_within_1'] * 100:.1f}%",
                help="Share of test player-Gameweeks with |error| <= 1 point.",
            )
            columns[1].metric(
                "Within 2 points",
                f"{row['share_within_2'] * 100:.1f}%",
                help="Share of test player-Gameweeks with |error| <= 2 points.",
            )
            columns[2].metric(
                "Within 3 points",
                f"{row['share_within_3'] * 100:.1f}%",
                help="Share of test player-Gameweeks with |error| <= 3 points.",
            )
            columns[3].metric(
                "Errors > 5 points",
                f"{(1 - row['share_within_5']) * 100:.1f}%",
                help="Rare hauls and blanks drive the largest misses.",
            )

        display = test.sort_values(
            ["mean_AE", "model"], kind="mergesort"
        )[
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
        ].rename(
            columns={
                "model": "Model",
                "n_rows": "Rows",
                "mean_AE": "Mean AE",
                "median_AE": "Median AE",
                "p90_AE": "P90 AE",
                "share_within_1": "Within 1 pt",
                "share_within_2": "Within 2 pts",
                "share_within_3": "Within 3 pts",
                "share_within_5": "Within 5 pts",
            }
        )
        percentage_columns = (
            "Within 1 pt",
            "Within 2 pts",
            "Within 3 pts",
            "Within 5 pts",
        )
        for column in percentage_columns:
            display[column] = display[column].map(
                lambda value: f"{value * 100:.1f}%"
            )
        st.dataframe(display, hide_index=True, width="stretch")

        figure_path = config.FIGURES_DIR / "error_distribution.png"
        if figure_path.exists():
            best_model = test.sort_values(
                ["mean_AE", "model"], kind="mergesort"
            ).iloc[0]["model"]
            st.image(
                str(figure_path),
                caption=(
                    "Left: share of test player-Gameweeks within an absolute "
                    "error for every model. Right: calibration deciles for the "
                    f"best test model ({best_model})."
                ),
            )
        else:
            st.caption(
                "Run `python -m src.evaluate_models` to generate "
                "results/figures/error_distribution.png."
            )

        st.caption(
            "Most test predictions are close, but a small tail of rare hauls "
            "produces large misses. The calibration panel compares decile means "
            "with y = x: they track closely, so the model is not systematically "
            "biased, but a conditional-mean model cannot forecast explosive "
            "individual scores."
        )


def _show_player_detail(
    ranked: pd.DataFrame,
    season: str,
    round_number: int,
    model_name: str,
    player_gw: pd.DataFrame,
) -> None:
    labels = {
        str(row.player_code): (
            f"{row.name} ({row.team}, {row.position})"
        )
        for row in ranked.itertuples()
    }
    selected_code = st.selectbox(
        "Player detail",
        options=ranked["player_code"].astype(str).tolist(),
        format_func=lambda code: labels.get(code, code),
    )
    player = ranked[
        ranked["player_code"].astype(str) == str(selected_code)
    ].iloc[0]

    st.subheader(f"Player detail — {player['name']}")
    st.caption(
        f"{player['team']} · {player['position']} · "
        f"£{float(player['price']):.1f}m · model: **{model_name}**"
    )
    metrics = st.columns(4)
    metrics[0].metric("Predicted", f"{float(player['predicted_points']):.2f}")
    metrics[1].metric("Actual (backtest)", f"{float(player['actual_points']):.0f}")
    metrics[2].metric("Pts roll3", f"{float(player['pts_roll3']):.2f}")
    metrics[3].metric("Min roll5", f"{float(player['min_roll5']):.1f}")

    history = player_history(
        selected_code,
        season,
        round_number,
        n=10,
        include_current=True,
        player_gw=player_gw,
    )
    if history.empty:
        st.info("No Gameweek history is available for this player.")
        return

    left, right = st.columns(2)
    left.caption("Actual points, last 10 Gameweeks up to the selected GW")
    left.line_chart(
        history.set_index("gameweek")[["points"]], width="stretch"
    )
    right.caption("Minutes, last 10 Gameweeks up to the selected GW")
    right.line_chart(
        history.set_index("gameweek")[["minutes"]], width="stretch"
    )
    st.caption(
        f"{len(history)} Gameweeks shown, ending at {season} GW {round_number}."
    )


def main() -> None:
    st.title("FPL Player Points Predictor")

    try:
        table = cached_model_table()
        player_gw = cached_player_gw()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    metrics = cached_metrics()
    error_analysis = cached_error_analysis()
    seasons = available_backtest_seasons(table)
    if not seasons:
        st.error(
            "No validation or test season rows were found. "
            "Run `python -m src.features` first."
        )
        st.stop()

    prospective = prospective_files()
    with st.sidebar:
        st.header("Controls")
        if prospective:
            mode = st.radio(
                "Mode",
                ["Historical backtest", "Prospective"],
                index=0,
            )
        else:
            mode = "Historical backtest"
            st.info(
                "Prospective mode is unavailable: no "
                "data/processed/prospective_*.csv file exists yet. "
                "Add one to enable it."
            )

        default_season = "2025-26" if "2025-26" in seasons else seasons[0]
        season = st.selectbox(
            "Season", seasons, index=seasons.index(default_season)
        )
        rounds = available_gameweeks(season, table)
        if not rounds:
            st.error(
                f"No Gameweeks found for {season}. "
                "Run `python -m src.features` first."
            )
            st.stop()
        round_number = st.selectbox(
            "Gameweek",
            rounds,
            format_func=lambda value: f"GW {value}",
        )
        default_model_index = (
            MODEL_NAMES.index("hgb") if "hgb" in MODEL_NAMES else 0
        )
        model_name = st.selectbox(
            "Model", MODEL_NAMES, index=default_model_index
        )
        positions = st.multiselect(
            "Positions",
            options=list(config.POSITIONS),
            default=list(config.POSITIONS),
        )
        price_low, price_high = _price_bounds(player_gw)
        price_range = st.slider(
            "Price range (£m)",
            min_value=price_low,
            max_value=price_high,
            value=(price_low, price_high),
            step=0.1,
            format="%.1f",
        )
        top_n = st.slider(
            "Top N players", min_value=1, max_value=50, value=20, step=1
        )

    if mode == "Prospective":
        st.warning(PROSPECTIVE_BANNER)
        st.info(
            "A prospective data file was found, but prospective scoring is not "
            "implemented in this Phase 6 build. No predictions are generated."
        )
        st.stop()

    st.success(BACKTEST_BANNER)
    st.caption(DISCLAIMER)
    st.caption(
        f"Selected model: **{model_name}** · Season {season} · GW {round_number}"
    )
    _show_headline_metrics(metrics, model_name)

    if not positions:
        st.warning(
            "No positions selected. Choose at least one position to rank players."
        )
        st.stop()

    try:
        model = cached_model(model_name)
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    try:
        ranked = ranked_players(
            season,
            round_number,
            model_name,
            positions,
            price_range[0],
            price_range[1],
            top_n,
            table=table,
            player_gw=player_gw,
            model=model,
        )
    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))
        st.stop()

    if ranked.empty:
        st.warning(
            "No players match the current filters. Try a wider price range "
            "or select more positions."
        )
        st.stop()

    st.subheader(f"Ranked players — {model_name}")
    st.caption(
        f"{len(ranked)} player(s) shown · positions: {', '.join(positions)} · "
        f"price £{price_range[0]:.1f}m–£{price_range[1]:.1f}m · model: {model_name}"
    )
    _show_ranked_table(ranked, model_name)

    st.subheader("Predicted vs actual")
    _show_bar_chart(ranked)

    _show_error_diagnostics(error_analysis, model_name)

    st.divider()
    _show_player_detail(
        ranked, season, int(round_number), model_name, player_gw
    )
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
