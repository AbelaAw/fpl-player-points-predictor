"""Tests for the chronological train/validation/test split."""

from __future__ import annotations

from src import config
from src.features import SPLIT_ORDER


def test_splits_are_chronological_and_disjoint():
    ordered_seasons = [season for split in SPLIT_ORDER for season in config.SPLITS[split]]

    assert ordered_seasons == config.SEASONS
    assert len(set(ordered_seasons)) == len(ordered_seasons)

    split_positions = {
        season: index
        for index, split in enumerate(SPLIT_ORDER)
        for season in config.SPLITS[split]
    }
    assert [split_positions[season] for season in config.SEASONS] == sorted(
        split_positions[season] for season in config.SEASONS
    )


def test_every_season_maps_to_exactly_one_split():
    assert set(config.SEASON_TO_SPLIT) == set(config.SEASONS)
    for split, seasons in config.SPLITS.items():
        for season in seasons:
            assert config.SEASON_TO_SPLIT[season] == split
