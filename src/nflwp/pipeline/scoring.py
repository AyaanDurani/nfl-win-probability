import pandas as pd
import polars as pl

from nflwp.data.features import FEATURE_COLS, add_model_features


def update_opening_receiver(state: dict, play: dict) -> None:
    """Remember who received each game's opening kickoff, the first time we see it."""
    if (
        play["play_type"] == "kickoff"
        and play["qtr"] == 1
        and play["game_id"] not in state
    ):
        state[play["game_id"]] = play["posteam"]


def is_scorable(play: dict) -> bool:
    """Same rule as SCORABLE in features.py: needs a down and an offense."""
    return play["down"] is not None and play["posteam"] is not None


def play_features(play: dict, opening_receiver: str | None) -> pd.DataFrame:
    """Build the model's 13 features for a single play, as a 1-row table."""
    row = pl.DataFrame([{**play, "opening_receiver": opening_receiver}])
    return add_model_features(row).select(FEATURE_COLS).to_pandas()