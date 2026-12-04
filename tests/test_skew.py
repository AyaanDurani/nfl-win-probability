import pandas as pd
import polars as pl
import pytest

from nflwp.data.features import FEATURE_COLS, FEATURES_PATH
from nflwp.pipeline.producer import load_game
from nflwp.pipeline.scoring import is_scorable, play_features, update_opening_receiver

GAME_ID = "2025_02_TB_HOU"

# Skip (don't fail) on machines without the data, e.g. GitHub Actions in CP13
pytestmark = pytest.mark.skipif(not FEATURES_PATH.exists(), reason="feature table not built")


def test_live_features_match_training():
    # Live path: the exact rows the producer sends, processed one at a time
    state = {}
    live_rows = []
    for play in load_game(GAME_ID):
        update_opening_receiver(state, play)
        if is_scorable(play):
            live_rows.append(play_features(play, state.get(GAME_ID)))
    live = pd.concat(live_rows, ignore_index=True)

    # Training path: the same game from the feature table
    train = (
        pl.read_parquet(FEATURES_PATH)
        .filter(pl.col("game_id") == GAME_ID)
        .sort("play_id")
        .select(FEATURE_COLS)
        .to_pandas()
    )

    assert len(live) == len(train) == 142
    pd.testing.assert_frame_equal(live, train, check_dtype=False)