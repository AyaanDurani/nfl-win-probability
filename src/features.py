from pathlib import Path

import polars as pl

from src.data import load_pbp

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"

FEATURE_COLS = [
    "score_differential", "game_seconds_remaining", "half_seconds_remaining",
    "down", "ydstogo", "yardline_100",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "is_home", "posteam_spread", "receive_2h_ko",
    "spread_time", "diff_time_ratio",
]
ID_COLS = ["game_id", "season", "play_id", "posteam", "home_team", "away_team"]
BENCHMARK_COLS = ["wp", "vegas_wp"]
CONTEXT_COLS = ["qtr", "desc"]
LABEL_COL = "label"

# A row is a real play (worth scoring) if it has a down and an offense
SCORABLE = pl.col("down").is_not_null() & pl.col("posteam").is_not_null()


def opening_receivers(pbp: pl.DataFrame) -> pl.DataFrame:
    """One row per game: the team that received the opening kickoff."""
    return (
        pbp.filter((pl.col("play_type") == "kickoff") & (pl.col("qtr") == 1))
        .group_by("game_id")
        .agg(pl.col("posteam").sort_by("play_id").first().alias("opening_receiver"))
    )


def add_model_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add every model feature. Works on 1 row (live) or all history (training).

    Expects raw play columns plus an 'opening_receiver' column.
    """
    is_home = pl.col("posteam") == pl.col("home_team")

    df = df.with_columns(
        ((pl.col("qtr") <= 2) & (pl.col("posteam") != pl.col("opening_receiver")))
        .fill_null(False).cast(pl.Int8).alias("receive_2h_ko"),
        is_home.cast(pl.Int8).alias("is_home"),
        pl.when(is_home).then(pl.col("spread_line"))
        .otherwise(-pl.col("spread_line")).alias("posteam_spread"),
        ((3600 - pl.col("game_seconds_remaining")) / 3600).clip(0, 1).alias("elapsed_share"),
    )

    decay = (-4 * pl.col("elapsed_share")).exp()
    return df.with_columns(
        (pl.col("posteam_spread") * decay).alias("spread_time"),
        (pl.col("score_differential") / decay).alias("diff_time_ratio"),
    )


def build_features(pbp: pl.DataFrame) -> pl.DataFrame:
    """Training table: scorable plays from games with a winner, plus the label."""
    df = pbp.join(opening_receivers(pbp), on="game_id", how="left")
    df = df.filter(SCORABLE & (pl.col("result") != 0))
    df = add_model_features(df)

    df = df.with_columns(
        pl.when(pl.col("is_home") == 1).then(pl.col("result") > 0)
        .otherwise(pl.col("result") < 0)
        .cast(pl.Int8).alias(LABEL_COL)
    )
    return df.select(ID_COLS + FEATURE_COLS + BENCHMARK_COLS + CONTEXT_COLS + [LABEL_COL])


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw play-by-play...")
    features = build_features(load_pbp())

    before = features.height
    features = features.drop_nulls(subset=FEATURE_COLS + [LABEL_COL])
    print(f"Dropped {before - features.height:,} rows with missing values")

    assert features.height > 0, "Feature table is empty"
    label_rate = features[LABEL_COL].mean()
    assert 0.4 < label_rate < 0.6, f"Label rate {label_rate:.3f} looks wrong"

    features.write_parquet(FEATURES_PATH)
    print(f"Saved {features.height:,} plays x {features.width} columns")
    print(f"Label rate: {label_rate:.3f}")