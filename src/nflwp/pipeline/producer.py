import argparse
import json
import os
import time

import polars as pl
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from nflwp.data.download import load_pbp

BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
TOPIC = "plays"

# Raw fields a live feed would provide.
FIELDS = [
    "game_id", "play_id", "season", "week",
    "home_team", "away_team", "spread_line",
    "qtr", "game_seconds_remaining", "half_seconds_remaining",
    "posteam", "defteam", "posteam_score", "defteam_score", "score_differential",
    "down", "ydstogo", "yardline_100",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "play_type", "desc",
]


def ensure_topic():
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    if TOPIC not in admin.list_topics(timeout=10).topics:
        futures = admin.create_topics([NewTopic(TOPIC, num_partitions=1, replication_factor=1)])
        futures[TOPIC].result()
        print(f"Created topic '{TOPIC}'")


def load_game(game_id: str) -> list[dict]:
    season = int(game_id[:4])     # game_id starts with the season, e.g. 2025_02_TB_HOU
    game = (
        load_pbp(seasons=[season])
        .filter(pl.col("game_id") == game_id)
        .sort("play_id")
        .select(FIELDS)
    )
    assert game.height > 0, f"No plays found for {game_id}"
    return game.to_dicts()


def on_delivery(err, msg):
    if err is not None:
        print(f"Delivery failed: {err}")


def main():
    parser = argparse.ArgumentParser(description="Replay an NFL game into Redpanda")
    parser.add_argument("--game-id", default="2025_02_TB_HOU")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between plays")
    args = parser.parse_args()

    ensure_topic()
    plays = load_game(args.game_id)
    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    print(f"Replaying {args.game_id}: {len(plays)} rows, {args.delay}s apart\n")

    for i, play in enumerate(plays, start=1):
        producer.produce(
            TOPIC,
            key=args.game_id,
            value=json.dumps(play),
            callback=on_delivery,
        )
        producer.poll(0)   # lets the client run delivery callbacks for earlier messages

        desc = (play["desc"] or "")[:70]
        print(f"[{i:>3}/{len(plays)}] Q{play['qtr']:.0f}  {desc}")
        time.sleep(args.delay)

    producer.flush()       # wait until every queued message has been delivered
    print(f"\nDone: sent {len(plays)} messages to '{TOPIC}'")


if __name__ == "__main__":
    main()