import json
import os
import time

import joblib
import psycopg
from confluent_kafka import Consumer
from dotenv import load_dotenv

from src.producer import BOOTSTRAP, TOPIC
from src.scoring import is_scorable, play_features, update_opening_receiver
from src.train_lgbm import LGBM_PATH

load_dotenv()   # reads .env into environment variables
MODEL_VERSION = "lgbm-v1"


def db_connect():
    return psycopg.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        dbname=os.environ["POSTGRES_DB"],
        connect_timeout=5,
    )


def to_int(x):
    """nflverse stores whole numbers as floats (4133.0); Postgres INT columns need ints."""
    return None if x is None else int(x)


def save_game_and_play(cur, play: dict) -> None:
    cur.execute(
        """INSERT INTO games (game_id, season, week, home_team, away_team, spread_line)
           VALUES (%s, %s, %s, %s, %s, %s)
           ON CONFLICT (game_id) DO NOTHING""",
        (play["game_id"], to_int(play["season"]), to_int(play["week"]),
         play["home_team"], play["away_team"], play["spread_line"]),
    )

    # Convert offense/defense scores to home/away for the dashboard
    if play["posteam"] is None:
        home_score = away_score = None
    elif play["posteam"] == play["home_team"]:
        home_score, away_score = play["posteam_score"], play["defteam_score"]
    else:
        home_score, away_score = play["defteam_score"], play["posteam_score"]

    cur.execute(
        """INSERT INTO plays (game_id, play_id, qtr, game_seconds_remaining, posteam,
                              home_score, away_score, down, ydstogo, yardline_100, description)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (game_id, play_id) DO NOTHING""",
        (play["game_id"], to_int(play["play_id"]), to_int(play["qtr"]),
         to_int(play["game_seconds_remaining"]), play["posteam"],
         to_int(home_score), to_int(away_score), to_int(play["down"]),
         to_int(play["ydstogo"]), to_int(play["yardline_100"]), play["desc"]),
    )


def save_score(cur, play: dict, p_offense: float) -> None:
    # The model answers "will the OFFENSE win?"; store it from the home team's view
    home_wp = p_offense if play["posteam"] == play["home_team"] else 1 - p_offense
    cur.execute(
        """INSERT INTO win_probability (game_id, play_id, model_version, home_wp, away_wp)
           VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (game_id, play_id, model_version)
           DO UPDATE SET home_wp = EXCLUDED.home_wp,
                         away_wp = EXCLUDED.away_wp,
                         scored_at = now()""",
        (play["game_id"], to_int(play["play_id"]), MODEL_VERSION, home_wp, 1 - home_wp),
    )


def main():
    model = joblib.load(LGBM_PATH)   # load once at startup, not per play
    consumer = Consumer({
        "bootstrap.servers": BOOTSTRAP,
        "group.id": "wp-scorer",
        "auto.offset.reset": "earliest",
    })
    consumer.subscribe([TOPIC])

    opening_receivers = {}
    latencies_ms = []

    with db_connect() as conn:
        print("Listening for plays... (Ctrl+C to stop)")
        try:
            while True:
                msg = consumer.poll(1.0)   # wait up to 1s for a message
                if msg is None:
                    continue
                if msg.error():
                    print(f"Consumer error: {msg.error()}")
                    continue

                start = time.perf_counter()
                play = json.loads(msg.value())
                update_opening_receiver(opening_receivers, play)

                with conn.cursor() as cur:
                    save_game_and_play(cur, play)
                    scored = is_scorable(play)
                    if scored:
                        X = play_features(play, opening_receivers.get(play["game_id"]))
                        p = float(model.predict_proba(X)[0, 1])
                        save_score(cur, play, p)
                conn.commit()

                if scored:
                    latencies_ms.append((time.perf_counter() - start) * 1000)
                    print(f"Q{play['qtr']:.0f} {play['posteam']} ball, "
                          f"offense WP {p:5.1%}  | {(play['desc'] or '')[:55]}")
        except KeyboardInterrupt:
            pass
        finally:
            consumer.close()
            if latencies_ms:
                avg = sum(latencies_ms) / len(latencies_ms)
                print(f"\nScored {len(latencies_ms)} plays, avg {avg:.1f} ms per play")


if __name__ == "__main__":
    main()