import json
import time
import joblib
from confluent_kafka import Consumer
from nflwp.pipeline.db import db_connect
from nflwp.pipeline.producer import BOOTSTRAP, TOPIC
from nflwp.pipeline.scoring import is_scorable, play_features, update_opening_receiver
from nflwp.modeling.train_lgbm import LGBM_PATH

MODEL_VERSION = "lgbm-v1"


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


def save_home_wp(cur, play: dict, home_wp: float) -> None:
    cur.execute(
        """INSERT INTO win_probability (game_id, play_id, model_version, home_wp, away_wp)
           VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (game_id, play_id, model_version)
           DO UPDATE SET home_wp = EXCLUDED.home_wp,
                         away_wp = EXCLUDED.away_wp,
                         scored_at = now()""",
        (play["game_id"], to_int(play["play_id"]), MODEL_VERSION, home_wp, 1 - home_wp),
    )


def save_score(cur, play: dict, p_offense: float) -> None:
    home_wp = p_offense if play["posteam"] == play["home_team"] else 1 - p_offense
    save_home_wp(cur, play, home_wp)


def final_home_wp(play: dict) -> float | None:
    """At END GAME the result is known: 1.0 if home won, 0.0 if lost, 0.5 if tied."""
    if play["posteam"] is None or play["posteam_score"] is None:
        return None
    if play["posteam"] == play["home_team"]:
        home, away = play["posteam_score"], play["defteam_score"]
    else:
        home, away = play["defteam_score"], play["posteam_score"]
    return 1.0 if home > away else 0.0 if home < away else 0.5

def main():
    model = joblib.load(LGBM_PATH)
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
                msg = consumer.poll(1.0)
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
                    elif play["desc"] == "END GAME":
                        final = final_home_wp(play)
                        if final is not None:
                            save_home_wp(cur, play, final)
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