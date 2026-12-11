import argparse
import json
import time
import traceback

from confluent_kafka import Producer

from nflwp.espn.adapter import to_messages
from nflwp.pipeline.producer import BOOTSTRAP, TOPIC, ensure_topic, on_delivery
from nflwp.espn.client import fetch_scoreboard, fetch_summary, find_event, is_final


def new_messages(messages: list[dict], sent_ids: set[int]) -> list[dict]:
    """Plays we haven't published yet."""
    return [m for m in messages if m["play_id"] not in sent_ids]

def publish_new(producer, summary: dict, sent: set[int]) -> int:
    """Send plays from this summary that haven't been sent yet. Returns how many."""
    count = 0
    for m in new_messages(to_messages(summary), sent):
        producer.produce(TOPIC, key=m["game_id"], value=json.dumps(m), callback=on_delivery)
        sent.add(m["play_id"])
        print(f"{m['game_id']}  Q{m['qtr']} {m['posteam'] or '---':>3} | {m['desc'][:60]}")
        count += 1
    producer.poll(0)
    return count

def follow_all(producer, interval: float) -> None:
    """Follow every in-progress game until none are left for today."""
    sent: dict[str, set[int]] = {}   # event id -> play ids already sent
    finished: set[str] = set()

    while True:
        try:
            events = fetch_scoreboard()["events"]
            states = {e["id"]: e["status"]["type"]["state"] for e in events}   # pre / in / post

            # Live games, plus games we followed that just went final (to catch their last plays)
            to_poll = [eid for eid, s in states.items()
                    if s == "in" or (eid in sent and eid not in finished)]
            if not to_poll:
                upcoming = sum(s == "pre" for s in states.values())
                print(f"No game in progress; {upcoming} upcoming. Checking again in 5 minutes.")
                time.sleep(300)
                continue
            for eid in to_poll:
                summary = fetch_summary(eid)
                publish_new(producer, summary, sent.setdefault(eid, set()))
                if is_final(summary):
                    finished.add(eid)

            if not any(s in ("pre", "in") for s in states.values()):
                print("No more games today.")
                break
        except Exception:
            traceback.print_exc()
            print("Poll failed; retrying next interval.")

        time.sleep(interval)

def follow_one(producer, event_id: str, interval: float) -> None:
    """Follow one game until it's final."""
    sent: set[int] = set()
    while True:
        try:
            summary = fetch_summary(event_id)
            publish_new(producer, summary, sent)
            if is_final(summary):
                print(f"\nGame final. Sent {len(sent)} plays.")
                return
        except Exception:
            traceback.print_exc()
            print("Poll failed; retrying next interval.")
        time.sleep(interval)

def main():
    parser = argparse.ArgumentParser(description="Stream a live NFL game from ESPN into Redpanda")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--team", help="nflverse team code, e.g. HOU")
    group.add_argument("--all", action="store_true", help="follow every in-progress game")
    group.add_argument("--event-id", help="ESPN event id")
    parser.add_argument("--interval", type=float, default=10, help="seconds between polls")
    args = parser.parse_args()

    ensure_topic()
    producer = Producer({"bootstrap.servers": BOOTSTRAP})

    try:
        if args.all:
            print(f"Following every live game, polling every {args.interval}s (Ctrl+C to stop)\n")
            follow_all(producer, args.interval)
        else:
            event_id = args.event_id or find_event(args.team)
            print(f"Following ESPN event {event_id}, polling every {args.interval}s (Ctrl+C to stop)\n")
            follow_one(producer, event_id, args.interval)
    finally:
        producer.flush()


if __name__ == "__main__":
    main()