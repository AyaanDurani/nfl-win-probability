import json
from pathlib import Path

import pytest

from nflwp.espn.adapter import game_clock, spread_line, to_messages
from nflwp.pipeline.producer import FIELDS
from nflwp.espn.client import is_final
from nflwp.pipeline.live_producer import new_messages

FIXTURE = Path(__file__).parent / "fixtures" / "espn_HOU_at_PIT.json"


@pytest.fixture(scope="module")
def summary():
    return json.loads(FIXTURE.read_text())


@pytest.fixture(scope="module")
def messages(summary):
    return to_messages(summary)


def hou_timeouts(msg):
    return msg["posteam_timeouts_remaining"] if msg["posteam"] == "HOU" else msg["defteam_timeouts_remaining"]


def test_messages_match_replay_format(messages):
    assert all(set(m) == set(FIELDS) for m in messages)


def test_teams_and_game_id(messages):
    assert messages[0]["home_team"] == "PIT" and messages[0]["away_team"] == "HOU"
    assert messages[0]["game_id"].endswith("_HOU_PIT")


def test_spread_sign_follows_nflverse(summary):
    # ESPN: "HOU -2.5", spread field +2.5. HOU is away, so home margin = -2.5
    assert spread_line(summary) == -2.5


def test_kickoff_posteam_is_receiver(messages):
    kickoff = next(m for m in messages if m["play_type"] == "kickoff")
    assert kickoff["posteam"] == "PIT"   # Houston kicked off


def test_scores_are_pre_snap(messages):
    i = next(i for i, m in enumerate(messages) if "field goal is GOOD" in m["desc"])
    fg, after = messages[i], messages[i + 1]
    assert (fg["posteam"], fg["posteam_score"]) == ("HOU", 0)   # before the kick
    hou_after = after["posteam_score"] if after["posteam"] == "HOU" else after["defteam_score"]
    assert hou_after == 3


def test_timeouts_parsed_from_text(messages):
    i = next(i for i, m in enumerate(messages) if "Timeout #3 by HST" in m["desc"])
    assert hou_timeouts(messages[i]) == 1        # before the timeout: one left
    assert hou_timeouts(messages[i + 1]) == 0    # after it: none left


def test_non_plays_are_not_scorable(messages):
    for m in messages:
        if m["play_type"] in ("kickoff", "end of game") or "Timeout" in m["desc"]:
            assert m["down"] is None


def test_end_game_has_final_score(messages):
    last = messages[-1]
    assert last["desc"] == "END GAME"
    assert last["posteam_score"] is not None and last["defteam_score"] is not None

def test_scorable_play_count(messages):
    scorable = [m for m in messages if m["down"] is not None and m["posteam"] is not None]
    assert len(scorable) == 139   # matches nflverse for this game

def test_punt_yardline_from_offense_side(messages):
    punt = next(m for m in messages if m["play_type"].startswith("punt"))
    assert punt["yardline_100"] == 69

def test_punt_yardline_from_offense_side(messages):
    punts = [m for m in messages if m["play_type"].startswith("punt")]
    pit = next(m for m in punts if m["posteam"] == "PIT")
    hou = next(m for m in punts if m["posteam"] == "HOU")
    assert pit["yardline_100"] == 69   # "punts 50 yards to HST 19": from own 31
    assert hou["yardline_100"] == 71   # "punts 42 yards to PIT 29": from own 29

def test_finished_game_is_final(summary):
    assert is_final(summary)


def test_new_messages_skips_sent_plays(messages):
    first_ten = {m["play_id"] for m in messages[:10]}
    remaining = new_messages(messages, first_ten)
    assert len(remaining) == len(messages) - 10
    assert all(m["play_id"] not in first_ten for m in remaining)


@pytest.mark.parametrize("qtr, secs, expected", [
    (1, 895, (3595, 1795)),   # 14:55 in Q1
    (2, 0, (1800, 0)),        # halftime
    (3, 900, (1800, 1800)),   # start of Q3
    (4, 9, (9, 9)),           # 0:09 in Q4
    (5, 600, (600, 600)),     # start of overtime
])
def test_game_clock(qtr, secs, expected):
    assert game_clock(qtr, secs) == expected