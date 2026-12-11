import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from nflwp.espn.adapter import ESPN_TO_NFLVERSE

BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
TIMEOUT = 10


def make_session() -> requests.Session:
    """A session that retries temporary failures: rate limits (429) and server errors (5xx).
    Waits 1s, 2s, 4s between attempts (exponential backoff)."""
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


_session = make_session()


def get_json(path: str, **params) -> dict:
    response = _session.get(f"{BASE}/{path}", params=params, timeout=TIMEOUT)
    response.raise_for_status()   # turn a 404 or similar into an exception instead of bad JSON
    return response.json()


def fetch_scoreboard() -> dict:
    return get_json("scoreboard")


def fetch_summary(event_id: str) -> dict:
    return get_json("summary", event=event_id)


def find_event(team: str) -> str:
    """ESPN event id for the game this week involving `team` (nflverse code, e.g. 'HOU')."""
    for event in fetch_scoreboard()["events"]:
        competitors = event["competitions"][0]["competitors"]
        codes = {ESPN_TO_NFLVERSE.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
                for c in competitors}
        if team in codes:
            return event["id"]
    raise ValueError(f"No game found for {team} on this week's scoreboard")


def is_final(summary: dict) -> bool:
    return summary["header"]["competitions"][0]["status"]["type"]["completed"]