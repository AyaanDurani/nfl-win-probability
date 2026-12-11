import re

# ESPN header abbreviations that differ from nflverse's
ESPN_TO_NFLVERSE = {"LAR": "LA", "WSH": "WAS"}
# NFL gamebook codes that appear inside play text (e.g. "Timeout #3 by HST")
GAMEBOOK_TO_NFLVERSE = {"HST": "HOU", "BLT": "BAL", "ARZ": "ARI", "CLV": "CLE", **ESPN_TO_NFLVERSE}

TIMEOUT_RE = re.compile(r"Timeout #(\d) by ([A-Z]{2,3})")
NOT_A_PLAY = ("timeout", "two-minute warning", "end period", "end of half", "end of game")

def spread_line(summary: dict) -> float | None:
    odds = (summary.get("pickcenter") or [{}])[0]
    spread = odds.get("spread")
    if spread is None:
        return None
    home_favored = odds.get("homeTeamOdds", {}).get("favorite", False)
    return abs(spread) if home_favored else -abs(spread)

def game_info(summary: dict) -> dict:
    header = summary["header"]
    teams, home, away = {}, None, None
    for c in header["competitions"][0]["competitors"]:
        abbr = c["team"]["abbreviation"]
        abbr = ESPN_TO_NFLVERSE.get(abbr, abbr)
        teams[c["id"]] = abbr
        if c["homeAway"] == "home":
            home = abbr
        else:
            away = abbr

    season, week = header["season"]["year"], header["week"]
    return {
        "game_id": f"{season}_{week:02d}_{away}_{home}",   # same format as nflverse
        "season": season,
        "week": week,
        "home_team": home,
        "away_team": away,
        "spread_line": spread_line(summary),
        "teams": teams,
    }

def clock_seconds(display: str) -> int:
    minutes, seconds = display.split(":")
    return int(minutes) * 60 + int(float(seconds))


def game_clock(qtr: int, quarter_secs: int) -> tuple[int, int]:
    if qtr >= 5:
        return quarter_secs, quarter_secs
    game = (4 - qtr) * 900 + quarter_secs
    half = quarter_secs + (900 if qtr in (1, 3) else 0)
    return game, half


def all_plays(summary: dict) -> list[dict]:
    drives = summary.get("drives", {})
    plays = [p for d in drives.get("previous", []) for p in d.get("plays", [])]
    plays += drives.get("current", {}).get("plays", [])
    unique = {int(p["sequenceNumber"]): p for p in plays}
    return [unique[k] for k in sorted(unique)]


def to_messages(summary: dict) -> list[dict]:
    info = game_info(summary)
    home, away, teams = info["home_team"], info["away_team"], info["teams"]
    other = {home: away, away: home}

    score = {home: 0, away: 0}       # score BEFORE the current play
    timeouts = {home: 3, away: 3}
    half = 1
    messages = []

    for p in all_plays(summary):
        qtr = p["period"]["number"]

        # Timeouts reset at halftime (3 each) and for overtime (2 each)
        current_half = 1 if qtr <= 2 else 2 if qtr <= 4 else 3
        if current_half != half:
            half = current_half
            per_half = 3 if half < 3 else 2
            timeouts = {home: per_half, away: per_half}

        start = p.get("start", {})
        posteam = teams.get(start.get("team", {}).get("id"))
        if p["type"]["text"] == "Kickoff" and posteam:
            posteam = other[posteam]
        if p["text"] == "END GAME":
            posteam = home
        defteam = other.get(posteam)

        game_secs, half_secs = game_clock(qtr, clock_seconds(p["clock"]["displayValue"]))

        ptype = p["type"]["text"].lower()
        down = start.get("down")
        is_play = down in (1, 2, 3, 4) and not any(t in ptype for t in NOT_A_PLAY)
        yard_line = start.get("yardLine")
        offense = teams.get(start.get("team", {}).get("id"))   # before the kickoff swap
        if yard_line is None or offense is None:
            yardline = None
        else:
            yardline = 100 - yard_line if offense == home else yard_line

        messages.append({
            "game_id": info["game_id"],
            "play_id": int(p["sequenceNumber"]),
            "season": info["season"],
            "week": info["week"],
            "home_team": home,
            "away_team": away,
            "spread_line": info["spread_line"],
            "qtr": qtr,
            "game_seconds_remaining": game_secs,
            "half_seconds_remaining": half_secs,
            "posteam": posteam,
            "defteam": defteam,
            "posteam_score": score[posteam] if posteam else None,
            "defteam_score": score[defteam] if defteam else None,
            "score_differential": score[posteam] - score[defteam] if posteam else None,
            "down": down if is_play else None,
            "ydstogo": start.get("distance"),
            "yardline_100": yardline,
            "posteam_timeouts_remaining": timeouts.get(posteam),
            "defteam_timeouts_remaining": timeouts.get(defteam),
            "play_type": ptype,
            "desc": p["text"],
        })

        # After the play: ESPN's scores already include this play's result
        score = {home: p["homeScore"], away: p["awayScore"]}
        match = TIMEOUT_RE.search(p["text"])
        if match:
            caller = GAMEBOOK_TO_NFLVERSE.get(match.group(2), match.group(2))
            if caller in timeouts:
                per_half = 3 if half < 3 else 2
                timeouts[caller] = per_half - int(match.group(1))   # "#3" means 3 used

    return messages