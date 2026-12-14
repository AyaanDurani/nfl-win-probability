"""
Live win probability dashboard.
Sidebar: pick a week, then one game or "All games" for a grid of every game that week.

Run with:  python -m streamlit run app/dashboard.py
"""

import altair as alt
import nflreadpy as nfl
import numpy as np
import pandas as pd
import streamlit as st

from nflwp.pipeline.db import db_connect

MODEL_VERSION = "lgbm-v1"
ALERT_THRESHOLD = 0.15   # 15 percentage points
VIEW_ALL = "__all__"
GREEN, RED, GREY = "#22c55e", "#ef4444", "#9ca3af"

st.set_page_config(page_title="NFL Win Probability", layout="wide")

if "alerted" not in st.session_state:
    st.session_state.alerted = set()   # (game_id, play_id) pairs already alerted
    st.session_state.loaded = set()    # games whose existing swings were marked as seen


# --- Data ----------------------------------------------------------------

@st.cache_resource
def get_conn():
    # One shared connection; autocommit so every query sees the latest data
    return db_connect(autocommit=True)


def query(sql: str, params=None) -> pd.DataFrame:
    with get_conn().cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def game_minute(row) -> float:
    """Minutes elapsed. Regulation is 0-60; overtime continues past 60."""
    if row["qtr"] == 5:
        return 60 + (600 - row["game_seconds_remaining"]) / 60
    return (3600 - row["game_seconds_remaining"]) / 60


def clock(row) -> str:
    """Time left in the current quarter, as m:ss."""
    secs = row["game_seconds_remaining"]
    if row["qtr"] <= 4:
        secs -= (4 - row["qtr"]) * 900
    return f"{int(secs) // 60}:{int(secs) % 60:02d}"


def current_season() -> int:
    """NFL seasons run Sept-Feb, so January and February belong to last year's season."""
    today = pd.Timestamp.today()
    return today.year if today.month >= 9 else today.year - 1


@st.cache_data(ttl=3600)
def schedule(season: int) -> pd.DataFrame:
    """Every game in a season from nflverse. Cached for an hour."""
    s = nfl.load_schedules(seasons=[season]).to_pandas()
    return s[["game_id", "week", "home_team", "away_team", "gameday", "gametime"]]


def schedule_weeks(season: int) -> list[int]:
    """Weeks of the season that have started or start within the next 7 days."""
    s = schedule(season)
    cutoff = (pd.Timestamp.today() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    return sorted(s.loc[s["gameday"] <= cutoff, "week"].unique())


def week_games(season: int, week: int) -> pd.DataFrame:
    """All of the week's games from the schedule, plus whether each has data or is live.
    Order: live first, then games with data, then the rest by kickoff time."""
    sched = schedule(season)
    sched = sched[sched["week"] == week]

    status = query(
        """SELECT g.game_id,
                  COALESCE(MAX(w.scored_at) > now() - interval '5 minutes', false) AS is_live,
                  COUNT(w.play_id) > 0 AS has_data
           FROM games g
           LEFT JOIN win_probability w ON w.game_id = g.game_id AND w.model_version = %s
           WHERE g.season = %s AND g.week = %s
           GROUP BY g.game_id""",
        (MODEL_VERSION, season, week),
    )

    games = sched.merge(status, on="game_id", how="left")
    games["is_live"] = games["is_live"].fillna(False).astype(bool)
    games["has_data"] = games["has_data"].fillna(False).astype(bool)
    return games.sort_values(["is_live", "has_data", "gameday", "gametime"],
                             ascending=[False, False, True, True])


def load_plays(season: int, week: int, game_id: str | None = None) -> pd.DataFrame:
    """Scored plays for a week (or one game), with WPA computed separately per game."""
    df = query(
        """SELECT p.game_id, p.play_id, p.qtr, p.game_seconds_remaining, p.posteam,
                  p.home_score, p.away_score, p.description, w.home_wp,
                  LEAD(w.home_wp) OVER (PARTITION BY p.game_id ORDER BY p.play_id)
                      - w.home_wp AS wpa_home
           FROM plays p
           JOIN win_probability w USING (game_id, play_id)
           JOIN games g USING (game_id)
           WHERE g.season = %s AND g.week = %s AND w.model_version = %s
             AND (%s::text IS NULL OR p.game_id = %s)
           ORDER BY p.game_id, p.play_id""",
        (season, week, MODEL_VERSION, game_id, game_id),
    )
    if not df.empty:
        df["wpa_home"] = pd.to_numeric(df["wpa_home"])   # NULL on each game's latest row -> NaN
        df["minute"] = df.apply(game_minute, axis=1)
        df["clock"] = df.apply(clock, axis=1)
    return df


def add_swing_columns(df: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    return df.assign(
        benefits=np.where(df["wpa_home"] > 0, home, away),   # which team the play helped
        swing_pts=(df["wpa_home"].abs() * 100).round(1),
    )


# --- Colors, card header and chart ---------------------------------------

def readable(color: str, fallback: str) -> str:
    """Return the fallback if `color` is too dark to see on a dark background."""
    h = color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    brightness = 0.299 * r + 0.587 * g + 0.114 * b   # perceived brightness, 0-255
    return color if brightness > 60 else fallback


@st.cache_data
def team_colors() -> dict:
    teams = nfl.load_teams().to_pandas()
    return {t.team_abbr: readable(t.team_color, t.team_color2) for t in teams.itertuples()}


def team_block(team: str, score, wp, align: str, wp_color: str) -> str:
    """One side of a card: team name, score, win probability. Single-line HTML on purpose:
    indented lines would be treated as a Markdown code block."""
    name_color = team_colors().get(team, "#cccccc")
    score_txt = "–" if score is None or pd.isna(score) else int(score)
    wp_txt = "&nbsp;" if wp is None else f"{wp:.0%}"
    return (
        f'<div style="text-align:{align};min-width:72px">'
        f'<div style="font-weight:700;font-size:1.05rem;color:{name_color}">{team}</div>'
        f'<div style="font-size:1.9rem;font-weight:700;line-height:1.15">{score_txt}</div>'
        f'<div style="font-size:1.05rem;font-weight:600;color:{wp_color}">{wp_txt}</div>'
        f'</div>'
    )


def card_header(away: str, home: str, away_score, home_score, home_wp, middle: str) -> str:
    """Away team left, home team right; the favored side's win probability in green."""
    if home_wp is None or home_wp == 0.5:
        home_color = away_color = GREY
    elif home_wp > 0.5:
        home_color, away_color = GREEN, RED
    else:
        home_color, away_color = RED, GREEN
    away_wp = None if home_wp is None else 1 - home_wp
    return (
        '<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 4px 10px">'
        + team_block(away, away_score, away_wp, "left", away_color)
        + f'<div style="text-align:center;font-size:0.85rem;opacity:0.85">{middle}</div>'
        + team_block(home, home_score, home_wp, "right", home_color)
        + '</div>'
    )


def wp_chart(df: pd.DataFrame, home: str, away: str, compact: bool = False):
    """Win probability line with tinted halves and swing-play dots. compact=True for cards."""
    colors = team_colors()
    team_scale = alt.Scale(domain=[home, away],
                           range=[colors.get(home, "#888888"), colors.get(away, "#bbbbbb")])

    x = alt.X("minute:Q", title=None if compact else "Game minute",
              scale=alt.Scale(domain=[0, max(60, df["minute"].max())]))
    y = alt.Y("home_wp:Q", title=None if compact else f"{home} win probability",
              scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", tickCount=3 if compact else 5))

    bands = alt.Chart(pd.DataFrame({"lo": [0.5, 0.0], "hi": [1.0, 0.5], "team": [home, away]})) \
        .mark_rect(opacity=0.12) \
        .encode(y="lo:Q", y2="hi:Q", color=alt.Color("team:N", scale=team_scale, legend=None))
    midline = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
    line = alt.Chart(df).mark_line(interpolate="step-after").encode(
        x=x, y=y,
        tooltip=["qtr", "clock", "home_score", "away_score",
                 alt.Tooltip("home_wp:Q", format=".1%"), "description"],
    )
    swings = df[df["wpa_home"].abs() >= ALERT_THRESHOLD]
    points = alt.Chart(swings).mark_point(filled=True, size=40 if compact else 90).encode(
        x=x, y=y,
        color=alt.Color("benefits:N", scale=team_scale,
                        legend=None if compact else alt.Legend(title="Swing helped")),
        tooltip=["qtr", "clock", "benefits", alt.Tooltip("swing_pts:Q", title="WPA (pts)"),
                 "description"],
    )

    layers = [bands, midline, line, points]
    if not compact:
        labels = alt.Chart(pd.DataFrame({
            "minute": [0.5, 0.5], "home_wp": [0.95, 0.05],
            "text": [f"{home} favored", f"{away} favored"],
        })).mark_text(align="left", fontWeight="bold", color="#cccccc").encode(x=x, y=y, text="text:N")
        layers.insert(2, labels)
    return alt.layer(*layers).properties(height=150 if compact else 400)


# --- Views ---------------------------------------------------------------

@st.fragment(run_every="1s")
def single_game_view(season: int, week: int, game_id: str, home: str, away: str):
    df = load_plays(season, week, game_id)
    if df.empty:
        st.write("Waiting for plays...")
        return
    df = add_swing_columns(df, home, away)
    swings = df[df["wpa_home"].abs() >= ALERT_THRESHOLD]

    # Alerts: pop up once per new swing; stay quiet for swings already there on first load
    first_load = game_id not in st.session_state.loaded
    for _, r in swings.iterrows():
        key = (game_id, r["play_id"])
        if key not in st.session_state.alerted:
            st.session_state.alerted.add(key)
            if not first_load:
                st.toast(f"🚨 {r['benefits']} +{r['swing_pts']:.0f} pts: {r['description'][:70]}")
    st.session_state.loaded.add(game_id)

    last = df.iloc[-1]
    prev_wp = df["home_wp"].iloc[-2] if len(df) > 1 else last["home_wp"]
    change = (last["home_wp"] - prev_wp) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f"{away} {last['away_score']} – {home} {last['home_score']}")
    c2.metric("Clock", f"Q{last['qtr']}  {last['clock']}")
    c3.metric(f"{home} win prob.", f"{last['home_wp']:.0%}", delta=f"{change:+.1f} pts")
    c4.metric(f"{away} win prob.", f"{1 - last['home_wp']:.0%}", delta=f"{-change:+.1f} pts")

    st.altair_chart(wp_chart(df, home, away), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Biggest swing plays")
        top = df.dropna(subset=["wpa_home"]).nlargest(5, "swing_pts")
        st.dataframe(top[["qtr", "clock", "benefits", "swing_pts", "description"]]
                     .rename(columns={"benefits": "helped", "swing_pts": "WPA (pts)"}),
                     hide_index=True, width="stretch")
    with right:
        st.subheader("Latest plays")
        st.dataframe(df.tail(5).iloc[::-1][["qtr", "clock", "posteam", "description"]],
                     hide_index=True, width="stretch")


@st.fragment(run_every="2s")
def week_grid(season: int, week: int):
    games = week_games(season, week)
    plays = load_plays(season, week)

    cols = st.columns(3)
    for i, g in enumerate(games.itertuples()):
        df = plays[plays["game_id"] == g.game_id] if not plays.empty else plays

        with cols[i % 3].container(border=True):
            if df.empty:
                # Scheduled game with no data yet: same layout, dashes, kickoff time in the middle
                middle = f"Kickoff<br>{g.gameday}<br>{g.gametime} ET"
                st.markdown(card_header(g.away_team, g.home_team, None, None, None, middle),
                            unsafe_allow_html=True)
                continue

            df = add_swing_columns(df, g.home_team, g.away_team)
            last = df.iloc[-1]
            status = "🔴 LIVE" if g.is_live else "Final" if last["description"] == "END GAME" else "Paused"
            middle = f"{status}<br>Q{last['qtr']} {last['clock']}"

            st.markdown(card_header(g.away_team, g.home_team, last["away_score"], last["home_score"],
                                    float(last["home_wp"]), middle),
                        unsafe_allow_html=True)
            st.altair_chart(wp_chart(df, g.home_team, g.away_team, compact=True), width="stretch")


# --- Sidebar and routing -------------------------------------------------

db_weeks = query(
    """SELECT g.season, g.week,
              COALESCE(BOOL_OR(w.scored_at > now() - interval '5 minutes'), false) AS has_live
       FROM games g
       LEFT JOIN win_probability w USING (game_id)
       GROUP BY g.season, g.week"""
)

# Every week of the current season so far, plus any other weeks that have data
season_now = current_season()
sched_weeks = pd.DataFrame({"season": season_now, "week": schedule_weeks(season_now)})
weeks = (pd.concat([db_weeks, sched_weeks])
         .groupby(["season", "week"], as_index=False)["has_live"].max()
         .fillna({"has_live": False})
         .sort_values(["has_live", "season", "week"], ascending=[False, False, False]))

week_labels = {(r.season, r.week): f"{'🔴 ' if r.has_live else ''}{r.season} · Week {r.week}"
               for r in weeks.itertuples()}
season, week = st.sidebar.selectbox("Week", list(week_labels), format_func=week_labels.get)

games = week_games(season, week)
game_labels = {
    VIEW_ALL: "All games",
    **{g.game_id: ("🔴 " if g.is_live else "")
                  + f"{g.away_team} at {g.home_team}"
                  + ("" if g.has_data else "  · no data")
       for g in games.itertuples()},
}
choice = st.sidebar.radio("Game", list(game_labels), format_func=game_labels.get,
                          key=f"game_{season}_{week}")

if choice == VIEW_ALL:
    st.title(f"{season} · Week {week}")
    week_grid(season, week)
else:
    g = games.set_index("game_id").loc[choice]
    st.title(f"{g.away_team} at {g.home_team}")
    single_game_view(season, week, choice, g.home_team, g.away_team)