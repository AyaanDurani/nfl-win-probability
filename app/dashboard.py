import altair as alt
import nflreadpy as nfl
import numpy as np
import pandas as pd
import streamlit as st

from nflwp.pipeline.db import db_connect

MODEL_VERSION = "lgbm-v1"
ALERT_THRESHOLD = 0.15
VIEW_ALL = "__all__"

st.set_page_config(page_title="NFL Win Probability", layout="wide")

if "alerted" not in st.session_state:
    st.session_state.alerted = set()   # (game_id, play_id) pairs already alerted
    st.session_state.loaded = set()    # games whose existing swings were marked as seen


#Data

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


@st.cache_data(ttl=3600)
def schedule(season: int) -> pd.DataFrame:
    """Every game in a season from nflverse. Cached for an hour."""
    s = nfl.load_schedules(seasons=[season]).to_pandas()
    return s[["game_id", "week", "home_team", "away_team", "gameday", "gametime"]]

def current_season() -> int:
    """NFL seasons run Sept-Feb, so January and February belong to last year's season."""
    today = pd.Timestamp.today()
    return today.year if today.month >= 9 else today.year - 1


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


#Colors and chart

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
    return alt.layer(*layers).properties(height=170 if compact else 400)


# Views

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
    shown = 0
    for g in games.itertuples():
        df = plays[plays["game_id"] == g.game_id] if not plays.empty else plays

        if df.empty:
            # Scheduled game with no data in the database yet
            with cols[shown % 3].container(border=True):
                st.markdown(f"**{g.away_team} at {g.home_team}**")
                st.caption(f"No data yet · {g.gameday} {g.gametime}")
            shown += 1
            continue

        df = add_swing_columns(df, g.home_team, g.away_team)
        last = df.iloc[-1]
        status = "🔴 LIVE" if g.is_live else "Final" if last["description"] == "END GAME" else "Paused"

        with cols[shown % 3].container(border=True):
            st.markdown(f"**{g.away_team} at {g.home_team}** · {status}")
            st.markdown(f"#### {g.away_team} {last['away_score']} – {g.home_team} {last['home_score']}")
            st.caption(f"Q{last['qtr']} {last['clock']}  ·  "
                    f"{g.home_team} {last['home_wp']:.0%}  ·  {g.away_team} {1 - last['home_wp']:.0%}")
            st.altair_chart(wp_chart(df, g.home_team, g.away_team, compact=True), width="stretch")
        shown += 1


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