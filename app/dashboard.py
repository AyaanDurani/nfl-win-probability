import altair as alt
import nflreadpy as nfl
import numpy as np
import pandas as pd
import streamlit as st

from nflwp.pipeline.db import db_connect

MODEL_VERSION = "lgbm-v1"
ALERT_THRESHOLD = 0.15   # 15 percentage points

st.set_page_config(page_title="NFL Win Probability", layout="wide")


@st.cache_resource
def get_conn():
    return db_connect(autocommit=True)


@st.cache_data
def team_colors() -> dict:
    """Primary color for each team, from nflverse. Downloaded once, then cached."""
    teams = nfl.load_teams().to_pandas()
    return dict(zip(teams["team_abbr"], teams["team_color"]))


def query(sql: str, params=None) -> pd.DataFrame:
    with get_conn().cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def game_minute(row) -> float:
    if row["qtr"] == 5:
        return 60 + (600 - row["game_seconds_remaining"]) / 60
    return (3600 - row["game_seconds_remaining"]) / 60


def clock(row) -> str:
    secs = row["game_seconds_remaining"]
    if row["qtr"] <= 4:
        secs -= (4 - row["qtr"]) * 900
    return f"{int(secs) // 60}:{int(secs) % 60:02d}"


games = query("SELECT game_id, home_team, away_team FROM games ORDER BY game_id")
if games.empty:
    st.info("No games yet. Start the consumer and replay a game with the producer.")
    st.stop()

game_id = st.sidebar.selectbox("Game", games["game_id"], index=len(games) - 1)
game = games.set_index("game_id").loc[game_id]
home, away = game["home_team"], game["away_team"]
colors = team_colors()
home_color, away_color = colors.get(home, "#888888"), colors.get(away, "#bbbbbb")

st.title(f"{away} at {home}")

if "alerted" not in st.session_state:
    st.session_state.alerted = set()   # (game_id, play_id) pairs already alerted
    st.session_state.loaded = set()    # games whose existing swings were marked as seen


@st.fragment(run_every="1s")
def live_view():
    df = query(
        """SELECT p.play_id, p.qtr, p.game_seconds_remaining, p.posteam,
                p.home_score, p.away_score, p.description, w.home_wp,
                LEAD(w.home_wp) OVER (ORDER BY p.play_id) - w.home_wp AS wpa_home
        FROM plays p
        JOIN win_probability w USING (game_id, play_id)
        WHERE p.game_id = %s AND w.model_version = %s
        ORDER BY p.play_id""",
        (game_id, MODEL_VERSION),
    )
    if df.empty:
        st.write("Waiting for plays...")
        return

    df["wpa_home"] = pd.to_numeric(df["wpa_home"])           # NULL on the latest row -> NaN
    df["minute"] = df.apply(game_minute, axis=1)
    df["clock"] = df.apply(clock, axis=1)
    df["benefits"] = np.where(df["wpa_home"] > 0, home, away)  # which team the play helped
    df["swing_pts"] = (df["wpa_home"].abs() * 100).round(1)
    swings = df[df["wpa_home"].abs() >= ALERT_THRESHOLD]

    # --- Alerts: pop up once per new swing play -------------------------
    new_swings = [pid for pid in swings["play_id"] if (game_id, pid) not in st.session_state.alerted]
    first_load = game_id not in st.session_state.loaded
    for _, r in swings[swings["play_id"].isin(new_swings)].iterrows():
        st.session_state.alerted.add((game_id, r["play_id"]))
        if not first_load:
            st.toast(f"{r['benefits']} +{r['swing_pts']:.0f} pts: {r['description'][:70]}")
    st.session_state.loaded.add(game_id)

    # --- Header: score, clock, and each team's win probability ----------
    last = df.iloc[-1]
    prev_wp = df["home_wp"].iloc[-2] if len(df) > 1 else last["home_wp"]
    change = (last["home_wp"] - prev_wp) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f"{away} {last['away_score']} – {home} {last['home_score']}")
    c2.metric("Clock", f"Q{last['qtr']}  {last['clock']}")
    c3.metric(f"{home} win prob.", f"{last['home_wp']:.0%}", delta=f"{change:+.1f} pts")
    c4.metric(f"{away} win prob.", f"{1 - last['home_wp']:.0%}", delta=f"{-change:+.1f} pts")

    # --- Chart -----------------------------------------------------------
    x = alt.X("minute:Q", title="Game minute",
            scale=alt.Scale(domain=[0, max(60, df["minute"].max())]))
    y = alt.Y("home_wp:Q", title=f"{home} win probability",
            scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"))
    team_scale = alt.Scale(domain=[home, away], range=[home_color, away_color])

    # Tint the top half in the home team's color, the bottom half in the away team's
    bands = alt.Chart(pd.DataFrame({
        "lo": [0.5, 0.0], "hi": [1.0, 0.5], "team": [home, away],
    })).mark_rect(opacity=0.10).encode(
        y="lo:Q", y2="hi:Q", color=alt.Color("team:N", scale=team_scale, legend=None),
    )
    labels = alt.Chart(pd.DataFrame({
        "minute": [0.5, 0.5], "home_wp": [0.95, 0.05], "text": [f"{home} favored", f"{away} favored"],
    })).mark_text(align="left", fontWeight="bold", opacity=0.6).encode(x=x, y=y, text="text:N")
    midline = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")

    line = alt.Chart(df).mark_line(interpolate="step-after").encode(
        x=x, y=y,
        tooltip=["qtr", "clock", "home_score", "away_score",
                alt.Tooltip("home_wp:Q", format=".1%"), "description"],
    )
    # Swing plays as dots, colored by the team that benefited
    points = alt.Chart(swings).mark_point(filled=True, size=90).encode(
        x=x, y=y,
        color=alt.Color("benefits:N", scale=team_scale, title="Swing helped"),
        tooltip=["qtr", "clock", "benefits", alt.Tooltip("swing_pts:Q", title="WPA (pts)"),
                "description"],
    )
    st.altair_chart(alt.layer(bands, midline, labels, line, points), width="stretch")

    # --- Swing plays and latest plays ------------------------------------
    left, right = st.columns(2)
    with left:
        st.subheader("Biggest swing plays")
        top = df.dropna(subset=["wpa_home"]).nlargest(5, "swing_pts")
        st.dataframe(
            top[["qtr", "clock", "benefits", "swing_pts", "description"]]
            .rename(columns={"benefits": "helped", "swing_pts": "WPA (pts)"}),
            hide_index=True, width="stretch",
        )
    with right:
        st.subheader("Latest plays")
        st.dataframe(
            df.tail(5).iloc[::-1][["qtr", "clock", "posteam", "description"]],
            hide_index=True, width="stretch",
        )


live_view()