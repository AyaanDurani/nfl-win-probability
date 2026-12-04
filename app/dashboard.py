import altair as alt
import pandas as pd
import streamlit as st

from nflwp.pipeline.db import db_connect

MODEL_VERSION = "lgbm-v1"

st.set_page_config(page_title="NFL Win Probability", layout="wide")


@st.cache_resource
def get_conn():
    # One shared connection, created once. autocommit=True means each query sees
    # the latest data the consumer has committed, instead of a stale snapshot.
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


games = query("SELECT game_id, home_team, away_team FROM games ORDER BY game_id")
if games.empty:
    st.info("No games yet. Start the consumer and replay a game with the producer.")
    st.stop()

game_id = st.sidebar.selectbox("Game", games["game_id"], index=len(games) - 1)
game = games.set_index("game_id").loc[game_id]
home, away = game["home_team"], game["away_team"]
st.title(f"{away} at {home}")


@st.fragment(run_every="1s")
def live_view():
    df = query(
        """SELECT p.play_id, p.qtr, p.game_seconds_remaining, p.posteam,
                p.home_score, p.away_score, p.description, w.home_wp
        FROM plays p
        JOIN win_probability w USING (game_id, play_id)
        WHERE p.game_id = %s AND w.model_version = %s
        ORDER BY p.play_id""",
        (game_id, MODEL_VERSION),
    )
    if df.empty:
        st.write("Waiting for plays...")
        return

    df["minute"] = df.apply(game_minute, axis=1)
    df["clock"] = df.apply(clock, axis=1)
    last = df.iloc[-1]
    prev_wp = df["home_wp"].iloc[-2] if len(df) > 1 else last["home_wp"]

    # Header: score, game clock, and win probability with its change since last play
    c1, c2, c3 = st.columns(3)
    c1.metric("Score", f"{away} {last['away_score']} – {home} {last['home_score']}")
    c2.metric("Clock", f"Q{last['qtr']}  {last['clock']}")
    c3.metric(f"{home} win probability", f"{last['home_wp']:.0%}",
              delta=f"{(last['home_wp'] - prev_wp) * 100:+.1f} pts")

    # The win probability line, with a dashed 50% reference
    x_max = max(60, df["minute"].max())
    line = alt.Chart(df).mark_line(interpolate="step-after").encode(
        x=alt.X("minute:Q", title="Game minute", scale=alt.Scale(domain=[0, x_max])),
        y=alt.Y("home_wp:Q", title=f"{home} win probability",
                scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        tooltip=["qtr", "clock", "home_score", "away_score",
                alt.Tooltip("home_wp:Q", format=".1%"), "description"],
    )
    midline = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart(midline + line, width = "stretch")

    st.subheader("Latest plays")
    recent = df.tail(5).iloc[::-1][["qtr", "clock", "posteam", "description"]]
    st.dataframe(recent, hide_index=True, width = "stretch")


live_view()