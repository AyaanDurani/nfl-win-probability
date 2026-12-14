# NFL win probability, live

![tests](https://github.com/YOUR-USERNAME/nfl-win-probability/actions/workflows/tests.yml/badge.svg)

A model that estimates each team's chance of winning after every play, and a pipeline that runs it
on live NFL games. Plays come from ESPN's feed (live) or nflverse (replay), go through Redpanda,
get scored by a LightGBM model and stored in Postgres, and show up on a Streamlit dashboard.

![dashboard](reports/dashboard.png)

## Results

Tested on the 2025 season, which the model never saw during training or tuning.

| Model | Log loss | Brier |
|---|---|---|
| Logistic regression (baseline) | 0.479 | 0.160 |
| nflfastR (published model, with spread) | 0.478 | 0.159 |
| LightGBM (this project) | 0.477 | 0.159 |

It matches nflfastR overall. Where it pulls ahead of the baseline is the final 2 minutes of one-score
games: 0.402 vs. 0.458 log loss, 12% better. Those plays are only 3% of the data, so the overall
average hides the gap.

Calibration holds up. When the model says 70%, teams win about 70% of the time.

![calibration](reports/calibration_2025.png)

On a full Sunday of 2026 games, the live pipeline scored 2,441 plays at about 9 ms each.

## Approach

**Features.** Each play is described from the offense's point of view: score differential, time
left, down, distance, field position, timeouts, home field, the pregame spread, and whether the
offense gets the second-half kickoff. Two engineered features let the score and the spread change
importance over the game. The spread fades as time runs out, and the same lead counts for more late.

**Split by season, not at random.** Plays from one game are nearly identical and share a label. A
random split puts play 40 in training and play 41 in testing, which leaks the answer. So the model
trains on 2010–2023, is tuned on 2024, and is tested once on 2025.

**Model choice.** Logistic regression gives every feature one fixed weight, so it can't learn that
timeouts only matter late in close games. LightGBM can. Both tie on average, but LightGBM is clearly
better in the last two minutes of close games, which is when people actually watch win probability.

## Architecture

```mermaid
flowchart LR
    A[ESPN or nflverse] -->|plays| B[Producer]
    B --> C[(Redpanda)]
    C --> D[Consumer]
    D -->|win probability| E[(Postgres)]
    E --> F[Dashboard]
    M[Trained model] --> D
```

**Why a message broker.** The producers and the consumer don't know about each other. Adding the
live ESPN source meant writing a new producer and nothing else. The broker also holds plays if the
consumer is down, and keeps each game's plays in order.

**Why one message format.** Both producers send the same fields with the same conventions as the
training data, so the consumer and model can't tell replay from live. The ESPN adapter does all the
converting. ESPN differs from nflverse in 7 ways (scores recorded after the play, a flipped spread
sign, field position measured from the home goal line, and more). Each one has a test. On a
validation game, 134 of 139 plays matched nflverse exactly; the other 5 were off by a few seconds
on the clock.

**Why the same feature code for training and live.** If live features are computed even slightly
differently, the model gets inputs it never trained on, and nothing errors. Training and the
consumer call one shared function, and a test checks they produce identical features.

**Why idempotent writes.** Restarting a producer mid-game resends every play. Writes use
`ON CONFLICT`, so repeats overwrite instead of piling up.

## Reproduce

Needs Python 3.12+ and Docker.

```bash
git clone https://github.com/YOUR-USERNAME/nfl-win-probability.git
cd nfl-win-probability
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env                   # set a password in .env
docker compose up -d                   # Redpanda + Postgres
```

Build the data and models (the first download takes a few minutes):

```bash
python -m nflwp.data.download          # 2010–2025 play-by-play, cached as Parquet
python -m nflwp.data.features          # feature table
python -m nflwp.modeling.train_baseline
python -m nflwp.modeling.train_lgbm
python -m nflwp.modeling.evaluate_final   # results table and calibration chart
```

Run the pipeline, one command per terminal:

```bash
python -m nflwp.pipeline.consumer
python -m streamlit run app/dashboard.py
python -m nflwp.pipeline.producer --game-id 2025_02_TB_HOU --delay 0.3   # replay a game
python -m nflwp.pipeline.live_producer --all --interval 15               # or follow live games
```

Tests: `python -m pytest -q`

## Limitations

- Overconfident when the spread is large. A 16.5-point favorite up 6 at halftime gets 99.5%; about
  95% is fairer. The model leans on the raw spread too long.
- No concept of overtime. The OT clock looks like the 4th quarter to the model.
- ESPN timestamps scoring plays 3–4 seconds late, on about 5 plays a game.
- The consumer keeps the opening-kickoff team in memory, so a restart mid-game loses it.
- ESPN's feed is unofficial and could change without notice.

## Structure

```
src/nflwp/
  data/       download, features, season split
  modeling/   baseline, LightGBM, evaluation, error analysis
  espn/       live feed client and adapter
  pipeline/   producers, consumer, scoring, database
app/          dashboard
tests/        skew test, ESPN adapter tests and fixture
db/           Postgres schema
```

Python, Polars, pandas, scikit-learn, LightGBM, Redpanda, PostgreSQL, Docker, Streamlit, pytest,
GitHub Actions