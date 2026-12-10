# NHL Shots-on-Goal Pipeline

Predicts how many shots on goal (SOG) every NHL skater will take tonight, compares
those predictions with sportsbook prices, and suggests bets. It runs unattended every
day, keeps a full history of games, predictions, lines and results, and feeds a
dashboard backend.

Three folders in `/home/blumpkin` make up the project:

| Folder | Git repo | What it is |
|---|---|---|
| `pipeline/` (this one) | yes | Data collection, features, daily predictions, betting suggestions, dashboard export |
| `training/` | yes | Model training, walk-forward evaluation, betting backtest, calibration, retraining |
| `services/` | yes | Postgres + FastAPI backend that serves the dashboard (frontend lives elsewhere) |

`~/AUDIT.md` is the full audit (findings, evidence, phase-by-phase results), and
`~/archive/` holds everything retired, kept for reference.

---

## Contents

1. [Daily use](#1-daily-use)
2. [How a day runs](#2-how-a-day-runs)
3. [Project layout](#3-project-layout)
4. [How it works, piece by piece](#4-how-it-works-piece-by-piece)
5. [Settings you might change](#5-settings-you-might-change)
6. [How to…](#6-how-to)
7. [Troubleshooting](#7-troubleshooting)
8. [What changed on 2026-12-09](#8-what-changed-on-2026-12-09)

---

## 1. Daily use

Everything runs by itself (see [section 2](#2-how-a-day-runs)). Your part:

1. **After the pre-game job** (2 hours before the first puck drop), open today's
   suggestions: `outputs/suggested_bets/suggested_bets_full_YYYYMMDD.csv`, or the dashboard.
   Rows with `bet_type = under` are the suggestions; every other row is `avoid`.
2. **Check the price at Bovada.** Each suggestion has `min_odds_under`, the worst price
   that still gives at least 8% expected value. **Only bet if Bovada's price is that
   good or better.** For example, `min_odds_under = -135` means -130 is fine and -140 is not.
   `kelly_pct` is a suggested stake as a percentage of your bankroll.
3. **Log every bet you place** in `pipeline/bets_taken.csv`, one row per bet:

   ```
   bet_date,player_name,team,side,threshold,odds,stake,book
   2026-12-10,Stefan Noesen,NJD,under,2,-130,1,bovada
   ```

   `threshold` uses the "N+" convention: `3` means "3+ shots" (over 2.5), and an
   under at `3` wins with 2 or fewer. The next morning's run grades these at the prices
   you actually got (`outputs/evaluation/taken_bets_eval.csv`, plus a summary in
   `logs/daily.log`). This log is the only way to confirm the under edge is real.
4. **Once a month** (and after the playoffs), retrain. See [section 6](#retrain-the-model-monthly).

Over-side suggestions (value / single / parlay) are **paused**: the backtest found no
reliable edge on overs at a single book. They are still computed and kept in the
`rule_bet_type` column, so they can be re-evaluated later.

---

## 2. How a day runs

Two cron jobs (`crontab -l`):

```
30 8-22 * * *  flock -n  /tmp/nhl_pipeline.lock pipeline/run_daily.sh    >> logs/daily.log
0  * * * *  flock -w 900 /tmp/nhl_pipeline.lock pipeline/run_pregame.sh >> logs/pregame.log
```

Both share one lock file, so they never run at the same time.

The daily entry fires hourly but does real work once a day: `run_daily.sh` skips if
`logs/daily_done_YYYYMMDD` exists, so a machine that was off or asleep at 08:30 catches up at
the next half-hour after it wakes. A failed run retries next hour, at most 3 attempts a day
(`logs/daily_attempts_YYYYMMDD`). To force a rerun today, delete those two files.

**08:30 PT (or first chance after): daily job** (`run_daily.sh` → `daily_run.py`)

```
collection   collector.py      schedule (last 14 days) → every FINAL game not stored yet
                               → box score + play-by-play + shift chart → data/raw (gzip)
                               → re-stage that season → data/staged (Parquet tables)
             get_todays_games  today's slate → data/slate/todays_games.csv
features     new_data          staged skater-games (this + last season) → data/intermediate
             inject_slate      adds one empty "tonight" row per rostered player
             encode_categorical, feat_eng_player, team_strength_wins/goals, misc_feats,
             features_v3       pre-game features → data/features/daily/{df_model,player_latest}.parquet
reporting    prediction_results_all/bets, grade_taken_bets   grade past predictions and bets
modeling     predict_today     model v9 on tonight's rows → outputs/predictions/preds_YYYYMMDD.csv
betting      suggest_bets      no lines yet in the morning → skipped (warning only)
reporting    export_dashboard_parquets, preprocess_data      → dashboard_data/latest/
```

**Hourly: pre-game job** (`run_pregame.sh` → `pregame_lines.py`). It does real work
once a day, when today's slate and predictions exist and it's within 2 hours of the first
puck drop:

```
get_lines         Odds API: standard SOG over/under for today's games, all US books
                  (Bovada included whenever it has posted) → data/lines/api_cache
                  writes logs/pregame_fetched_YYYYMMDD so the paid fetch never repeats
aggregate_lines   → data/lines/daily/betting_lines_YYYYMMDD.csv  (average over prices)
                    data/lines/daily/ou/…    (two-sided: fair probability, real under prices, Bovada)
                    data/lines/daily/books/… (every book's price)
suggest_bets      → outputs/suggested_bets/suggested_bets_full_YYYYMMDD.csv
export dashboard  → dashboard_data/latest/suggested_bets.parquet
```

On matinee days (first game around 9:30–10:00 PT) the first check after the morning job
is at 9:00, so lines come in about 30 minutes before puck drop.

At the end of both jobs, `sog/reporting/load_db.py` loads the results into the dashboard
database. It runs `app.loader_v2` (the v2 schema behind `/api/v2`) and `app.loader` (the v1
tables the current frontend uses) inside the `dashboard` container. The pre-game job only
loads on the run that actually fetched lines. A load failure is logged but doesn't fail the job.

---

## 3. Project layout

```
pipeline/
├── README.md                 this file
├── requirements.txt          Python packages (installed in ~/venv)
├── run_daily.sh              cron: daily job (08:30, catch-up hourly)
├── run_pregame.sh            cron: hourly pre-game line check
├── daily_run.py              daily job = collection + sog/daily_pipeline.py
├── pregame_lines.py          pre-game job (lines → suggestions → dashboard)
├── build_train_data.py       builds the full-history training table
├── bets_taken.csv            YOUR bet log (created on first run; not in git)
│
├── sog/                      all the code, as a Python package
│   ├── paths.py              every folder and shared file, defined once
│   ├── model_spec.py         target, allowed features, feature sets, model loading/prediction
│   ├── daily_pipeline.py     the ordered list of daily steps
│   ├── collection/           getting data in
│   │   ├── collector.py      schedule-driven game downloader (with backfill)
│   │   ├── raw_store.py      gzip store of raw NHL responses
│   │   ├── staging.py        raw → Parquet tables; load_skater_games()
│   │   ├── shift_toi.py      shift charts → EV / PP / PK / empty-net TOI
│   │   ├── backfill_shifts.py  one-off, gentle shift-chart backfill
│   │   ├── get_todays_games.py today's slate
│   │   ├── get_lines.py      Odds API fetch (credit-guarded)
│   │   ├── aggregate_lines.py  line aggregation (average / best / two-sided)
│   │   └── collect_data.py   runs the collection steps for the daily job
│   ├── features/             feature build, in run order
│   │   ├── new_data.py, inject_slate.py, encode_categorical.py, feat_eng_player.py,
│   │   ├── team_strength_wins.py, team_strength_goals.py, misc_feats.py
│   │   └── features_v3.py    usage / rate / opponent features (f3_*)
│   ├── modeling/predict_today.py   tonight's predictions (MODEL_VERSION lives here)
│   ├── betting/
│   │   ├── suggest_bets.py   rules, under pricing, output file
│   │   ├── ev_layer.py       de-vig, model/market blend, EV, break-even prices, Kelly
│   │   ├── line_matching.py  attach sportsbook names to NHL player ids
│   │   └── grade_taken_bets.py  grades bets_taken.csv
│   └── reporting/            grading summaries and dashboard export
│
├── data/                     (git-ignored)
│   ├── raw/nhl/<season>/<02|03>/<game>_<boxscore|play-by-play|shiftcharts>.json.gz
│   ├── staged/<table>/<season>.parquet   games, skater_game, goalie_game, shot_events, skater_toi
│   ├── intermediate/         step-to-step files of the feature build
│   ├── features/daily/       today's feature table and tonight's rows
│   ├── features/train/       full-history training table
│   ├── slate/todays_games.csv
│   └── lines/api_cache/      raw Odds API responses (+ raw/<timestamp>/ snapshots)
│       lines/daily/          aggregated lines (+ books/, ou/, unmatched/)
├── models/
│   ├── v8/, v9/              one folder per model version (metadata.json says how it was built)
│   └── betting_calibration.json   de-vig + blend weights used by ev_layer.py (tracked in git)
├── outputs/                  (git-ignored)
│   ├── predictions/          preds_YYYYMMDD.csv  (every day's predictions, kept forever)
│   ├── suggested_bets/       suggested_bets_full_YYYYMMDD.csv
│   └── evaluation/           grading summaries, taken_bets_eval.csv
├── dashboard_data/           exported for the backend (path fixed: services/infra/.env)
└── logs/                     daily.log, pregame.log, pregame_fetched_* markers
```

`training/`: `train_model.py`, `evaluate.py`, `retrain.py`, `backtest_betting.py`,
`fit_betting_calibration.py`, `model_registry.csv` (one row per trained model),
`eval_results/<run>/` (metrics of every evaluation run).

---

## 4. How it works, piece by piece

### 4.1 Collection

- **Games.** `collector.py` asks the NHL schedule (`api-web.nhle.com/v1/schedule/<date>`,
  one request per week) which regular-season (type 02) and playoff (03) games are final.
  It downloads the box score and play-by-play for every final game not already stored,
  plus the shift chart (`api.nhle.com/stats/rest/en/shiftcharts`).
  - **Idempotent:** stored games are skipped, so re-running is harmless.
  - **Backfill:** the daily run looks back 14 days, so a missed day fills itself in.
  - **Reliable:** retries with backoff and keeps 0.35 s between requests.
  - **Postponed games** are reported and picked up once they're final.
  - **Failures:** a final game that can't be downloaded stops the daily job, so it never
    predicts on stale data. A missing shift chart only warns and is retried the next day.
  - **No playoffs switch:** game type comes from the schedule.
- **Raw store** (`raw_store.py`): one gzip JSON file per game and endpoint, written
  atomically and only for final games. It's never edited; everything downstream can be
  rebuilt from it.
- **Staged tables** (`staging.py`, rebuilt per season whenever new games arrive):

  | Table | One row per | Main columns |
  |---|---|---|
  | `games` | game | teams, scores, shots, venue, start, last period type, `game_state` |
  | `skater_game` | skater-game | box score + attempts (missed/blocked), hits taken, PP/PK counts (both conventions, see below) |
  | `goalie_game` | goalie-game | starter, TOI, shots/saves by strength, goals against |
  | `shot_events` | shot attempt | shooter, goalie, x/y, shot type, situationCode, strength |
  | `skater_toi` | skater-game | total / EV / PP / PK / empty-net TOI from shift charts (≈96% of games) |

  `load_skater_games(seasons, pp_mode, extras)` is the one loader every script uses. It
  applies the Arizona→Utah team remap and adds `is_playoffs`; `extras=True` attaches
  strength TOI and attempts/SOG by strength.
- **Power-play conventions.** `pp_*` columns come in two versions:
  - `legacy`: the original hard-coded code list. It counts 6-on-5 empty-net attempts as PP.
  - `corrected`: decodes `situationCode` properly.

  The model uses `legacy` (`model_spec.PP_MODE`), because retraining on corrected counts
  wasn't better. The dashboard shows corrected counts.
- **Lines** (`get_lines.py`, called by the pre-game job): the standard
  `player_shots_on_goal` market (Over and Under prices) from every US book. This costs
  1 credit per game, about 250 of the 500 free monthly credits. It logs the remaining
  credits and refuses to fetch if today would leave fewer than 10. Error responses never
  overwrite good cached data.

### 4.2 Features

**One row = one skater in one game, using only what was known before puck drop.**
Rolling stats use `shift(1)`, so a game never sees its own result; context (opponent,
home/away, rest, records) describes that same game.

The morning job adds one "skeleton" row per rostered player for tonight's game. It then
runs exactly the same feature code as training, so tonight's rows come out in the same
shape as training rows.

- `feat_eng_player`, `team_strength_*`, `misc_feats`: the original families. Player SOG
  and attempt rolling/season averages, home/away splits, PP/PK attempts, team and
  opponent records, goals, shots, attempts, rest days, PIM.
- `features_v3` (`f3_*`, 32 features):
  - EWM of total, EV, PP and PK TOI, and PP share of team PP time;
  - TOI-weighted SOG and attempt rates (season, last 10, EV and PP);
  - **expected SOG (`f3_xsog`) = shot rate × expected TOI by strength**, now the top feature;
  - previous-season carry-over, games played, days since last game;
  - opponent SOG allowed to the player's position, opponent PK time, expected PP TOI, pace.
- The daily build loads this season and last season (for carry-over features). The
  training build loads every season since 2022-23. **Train/serve parity is tested:** both
  builds give identical values for every feature on the same games.

### 4.3 Model

- **Deployed: v9.** One LightGBM model predicts each skater's expected SOG, with a
  negative-binomial tail (dispersion α≈0.05, fitted out of sample) for the full
  distribution. P(2+), P(3+), P(4+) and P(5+) all come from that one distribution, so
  they're consistent and calibrated (average predicted probability equals the hit rate).
- **53 "lean" features** (`model_spec.LEAN_BASE` + all `f3_*`).
- `model_spec.py` defines the target, the allowed features, the feature sets
  (`v8` / `all` / `lean`) and how a model folder is loaded (`load_model`) and applied
  (`predict_bundle`). Training, evaluation, backtests and daily prediction all use it.
  It refuses to train on any feature that looks like a same-game stat.
- **Performance** (walk-forward, retrained monthly, Jan–Dec 2026): v9 beats the old v8
  approach in 35 of 40 month×threshold cells and roughly ties the de-vigged market. See
  `~/AUDIT.md` §6 for the tables.

### 4.4 Betting

Each (player, threshold) market goes through these steps in `suggest_bets.py`:

1. **Match the line to a player** (`line_matching.py`): normalized names, matched only
   within the line's own game, nickname fallback (Zack/Zachary), plus an override for
   same-name teammates (Elias Pettersson). Unmatched lines go to `data/lines/daily/unmatched/`.
2. **Fair market probability** (`p_fair`):
   - Where the two-sided market exists, it's de-vigged exactly: Over ÷ (Over + Under), per book.
   - Otherwise an empirical map from the book-average over price is used (`betting_calibration.json`).
3. **Blend** (`p_blend`): model and fair market combined, with weights fitted out of
   sample (about 50/50). Bets are judged on `p_blend`, because the raw model over-reaches
   when it disagrees with the market.
4. **Under price** (`odds_under_est`, with its source in `under_price_source`), best source first:
   1. Bovada's real price, if posted (`bovada`);
   2. (1 − fair) × 1.06, i.e. Bovada's measured ~6% hold (`est_from_fair`);
   3. 1.06 − the average over price (`est_from_over`).
5. **Rules:**
   - The default `UNDER_RULE = "current"` keeps the original under rule: model P(under)
     ≥ 0.53, estimated edge ≥ 6%, odds between −150 and +130.
   - `"ev"` switches to: blended EV ≥ 8%, one market per player-game.
   - Over categories are paused (`PAUSE_OVER_CATEGORIES`).
6. **Helpers on every row:**
   - `ev_over`, `ev_under_est`: expected value;
   - `min_odds_over`, `min_odds_under`: the break-even price for 8% EV;
   - `kelly_pct`: quarter Kelly, capped at 1% per bet and 2% per game;
   - `best_odds_over` / `best_book`, `best_under_odds` / `best_under_book`, `bovada_over_odds`, `bovada_under_odds`.

Existing columns and `bet_type` values are unchanged, so the database loader and API
keep working.

### 4.5 Reporting and dashboard

- `prediction_results_all` / `_bets` grade every logged prediction and suggestion against
  actual results (all staged seasons).
- `grade_taken_bets` grades your real bets.
- `export_dashboard_parquets` writes `dashboard_data/latest/` and a dated copy in
  `dashboard_data/history/`. Before the pre-game job has run, it publishes an empty
  suggestions table rather than yesterday's.
- `preprocess_data` exports player game logs (2025-26 onward) for the backend.

### 4.6 Training (`training/`)

| Script | What it does |
|---|---|
| `train_model.py` | Fits a model on all games up to `--cutoff`, saves `models/<version>/` with `metadata.json`, appends to `model_registry.csv` |
| `evaluate.py` | Walk-forward evaluation (season or monthly folds). On the same rows it scores the candidate, a naive Poisson baseline, what production actually served, and the market |
| `retrain.py` | Rebuild features → train the next version → shadow check on the last 28 days → print the deploy line. `--refit-betting` also refits the betting calibration |
| `backtest_betting.py` | Walk-forward backtest of the betting rules on logged lines and out-of-sample predictions |
| `fit_betting_calibration.py` | Fits `models/betting_calibration.json` (fair-market map + blend weights) |

---

## 5. Settings you might change

| Setting | Where | Current | What it does |
|---|---|---|---|
| `MODEL_VERSION` | `sog/modeling/predict_today.py` | `"v9"` | Which `models/<version>/` makes daily predictions |
| `CURRENT_SEASON` | `sog/features/new_data.py` | `20262027` | Season the daily build focuses on. **Change at each new season** |
| `UNDER_RULE` | `sog/betting/suggest_bets.py` | `"current"` | `"current"` = original under rule, `"ev"` = blended-EV rule |
| `PAUSE_OVER_CATEGORIES` | `sog/betting/suggest_bets.py` | `True` | Hide over-side suggestions (still logged in `rule_bet_type`) |
| `VIG` | `sog/betting/suggest_bets.py` | `0.06` | Hold assumed when estimating Bovada under prices |
| `MIN_EDGE` | `sog/betting/ev_layer.py` | `0.08` | EV needed for EV picks and for `min_odds_*` |
| `KELLY_FRACTION`, `KELLY_CAP_BET`, `KELLY_CAP_GAME` | `sog/betting/ev_layer.py` | `0.25`, `1%`, `2%` | Stake sizing |
| `LEAD_HOURS` | `pregame_lines.py` | `2.0` | How long before the first puck drop the lines are fetched |
| `MARKETS`, `CREDIT_RESERVE` | `sog/collection/get_lines.py` | standard O/U, `10` | Odds API market and credit safety margin |
| `USER_BOOK` | `sog/collection/aggregate_lines.py` | `"bovada"` | The book whose prices get their own columns |
| `DAILY_SHIFTS` | `sog/collection/collector.py` | `True` | Fetch shift charts for new games |
| `PP_MODE` | `sog/model_spec.py` | `"legacy"` | PP counting convention of model inputs; must match the model |

The Odds API key is read from the `ODDS_API_KEY` environment variable (set in `~/.bashrc`).

---

## 6. How to…

All commands are run from `/home/blumpkin/pipeline` (or `training/`) with the venv active:
`source ~/venv/bin/activate`.

#### Run the daily job by hand
```bash
python daily_run.py
```
This re-collects (only new games), rebuilds features and re-predicts today. It spends no
Odds API credits.

#### Run the pre-game job now
```bash
python pregame_lines.py --force     # ignores the time window AND the daily marker: fetches again (~1 credit per game)
```

#### Backfill missed games / re-stage
```bash
python -m sog.collection.collector --since 2026-10-01      # fetch any final games since that date
python -m sog.collection.staging --season 20262027         # rebuild one season's tables
python -m sog.collection.backfill_shifts                   # fetch missing shift charts (gentle; stops if throttled)
```

#### Retrain the model (monthly)
```bash
cd ~/training
python retrain.py --version v10 --refit-betting
# read the shadow check it prints; to deploy, set MODEL_VERSION = "v10" in
# pipeline/sog/modeling/predict_today.py
```

#### Evaluate an idea
```bash
python evaluate.py --model lgbm_nb --features lean --folds month --start 2026-01-10 --run my_test
# results: training/eval_results/my_test/metrics.csv (log loss, ECE, vs served & market)
```

#### Rebuild the training table
```bash
cd ~/pipeline && python build_train_data.py      # ~15 min; don't run during the 08:30 job
```

#### Start a new season
1. Set `CURRENT_SEASON` in `sog/features/new_data.py` (e.g. `20272028`).
2. Nothing else: the collector finds the new season's games, and the carry-over features
   use last season automatically. Retrain once a few weeks of games exist.

#### Playoffs
Nothing to do: playoff games are collected and flagged automatically.

#### Check Odds API credits
Look for "credits remaining" in `logs/pregame.log`.

#### Switch to the EV under rule, or re-enable overs
Set `UNDER_RULE = "ev"` or `PAUSE_OVER_CATEGORIES = False` in `sog/betting/suggest_bets.py`.
Before re-enabling overs, re-run `training/backtest_betting.py` and look for a positive
ROI whose confidence interval excludes zero **at your book**.

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `logs/daily.log` ends with `Data collection failed in: …` | NHL API problem. The job stops on purpose. Re-run `python daily_run.py` later; the 14-day look-back catches up automatically |
| No suggestions today | Check `logs/pregame.log`: no games, slate not for today yet, not inside the 2-hour window, credit guard, or the books haven't posted SOG lines |
| `Only N Odds API credits left` | Monthly free credits nearly used up; suggestions resume when credits reset |
| `Model … was trained with pp_mode=…` | `MODEL_VERSION` and `model_spec.PP_MODE` disagree; deploy a model trained with the current convention |
| Lines not matched to a player | See `data/lines/daily/unmatched/unmatched_<date>.csv`. Add a first-name alias or override in `sog/betting/line_matching.py` |
| A bet in `bets_taken.csv` shows as unmatched | Check `bet_date` (game day), `team` abbreviation and player name spelling |

---

## 8. What changed on 2026-12-09

The audit (`~/AUDIT.md`) found the model was trained to predict the *next* game while
serving the *current* one, used stale and uncalibrated models, and had no proven edge.
In one day, Phases 0–4 of its plan were completed.

- **Phase 0 (fixes):**
  - removed the Odds API key from logs and code (rotation of the key is still on you);
  - fixed the home team's record, which was being copied from the away team;
  - removed duplicate 2025-26 playoff data;
  - collection failures now stop the job; absolute paths; over-side bets paused.
- **Phase 1 (correctness):**
  - same-game target and one shared feature path for training and serving;
  - walk-forward evaluation harness; the leaky backtest replaced;
  - model v8; `model_version` logged on every prediction.
- **Phase 2 (data):**
  - gzip raw store, staged Parquet tables (games, skaters, goalies, shot events, TOI);
  - schedule-driven collector with backfill; corrected PP parsing;
  - lines matched to players by ID;
  - shift-chart backfill (5,857 games) for EV/PP/PK TOI.
- **Phase 3 (model):**
  - 32 new usage / rate / opponent features;
  - **v9**: a negative-binomial count model on 53 features, better than v8 out of sample
    and roughly tied with the de-vigged market;
  - model registry and retraining script.
- **Phase 4 (betting):**
  - walk-forward betting backtest;
  - de-vig + model/market blend, EV, break-even prices, Kelly stakes;
  - real-bet grading;
  - the standard two-sided O/U market, Bovada-aware under pricing, and a pre-game line job
    2 hours before the first puck drop.
- **Cleanup:**
  - code moved into the `sog/` package, with every path defined in `sog/paths.py`;
  - `data/`, `models/` and `outputs/` folders;
  - legacy code, data and old models moved to `~/archive`.
- **Phase 5 (backend):**
  - additive schema v2: predictions, suggestions, lines, bets taken, goalie game logs, model versions;
  - automatic DB loading after both jobs;
  - `/api/v2` (documented in `services/infra/dashboard/API_V2.md`);
  - production hardening: Pacific time, no hot reload, debug container removed.
  - Goalie identity (full name, headshot) added to the staged `goalie_game` table.
- **Not done yet:**
  - the new frontend (planned next);
  - closing-line tracking, which needs a second, paid odds call.

---

## Archive

`~/archive/` (outside the repos) holds everything retired; see `~/archive/README.md`.
Nothing there is used by the pipeline.
