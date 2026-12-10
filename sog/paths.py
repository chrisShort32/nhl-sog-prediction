"""Every directory and shared file the pipeline uses, in one place.

Change a location here and every script follows. Paths are absolute (resolved
from this file), so scripts work no matter which directory they're started from.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # .../pipeline

# ---- data (inputs and intermediate tables; git-ignored)
DATA = ROOT / "data"
RAW = DATA / "raw" / "nhl"                  # immutable gzip API responses (collection/raw_store.py)
STAGED = DATA / "staged"                    # Parquet tables per season (collection/staging.py)
INTERMEDIATE = DATA / "intermediate"        # step-to-step parquet files of the feature build
FEATURES_DAILY = DATA / "features" / "daily"  # daily feature table + tonight's rows (player_latest)
FEATURES_TRAIN = DATA / "features" / "train"  # full-history training table (build_train_data.py)
SLATE_FILE = DATA / "slate" / "todays_games.csv"   # today's schedule (collection/get_todays_games.py)
LINES_CACHE = DATA / "lines" / "api_cache"  # raw Odds API responses (collection/get_lines.py)
LINES = DATA / "lines" / "daily"            # aggregated lines: betting_lines_YYYYMMDD.csv, books/, ou/, unmatched/

# ---- models
MODELS = ROOT / "models"                    # one folder per version: models/v9/...
CALIBRATION = MODELS / "betting_calibration.json"   # de-vig + blend weights (betting/ev_layer.py)


def model_dir(version: str) -> Path:
    return MODELS / version


# ---- outputs
OUTPUTS = ROOT / "outputs"
PREDICTIONS = OUTPUTS / "predictions"       # preds_YYYYMMDD.csv
SUGGESTED_BETS = OUTPUTS / "suggested_bets" # suggested_bets_full_YYYYMMDD.csv
EVALUATION = OUTPUTS / "evaluation"         # graded predictions / bets summaries

# ---- fixed locations used outside this repo (backend mount, cron) - don't move
DASHBOARD = ROOT / "dashboard_data"         # read by services/infra (DASHBOARD_DATA_PATH)
DASHBOARD_LATEST = DASHBOARD / "latest"
LOGS = ROOT / "logs"                        # cron output (daily.log, pregame.log), pre-game markers

# ---- user-maintained
BETS_TAKEN = ROOT / "bets_taken.csv"        # bets actually placed (betting/grade_taken_bets.py)
