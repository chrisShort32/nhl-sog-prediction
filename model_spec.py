"""Single source of truth for what the SOG model learns from and predicts.

Used by training (training/train_model.py), evaluation (training/evaluate.py),
backtesting and daily serving (predict_today.py), so all of them see the same
target and the same features.

Row definition: one row = one player in one game G. Its features describe what
was known BEFORE puck drop of G (rolling stats use .shift(1); context columns
such as opponent, is_home and rest describe G itself). The target is that same
row's shots_on_goal. Tonight's skeleton rows (inject_slate.py) have exactly
this shape, so training and serving rows are built the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THRESHOLDS = [2, 3, 4, 5]

# Power-play counting convention for pp_*/pk_* inputs (data_collection/staging.py).
# Must match what the deployed model was trained on: v8 was trained on "legacy".
# Switch to "corrected" only together with a model retrained on corrected data.
PP_MODE = "legacy"
TARGET_COL = "shots_on_goal"

# Identifiers, names, text and timestamps: never features.
ID_COLS = {
    "game_id", "player_id", "player_name", "sweater_number", "team_id", "team",
    "opponent_id", "opponent", "game_date", "start_time_UTC", "venue",
    "venue_location", "position", "team_logo", "opponent_logo", "headshot_url",
    "game_date_opp", "is_skeleton", "toi",
}

# Stats of game G itself. They are only known AFTER the game, so they are
# zero/NaN on tonight's skeleton rows and must never be features.
SAME_GAME_COLS = {
    # player box score / play-by-play
    "shots_on_goal", "blocked_shots", "goals", "assists", "points", "plus_minus",
    "power_play_goals", "hits", "pim", "toi_seconds", "shifts", "giveaways",
    "takeaways", "hits_taken", "shot_attempts_total", "shot_attempts_blocked",
    "shot_attempts_missed", "pp_shots", "pp_shots_blocked", "pp_shots_missed",
    "pp_attempts_total", "pk_shots", "pk_shots_blocked", "pk_shots_missed",
    "pk_attempts_total", "on_pp", "on_pk",
    # per-game rates derived from the above (misc_feats.py)
    "shots_per_toi60", "att_per_toi60", "shots_per_shift", "att_per_shift",
    # team / opponent outcomes of game G
    "team_shots", "team_goals", "team_shots_against", "team_goals_against",
    "team_win", "team_loss", "team_otl", "opponent_win", "opponent_loss",
    "opponent_otl", "game_outcome", "team_win_game", "team_goal_diff",
    "opp_goals_for", "opp_goals_against", "opp_goal_diff",
    "team_pim_game", "opp_pim_game",
    # strength TOI and attempts/SOG by strength (staging.EXTRA_COLUMNS)
    "sg_toi_ev_s", "sg_toi_pp_s", "sg_toi_pk_s", "sg_toi_en_s",
    "sg_ev_att", "sg_ev_sog", "sg_pp_att", "sg_pp_sog",
    # per-game intermediates built in features_v3.py
    "sg_team_pp_time_s", "sg_pp_share", "sg_toi_s",
}

# Columns that are pre-game but should not be features:
# season - extrapolates to an unseen value every new season;
# day_of_season_normalized - divides by the last date in the file, so it
#   leaks season length in training and is always 1.0 when serving.
EXCLUDED_COLS = {"season", "day_of_season_normalized"}

NON_FEATURE_COLS = ID_COLS | SAME_GAME_COLS | EXCLUDED_COLS


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All numeric/bool columns that are allowed as features, in frame order."""
    cols = []
    for c in df.columns:
        if c in NON_FEATURE_COLS:
            continue
        if pd.api.types.is_bool_dtype(df[c]) or pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def make_X(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Feature matrix. Missing values stay NaN (LightGBM handles them) in both
    training and serving, instead of fillna(0) in one place and NaN in the other."""
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Feature columns missing from frame: {missing[:10]}")
    X = df[feature_cols].copy()
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype("float32")
    return X.astype("float32")


def check_no_same_game_leak(df: pd.DataFrame, feature_cols: list[str], max_corr: float = 0.8) -> None:
    """Fail loudly if any feature is nearly a copy of the same-game target.

    Pre-game features (season averages etc.) correlate with SOG around 0.5;
    same-game stats such as shots_per_toi60 correlate around 0.9.
    """
    y = df[TARGET_COL].astype(float)
    bad = {}
    for c in feature_cols:
        x = pd.to_numeric(df[c], errors="coerce").astype(float)
        ok = x.notna() & y.notna()
        if ok.sum() < 100 or x[ok].std() == 0:
            continue
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        if abs(r) > max_corr:
            bad[c] = round(float(r), 3)
    if bad:
        raise ValueError(f"Features look like same-game stats (|corr| with target > {max_corr}): {bad}")


def monotone_probs(probs: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Enforce P(2+) >= P(3+) >= P(4+) >= P(5+) for independent classifiers."""
    out, running = {}, None
    for k in sorted(probs):
        p = np.asarray(probs[k], dtype=float)
        running = p if running is None else np.minimum(running, p)
        out[k] = running
    return out
