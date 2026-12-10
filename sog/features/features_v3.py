"""Phase 3 features: usage (EV/PP TOI), TOI-weighted shot rates, opponent
suppression by position, special-teams exposure, rest and carry-over.

Every feature uses only games BEFORE the row's game (shift(1) within the
player's or team's history), so tonight's skeleton rows get values from last
night backwards, exactly like training rows. Called by misc_feats.py on the
full frame (daily and training builds run the same code).

Inputs that are same-game stats (sg_* columns from staging.EXTRA_COLUMNS) are
listed in model_spec.SAME_GAME_COLS and never used directly as features.
All new features are prefixed "f3_".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HL_PLAYER = 5      # EWM half-life in games for player usage / volume
HL_TEAM = 10       # EWM half-life in games for team / opponent rates
ROLL = 10          # rolling window (games) for TOI-weighted rates


def _prior_ewm(s: pd.Series, hl: float) -> pd.Series:
    return s.shift(1).ewm(halflife=hl, min_periods=1, ignore_na=True).mean()


def _prior_roll_sum(s: pd.Series, w: int) -> pd.Series:
    return s.shift(1).rolling(w, min_periods=1).sum()


def _prior_cumsum(s: pd.Series) -> pd.Series:
    return s.shift(1).cumsum()


def _rate60(num: pd.Series, den: pd.Series, min_den: float = 600.0) -> pd.Series:
    """per-60 rate; NaN until at least min_den seconds of exposure."""
    num, den = num.astype("float64"), den.astype("float64")
    return np.where(den >= min_den, num / den.where(den > 0) * 3600.0, np.nan)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["player_id", "game_date", "game_id"]).copy()
    skel = df["is_skeleton"].fillna(False).astype(bool) if "is_skeleton" in df else pd.Series(False, index=df.index)
    played = ~skel

    # same-game helpers (NaN on tonight's skeleton rows)
    df["sg_toi_s"] = pd.to_numeric(df["toi_seconds"], errors="coerce").astype("float64").where(played)
    for c in ["sg_toi_ev_s", "sg_toi_pp_s", "sg_toi_pk_s", "sg_toi_en_s"]:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64").where(played)
    for c in ["sg_ev_att", "sg_ev_sog", "sg_pp_att", "sg_pp_sog"]:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64").where(played)
    sog = df["shots_on_goal"].where(played).astype(float)
    att = df["shot_attempts_total"].where(played).astype(float)

    # team PP time per game (sum of skater PP seconds / 5) and each player's share
    tg = df[played].groupby(["game_id", "team_id"])["sg_toi_pp_s"].sum(min_count=1) / 5.0
    df["sg_team_pp_time_s"] = pd.Series(list(zip(df["game_id"], df["team_id"])), index=df.index).map(tg)
    df["sg_pp_share"] = df["sg_toi_pp_s"] / df["sg_team_pp_time_s"].where(df["sg_team_pp_time_s"] > 0)

    # helper columns must exist before the groupby objects are created
    df["_sog"], df["_att"] = sog, att
    for st in ("ev", "pp"):
        has = df[f"sg_toi_{st}_s"].notna()
        for v in ("att", "sog"):
            df[f"_{st}_{v}"] = df[f"sg_{st}_{v}"].where(has)
        df[f"_{st}_toi"] = df[f"sg_toi_{st}_s"]

    gs = df.groupby(["player_id", "season"], sort=False)
    gp = df.groupby("player_id", sort=False)

    # --- availability / rest
    df["f3_gp_season"] = gs.cumcount()
    prev_date = gp["game_date"].shift(1)
    prev_season = gp["season"].shift(1)
    # Only look back to the previous season: the daily build loads two seasons, so
    # anything older would exist in training but not when serving.
    days = (df["game_date"] - prev_date).dt.days
    df["f3_days_since_last_game"] = days.where(df["season"] - prev_season <= 1)

    # --- usage (EWM over this season's games)
    df["f3_toi_ewm"] = gs["sg_toi_s"].transform(lambda s: _prior_ewm(s, HL_PLAYER))
    df["f3_toi_last"] = gs["sg_toi_s"].shift(1)
    df["f3_toi_ev_ewm"] = gs["sg_toi_ev_s"].transform(lambda s: _prior_ewm(s, HL_PLAYER))
    df["f3_toi_pp_ewm"] = gs["sg_toi_pp_s"].transform(lambda s: _prior_ewm(s, HL_PLAYER))
    df["f3_toi_pk_ewm"] = gs["sg_toi_pk_s"].transform(lambda s: _prior_ewm(s, HL_PLAYER))
    df["f3_pp_share_ewm"] = gs["sg_pp_share"].transform(lambda s: _prior_ewm(s, HL_PLAYER))
    df["f3_toi_pp_last"] = gs["sg_toi_pp_s"].shift(1)

    # --- volume (EWM per game)
    df["f3_sog_ewm"] = gs["_sog"].transform(lambda s: _prior_ewm(s, HL_PLAYER))
    df["f3_att_ewm"] = gs["_att"].transform(lambda s: _prior_ewm(s, HL_PLAYER))

    # --- TOI-weighted rates: season-to-date and last ROLL games
    for name, num in [("sog", "_sog"), ("att", "_att")]:
        n_s = gs[num].transform(_prior_cumsum)
        d_s = gs["sg_toi_s"].transform(lambda s: _prior_cumsum(s.fillna(0)))
        df[f"f3_{name}60_season"] = _rate60(n_s, d_s)
        n_r = gs[num].transform(lambda s: _prior_roll_sum(s, ROLL))
        d_r = gs["sg_toi_s"].transform(lambda s: _prior_roll_sum(s.fillna(0), ROLL))
        df[f"f3_{name}60_last{ROLL}"] = _rate60(n_r, d_r)
    # by strength (only games with shift charts contribute exposure)
    for st in ("ev", "pp"):
        den = gs[f"_{st}_toi"].transform(lambda s: _prior_cumsum(s.fillna(0)))
        min_den = 600.0 if st == "ev" else 120.0
        for v in ("att", "sog"):
            num = gs[f"_{st}_{v}"].transform(lambda s: _prior_cumsum(s.fillna(0)))
            df[f"f3_{st}_{v}60_season"] = _rate60(num, den, min_den)

    # structural expectation: rate x expected time, by strength
    df["f3_xsog"] = (df["f3_ev_sog60_season"] * df["f3_toi_ev_ewm"]
                     + df["f3_pp_sog60_season"].fillna(0) * df["f3_toi_pp_ewm"].fillna(0)) / 3600.0
    df["f3_xatt"] = (df["f3_ev_att60_season"] * df["f3_toi_ev_ewm"]
                     + df["f3_pp_att60_season"].fillna(0) * df["f3_toi_pp_ewm"].fillna(0)) / 3600.0

    # --- previous season carry-over (helps the first weeks of a season)
    ps = (df[played].groupby(["player_id", "season"])
          .agg(_ps_sog=("_sog", "mean"), _ps_att=("_att", "sum"), _ps_toi=("sg_toi_s", "sum"),
               _ps_pptoi=("sg_toi_pp_s", "mean"), _ps_gp=("_sog", "size"))
          .reset_index())
    ps["season"] = ps["season"] + 1
    df = df.merge(ps, on=["player_id", "season"], how="left")
    df["f3_prev_sog_pg"] = df["_ps_sog"]
    df["f3_prev_att60"] = _rate60(df["_ps_att"], df["_ps_toi"])
    df["f3_prev_pptoi_pg"] = df["_ps_pptoi"]
    df["f3_prev_gp"] = df["_ps_gp"]

    # --- team / opponent, from one row per team-game (incl. tonight's game)
    df["_is_d"] = (df["position"] == "D").astype(int)
    pg = df[played]
    tgame = (df.groupby(["season", "game_id", "team_id"], as_index=False)
             .agg(game_date=("game_date", "first"), opponent_id=("opponent_id", "first")))
    stats = (pg.assign(_sog_f=pg["_sog"].where(pg["_is_d"] == 0, 0), _sog_d=pg["_sog"].where(pg["_is_d"] == 1, 0))
             .groupby(["game_id", "team_id"], as_index=False)
             .agg(_t_sog_f=("_sog_f", "sum"), _t_sog_d=("_sog_d", "sum"), _t_att=("_att", "sum"),
                  _t_pp_time=("sg_team_pp_time_s", "first")))
    tgame = tgame.merge(stats, on=["game_id", "team_id"], how="left")
    # what each team ALLOWED = the opponent's offence in that game
    allowed = tgame[["game_id", "team_id", "_t_sog_f", "_t_sog_d", "_t_att", "_t_pp_time"]].rename(columns={
        "team_id": "opponent_id", "_t_sog_f": "_a_sog_f", "_t_sog_d": "_a_sog_d", "_t_att": "_a_att",
        "_t_pp_time": "_a_pk_time"})
    tgame = tgame.merge(allowed, on=["game_id", "opponent_id"], how="left")
    tgame = tgame.sort_values(["team_id", "season", "game_date", "game_id"])
    gt = tgame.groupby(["team_id", "season"], sort=False)
    for c, out in [("_a_sog_f", "allow_sog_f"), ("_a_sog_d", "allow_sog_d"), ("_a_att", "allow_att"),
                   ("_a_pk_time", "pk_time"), ("_t_pp_time", "pp_time"), ("_t_att", "att")]:
        tgame[f"t_{out}"] = gt[c].transform(lambda s: _prior_ewm(s, HL_TEAM))
    tcols = ["t_allow_sog_f", "t_allow_sog_d", "t_allow_att", "t_pk_time", "t_pp_time", "t_att"]
    own = tgame[["game_id", "team_id"] + tcols].rename(columns={c: f"own_{c}" for c in tcols})
    opp = tgame[["game_id", "team_id"] + tcols].rename(columns={"team_id": "opponent_id", **{c: f"opp_{c}" for c in tcols}})
    df = df.merge(own, on=["game_id", "team_id"], how="left").merge(opp, on=["game_id", "opponent_id"], how="left")

    df["f3_opp_allow_sog_pos"] = np.where(df["_is_d"] == 1, df["opp_t_allow_sog_d"], df["opp_t_allow_sog_f"])
    df["f3_opp_allow_att"] = df["opp_t_allow_att"]
    df["f3_opp_pk_time"] = df["opp_t_pk_time"]          # how long the opponent is usually shorthanded
    df["f3_team_pp_time"] = df["own_t_pp_time"]
    df["f3_exp_pp_time"] = df[["f3_opp_pk_time", "f3_team_pp_time"]].mean(axis=1)
    df["f3_exp_pp_toi"] = df["f3_exp_pp_time"] * df["f3_pp_share_ewm"]
    df["f3_pace"] = df["own_t_att"] + df["opp_t_allow_att"]

    drop = [c for c in df.columns if c.startswith("_") or c.startswith("own_t_") or c.startswith("opp_t_")]
    return df.drop(columns=drop)


F3_COLUMNS = [
    "f3_gp_season", "f3_days_since_last_game", "f3_toi_ewm", "f3_toi_last", "f3_toi_ev_ewm",
    "f3_toi_pp_ewm", "f3_toi_pk_ewm", "f3_pp_share_ewm", "f3_toi_pp_last", "f3_sog_ewm", "f3_att_ewm",
    "f3_sog60_season", "f3_sog60_last10", "f3_att60_season", "f3_att60_last10",
    "f3_ev_att60_season", "f3_ev_sog60_season", "f3_pp_att60_season", "f3_pp_sog60_season",
    "f3_xsog", "f3_xatt", "f3_prev_sog_pg", "f3_prev_att60", "f3_prev_pptoi_pg", "f3_prev_gp",
    "f3_opp_allow_sog_pos", "f3_opp_allow_att", "f3_opp_pk_time", "f3_team_pp_time",
    "f3_exp_pp_time", "f3_exp_pp_toi", "f3_pace",
]
