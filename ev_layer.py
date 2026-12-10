"""Expected-value layer for suggest_bets.py (AUDIT.md 2e / Phase 4).

For every (player, threshold) market:
  p_fair    de-vigged market probability of the over (empirical map from the
            book-average implied probability; betting_calibration.json)
  p_blend   model and market combined with weights fitted out of sample
            (training/fit_betting_calibration.py). Bets are judged on this, not
            on the raw model probability: the backtest showed the model alone
            over-reaches when it disagrees with the market.
  ev_over / ev_under_est   p_blend x decimal odds - 1 (under at the estimated price)
  min_odds_over / min_odds_under   the worst American odds that still give
            MIN_EDGE expected value: "take it at this price or better"
  kelly_pct quarter-Kelly stake as % of bankroll, capped per bet and per game
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CAL_PATH = Path(__file__).resolve().parent / "betting_calibration.json"
MIN_EDGE = 0.08          # minimum expected value (8%) for an EV pick and for the break-even price
KELLY_FRACTION = 0.25
KELLY_CAP_BET = 0.01     # max 1% of bankroll per bet
KELLY_CAP_GAME = 0.02    # max 2% of bankroll across all bets in one game


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def american_to_dec(o):
    o = np.asarray(o, float)
    return np.where(o < 0, 1 + 100 / np.abs(o), 1 + o / 100)


def dec_to_american(d):
    d = np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d >= 2, (d - 1) * 100, -100 / (d - 1))


def load_calibration(path: Path = CAL_PATH) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def add_ev_columns(ml: pd.DataFrame, cal: dict, min_edge: float = MIN_EDGE) -> pd.DataFrame:
    """ml: one row per (player, threshold) with p_over, imp_over, odds_over, odds_under_est."""
    ml = ml.copy()
    ml["p_fair"], ml["p_blend"] = np.nan, np.nan
    for k, c in cal["thresholds"].items():
        i = (ml["threshold"] == int(k)) & ml["imp_over"].notna() & ml["p_over"].notna()
        if not i.any():
            continue
        pf = _sig(c["fair"]["intercept"] + c["fair"]["slope"] * _logit(ml.loc[i, "imp_over"]))
        b = c["blend"]
        ml.loc[i, "p_fair"] = pf
        ml.loc[i, "p_blend"] = _sig(b["intercept"] + b["w_market"] * _logit(pf) + b["w_model"] * _logit(ml.loc[i, "p_over"]))
    # Where the standard two-sided market is available, its exact de-vig replaces the
    # empirical map; the blend weights are reused (fitted on alternate-market history,
    # refit once enough two-sided history exists).
    ml["fair_source"] = np.where(ml["p_fair"].notna(), "alt_map", None)
    if "fair_over_ou" in ml:
        for k, c in cal["thresholds"].items():
            i = (ml["threshold"] == int(k)) & ml["fair_over_ou"].notna() & ml["p_over"].notna()
            if not i.any():
                continue
            b = c["blend"]
            pf = ml.loc[i, "fair_over_ou"].astype(float)
            ml.loc[i, "p_fair"] = pf
            ml.loc[i, "p_blend"] = _sig(b["intercept"] + b["w_market"] * _logit(pf) + b["w_model"] * _logit(ml.loc[i, "p_over"]))
            ml.loc[i, "fair_source"] = "two_sided"
    p_u = 1 - ml["p_blend"]
    ml["p_under_blend"] = p_u
    ml["ev_over"] = ml["p_blend"] * american_to_dec(ml["odds_over"]) - 1
    ml["ev_under_est"] = p_u * american_to_dec(ml["odds_under_est"]) - 1
    ml["min_odds_over"] = np.round(dec_to_american((1 + min_edge) / ml["p_blend"]))
    ml["min_odds_under"] = np.round(dec_to_american((1 + min_edge) / p_u))
    return ml


def kelly_pct(p, odds, fraction: float = KELLY_FRACTION, cap: float = KELLY_CAP_BET) -> np.ndarray:
    d = american_to_dec(odds)
    f = (np.asarray(p, float) * d - 1) / (d - 1)
    return np.clip(fraction * f, 0, cap) * 100.0


def cap_per_game(df: pd.DataFrame, col: str = "kelly_pct", cap_pct: float = KELLY_CAP_GAME * 100) -> pd.Series:
    """Scale stakes down within a game so their sum never exceeds cap_pct (correlated outcomes)."""
    tot = df.groupby("game_id")[col].transform("sum")
    scale = np.where(tot > cap_pct, cap_pct / tot.replace(0, np.nan), 1.0)
    return df[col] * scale
