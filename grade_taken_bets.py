"""Grade the bets you actually placed, at the prices you actually got.

Fill in pipeline/bets_taken.csv (one row per bet; created with a header on first run):
  bet_date      YYYY-MM-DD (the day of the game)
  player_name   as shown in the suggestions (accents/case don't matter)
  team          team abbreviation, e.g. DET (needed to tell same-name players apart)
  side          over | under
  threshold     2, 3, 4 or 5   (3 = "3+ shots" / over 2.5; under 3 = 2 or fewer)
  odds          American odds you got, e.g. -125
  stake         units staked (default 1)
  book          optional, e.g. draftkings

Writes eval_outputs/taken_bets_eval.csv (every bet with result) and prints ROI overall,
by side, threshold and book, plus how your real prices compared with the estimate
in the suggestion file (the under estimate assumes 6% total vig).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data_collection.staging import load_skater_games  # noqa: E402
from line_matching import norm  # noqa: E402

TAKEN = ROOT / "bets_taken.csv"
COLUMNS = ["bet_date", "player_name", "team", "side", "threshold", "odds", "stake", "book"]


def dec(o):
    o = np.asarray(o, float)
    return np.where(o < 0, 1 + 100 / np.abs(o), 1 + o / 100)


def imp(o):
    o = np.asarray(o, float)
    return np.where(o < 0, -o / (-o + 100), 100 / (o + 100))


def main() -> None:
    if not TAKEN.exists():
        pd.DataFrame(columns=COLUMNS).to_csv(TAKEN, index=False)
        print(f"Created {TAKEN} - add one row per bet you place.")
        return
    t = pd.read_csv(TAKEN)
    if t.empty:
        print("No taken bets logged yet.")
        return
    t["stake"] = t.get("stake", 1).fillna(1)
    t["side"] = t["side"].str.lower().str.strip()
    t["n"] = t["player_name"].map(norm)
    t["date_key"] = pd.to_datetime(t["bet_date"]).dt.strftime("%Y-%m-%d")

    act = load_skater_games()
    act["n"] = act["player_name"].map(norm)
    act["date_key"] = act["game_date"].astype(str)
    m = t.merge(act[["date_key", "n", "team", "game_id", "player_id", "shots_on_goal"]],
                on=["date_key", "n", "team"], how="left")
    pending = m["shots_on_goal"].isna()
    over_hit = m["shots_on_goal"] >= m["threshold"]
    m["won"] = np.where(m["side"] == "under", ~over_hit, over_hit)
    m["profit"] = np.where(pending, np.nan, np.where(m["won"], (dec(m["odds"]) - 1) * m["stake"], -m["stake"]))

    # compare the price you got with the estimate in that day's suggestion file
    est = []
    for d, g in m.groupby("date_key"):
        f = ROOT / "suggested_bets" / f"suggested_bets_full_{d.replace('-', '')}.csv"
        if f.exists():
            s = pd.read_csv(f)
            cols = [c for c in ["game_id", "player_id", "threshold", "odds_over", "odds_under_est", "min_odds_under",
                                "min_odds_over", "bet_type"] if c in s.columns]
            est.append(g.merge(s[cols], on=["game_id", "player_id", "threshold"], how="left"))
        else:
            est.append(g)
    m = pd.concat(est, ignore_index=True)
    if "odds_under_est" in m:
        m["est_odds"] = np.where(m["side"] == "under", m["odds_under_est"], m.get("odds_over"))
        m["price_vs_est_pp"] = (imp(m["est_odds"]) - imp(m["odds"])) * 100  # + = you got a better price

    (ROOT / "eval_outputs").mkdir(exist_ok=True)
    m.drop(columns=["n"]).to_csv(ROOT / "eval_outputs" / "taken_bets_eval.csv", index=False)

    g = m[~m["profit"].isna()]
    unmatched = m["game_id"].isna().sum()
    print(f"{len(t)} bets logged, {len(g)} settled, {int(pending.sum())} pending/unmatched "
          f"({unmatched} not matched to a game: check name/team/date)")
    if g.empty:
        return
    print(f"ROI {g['profit'].sum() / g['stake'].sum():+.1%} on {g['stake'].sum():.0f} units "
          f"(profit {g['profit'].sum():+.2f}), hit rate {g['won'].mean():.1%}")
    for col in ["side", "threshold", "book"]:
        if col in g and g[col].notna().any():
            r = g.groupby(col).apply(lambda x: pd.Series({"bets": len(x), "hit": x["won"].mean(),
                                                          "roi": x["profit"].sum() / x["stake"].sum()}))
            print(f"\nby {col}:\n{r.round(3).to_string()}")
    if "price_vs_est_pp" in g and g["price_vs_est_pp"].notna().any():
        print(f"\nyour price vs the suggestion's estimate: {g['price_vs_est_pp'].mean():+.1f} percentage points of "
              f"implied probability on average (positive = better than estimated)")


if __name__ == "__main__":
    main()
