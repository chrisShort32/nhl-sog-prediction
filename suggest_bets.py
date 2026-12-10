# This script is dedicated to comparing predictions to betting lines and deciding which bets to take

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from line_matching import match_lines  # noqa: E402
import ev_layer  # noqa: E402

# Which rule picks unders:
#   "current": the original rule (model p_under >= 0.53, estimated edge >= 6%, odds range)
#   "ev"     : blended probability, expected value >= ev_layer.MIN_EDGE at the estimated
#              price, one market per player-game. More robust if real under prices are
#              worse than the 6%-vig estimate (AUDIT.md Phase 4), fewer bets.
UNDER_RULE = "current"

def main() -> None:
    ROOT = Path(__file__).resolve().parent
    
    PRED_DIR = Path(ROOT /"predictions")
    LINES_DIR = Path(ROOT /"betting_lines")
    OUT = Path(ROOT /"suggested_bets")
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Starting suggest bets process at {ts}...")
    
    today_str = datetime.now().strftime("%Y%m%d")
    pred_file = PRED_DIR/(f"preds_{today_str}.csv")
    try:
        predictions = pd.read_csv(pred_file)
    except:
        print(f"[{ts}] No games on today's slate. Nothing to suggest.")
        return
    
    line_file = LINES_DIR/f"betting_lines_{today_str}.csv"
    if not line_file.exists():
        # Lines fetch failed or returned nothing today. Predictions are still
        # saved; skip suggestions instead of aborting the rest of the pipeline.
        print(f"[{ts}] WARNING: no betting lines file {line_file.name}; skipping bet suggestions.")
        return
    betting_lines = pd.read_csv(line_file)

    # Attach each line to a player id within its own game (line_matching.py),
    # instead of joining on the display name.
    matched, unmatched = match_lines(predictions, betting_lines)
    if len(unmatched):
        um_dir = LINES_DIR / "unmatched"
        um_dir.mkdir(parents=True, exist_ok=True)
        unmatched.to_csv(um_dir / f"unmatched_{today_str}.csv", index=False)
        print(f"[{ts}] {len(unmatched)} of {len(betting_lines)} lines not matched to a player "
              f"(see betting_lines/unmatched/unmatched_{today_str}.csv)")
    odds_cols = [c for c in ["odds_2p", "odds_3p", "odds_4p", "odds_5p"] if c in betting_lines.columns]
    merged = predictions.merge(
        matched[["game_id", "player_id"] + odds_cols],
        on=["game_id", "player_id"],
        how="inner"
    )


    # Compute implied probability from odds

    VIG = 0.06

    def american_to_prob(odds):
        if pd.isna(odds):
            return np.nan
        odds = float(odds)
        if odds < 0:
            return abs(odds) / (abs(odds) + 100.0)
        return 100.0 / (odds + 100.0)
    
    def american_to_dec(odds):
        if pd.isna(odds):
            return np.nan
        odds = float(odds)
        if odds < 0:
            return 1 - (100.0/odds)
        return 1 + (odds/100.0)

    def prob_to_american(p):
        if pd.isna(p):
            return np.nan
        p = float(p)
        p = min(max(p, 1e-6), 1 - 1e-6)
        if p >= 0.5:
            return -100.0 * p / (1.0 - p)
        return 100.0 * (1.0 - p) / p

    def estimate_under_odds(over_odds, vig=VIG):
        """Estimate under odds from over odds using a vig assumption."""
        p_over_imp = american_to_prob(over_odds)
        if pd.isna(p_over_imp):
            return np.nan
        p_under_imp = (1.0 + vig) - p_over_imp
        p_under_imp = min(max(p_under_imp, 1e-6), 1 - 1e-6)
        return prob_to_american(p_under_imp)


    for col in ["odds_2p","odds_3p","odds_4p", "odds_5p"]:
        if col in merged.columns:
            merged[f"imp_{col[-2:]}"] = merged[col].apply(american_to_prob)


    # Compute edge from model predictions
    merged["edge_2p"] = merged["p_ge2"] - merged["imp_2p"]
    merged["edge_3p"] = merged["p_ge3"] - merged["imp_3p"]
    merged["edge_4p"] = merged["p_ge4"] - merged["imp_4p"]
    merged["edge_5p"] = merged["p_ge5"] - merged["imp_5p"]

    RULES = {
        # --- global ---
        "vig": 0.06,

        # value = strong +EV on OVER
        "value_edge_min": 0.06,
        "value_p_min": 0.50,
        "value_odds_max": 160,
        "value_odds_min": -110,

        # singles
        "single_p_min": 0.53,
        "single_odds_min": -150,
        "single_odds_max": -110,
        "single_edge_min": 0.06,

        # parlay fodder = very high p, price not too insane
        "parlay_p_min": 0.65,          
        "parlay_odds_min": -200,
        "parlay_odds_max": 100,

        # under
        "under_edge_min": 0.06,          
        "under_p_under_min": 0.53,
        "under_odds_min": -150,
        "under_odds_max": 130,

        # avoid = no action (used when lines are bad / model is unsure)
        "avoid_over_edge_max": -0.12,     # over is meaningfully overpriced
        "avoid_mid_p_low": 0.42,
        "avoid_mid_p_high": 0.54,
    }
    
    MARKETS = ["2p", "3p", "4p", "5p"]
    rows = []

    for m in MARKETS:
        k = m[0]  # '2','3','4','5'

        p_col = f"p_ge{k}"
        odds_col = f"odds_{m}"
        imp_col = f"imp_{m}"
        edge_col = f"edge_{m}"

        keep = ["game_id", "player_id", "player_name", "team", "opponent", "is_home",
                p_col, odds_col, imp_col, edge_col]
        if "model_version" in merged.columns:
            keep.append("model_version")
        tmp = merged[keep].copy()

        tmp.rename(columns={
            p_col: "p_over",
            odds_col: "odds_over",
            imp_col: "imp_over",
            edge_col: "edge_over",
        }, inplace=True)

        tmp["threshold"] = int(k)

        # Model under prob
        tmp["p_under"] = 1.0 - tmp["p_over"]

        # Estimate under odds + implied under prob
        tmp["odds_under_est"] = tmp["odds_over"].apply(lambda x: estimate_under_odds(x, vig=RULES["vig"]))
        tmp["imp_under_est"] = tmp["odds_under_est"].apply(american_to_prob)

        # Under "edge" (estimated)
        tmp["edge_under_est"] = tmp["p_under"] - tmp["imp_under_est"]

        rows.append(tmp)

    markets_long = pd.concat(rows, ignore_index=True)

    # Two-sided standard-market lines: exact de-vig and real Under prices.
    markets_long = attach_ou(markets_long, predictions, LINES_DIR, today_str)
    # Under price, best source first: Bovada's real price; else a Bovada-style
    # estimate from the de-vigged fair probability ((1 - p_fair) x (1 + VIG), VIG = the
    # user's measured ~6% Bovada hold); else the original estimate from the over price.
    markets_long["under_price_source"] = np.where(markets_long["odds_under_est"].notna(), "est_from_over", None)
    fair_ok = markets_long["fair_over_ou"].notna()
    est_fair = (1 - markets_long["fair_over_ou"]) * (1 + VIG)
    markets_long.loc[fair_ok, "odds_under_est"] = est_fair[fair_ok].apply(prob_to_american)
    markets_long.loc[fair_ok, "under_price_source"] = "est_from_fair"
    bov = markets_long["bovada_under_odds"].notna()
    markets_long.loc[bov, "odds_under_est"] = markets_long.loc[bov, "bovada_under_odds"]
    markets_long.loc[bov, "under_price_source"] = "bovada"
    markets_long["imp_under_est"] = markets_long["odds_under_est"].apply(american_to_prob)
    markets_long["edge_under_est"] = markets_long["p_under"] - markets_long["imp_under_est"]

    # Expected value vs the de-vigged market (ev_layer.py). Informational unless
    # UNDER_RULE = "ev"; break-even "min_odds_*" columns are always provided.
    cal = ev_layer.load_calibration()
    if cal is not None:
        markets_long = ev_layer.add_ev_columns(markets_long, cal)
    else:
        print(f"[{ts}] WARNING: betting_calibration.json missing; EV columns not computed")
    markets_long = attach_best_prices(markets_long, predictions, LINES_DIR, today_str)
    
    # Conditions
    is_under = (
        (markets_long["edge_under_est"] >= RULES["under_edge_min"]) &
        (markets_long["p_under"] >= RULES["under_p_under_min"]) &
        (markets_long["odds_under_est"] >= RULES["under_odds_min"]) &
        (markets_long["odds_under_est"] <= RULES["under_odds_max"])
    )
    if UNDER_RULE == "ev" and "ev_under_est" in markets_long:
        ok = markets_long["ev_under_est"] >= ev_layer.MIN_EDGE
        best = markets_long[ok].sort_values("ev_under_est", ascending=False).drop_duplicates(["game_id", "player_id"]).index
        is_under = markets_long.index.isin(best)

    is_value = (
        (markets_long["edge_over"] >= RULES["value_edge_min"]) &
        (markets_long["p_over"] >= RULES["value_p_min"]) &
        (markets_long["odds_over"] >= RULES["value_odds_min"]) &
        (markets_long["odds_over"] <= RULES["value_odds_max"])
    )

    is_parlay = (
        (markets_long["p_over"] >= RULES["parlay_p_min"]) &
        (markets_long["odds_over"] >= RULES["parlay_odds_min"]) &
        (markets_long["odds_over"] <= RULES["parlay_odds_max"])
    )

    is_single = (
        (markets_long["p_over"] >= RULES["single_p_min"]) &
        (markets_long["odds_over"] >= RULES["single_odds_min"]) &
        (markets_long["odds_over"] <= RULES["single_odds_max"]) &
        (markets_long["edge_over"] >= RULES["single_edge_min"]) 
    )

    is_avoid = (
        (markets_long["edge_over"] <= RULES["avoid_over_edge_max"]) |
        (markets_long["p_over"].between(RULES["avoid_mid_p_low"], RULES["avoid_mid_p_high"]))
    )

    markets_long["bet_type"] = np.select(
        [is_under, is_value, is_single, is_parlay, is_avoid],
        ["under", "value", "single", "parlay", "avoid"],
        default="avoid"
    )

    # Over-side categories showed no edge over the market in the Dec 2026 audit
    # (AUDIT.md section 2e). While paused they are relabelled "avoid" so they are
    # not shown or graded as bets; rule_bet_type keeps what the rules picked so
    # they can still be evaluated later. Set to False to re-enable.
    PAUSE_OVER_CATEGORIES = True
    markets_long["rule_bet_type"] = markets_long["bet_type"]
    if PAUSE_OVER_CATEGORIES:
        paused = markets_long["bet_type"].isin(["value", "single", "parlay"])
        markets_long.loc[paused, "bet_type"] = "avoid"

    markets_long["side"] = np.where(markets_long["rule_bet_type"] == "under", "under", "over")

    markets_long["bet_odds"] = np.where(
        markets_long["side"] == "under",
        markets_long["odds_under_est"],
        markets_long["odds_over"]
    )
        
    markets_long["bet_odds_d"] = markets_long["bet_odds"].apply(american_to_dec)


    markets_long["bet_imp"] = np.where(
        markets_long["side"] == "under",
        markets_long["imp_under_est"],
        markets_long["imp_over"]
    )

    markets_long["bet_p"] = np.where(
        markets_long["side"] == "under",
        markets_long["p_under"],
        markets_long["p_over"]
    )

    markets_long["bet_edge"] = np.where(
        markets_long["side"] == "under",
        markets_long["edge_under_est"],
        markets_long["edge_over"]
    )

    # Stake suggestion (quarter Kelly on the blended probability, capped per bet and
    # per game) for actionable rows; 0 for everything else.
    markets_long["under_rule"] = UNDER_RULE
    markets_long["kelly_pct"] = 0.0
    if "p_blend" in markets_long:
        act = markets_long["bet_type"].isin(["under", "value", "single", "parlay"])
        p_side = np.where(markets_long["side"] == "under", markets_long["p_under_blend"], markets_long["p_blend"])
        markets_long.loc[act, "kelly_pct"] = ev_layer.kelly_pct(p_side[act], markets_long.loc[act, "bet_odds"])
        markets_long["kelly_pct"] = ev_layer.cap_per_game(markets_long).round(2)

    feat_cols = [
        "game_id",
        "player_id",
        "player_name",
    ]

    markets_long = markets_long.merge(
        merged[feat_cols],
        on=["game_id", "player_id", "player_name"],
        how="left"
    )
    
    final = markets_long.copy()

    final = final.sort_values(
        ["game_id", "bet_type", "threshold", "bet_edge", "bet_p"],
        ascending=[True, True, True, False, False]
    ).reset_index(drop=True)
    
    today_str = datetime.now().strftime("%Y%m%d")
    out_path = f"{OUT}/suggested_bets_full_{today_str}.csv"
    bet_date = datetime.now().strftime("%Y-%m-%d")
    final["bet_date"] = bet_date
    final.to_csv(out_path, index=False)
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Suggest bets process complete at {ts}. Data saved to {out_path}")
    
OU_COLUMNS = {"fair_over": "fair_over_ou", "n_books": "n_books_ou", "avg_hold": "avg_hold_ou",
              "avg_under_odds": "avg_under_odds", "best_under_odds": "best_under_odds",
              "best_under_book": "best_under_book", "bovada_over_odds": "bovada_over_odds",
              "bovada_under_odds": "bovada_under_odds"}


def attach_ou(ml: pd.DataFrame, predictions: pd.DataFrame, lines_dir: Path, today_str: str) -> pd.DataFrame:
    """Merge aggregate_lines' two-sided file (fair probability, real Under prices)."""
    ml = ml.copy()
    f = lines_dir / "ou" / f"betting_lines_ou_{today_str}.csv"
    for c in OU_COLUMNS.values():
        ml[c] = np.nan
    if not f.exists():
        return ml
    ou = pd.read_csv(f)
    names = ou[["player_name", "home_team", "away_team"]].drop_duplicates()
    m, _ = match_lines(predictions, names)
    if m.empty:
        return ml
    m = m.rename(columns={"line_player_name": "player_name"})
    ou = ou.merge(m[["player_name", "home_team", "away_team", "game_id", "player_id"]],
                  on=["player_name", "home_team", "away_team"])
    keep = ["game_id", "player_id", "threshold"] + [c for c in OU_COLUMNS if c in ou.columns]
    ou = ou[keep].rename(columns=OU_COLUMNS).drop_duplicates(["game_id", "player_id", "threshold"])
    ml = ml.drop(columns=[c for c in ou.columns if c in ml.columns and c not in ("game_id", "player_id", "threshold")])
    ml = ml.merge(ou, on=["game_id", "player_id", "threshold"], how="left")
    for c in OU_COLUMNS.values():
        if c not in ml:
            ml[c] = np.nan
    return ml


def attach_best_prices(ml: pd.DataFrame, predictions: pd.DataFrame, lines_dir: Path, today_str: str) -> pd.DataFrame:
    """Best over price across books (from aggregate_lines' per-book file), if present."""
    f = lines_dir / "books" / f"betting_lines_books_{today_str}.csv"
    ml = ml.copy()
    ml["best_odds_over"], ml["best_book"] = np.nan, None
    if not f.exists():
        return ml
    b = pd.read_csv(f)
    if "side" in b.columns:
        b = b[b["side"] == "Over"]
    b = b[(b["point"] % 1 == 0.5) & b["point"].between(1.5, 4.5)].copy()
    b["threshold"] = (b["point"] + 0.5).astype(int)
    b["dec"] = ev_layer.american_to_dec(b["price"])
    b = b.sort_values("dec", ascending=False).drop_duplicates(["player_name", "home_team", "away_team", "threshold"])
    m, _ = match_lines(predictions, b[["player_name", "home_team", "away_team"]].drop_duplicates())
    m = m.rename(columns={"line_player_name": "player_name"})
    b = b.merge(m[["player_name", "home_team", "away_team", "game_id", "player_id"]],
                on=["player_name", "home_team", "away_team"])
    b = b[["game_id", "player_id", "threshold", "price", "book_key"]].rename(
        columns={"price": "best_odds_over", "book_key": "best_book"})
    ml = ml.drop(columns=["best_odds_over", "best_book"]).merge(b, on=["game_id", "player_id", "threshold"], how="left")
    return ml


if __name__ == "__main__":
    main()