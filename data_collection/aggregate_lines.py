import csv
import json, os
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List, Optional
from datetime import datetime
from zoneinfo import ZoneInfo


ALT_MARKET_KEY = "player_shots_on_goal_alternate"
STD_MARKET_KEY = "player_shots_on_goal"          # standard over/under (both sides priced)
USER_BOOK = "bovada"                             # the book bets are placed at
LOCAL_TZ = ZoneInfo("America/Los_Angeles")


TEAM_ABBR = {
    "Anaheim Ducks": "ANA",
    "Boston Bruins": "BOS",
    "Buffalo Sabres": "BUF",
    "Calgary Flames": "CGY",
    "Carolina Hurricanes": "CAR",
    "Chicago Blackhawks": "CHI",
    "Colorado Avalanche": "COL",
    "Columbus Blue Jackets": "CBJ",
    "Dallas Stars": "DAL",
    "Detroit Red Wings": "DET",
    "Edmonton Oilers": "EDM",
    "Florida Panthers": "FLA",
    "Los Angeles Kings": "LAK",
    "Minnesota Wild": "MIN",
    "Montréal Canadiens": "MTL",
    "Nashville Predators": "NSH",
    "New Jersey Devils": "NJD",
    "New York Islanders": "NYI",
    "New York Rangers": "NYR",
    "Ottawa Senators": "OTT",
    "Philadelphia Flyers": "PHI",
    "Pittsburgh Penguins": "PIT",
    "San Jose Sharks": "SJS",
    "Seattle Kraken": "SEA",
    "St Louis Blues": "STL",
    "Tampa Bay Lightning": "TBL",
    "Toronto Maple Leafs": "TOR",
    "Vancouver Canucks": "VAN",
    "Vegas Golden Knights": "VGK",
    "Washington Capitals": "WSH",
    "Winnipeg Jets": "WPG",
    "Utah Mammoth": "UTA",
}


def team_to_abbr(name: str) -> str:
    return TEAM_ABBR.get(name, name)  # fallback to full name if unknown


def american_to_implied_prob(odds: Optional[float]) -> Optional[float]:
    if odds is None:
        return None
    try:
        o = float(odds)
    except (TypeError, ValueError):
        return None
    if o > 0:
        return 100.0 / (o + 100.0)
    if o < 0:
        return (-o) / ((-o) + 100.0)
    return None


def implied_prob_to_american(p: Optional[float]) -> Optional[int]:
    if p is None or p <= 0 or p >= 1:
        return None
    if p >= 0.5:
        odds = - (p / (1 - p)) * 100
    else:
        odds = ((1 - p) / p) * 100
    return int(round(odds))


def parse_iso_utc(s: Optional[str]) -> Optional[datetime]:
    """
    Parse '2026-01-14T01:10:00Z' -> aware datetime in UTC.
    """
    if not s:
        return None
    try:
        # 'Z' => UTC
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def is_today_local(commence_time_utc: Optional[str]) -> bool:
    dt_utc = parse_iso_utc(commence_time_utc)
    if dt_utc is None:
        return False
    dt_local = dt_utc.astimezone(LOCAL_TZ)
    today_local = datetime.now(LOCAL_TZ).date()
    return dt_local.date() == today_local


def parse_events_to_alt_rows_today(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Per-book alt rows, but ONLY for games whose commence_time is today in America/Los_Angeles.
    """
    alt_rows: List[Dict[str, Any]] = []

    for ev in events:
        commence_time = ev.get("commence_time")

        # Filter out tomorrow/other days
        if not is_today_local(commence_time):
            continue

        event_id = ev.get("id", "")
        home_team = team_to_abbr(ev.get("home_team", ""))
        away_team = team_to_abbr(ev.get("away_team", ""))

        for book in ev.get("bookmakers", []) or []:
            book_key = book.get("key", "")
            markets = book.get("markets", []) or []

            for alt_market in (m for m in markets if m.get("key") in (ALT_MARKET_KEY, STD_MARKET_KEY)):
                last_update = alt_market.get("last_update") or book.get("last_update")
                for out in alt_market.get("outcomes", []) or []:
                    player = out.get("description") or out.get("player") or ""
                    point = out.get("point")
                    price = out.get("price")
                    if not player or point is None:
                        continue

                    try:
                        pt = float(point)
                    except (TypeError, ValueError):
                        continue

                    alt_rows.append({
                        "event_id": event_id,
                        "home_team": home_team,
                        "away_team": away_team,
                        "book_key": book_key,
                        "market": alt_market.get("key"),
                        "side": out.get("name") or "Over",
                        "player_name": player,
                        "point": pt,          # e.g. 1.5, 2.5, 3.5...
                        "price": price,
                        "imp_prob": american_to_implied_prob(price),
                        "last_update": last_update,
                    })

    return alt_rows


def aggregate_alt_wide_mincols(alt_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Output one row per (event_id, player_name, home_team, away_team) with:
      odds_2p = Over 1.5
      odds_3p = Over 2.5
      odds_4p = Over 3.5
      odds_5p = Over 4.5
    Minimal columns only. Built from Over prices of either market.
    """
    alt_rows = [r for r in alt_rows if r.get("side", "Over") == "Over"]
    VALID_K = {2, 3, 4, 5}

    def point_to_kplus(pt: float) -> Optional[int]:
        # Keep only x.5 lines
        if abs(pt - (int(pt) + 0.5)) > 1e-9:
            return None
        return int(pt + 0.5)  # 1.5->2, 2.5->3, 3.5->4, 4.5->5, ...

    # collect implied probs per (event, player, matchup, k)
    bucket = defaultdict(lambda: {"probs": [], "meta": None})

    for r in alt_rows:
        k = point_to_kplus(r["point"])
        if k is None or k not in VALID_K:
            continue

        key = (r["event_id"], r["player_name"], r["home_team"], r["away_team"], k)
        b = bucket[key]

        if b["meta"] is None:
            b["meta"] = {
                "player_name": r["player_name"],
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "k": k,
            }

        p = r.get("imp_prob")
        if p is not None:
            b["probs"].append(p)

    # compute consensus odds per (event, player, k)
    per_point = []
    for _, b in bucket.items():
        avg_p = (sum(b["probs"]) / len(b["probs"])) if b["probs"] else None
        per_point.append({
            "player_name": b["meta"]["player_name"],
            "home_team": b["meta"]["home_team"],
            "away_team": b["meta"]["away_team"],
            "k": b["meta"]["k"],
            "avg_price": implied_prob_to_american(avg_p),
        })

    # pivot wide to minimal cols
    wide = {}
    for r in per_point:
        key = (r["player_name"], r["home_team"], r["away_team"])
        if key not in wide:
            wide[key] = {
                "player_name": r["player_name"],
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "odds_2p": None,
                "odds_3p": None,
                "odds_4p": None,
                "odds_5p": None,
            }

        wide[key][f"odds_{r['k']}p"] = r["avg_price"]

    out = list(wide.values())
    out.sort(key=lambda x: (x["home_team"], x["away_team"], x["player_name"]))
    return out


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print(f"No rows for {path}, skipping.")
        return
    
    os.makedirs(os.path.dirname(path), exist_ok=True)  # add this line
    
    fieldnames = ["player_name", "home_team", "away_team", "odds_2p", "odds_3p", "odds_4p", "odds_5p"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def aggregate_ou(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Two-sided lines (standard market): one row per (player, game, point) with
    average / best Over and Under prices, the fair Over probability (each book's
    Over/Under de-vigged multiplicatively, then averaged) and the user's book prices."""
    import pandas as pd
    df = pd.DataFrame([r for r in rows if r.get("market") == STD_MARKET_KEY])
    if df.empty:
        return []
    df["dec"] = df["price"].map(lambda o: (1 + 100 / abs(o)) if o < 0 else (1 + o / 100))
    key = ["event_id", "player_name", "home_team", "away_team", "point"]
    piv = df.pivot_table(index=key + ["book_key"], columns="side", values="imp_prob", aggfunc="mean").reset_index()
    if not {"Over", "Under"} <= set(piv.columns):
        return []
    piv = piv.dropna(subset=["Over", "Under"])
    piv["fair_over"] = piv["Over"] / (piv["Over"] + piv["Under"])
    piv["hold"] = piv["Over"] + piv["Under"] - 1
    out = piv.groupby(key).agg(n_books=("book_key", "nunique"), fair_over=("fair_over", "mean"),
                               avg_hold=("hold", "mean"), imp_over=("Over", "mean"), imp_under=("Under", "mean")).reset_index()
    out["avg_over_odds"] = out["imp_over"].map(implied_prob_to_american)
    out["avg_under_odds"] = out["imp_under"].map(implied_prob_to_american)
    for side in ("Over", "Under"):
        best = (df[df["side"] == side].sort_values("dec", ascending=False).drop_duplicates(key)
                [key + ["price", "book_key"]].rename(columns={"price": f"best_{side.lower()}_odds",
                                                               "book_key": f"best_{side.lower()}_book"}))
        out = out.merge(best, on=key, how="left")
        ub = (df[(df["side"] == side) & (df["book_key"] == USER_BOOK)][key + ["price"]]
              .rename(columns={"price": f"{USER_BOOK}_{side.lower()}_odds"}))
        out = out.merge(ub.drop_duplicates(key), on=key, how="left")
    out["threshold"] = (out["point"] + 0.5).astype(int)
    out = out[(out["point"] % 1 == 0.5) & out["threshold"].between(2, 5)]
    return out.drop(columns=["imp_over", "imp_under"]).to_dict("records")


# -------------------------
# Main: load cache, filter today, aggregate, write
# -------------------------
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "betting_lines_cache"

def main() -> None:
    all_events: List[Dict[str, Any]] = []
    for file in CACHE_DIR.glob("odds_*.json"):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Failed to load {file.name}: {e}")
            continue

        if isinstance(data, list):
            all_events.extend(data)
        elif isinstance(data, dict):
            all_events.append(data)

    print(f"Total events loaded (raw): {len(all_events)}")

    alt_rows = parse_events_to_alt_rows_today(all_events)
    print(f"Alt rows (today only, per-book): {len(alt_rows)}")

    alt_wide = aggregate_alt_wide_mincols(alt_rows)
    print(f"Alt wide rows (today only): {len(alt_wide)}")
    today_str = datetime.now().strftime("%Y%m%d")
    write_csv(ROOT / f"betting_lines/betting_lines_{today_str}.csv", alt_wide)
    print(f"Wrote betting_lines_{today_str}.csv")

    # Two-sided standard-market lines (real Under prices, exact de-vig).
    ou = aggregate_ou(alt_rows)
    if ou:
        ou_dir = ROOT / "betting_lines" / "ou"
        ou_dir.mkdir(parents=True, exist_ok=True)
        import pandas as pd
        pd.DataFrame(ou).to_csv(ou_dir / f"betting_lines_ou_{today_str}.csv", index=False)
        print(f"Wrote ou/betting_lines_ou_{today_str}.csv ({len(ou)} two-sided lines)")
    else:
        print("No two-sided (standard market) lines today.")

    # Per-book prices (one row per book / market / side / player / point) with the
    # book's update time.
    if alt_rows:
        books_dir = ROOT / "betting_lines" / "books"
        books_dir.mkdir(parents=True, exist_ok=True)
        fields = ["event_id", "home_team", "away_team", "book_key", "market", "side", "player_name",
                  "point", "price", "imp_prob", "last_update"]
        with open(books_dir / f"betting_lines_books_{today_str}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(alt_rows)
        print(f"Wrote books/betting_lines_books_{today_str}.csv ({len(alt_rows)} rows)")

if __name__ == "__main__":
    main()