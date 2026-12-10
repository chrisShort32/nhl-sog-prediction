"""Pre-game betting-lines job. Cron runs it hourly; it does real work once a day.

When today's slate and predictions exist (from the 08:30 daily job) and it is
within LEAD_HOURS of the first puck drop, it:
  1. fetches today's SOG odds (all US books, incl. Bovada once posted) - the only
     step that spends Odds API credits (1 per game)
  2. aggregates them (average / best / two-sided lines)
  3. suggests bets against today's predictions
  4. refreshes the dashboard export
A marker file (logs/pregame_fetched_YYYYMMDD) is written right after a successful
fetch, so a later failure never causes a second, paid fetch on the same day.

    python pregame_lines.py           # what cron runs
    python pregame_lines.py --force   # run now, ignoring the time window (spends credits)
"""
from __future__ import annotations

import argparse
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from sog import paths

LOCAL_TZ = ZoneInfo("America/Los_Angeles")
LEAD_HOURS = 2.0


def ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def main(force: bool = False) -> None:
    now = datetime.now(LOCAL_TZ)
    today = now.strftime("%Y%m%d")
    marker = paths.LOGS / f"pregame_fetched_{today}"
    if marker.exists() and not force:
        return  # already done today; stay quiet on the remaining hourly checks

    slate_file = paths.SLATE_FILE
    try:
        slate = pd.read_csv(slate_file)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        slate = pd.DataFrame()
    if slate.empty:
        return  # no games today
    if str(slate["game_date"].iloc[0]).replace("-", "") != today:
        print(f"[{ts()}] Slate file is not for today yet (daily job pending); waiting.")
        return
    if not (paths.PREDICTIONS / f"preds_{today}.csv").exists():
        print(f"[{ts()}] No predictions for today yet; waiting.")
        return

    first = pd.to_datetime(slate["start_time_UTC"], utc=True).min().tz_convert(LOCAL_TZ)
    fetch_at = first - timedelta(hours=LEAD_HOURS)
    if now < fetch_at and not force:
        return  # too early; a later hourly check will run it
    print(f"[{ts()}] Pre-game lines job: first puck drop {first:%H:%M %Z}, running now ({now:%H:%M}).")

    from sog.collection.get_lines import main as fetch_lines
    from sog.collection.aggregate_lines import main as aggregate_lines
    from sog.betting.suggest_bets import main as suggest_bets
    from sog.reporting.export_dashboard_parquets import main as export_dashboard

    fetch_lines()  # raises (no marker) if the credit guard refuses or the API fails
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"fetched {datetime.now(LOCAL_TZ).isoformat()}\n")

    for name, step in [("aggregate lines", aggregate_lines), ("suggest bets", suggest_bets),
                       ("export dashboard", export_dashboard)]:
        try:
            print(f"[{ts()}] {name}...")
            step()
        except Exception:
            print(f"[{ts()}] ERROR in {name} (lines already fetched; not refetching today)")
            traceback.print_exc()
            raise
    from sog.reporting.load_db import main as load_db
    print(f"[{ts()}] Loading suggestions into the dashboard database...")
    load_db(days=2)
    print(f"[{ts()}] Pre-game lines job complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
