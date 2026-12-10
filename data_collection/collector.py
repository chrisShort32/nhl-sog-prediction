"""Schedule-driven, idempotent NHL game collector.

Asks the schedule which games are final, fetches the boxscore and play-by-play
for every final game not yet in the raw store, then re-stages the touched
seasons. Re-running is safe: stored games are skipped. Games missed on earlier
days (cron didn't run, API error, postponement) are picked up automatically as
long as they fall inside the look-back window.

    python -m data_collection.collector                       # daily: last 14 days
    python -m data_collection.collector --since 2026-10-01    # backfill from a date
"""
from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import raw_store, staging

API = "https://api-web.nhle.com/v1"
SHIFTS_URL = "https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={gid}"
GAME_TYPES = {2, 3}           # regular season, playoffs
MIN_INTERVAL_S = 0.35         # polite rate limit between requests
DEFAULT_LOOKBACK_DAYS = 14
# Fetch shift charts (EV/PP/SH TOI) for games in the daily look-back window.
# Historical backfill done 2026-12-09 (backfill_shifts.py). Missing charts in the
# 14-day window are retried each day; older gaps: rerun backfill_shifts.
DAILY_SHIFTS = True


class Client:
    def __init__(self):
        self.s = requests.Session()
        retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        self.s.mount("https://", HTTPAdapter(max_retries=retry))
        self._last = 0.0

    def get(self, path: str) -> dict:
        """path relative to the api-web base, or a full https URL."""
        wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        url = path if path.startswith("https://") else f"{API}/{path}"
        r = self.s.get(url, timeout=30)
        self._last = time.monotonic()
        r.raise_for_status()
        return r.json()


def scheduled_games(client: Client, since: date, through: date) -> list[dict]:
    """All regular-season/playoff games dated since..through (one request per week)."""
    games, day = [], since
    while day <= through:
        data = client.get(f"schedule/{day.isoformat()}")
        for wk in data.get("gameWeek", []):
            d = date.fromisoformat(wk["date"])
            if since <= d <= through:
                for g in wk.get("games", []):
                    if g.get("gameType") in GAME_TYPES:
                        games.append({**g, "_date": d})
        nxt = data.get("nextStartDate")
        day = date.fromisoformat(nxt) if nxt else day + timedelta(days=7)
    return games


def fetch_shifts(client: Client, gid) -> bool:
    """Store the shift chart for a final game. Returns False if it isn't published
    yet (empty response) so a later run retries it. Non-critical for the daily job."""
    data = client.get(SHIFTS_URL.format(gid=gid))
    if not data.get("data"):
        return False
    raw_store.write(gid, "shiftcharts", data)
    return True


def collect(since: date, through: date | None = None, client: Client | None = None,
            shifts: bool = True) -> dict:
    """Fetch every final game in [since, through] that isn't stored yet, then re-stage.

    Returns a summary; raises RuntimeError if any final game could not be stored.
    """
    client = client or Client()
    through = through or (date.today() - timedelta(days=1))
    games = scheduled_games(client, since, through)
    new, failed, not_final = [], [], []
    shifts_new, shifts_missing = [], []
    for g in games:
        gid = g["id"]
        if g.get("gameState") not in raw_store.FINAL_STATES:
            not_final.append((gid, g["_date"].isoformat(), g.get("gameState"), g.get("gameScheduleState")))
            continue
        if raw_store.exists(gid, "boxscore") and raw_store.exists(gid, "play-by-play"):
            if shifts and not raw_store.exists(gid, "shiftcharts"):
                try:
                    (shifts_new if fetch_shifts(client, gid) else shifts_missing).append(gid)
                except Exception as e:
                    shifts_missing.append(gid)
                    print(f"shift chart {gid} not stored: {type(e).__name__}: {e}")
            continue
        try:
            box = client.get(f"gamecenter/{gid}/boxscore")
            pbp = client.get(f"gamecenter/{gid}/play-by-play")
            if box.get("gameState") not in raw_store.FINAL_STATES or pbp.get("gameState") not in raw_store.FINAL_STATES:
                not_final.append((gid, g["_date"].isoformat(), box.get("gameState"), "gamecenter not final"))
                continue
            # play-by-play first: a stored boxscore is the "game is complete" marker
            raw_store.write(gid, "play-by-play", pbp)
            raw_store.write(gid, "boxscore", box)
            new.append(gid)
            print(f"stored {gid}")
            if shifts:
                try:
                    (shifts_new if fetch_shifts(client, gid) else shifts_missing).append(gid)
                except Exception as e:
                    shifts_missing.append(gid)
                    print(f"shift chart {gid} not stored: {type(e).__name__}: {e}")
        except Exception as e:
            failed.append((gid, f"{type(e).__name__}: {e}"))
            print(f"FAILED {gid}: {type(e).__name__}: {e}")

    seasons = {raw_store.season_of(g) for g in new + shifts_new}
    for s in sorted(seasons):
        print(f"staging {s}: {staging.stage_season(s)}")

    summary = {"scheduled": len(games), "new": len(new), "failed": failed, "not_final": not_final,
               "shifts_new": len(shifts_new), "shifts_missing": shifts_missing[:20],
               "restaged": sorted(seasons)}
    if not_final:
        print(f"WARNING: {len(not_final)} past game(s) not final (postponed/in progress); "
              f"they will be collected on a later run: {not_final[:10]}")
    if failed:
        raise RuntimeError(f"{len(failed)} game(s) failed to download: {failed[:10]}")
    return summary


def daily() -> dict:
    return collect(date.today() - timedelta(days=DEFAULT_LOOKBACK_DAYS), shifts=DAILY_SHIFTS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="first game date to check (YYYY-MM-DD); default: 14 days ago")
    ap.add_argument("--through", help="last game date to check; default: yesterday")
    ap.add_argument("--no-shifts", action="store_true", help="skip shift charts")
    args = ap.parse_args()
    since = date.fromisoformat(args.since) if args.since else date.today() - timedelta(days=DEFAULT_LOOKBACK_DAYS)
    through = date.fromisoformat(args.through) if args.through else None
    print(collect(since, through, shifts=not args.no_shifts))


if __name__ == "__main__":
    main()
