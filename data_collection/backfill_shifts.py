"""Backfill shift charts for every stored final game that doesn't have one.

Deliberately gentle on api.nhle.com:
  - one request every INTERVAL_S seconds (slower than the daily collector);
  - HTTP 429 (rate limited) or 403 (blocked): stop immediately, no retry;
  - 5 consecutive failures: pause 5 minutes; after 3 pauses, stop;
  - resumable: games that already have a stored chart are skipped.
Empty charts (not published) are listed and can be retried later.

    python -m data_collection.backfill_shifts [--limit N] [--season 20222023]
"""
from __future__ import annotations

import argparse
import time

import requests

from . import raw_store
from .collector import SHIFTS_URL

INTERVAL_S = 1.2
PAUSE_S = 300
MAX_PAUSES = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--season", default=None)
    args = ap.parse_args()

    todo = [g for g in raw_store.iter_game_ids("boxscore", season=args.season)
            if not raw_store.exists(g, "shiftcharts")]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} games to backfill (~{len(todo) * INTERVAL_S / 3600:.1f} h)", flush=True)

    s = requests.Session()
    s.headers["User-Agent"] = "nhl-sog-pipeline/1.0 (personal research; low request rate)"
    stored, empty, consecutive_fail, pauses = 0, [], 0, 0
    t0 = time.monotonic()
    for i, gid in enumerate(todo, 1):
        time.sleep(INTERVAL_S)
        try:
            r = s.get(SHIFTS_URL.format(gid=gid), timeout=30)
            if r.status_code in (429, 403):
                print(f"STOP: HTTP {r.status_code} at game {gid} (rate limited/blocked). "
                      f"Retry-After={r.headers.get('Retry-After')}. Stored {stored} so far; rerun later to resume.",
                      flush=True)
                break
            r.raise_for_status()
            data = r.json()
            consecutive_fail = 0
            if data.get("data"):
                raw_store.write(gid, "shiftcharts", data)
                stored += 1
            else:
                empty.append(gid)
        except Exception as e:
            consecutive_fail += 1
            print(f"error {gid}: {type(e).__name__}: {e}", flush=True)
            if consecutive_fail >= 5:
                pauses += 1
                if pauses > MAX_PAUSES:
                    print("STOP: repeated failures; rerun later to resume.", flush=True)
                    break
                print(f"5 failures in a row: pausing {PAUSE_S}s ({pauses}/{MAX_PAUSES})", flush=True)
                time.sleep(PAUSE_S)
                consecutive_fail = 0
        if i % 100 == 0:
            rate = i / (time.monotonic() - t0)
            print(f"{i}/{len(todo)} done, {stored} stored, {len(empty)} empty, "
                  f"ETA {(len(todo) - i) / rate / 60:.0f} min", flush=True)
    print(f"finished: {stored} stored, {len(empty)} empty: {empty[:50]}", flush=True)


if __name__ == "__main__":
    main()
