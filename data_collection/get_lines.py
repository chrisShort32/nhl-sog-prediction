"""Fetch today's NHL player shots-on-goal odds from The Odds API.

Market: the standard over/under market (player_shots_on_goal), which has real Over
AND Under prices per book, so the vig can be removed exactly. Cost: 1 credit per game
that returns data (markets returned x regions); listing events is free. At ~220-250
games a month that is ~250 of the 500 free monthly credits.

Bovada is in the "us" region, so its prices come at no extra cost whenever it posts
SOG props (as of Dec 2026 it rarely does through the API).

Every run logs the remaining monthly credits and skips the fetch if today's games
would use more than are left (keeping CREDIT_RESERVE spare).
"""
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("ODDS_API_KEY")
if not API_KEY:
    raise ValueError("Please set the ODDS_API_KEY environment variable.")
SPORT = "icehockey_nhl"
# Standard O/U market (1 credit/game). Adding "player_shots_on_goal_alternate" would
# double the cost per game and exceed the free tier in busy months.
MARKETS = "player_shots_on_goal"
REGIONS = "us"
CREDIT_RESERVE = 10

URL_BASE = f"https://api.the-odds-api.com/v4/sports/{SPORT}"

# Absolute path: the cron job runs from pipeline/, but manual runs from other dirs
# used to write a second cache wherever they were started.
CACHE_DIR = Path(__file__).resolve().parent.parent / "betting_lines_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
LOCAL_TZ = ZoneInfo("America/Los_Angeles")


def _get(path: str, **params):
    """GET with the key passed as a parameter (never printed). Returns (json, headers)."""
    r = requests.get(f"{URL_BASE}/{path}", params={"apiKey": API_KEY, **params}, timeout=20)
    return r.json(), r.headers


def get_event_ids():
    data, headers = _get("events")
    return [event["id"] for event in data], data, headers


def get_odds_for_event(event_id: str):
    data, headers = _get(f"events/{event_id}/odds", regions=REGIONS, markets=MARKETS,
                         dateFormat="iso", oddsFormat="american")
    return data, headers


def starts_today(event: dict) -> bool:
    """True if the event's commence_time falls on today's local (LA) date."""
    ct = event.get("commence_time")
    if not ct:
        return False
    start = datetime.fromisoformat(ct.replace("Z", "+00:00")).astimezone(LOCAL_TZ)
    return start.date() == datetime.now(LOCAL_TZ).date()


def _remaining(headers) -> int | None:
    try:
        return int(float(headers.get("x-requests-remaining")))
    except (TypeError, ValueError):
        return None


def main() -> None:
    event_ids, data, headers = get_event_ids()
    with open(os.path.join(CACHE_DIR, "event_ids.json"), "w") as f:
        json.dump(event_ids, f, indent=2)
    with open(os.path.join(CACHE_DIR, "events_data.json"), "w") as f:
        json.dump(data, f, indent=2)

    # Only today's games are used downstream (aggregate_lines filters to today),
    # so don't spend credits on events days ahead.
    today_events = [e for e in data if starts_today(e)]
    remaining = _remaining(headers)
    print(f"Found {len(event_ids)} events, {len(today_events)} starting today. "
          f"Odds API credits remaining this month: {remaining if remaining is not None else 'unknown'}")
    if remaining is not None and remaining - len(today_events) < CREDIT_RESERVE:
        raise RuntimeError(f"Only {remaining} Odds API credits left; today needs up to {len(today_events)} "
                           f"(+{CREDIT_RESERVE} reserve). Skipping the lines fetch.")

    # Timestamped copy of every raw response, so line timing can be analysed later.
    fetched_at = datetime.now(LOCAL_TZ)
    snap_dir = CACHE_DIR / "raw" / fetched_at.strftime("%Y%m%d_%H%M%S")
    snap_dir.mkdir(parents=True, exist_ok=True)

    used = 0
    for event in today_events:
        event_id = event["id"]
        print(f"Fetching odds for event {event_id}...")
        odds_data, h = get_odds_for_event(event_id)
        used += int(float(h.get("x-requests-last") or 0))
        remaining = _remaining(h) if _remaining(h) is not None else remaining
        with open(snap_dir / f"odds_{event_id}.json", "w") as f:
            json.dump({"fetched_at": fetched_at.isoformat(), "markets": MARKETS, "response": odds_data}, f, indent=2)
        if isinstance(odds_data, dict) and "bookmakers" in odds_data:
            with open(os.path.join(CACHE_DIR, f"odds_{event_id}.json"), "w") as f:
                json.dump(odds_data, f, indent=2)
        else:
            # Error bodies (e.g. {"message": "Service Unavailable"}) must not
            # overwrite a good cached response for the same event.
            print(f"WARNING: bad odds response for {event_id}: {str(odds_data)[:200]}")

    print(f"Done. Credits used this run: {used}; remaining this month: {remaining}")


if __name__ == "__main__":
    main()
