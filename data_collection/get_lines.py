import json
import requests
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.environ.get("ODDS_API_KEY")
if not API_KEY:
    raise ValueError("Please set the ODDS_API_KEY environment variable.")
SPORT = "icehockey_nhl"
MARKETS = "player_shots_on_goal_alternate"  # "player_shots_on_goal" -- also available
REGIONS = "us"
ODDS_FORMAT = "american"
DATE_FORMAT = "iso"

URL_BASE = "https://api.the-odds-api.com/v4/sports"

# Absolute path: the cron job runs from pipeline/, but manual runs from other dirs
# used to write a second cache wherever they were started.
CACHE_DIR = Path(__file__).resolve().parent.parent / "betting_lines_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

#Event ids can be found in the id field in the response of the /events endpoint (see /v4/sports/{sports}/events).
#If the event has expired (not receiving updates due to completion or cancellation), a HTTP 404 status code will be returned.
EVENT_URL = URL_BASE + "/{SPORT}/events/?apiKey={API_KEY}"
# Get odds for event id
ODDS_URL = URL_BASE + "/{SPORT}/events/{eventId}/odds/?apiKey={API_KEY}&regions={REGIONS}&markets={MARKETS}&dateFormat={DATE_FORMAT}&oddsFormat={ODDS_FORMAT}"

def get_event_ids():
    url = EVENT_URL.format(SPORT=SPORT, API_KEY=API_KEY)
    r = requests.get(url, timeout=20)
    data = r.json()
    event_ids = [event['id'] for event in data]
    return event_ids, data

def get_odds_for_event(event_id: str):
    url = ODDS_URL.format(SPORT=SPORT, API_KEY=API_KEY, REGIONS=REGIONS, MARKETS=MARKETS, DATE_FORMAT=DATE_FORMAT, ODDS_FORMAT=ODDS_FORMAT, eventId=event_id)
    r = requests.get(url, timeout=20)
    data = r.json()
    return data

LOCAL_TZ = ZoneInfo("America/Los_Angeles")


def starts_today(event: dict) -> bool:
    """True if the event's commence_time falls on today's local (LA) date."""
    ct = event.get("commence_time")
    if not ct:
        return False
    start = datetime.fromisoformat(ct.replace("Z", "+00:00")).astimezone(LOCAL_TZ)
    return start.date() == datetime.now(LOCAL_TZ).date()


def main() -> None:
    event_ids, data = get_event_ids()
    with open(os.path.join(CACHE_DIR, "event_ids.json"), "w") as f:
        json.dump(event_ids, f, indent=2)
    with open(os.path.join(CACHE_DIR, "events_data.json"), "w") as f:
        json.dump(data, f, indent=2)

    # Only today's games are used downstream (aggregate_lines filters to today),
    # so don't spend quota on events days ahead (they usually have no bookmakers yet).
    today_events = [e for e in data if starts_today(e)]
    print(f"Found {len(event_ids)} events, {len(today_events)} starting today.")

    # Timestamped copy of every raw response, so line timing can be analysed later.
    fetched_at = datetime.now(LOCAL_TZ)
    snap_dir = CACHE_DIR / "raw" / fetched_at.strftime("%Y%m%d_%H%M%S")
    snap_dir.mkdir(parents=True, exist_ok=True)

    for event in today_events:
        event_id = event["id"]
        print(f"Fetching odds for event {event_id}...")
        odds_data = get_odds_for_event(event_id)
        with open(snap_dir / f"odds_{event_id}.json", "w") as f:
            json.dump({"fetched_at": fetched_at.isoformat(), "response": odds_data}, f, indent=2)
        if isinstance(odds_data, dict) and "bookmakers" in odds_data:
            with open(os.path.join(CACHE_DIR, f"odds_{event_id}.json"), "w") as f:
                json.dump(odds_data, f, indent=2)
        else:
            # Error bodies (e.g. {"message": "Service Unavailable"}) must not
            # overwrite a good cached response for the same event.
            print(f"WARNING: bad odds response for {event_id}: {str(odds_data)[:200]}")

    print("Done.")

if __name__ == "__main__":
    main()
    
    