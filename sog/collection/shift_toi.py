"""Per-player time on ice by strength state, from shift charts + play-by-play.

Shift charts (api.nhle.com/stats/rest/en/shiftcharts) give each player's on-ice
intervals. The play-by-play gives a situationCode at every event; between two
events the strength state is taken from the earlier event. Each second a player
is on the ice is assigned the strength from his team's point of view
(staging.strength): pp, pk, ev or en (opponent's net empty).

Strength changes that happen between two events (e.g. a penalty expiring with
no stoppage) are attributed from the next event on, so PP/SH TOI can be off by
a few seconds per power play. Total TOI matches the boxscore once duplicate
shift rows (present in the feed) are removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .staging import strength


def _mmss(s: str) -> int:
    m, sec = str(s).split(":")
    return int(m) * 60 + int(sec)


def strength_timeline(pbp: dict) -> dict[int, list[tuple[int, str]]]:
    """period -> sorted [(second_in_period, situationCode)] change points."""
    out: dict[int, list[tuple[int, str]]] = {}
    for e in pbp.get("plays", []):
        pdsc = e.get("periodDescriptor", {})
        if pdsc.get("periodType") == "SO":
            continue
        sc = e.get("situationCode")
        if not sc:
            continue
        out.setdefault(pdsc.get("number"), []).append((_mmss(e.get("timeInPeriod", "0:00")), sc))
    for p in out:
        out[p].sort(key=lambda x: x[0])
    return out


def toi_by_strength(shifts: dict, pbp: dict) -> pd.DataFrame:
    """One row per player: toi_total_s, toi_ev_s, toi_pp_s, toi_pk_s, toi_en_s, n_shifts."""
    home_id = pbp["homeTeam"]["id"]
    timeline = strength_timeline(pbp)
    rows: dict[int, dict] = {}
    seen = set()
    for s in shifts.get("data", []):
        if s.get("typeCode") != 517 or not s.get("duration"):
            continue  # 505 = goal markers, not shifts
        key = (s["playerId"], s["period"], s["startTime"], s["endTime"])
        if key in seen:
            continue  # the feed sometimes lists the same shift twice
        seen.add(key)
        period, pid, team = s["period"], s["playerId"], s["teamId"]
        start, end = _mmss(s["startTime"]), _mmss(s["endTime"])
        if end <= start:
            continue
        r = rows.setdefault(pid, {"player_id": pid, "team_id": team, "toi_total_s": 0, "toi_ev_s": 0,
                                  "toi_pp_s": 0, "toi_pk_s": 0, "toi_en_s": 0, "n_shifts": 0})
        r["n_shifts"] += 1
        r["toi_total_s"] += end - start
        pts = timeline.get(period) or [(0, "1551")]
        times = np.array([t for t, _ in pts])
        # walk the strength segments that overlap [start, end)
        i = max(int(np.searchsorted(times, start, side="right")) - 1, 0)
        t = start
        while t < end:
            seg_end = pts[i + 1][0] if i + 1 < len(pts) else end
            seg_end = min(max(seg_end, t + 1) if seg_end <= t else seg_end, end)
            state = strength(pts[i][1], team == home_id)
            r[f"toi_{state}_s"] += seg_end - t
            t = seg_end
            if i + 1 < len(pts) and t >= pts[i + 1][0]:
                i += 1
    return pd.DataFrame(rows.values())
