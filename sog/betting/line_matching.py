"""Match sportsbook prop lines (player name + game) to NHL player ids.

Lines from the Odds API only carry a display name and the game's teams. The old
join on exact player_name dropped ~4% of lines (accents, Nick/Nicholas,
Egor/Yegor, ...) and could attach a line to the wrong player sharing a name.

Rules, applied per game (a line can only match a player on one of its two teams):
 1. explicit override (OVERRIDES) for players a name + team can't separate;
 2. exact match on the normalized full name (accents/punctuation/case removed);
 3. same team, same normalized last name and same first initial (nicknames),
    only when exactly one predicted player fits.
If two lines match one player, the better rule wins (override > exact > last+initial).
A line that matches no player, or more than one, is reported and dropped.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

# (normalized odds name, team abbrev) -> player_id. Books mean the forward.
OVERRIDES = {
    ("elias pettersson", "VAN"): 8480012,  # forward; the defenseman 8483678 has the same name and team
}


# First-name spellings that differ in their first letter (transliterations).
FIRST_NAME_ALIASES = {"yegor": "egor"}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[.\-'’]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii)\b", " ", s)
    parts = re.sub(r"\s+", " ", s).strip().split(" ")
    if parts and parts[0] in FIRST_NAME_ALIASES:
        parts[0] = FIRST_NAME_ALIASES[parts[0]]
    return " ".join(parts)


def _last_first(n: str) -> tuple[str, str]:
    parts = n.split()
    return (parts[-1] if parts else "", parts[0][:1] if parts else "")


def match_lines(preds: pd.DataFrame, lines: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """preds: game_id, player_id, player_name, team, opponent, ...
    lines: player_name, home_team, away_team, odds_*.
    Returns (matched lines with game_id + player_id, unmatched/ambiguous lines with reason)."""
    p = preds[["game_id", "player_id", "player_name", "team", "opponent"]].drop_duplicates("player_id").copy()
    p["n"] = p["player_name"].map(norm)
    p[["last", "first_i"]] = p["n"].map(_last_first).apply(pd.Series)

    matched, unmatched = [], []
    for row in lines.itertuples(index=False):
        n = norm(row.player_name)
        teams = {row.home_team, row.away_team}
        cand = p[p["team"].isin(teams) & p["opponent"].isin(teams)]
        pid, rule = None, None
        for t in teams:
            if (n, t) in OVERRIDES and OVERRIDES[(n, t)] in set(cand["player_id"]):
                pid, rule = OVERRIDES[(n, t)], "override"
        if pid is None:
            hit = cand[cand["n"] == n]
            if len(hit) == 1:
                pid, rule = hit["player_id"].iloc[0], "exact"
            elif len(hit) > 1:
                unmatched.append({**row._asdict(), "reason": f"ambiguous exact ({len(hit)} players)"})
                continue
        if pid is None:
            last, fi = _last_first(n)
            hit = cand[(cand["last"] == last) & (cand["first_i"] == fi)]
            if len(hit) == 1:
                pid, rule = hit["player_id"].iloc[0], "last+initial"
            else:
                unmatched.append({**row._asdict(), "reason": "no match" if hit.empty else f"ambiguous ({len(hit)})"})
                continue
        matched.append({**row._asdict(), "player_id": int(pid), "match_rule": rule})

    m = pd.DataFrame(matched)
    if not m.empty:
        m = m.rename(columns={"player_name": "line_player_name"})
        m = m.merge(p[["player_id", "game_id"]], on="player_id", how="left")
        # Two books can spell one player differently ("Alex"/"Alexander Wennberg"),
        # giving two lines for one player: keep the best-ranked match, and drop
        # both only if they tie.
        rank = {"override": 0, "exact": 1, "last+initial": 2}
        m["_r"] = m["match_rule"].map(rank)
        m = m.sort_values(["player_id", "_r"])
        best = m.groupby("player_id")["_r"].transform("min")
        m = m[m["_r"] == best].drop(columns="_r")
        dup = m.duplicated(["player_id"], keep=False)
        if dup.any():  # tie: two equally good lines claim one player, keep neither
            back = m[dup].rename(columns={"line_player_name": "player_name"})
            unmatched += [{**r, "reason": "two lines matched one player"} for r in back.to_dict("records")]
            m = m[~dup]
    return m, pd.DataFrame(unmatched)
