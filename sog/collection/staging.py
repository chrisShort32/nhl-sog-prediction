"""Parse the raw store (raw_store.py) into staged Parquet tables.

Tables, one Parquet file per season under pipeline/data/staged/<table>/<season>.parquet:
  games        one row per game: teams, scores, shots, venue, start, last period type,
               gameState (the manifest: "which games do we have, in what state")
  skater_game  one row per skater per game. Same columns as the legacy
               box CSV merged with the play-by-play CSV (see SKATER_COLUMNS), plus
               the power-play counts in both conventions (see below)
  goalie_game  one row per goalie per game (starter, TOI, shots/saves by strength)
  skater_toi   one row per skater per game with a stored shift chart: total, EV, PP,
               PK and empty-net TOI in seconds (shift_toi.py)
  shot_events  one row per shot attempt (SOG, miss, block, goal) with shooter, goalie,
               coordinates, shot type, situationCode and the shooter's strength state

Power-play conventions in skater_game:
  pp_* / pk_*          CORRECTED: strength from situationCode skater counts, with a
                       pulled goalie's extra attacker not counted as a power play
  legacy_pp_* / ...    the old parse_play_by_play.py rules (hard-coded code list), kept
                       so models trained on them keep getting the same inputs until retrained

    python -m sog.collection.staging --season 20262027      # one season
    python -m sog.collection.staging --all                  # every season in the raw store
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd

from . import raw_store

from sog import paths

STAGED_ROOT = paths.STAGED
PARSER_VERSION = 1

BOX_COLUMNS = [
    "season", "game_id", "game_date", "player_id", "name", "position", "team_id", "team",
    "team_logo", "opponent_id", "opponent", "opponent_logo", "is_home", "shots_on_goal",
    "blocked_shots", "goals", "assists", "points", "plus_minus", "power_play_goals", "hits",
    "pim", "toi", "shifts", "giveaways", "takeaways", "team_shots", "team_goals",
    "team_shots_against", "team_goals_against", "team_win", "team_otl", "team_loss",
    "opponent_win", "opponent_otl", "opponent_loss", "venue_location", "venue", "start_time_UTC",
]
PP_COUNT_COLUMNS = ["on_pp", "on_pk", "pp_shots", "pp_shots_blocked", "pp_shots_missed",
                    "pp_attempts_total", "pk_shots", "pk_shots_blocked", "pk_shots_missed",
                    "pk_attempts_total"]
PBP_COLUMNS = ["first_name", "last_name", "player_name", "sweater_number", "headshot_url",
               "shot_attempts_total", "shot_attempts_blocked", "shot_attempts_missed",
               "hits_taken"] + PP_COUNT_COLUMNS
# Exactly the columns new_data.py used to get from merging the box and pbp CSVs.
SKATER_COLUMNS = BOX_COLUMNS + PBP_COLUMNS

SHOT_TYPES = {"shot-on-goal", "missed-shot", "blocked-shot", "goal"}
LEGACY_HOME_PP = {"1451", "1351", "1560"}
LEGACY_AWAY_PP = {"1541", "1531", "0651"}


# ------------------------------------------------------------------ helpers
def _toi_seconds(s):
    try:
        m, sec = str(s).split(":")
        return int(m) * 60 + int(sec)
    except Exception:
        return None


def _saves_shots(s):
    """'12/14' -> (12, 14)"""
    try:
        a, b = str(s).split("/")
        return int(a), int(b)
    except Exception:
        return None, None


def strength(situation_code, home: bool) -> str:
    """Strength state from the shooting team's point of view.

    situationCode digits: away goalie in net (1/0), away skaters, home skaters,
    home goalie in net (1/0). A pulled goalie's extra attacker is not a power play.
    Returns 'pp', 'pk', 'ev', or 'en' when the opposing net is empty.
    """
    if not situation_code or len(str(situation_code)) != 4 or not str(situation_code).isdigit():
        return "ev"
    ag, as_, hs, hg = (int(c) for c in str(situation_code))
    h_sk = hs - (1 if hg == 0 else 0)
    a_sk = as_ - (1 if ag == 0 else 0)
    own, opp = (h_sk, a_sk) if home else (a_sk, h_sk)
    opp_goalie_in = ag if home else hg
    if own > opp:
        return "pp"
    if own < opp:
        return "pk"
    return "en" if opp_goalie_in == 0 else "ev"


# ------------------------------------------------------------------ boxscore
def parse_box(box: dict) -> tuple[dict, list[dict], list[dict]]:
    """-> (games row, skater box rows, goalie rows). Mirrors parse_box_score.py."""
    period_type = box.get("periodDescriptor", {}).get("periodType")
    is_so, is_ot = period_type == "SO", period_type == "OT"
    gid = box.get("id")
    season = box.get("season")
    game_date = box.get("gameDate")
    meta = {"venue_location": box.get("venueLocation", {}).get("default"),
            "venue": box.get("venue", {}).get("default"),
            "start_time_UTC": box.get("startTimeUTC")}

    team = {}
    for side, other in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam")):
        t, o = box.get(side, {}), box.get(other, {})
        ts, os_ = t.get("score", 0), o.get("score", 0)
        lost = ts < os_
        team[side] = dict(
            id=t.get("id"), abbrev=t.get("abbrev"), logo=t.get("darkLogo"), score_box=ts,
            sog=t.get("sog", 0), sog_against=o.get("sog"), opp_id=o.get("id"), opp=o.get("abbrev"),
            opp_logo=o.get("logo"),
            win=int(not lost), otl=int(lost and (is_ot or is_so)), loss=int(lost and not (is_ot or is_so)),
            opp_win=int(lost), opp_otl=int((not lost) and (is_ot or is_so)), opp_loss=int((not lost) and not (is_ot or is_so)),
        )
    if is_so:
        true = min(team["homeTeam"]["score_box"], team["awayTeam"]["score_box"])
        team["homeTeam"]["score_true"] = team["awayTeam"]["score_true"] = true
    else:
        for s in team.values():
            s["score_true"] = s["score_box"]

    game = dict(game_id=gid, season=season, game_type=box.get("gameType"), game_date=game_date,
                start_time_utc=box.get("startTimeUTC"), venue=meta["venue"], venue_location=meta["venue_location"],
                venue_utc_offset=box.get("venueUTCOffset"),
                home_team_id=team["homeTeam"]["id"], home_team=team["homeTeam"]["abbrev"],
                away_team_id=team["awayTeam"]["id"], away_team=team["awayTeam"]["abbrev"],
                home_score=team["homeTeam"]["score_box"], away_score=team["awayTeam"]["score_box"],
                home_sog=team["homeTeam"]["sog"], away_sog=team["awayTeam"]["sog"],
                last_period_type=period_type, game_state=box.get("gameState"),
                parser_version=PARSER_VERSION)

    skaters, goalies = [], []
    for side in ("homeTeam", "awayTeam"):
        t = team[side]
        other = team["awayTeam" if side == "homeTeam" else "homeTeam"]
        is_home = int(side == "homeTeam")
        players = box.get("playerByGameStats", {}).get(side, {})
        for group in ("forwards", "defense"):
            for p in players.get(group, []):
                pid = p.get("playerId")
                if not pid:
                    continue
                skaters.append({
                    "season": season, "game_id": gid, "game_date": game_date, "player_id": pid,
                    "name": p["name"]["default"], "position": p.get("position"),
                    "team_id": t["id"], "team": t["abbrev"], "team_logo": t["logo"],
                    "opponent_id": t["opp_id"], "opponent": t["opp"], "opponent_logo": t["opp_logo"],
                    "is_home": is_home, "shots_on_goal": p.get("sog", 0), "blocked_shots": p.get("blockedShots", 0),
                    "goals": p.get("goals", 0), "assists": p.get("assists", 0), "points": p.get("points", 0),
                    "plus_minus": p.get("plusMinus", 0), "power_play_goals": p.get("powerPlayGoals", 0),
                    "hits": p.get("hits", 0), "pim": p.get("pim", 0), "toi": p.get("toi", 0),
                    "shifts": p.get("shifts", 0), "giveaways": p.get("giveaways", 0), "takeaways": p.get("takeaways", 0),
                    "team_shots": t["sog"], "team_goals": t["score_true"], "team_shots_against": t["sog_against"],
                    "team_goals_against": other["score_true"],
                    "team_win": t["win"], "team_otl": t["otl"], "team_loss": t["loss"],
                    "opponent_win": t["opp_win"], "opponent_otl": t["opp_otl"], "opponent_loss": t["opp_loss"],
                    **meta,
                })
        for g in players.get("goalies", []):
            es_sv, es_sa = _saves_shots(g.get("evenStrengthShotsAgainst"))
            pp_sv, pp_sa = _saves_shots(g.get("powerPlayShotsAgainst"))
            sh_sv, sh_sa = _saves_shots(g.get("shorthandedShotsAgainst"))
            goalies.append({
                "season": season, "game_id": gid, "game_date": game_date, "player_id": g.get("playerId"),
                "name": g.get("name", {}).get("default"), "team_id": t["id"], "team": t["abbrev"],
                "opponent_id": t["opp_id"], "opponent": t["opp"], "is_home": is_home,
                "starter": g.get("starter"), "toi_seconds": _toi_seconds(g.get("toi")),
                "shots_against": g.get("shotsAgainst"), "saves": g.get("saves"),
                "goals_against": g.get("goalsAgainst"),
                "es_shots_against": es_sa, "es_saves": es_sv, "pp_shots_against": pp_sa, "pp_saves": pp_sv,
                "sh_shots_against": sh_sa, "sh_saves": sh_sv,
                "es_goals_against": g.get("evenStrengthGoalsAgainst"), "pp_goals_against": g.get("powerPlayGoalsAgainst"),
                "sh_goals_against": g.get("shorthandedGoalsAgainst"), "pim": g.get("pim"),
                "decision": g.get("decision"),
            })
    return game, skaters, goalies


# ------------------------------------------------------------------ play-by-play
def _zero_counts():
    return {c: 0 for c in ["shot_attempts_total", "shot_attempts_blocked", "shot_attempts_missed",
                           "hits_taken"] + PP_COUNT_COLUMNS + [f"legacy_{c}" for c in PP_COUNT_COLUMNS]}


def _add_pp(row, prefix, state, kind):
    """state in pp/pk/ev; kind in shot/blocked/missed (goal counts as 'shot', as before)."""
    if state not in ("pp", "pk"):
        return
    suffix = {"shot": "shots", "blocked": "shots_blocked", "missed": "shots_missed"}[kind]
    row[f"{prefix}{state}_{suffix}"] += 1
    row[f"{prefix}{state}_attempts_total"] += 1
    row[f"{prefix}on_{state}"] = 1


def parse_pbp(pbp: dict) -> tuple[list[dict], list[dict]]:
    """-> (skater pbp rows, shot events). Shot/attempt counts mirror parse_play_by_play.py."""
    gid, season = pbp.get("id"), pbp.get("season")
    home_id, away_id = pbp["homeTeam"]["id"], pbp["awayTeam"]["id"]
    players = {}
    for r in pbp.get("rosterSpots", []):
        if r.get("positionCode") == "G":
            continue
        pid = r.get("playerId")
        first, last = r["firstName"]["default"], r["lastName"]["default"]
        players[pid] = {"season": season, "game_id": gid, "team_id": r.get("teamId"), "player_id": pid,
                        "first_name": first, "last_name": last, "player_name": f"{first} {last}",
                        "sweater_number": r.get("sweaterNumber"), "headshot_url": r.get("headshot"),
                        **_zero_counts()}

    events = []
    legacy_home_pp = legacy_away_pp = False  # legacy state machine (see staging docstring)
    for e in pbp.get("plays", []):
        pd_ = e.get("periodDescriptor", {})
        if pd_.get("periodType") == "SO":
            continue
        sc = e.get("situationCode")
        # legacy rules: the matching flag is set, but the other flag is only reset on a
        # non-PP code, reproducing parse_play_by_play.py exactly
        if sc in LEGACY_HOME_PP:
            legacy_home_pp = True
        elif sc in LEGACY_AWAY_PP:
            legacy_away_pp = True
        else:
            legacy_home_pp = legacy_away_pp = False

        etype = e.get("typeDescKey")
        d = e.get("details") or {}
        if etype == "hit":
            h = d.get("hitteePlayerId")
            if h in players:
                players[h]["hits_taken"] += 1
            continue
        if etype not in SHOT_TYPES:
            continue
        shooter = d.get("scoringPlayerId") if etype == "goal" else d.get("shootingPlayerId")
        shooter_team = players[shooter]["team_id"] if shooter in players else None
        is_home = shooter_team == home_id if shooter_team is not None else None
        state = strength(sc, bool(is_home)) if is_home is not None else None
        tip = e.get("timeInPeriod") or "0:00"
        events.append({
            "season": season, "game_id": gid, "event_id": e.get("eventId"), "sort_order": e.get("sortOrder"),
            "period": pd_.get("number"), "period_type": pd_.get("periodType"),
            "time_in_period_s": _toi_seconds(tip), "event_type": etype, "shooter_id": shooter,
            "shooter_team_id": shooter_team, "shooter_is_home": is_home,
            "goalie_id": d.get("goalieInNetId"), "blocker_id": d.get("blockingPlayerId"),
            "shot_type": d.get("shotType"), "x": d.get("xCoord"), "y": d.get("yCoord"),
            "zone": d.get("zoneCode"), "miss_reason": d.get("reason") if etype == "missed-shot" else None,
            "situation_code": sc, "strength": state, "is_goal": etype == "goal",
        })
        if shooter not in players:
            continue  # goalie / unknown shooter: not a skater row (legacy logged these)
        row = players[shooter]
        kind = {"blocked-shot": "blocked", "missed-shot": "missed"}.get(etype, "shot")
        row["shot_attempts_total"] += 1
        if kind == "blocked":
            row["shot_attempts_blocked"] += 1
        elif kind == "missed":
            row["shot_attempts_missed"] += 1
        # corrected
        _add_pp(row, "", "pk" if state == "pk" else ("pp" if state == "pp" else "ev"), kind)
        # legacy
        lstate = "ev"
        if legacy_home_pp:
            lstate = "pp" if row["team_id"] == home_id else ("pk" if row["team_id"] == away_id else "ev")
        elif legacy_away_pp:
            lstate = "pp" if row["team_id"] == away_id else ("pk" if row["team_id"] == home_id else "ev")
        _add_pp(row, "legacy_", lstate, kind)
    return list(players.values()), events


# ------------------------------------------------------------------ season build
def build_season(season: str) -> dict[str, pd.DataFrame]:
    from .shift_toi import toi_by_strength
    games, skaters, goalies, shots, tois = [], [], [], [], []
    for gid in raw_store.iter_game_ids("boxscore", season=season):
        box = raw_store.read(gid, "boxscore")
        if box.get("gameState") not in raw_store.FINAL_STATES:
            continue
        if not raw_store.exists(gid, "play-by-play"):
            raise RuntimeError(f"{gid}: boxscore stored without play-by-play")
        g, sk_box, gl = parse_box(box)
        pbp = raw_store.read(gid, "play-by-play")
        # goalie identity (full name, number, headshot) comes from the play-by-play roster
        roster = {r.get("playerId"): r for r in pbp.get("rosterSpots", []) if r.get("positionCode") == "G"}
        for row in gl:
            r = roster.get(row["player_id"], {})
            row["first_name"] = (r.get("firstName") or {}).get("default")
            row["last_name"] = (r.get("lastName") or {}).get("default")
            row["player_name"] = f"{row['first_name']} {row['last_name']}" if row["first_name"] else row["name"]
            row["sweater_number"] = r.get("sweaterNumber")
            row["headshot_url"] = r.get("headshot")
        sk_pbp, ev = parse_pbp(pbp)
        if raw_store.exists(gid, "shiftcharts"):
            t = toi_by_strength(raw_store.read(gid, "shiftcharts"), pbp)
            if len(t):
                t.insert(0, "game_id", int(gid))
                t.insert(0, "season", int(season))
                tois.append(t)
        games.append(g); goalies += gl; shots += ev
        pbp_by_key = {(r["team_id"], r["player_id"]): r for r in sk_pbp}
        for r in sk_box:  # inner join on team + player, as new_data.py did
            p = pbp_by_key.get((r["team_id"], r["player_id"]))
            if p is not None:
                skaters.append({**r, **{k: v for k, v in p.items() if k not in ("season", "game_id", "team_id", "player_id")}})
    out = {"games": pd.DataFrame(games), "skater_game": pd.DataFrame(skaters),
           "goalie_game": pd.DataFrame(goalies), "shot_events": pd.DataFrame(shots),
           "skater_toi": pd.concat(tois, ignore_index=True) if tois else pd.DataFrame(
               columns=["season", "game_id", "player_id", "team_id", "toi_total_s", "toi_ev_s",
                        "toi_pp_s", "toi_pk_s", "toi_en_s", "n_shifts"])}
    for df in out.values():
        for c in ("season", "game_id", "player_id", "team_id", "opponent_id"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c]).astype("int64")
    return out


def write_table(df: pd.DataFrame, table: str, season: str, root: Path = STAGED_ROOT) -> Path:
    target = root / table / f"{season}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target


def stage_season(season: str) -> dict[str, int]:
    tables = build_season(season)
    for name, df in tables.items():
        write_table(df, name, season)
    return {k: len(v) for k, v in tables.items()}


def read_table(table: str, seasons: list[str] | None = None, root: Path = STAGED_ROOT) -> pd.DataFrame:
    files = sorted((root / table).glob("*.parquet"))
    if seasons is not None:
        files = [f for f in files if f.stem in {str(s) for s in seasons}]
    if not files:
        raise FileNotFoundError(f"no staged files for {table} {seasons or ''}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# Arizona Coyotes (53) and Utah Hockey Club (59) are mapped to Utah Mammoth (68).
TEAM_REMAP = {53: (68, "UTA"), 59: (68, "UTA")}


# Same-game inputs for the strength-based features (features_v3.py). They are
# post-game stats and are listed in model_spec.SAME_GAME_COLS.
EXTRA_COLUMNS = ["sg_toi_ev_s", "sg_toi_pp_s", "sg_toi_pk_s", "sg_toi_en_s",
                 "sg_ev_att", "sg_ev_sog", "sg_pp_att", "sg_pp_sog"]


def _strength_extras(seasons) -> pd.DataFrame:
    """Per player-game strength TOI (shift charts) and attempts/SOG by strength (shot events)."""
    key = ["game_id", "player_id"]
    sel = None if seasons is None else [str(s) for s in seasons]
    toi = read_table("skater_toi", sel)[key + ["toi_ev_s", "toi_pp_s", "toi_pk_s", "toi_en_s"]]
    toi = toi.rename(columns={c: f"sg_{c}" for c in ["toi_ev_s", "toi_pp_s", "toi_pk_s", "toi_en_s"]})
    ev = read_table("shot_events", sel)
    ev = ev[ev["shooter_id"].notna()].copy()
    ev["player_id"] = ev["shooter_id"].astype("int64")
    ev["sog"] = ev["event_type"].isin(["shot-on-goal", "goal"]).astype(int)
    ev["att"] = 1
    agg = ev.pivot_table(index=key, columns="strength", values=["att", "sog"], aggfunc="sum", fill_value=0)
    out = pd.DataFrame(index=agg.index)
    for st in ("ev", "pp"):
        for v in ("att", "sog"):
            out[f"sg_{st}_{v}"] = agg[(v, st)] if (v, st) in agg.columns else 0
    return toi.merge(out.reset_index(), on=key, how="outer")


def load_skater_games(seasons: list[int] | None = None, pp_mode: str = "corrected",
                      extras: bool = False) -> pd.DataFrame:
    """One row per skater per game: the columns the feature pipeline expects
    (SKATER_COLUMNS) plus is_playoffs. Replaces the box+pbp CSV merges.

    seasons: e.g. [20262027]; None = every staged season.
    pp_mode: "corrected" or "legacy" PP/PK counting (see module docstring). It must
             match the convention the model in use was trained on (model_spec.PP_MODE).
    extras: also attach EXTRA_COLUMNS (NaN TOI where no shift chart exists; attempt
            and SOG counts by strength are 0 when the player had none).
    """
    if pp_mode not in ("corrected", "legacy"):
        raise ValueError(pp_mode)
    df = read_table("skater_game", None if seasons is None else [str(s) for s in seasons])
    if pp_mode == "legacy":
        df = df.drop(columns=PP_COUNT_COLUMNS).rename(columns={f"legacy_{c}": c for c in PP_COUNT_COLUMNS})
    df = df[SKATER_COLUMNS].copy()
    for old, (new, abbrev) in TEAM_REMAP.items():
        df.loc[df["team_id"] == old, ["team_id", "team"]] = [new, abbrev]
        df.loc[df["opponent_id"] == old, ["opponent_id", "opponent"]] = [new, abbrev]
    df["is_playoffs"] = (df["game_id"].astype(str).str[4:6] == "03").astype(int)
    if extras:
        x = _strength_extras(seasons)
        df = df.merge(x, on=["game_id", "player_id"], how="left")
        for c in ["sg_ev_att", "sg_ev_sog", "sg_pp_att", "sg_pp_sog"]:
            df[c] = df[c].fillna(0).astype("int64")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--season")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()
    seasons = sorted({p.name for p in raw_store.RAW_ROOT.iterdir() if p.is_dir()}) if args.all else [args.season]
    for s in seasons:
        print(s, stage_season(s))


if __name__ == "__main__":
    main()
