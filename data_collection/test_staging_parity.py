"""Parity tests for the staged skater_game table (legacy PP convention).

1. CODE parity (must pass): the legacy parsers (parse_box_score.py,
   parse_play_by_play.py) run over the current legacy cache folders must give
   exactly the staged rows, every column of every row.
2. DATA drift (report only): the same comparison against the legacy CSVs. The
   2025-26 games in game_cache_2022_2026 were re-written after
   2022-2026_box.csv was built (NHL stat corrections), so those CSV rows are stale.

    python -m data_collection.test_staging_parity
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .staging import PP_COUNT_COLUMNS, SKATER_COLUMNS, read_table

DC = Path(__file__).resolve().parent
SOURCES = [("2022-2026_box.csv", "2022-2026_pbp.csv"), ("update_box.csv", "update_pbp.csv"),
           ("2022-2026_playoff_box.csv", "2022-2026_playoff_pbp.csv"), ("playoff_box.csv", "playoff_pbp.csv")]
KEY = ["season", "game_id", "team_id", "player_id"]


def legacy_frame() -> pd.DataFrame:
    parts = [pd.read_csv(DC / b).merge(pd.read_csv(DC / p), on=KEY, how="inner") for b, p in SOURCES]
    return pd.concat(parts, ignore_index=True).drop_duplicates(["game_id", "player_id"])


LEGACY_CACHES = ["game_cache_2022_2026", "update_game_cache", "playoff_game_cache_2022_2025", "playoff_game_cache"]


def legacy_parsers_frame() -> pd.DataFrame:
    """Run the old parser functions in memory over the current legacy caches."""
    from . import parse_box_score as pb, parse_play_by_play as pp
    box_rows, pbp_rows = [], []
    for d in LEGACY_CACHES:
        cache = DC / d
        for gid in pb.gather_game_ids(cache):
            box_rows += pb.get_boxscore_data(gid, cache)
            pbp = pp.get_pbp_data(gid, cache)
            pbp_rows += list(pp.scrape_plays(pbp, pp.player_info(pbp), []).values())
    box, pbp = pd.DataFrame(box_rows), pd.DataFrame(pbp_rows)
    for df in (box, pbp):
        for c in ("season", "game_id", "player_id", "team_id"):
            df[c] = pd.to_numeric(df[c]).astype("int64")
    return box.merge(pbp, on=KEY, how="inner").drop_duplicates(["game_id", "player_id"])


def staged_frame_legacy_pp() -> pd.DataFrame:
    st = read_table("skater_game")
    st = st.drop(columns=PP_COUNT_COLUMNS).rename(columns={f"legacy_{c}": c for c in PP_COUNT_COLUMNS})
    return st[SKATER_COLUMNS]


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    m = a.merge(b, on=["game_id", "player_id"], how="outer", suffixes=("_a", "_b"), indicator=True)
    res = {"rows_a": len(a), "rows_b": len(b), "only_a": int((m._merge == "left_only").sum()),
           "only_b": int((m._merge == "right_only").sum()), "diff": {}}
    m = m[m._merge == "both"]
    for c in SKATER_COLUMNS:
        if c in ("game_id", "player_id"):
            continue
        x, y = m[f"{c}_a"], m[f"{c}_b"]
        xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
        if xn.notna().all() and yn.notna().all():
            bad = ~np.isclose(xn.astype(float), yn.astype(float))
        else:
            bad = ~((x.astype(str) == y.astype(str)) | (x.isna() & y.isna()))
        if bad.any():
            res["diff"][c] = int(bad.sum())
    return res


def main() -> None:
    staged = staged_frame_legacy_pp()
    r = compare(legacy_parsers_frame(), staged)
    print("1) legacy parsers on current cache vs staged:", r)
    ok = r["only_a"] == 0 and r["only_b"] == 0 and not r["diff"]
    print("   CODE PARITY OK" if ok else "   CODE PARITY FAILED")
    d = compare(legacy_frame(), staged)
    print("2) legacy CSVs vs staged (stale-CSV drift, informational):", d)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
