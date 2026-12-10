"""Immutable store of raw NHL API responses.

Layout: pipeline/data/raw/nhl/<season>/<game_type>/<game_id>_<endpoint>.json.gz
  season     e.g. 20262027 (derived from the game id: 2026xxxxxx -> 20262027)
  game_type  02 = regular season, 03 = playoffs (digits 5-6 of the game id)
  endpoint   boxscore | play-by-play | shiftcharts

Files are written atomically (temp file + rename) so a crash never leaves a
half-written response, and are only ever written for games in a final state.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Iterator

RAW_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw" / "nhl"
ENDPOINTS = ("boxscore", "play-by-play", "shiftcharts")
FINAL_STATES = {"OFF", "FINAL"}
_NAME = re.compile(r"^(\d{10})_(boxscore|play-by-play|shiftcharts)\.json\.gz$")


def season_of(game_id: int | str) -> str:
    y = int(str(game_id)[:4])
    return f"{y}{y + 1}"


def game_type_of(game_id: int | str) -> str:
    return str(game_id)[4:6]


def path_for(game_id: int | str, endpoint: str, root: Path = RAW_ROOT) -> Path:
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unknown endpoint {endpoint!r}")
    gid = str(game_id)
    return root / season_of(gid) / game_type_of(gid) / f"{gid}_{endpoint}.json.gz"


def exists(game_id, endpoint, root: Path = RAW_ROOT) -> bool:
    return path_for(game_id, endpoint, root).exists()


def read(game_id, endpoint, root: Path = RAW_ROOT) -> dict:
    with gzip.open(path_for(game_id, endpoint, root), "rt", encoding="utf-8") as f:
        return json.load(f)


def write(game_id, endpoint, data: dict, root: Path = RAW_ROOT) -> Path:
    target = path_for(game_id, endpoint, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write(json.dumps(data, separators=(",", ":")).encode("utf-8"))
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target


def iter_game_ids(endpoint: str = "boxscore", season: str | None = None,
                  game_type: str | None = None, root: Path = RAW_ROOT) -> Iterator[str]:
    """Game ids that have a stored response for `endpoint`, sorted."""
    pattern = f"{season or '*'}/{game_type or '*'}/*_{endpoint}.json.gz"
    for p in sorted(root.glob(pattern)):
        m = _NAME.match(p.name)
        if m:
            yield m.group(1)
