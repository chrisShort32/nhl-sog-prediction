"""One-off: copy the legacy cache folders into the raw store (raw_store.py).

The legacy folders are only read, never changed. Every written file is read
back and compared with the source JSON; any mismatch stops the run.
Safe to re-run: games already in the store with identical content are skipped.

    python -m data_collection.migrate_raw_cache
"""
import json
from pathlib import Path

from . import raw_store

BASE = Path(__file__).resolve().parent
LEGACY_DIRS = ["game_cache_2022_2026", "update_game_cache",
               "playoff_game_cache_2022_2025", "playoff_game_cache"]
LEGACY_ENDPOINTS = {"boxscore": "boxscore", "play-by-play": "play-by-play"}


def main() -> None:
    written = skipped = 0
    for d in LEGACY_DIRS:
        n_dir = 0
        for p in sorted((BASE / d).iterdir()):
            parts = p.name.split("_", 1)
            if len(parts) != 2 or parts[1] not in LEGACY_ENDPOINTS or not parts[0].isdigit():
                continue  # .DS_Store, .ipynb_checkpoints, ...
            gid, endpoint = parts[0], LEGACY_ENDPOINTS[parts[1]]
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("gameState") not in raw_store.FINAL_STATES:
                raise SystemExit(f"{p} is not final (gameState={data.get('gameState')}); not migrating")
            if raw_store.exists(gid, endpoint):
                if raw_store.read(gid, endpoint) != data:
                    raise SystemExit(f"{gid} {endpoint}: store differs from {p}")
                skipped += 1
                continue
            raw_store.write(gid, endpoint, data)
            if raw_store.read(gid, endpoint) != data:
                raise SystemExit(f"{gid} {endpoint}: read-back mismatch")
            written += 1
            n_dir += 1
        print(f"{d}: {n_dir} files written")
    print(f"done: {written} written, {skipped} already present and identical")


if __name__ == "__main__":
    main()
