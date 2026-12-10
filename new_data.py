# Script to take in new data and prepare it for feature engineering
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_spec  # noqa: E402
from data_collection.staging import load_skater_games  # noqa: E402

# Season used by the daily run. Features are computed per (player, season) and
# per (team, season), so the daily run only needs this season's games.
CURRENT_SEASON = 20262027


def main(mode: str = "daily", pp_mode: str | None = None) -> None:
    """mode="daily": keep only CURRENT_SEASON (fast daily run).
    mode="train": keep every season (training / evaluation build).
    pp_mode: override model_spec.PP_MODE (only for building comparison training sets).

    Reads the staged skater_game table (data_collection/staging.py), which
    replaces the eight box/pbp CSVs, their merges and the ARI->UTA patch.
    """
    if mode not in ("daily", "train"):
        raise ValueError(f"mode must be 'daily' or 'train', got {mode!r}")
    ROOT = Path(__file__).resolve().parent
    OUT = ROOT / "parquets"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pp_mode = pp_mode or model_spec.PP_MODE
    print(f"[{ts}] Starting new data pipeline ({mode}, PP convention: {pp_mode})...")

    # The daily run also loads last season: features are grouped by season, so this
    # only feeds the carry-over features (previous-season rates, days since last game).
    prev = (CURRENT_SEASON // 10000 - 1) * 10000 + CURRENT_SEASON // 10000
    seasons = [prev, CURRENT_SEASON] if mode == "daily" else None
    df = load_skater_games(seasons, pp_mode=pp_mode, extras=True)
    dups = df.duplicated(["game_id", "player_id"]).sum()
    if dups:
        raise RuntimeError(f"{dups} duplicate player-game rows in staged data")

    df.to_parquet(OUT / "player_data.parquet", index=False)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[{ts}] New data pipeline complete: {len(df)} rows saved to {OUT / 'player_data.parquet'}")


if __name__ == "__main__":
    main()
