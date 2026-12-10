# Script to take in new data and prepare it for feature engineering
from pathlib import Path
import pandas as pd
from datetime import datetime

# Season used by the daily run. Features are computed per (player, season) and
# per (team, season), so the daily run only needs this season's games.
CURRENT_SEASON = 20262027


def main(mode: str = "daily") -> None:
    """mode="daily": keep only CURRENT_SEASON (fast daily run).
    mode="train": keep every season (training / evaluation build)."""
    if mode not in ("daily", "train"):
        raise ValueError(f"mode must be 'daily' or 'train', got {mode!r}")
    ROOT = Path(__file__).resolve().parent
    DATA = ROOT / "data_collection"
    OUT = ROOT / "parquets"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[{ts}] Starting new data pipeline...")
    
    # Load data
    box_df = pd.read_csv(DATA / "2022-2026_box.csv")
    pbp_df = pd.read_csv(DATA / "2022-2026_pbp.csv")
    update_box_df = pd.read_csv(DATA / "update_box.csv")
    update_pbp_df = pd.read_csv(DATA / "update_pbp.csv")
    playoff_box_df = pd.read_csv(DATA / "playoff_box.csv")
    playoff_pbp_df = pd.read_csv(DATA / "playoff_pbp.csv")
    playoff_box_hist_df = pd.read_csv(DATA / "2022-2026_playoff_box.csv")
    playoff_pbp_hist_df = pd.read_csv(DATA / "2022-2026_playoff_pbp.csv")

    # Merge PBP and box
    df = pd.merge(
        box_df,
        pbp_df,
        on=["season", "game_id", "team_id", "player_id"],
        how="inner"
    )

    # Merge updated PBP and box
    update_df = pd.merge(
        update_box_df,
        update_pbp_df,
        on=["season", "game_id", "team_id", "player_id"],
        how="inner"
    )
    
    # Merge playoff box and PBP
    # Note that while there arent any instances of ARI in the current data set --
    # if we later decide to go further back than 2022 we may need to fix ARI in 
    # the same mannor as we do below for regular season games
    playoff_df = pd.merge(
        playoff_box_df,
        playoff_pbp_df,
        on=["season", "game_id", "team_id", "player_id"],
        how="inner"
    )
    playoff_df["is_playoffs"] = 1
    
    
    # ARI is a poverty franchise and hasnt made the playoffs in the last 5 years -- so we good
    playoff_hist_df = pd.merge(
        playoff_box_hist_df,
        playoff_pbp_hist_df,
        on=["season", "game_id", "team_id", "player_id"],
        how="inner"
    )
    playoff_hist_df["is_playoffs"] = 1

    # Fix team change Arizona Coyotes to Utah Mammoth
    df.loc[df["team_id"] == 53, ["team_id", "team"]] = [68, "UTA"]
    df.loc[df["opponent_id"] == 53, ["opponent_id", "opponent"]] = [68, "UTA"]
    df.loc[df["team_id"] == 59, ["team_id", "team"]] = [68, "UTA"]
    df.loc[df["opponent_id"] == 59, ["opponent_id", "opponent"]] = [68, "UTA"]

    # Combine dataframes
    df = pd.concat([df, update_df], ignore_index=True)
    df["is_playoffs"] = 0
    
    # Add playoffs to the df
    df = pd.concat([df, playoff_df, playoff_hist_df], ignore_index=True)

    # The current-playoffs files and the historical playoff files can contain the
    # same games (e.g. 2025-26 playoffs are in both). Duplicates get double-counted
    # in every rolling feature, so keep one row per player-game.
    n_before = len(df)
    df = df.drop_duplicates(subset=["game_id", "player_id"], keep="first")
    if len(df) < n_before:
        print(f"[{ts}] Dropped {n_before - len(df)} duplicate player-game rows across source files.")

    if mode == "daily":
        df = df[df["season"] == CURRENT_SEASON].copy()

    # Save to parquet
    df.to_parquet(OUT / "player_data.parquet", index=False)
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[{ts}] New data pipeline complete. Data saved to {OUT / 'player_data.parquet'}")
    
if __name__ == "__main__":
    main()