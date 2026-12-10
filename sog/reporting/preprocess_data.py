import pandas as pd
from pathlib import Path

from sog import paths
from sog.collection.staging import load_skater_games

OUT = paths.DASHBOARD_LATEST
# Output keeps the old player_latest_v6.parquet name so the dashboard reader is unchanged.
V6_DATA = paths.FEATURES_DAILY / "player_latest.parquet"

def preprocess_data():
    # Staged skater-game table (ARI/UTA already remapped). Dashboard stats use the
    # corrected power-play counts: they are displayed numbers, not model inputs.
    df = load_skater_games(pp_mode="corrected")
    df = df[df["season"] > 20242025].copy()
    df["logo_path_dark"] = "dashboard_data/team_logos/" + df["team"] + "_dark.svg"
    df["logo_path"] = "dashboard_data/team_logos/" + df["team"] + ".svg"
    
    
    df.to_parquet(OUT / "processed_player_data.parquet")
    print(f"Processed {len(df)} rows and saved to processed_player_data.parquet")


    v6_df = pd.read_parquet(V6_DATA)
    v6_df.to_parquet(OUT / "player_latest_v6.parquet", index=False)
    print(f"Copied {len(v6_df)} rows from features/daily/player_latest.parquet to player_latest_v6.parquet")

    try:
        todays_games = pd.read_csv(paths.SLATE_FILE)
    except pd.errors.EmptyDataError:
        todays_games = pd.DataFrame()
        print("No games today — CSV is empty")
    todays_games.to_parquet(OUT / "todays_games.parquet")

if __name__ == "__main__":
    preprocess_data()