import sys
import pandas as pd
from pathlib import Path
from datetime import datetime

from sog import model_spec, paths

# Model used for daily predictions. Change this (and nothing else) to deploy a new version.
MODEL_VERSION = "v9"


def main() -> None:
    ART_DIR = paths.model_dir(MODEL_VERSION)
    LATEST = paths.FEATURES_DAILY / "player_latest.parquet"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[{ts}] Starting today's prediction process (model {MODEL_VERSION})...")

    bundle = model_spec.load_model(ART_DIR)
    model_pp = bundle["meta"].get("pp_mode", "legacy")  # v8 predates the field and used legacy counts
    if model_pp != model_spec.PP_MODE:
        raise RuntimeError(f"Model {MODEL_VERSION} was trained with pp_mode={model_pp!r} but the "
                           f"pipeline builds features with model_spec.PP_MODE={model_spec.PP_MODE!r}")

    # Tonight's rows are the skeleton rows added by inject_slate.py: one per player
    # on each team playing today, with features built by the same code as training
    # (rolling stats through last night, tonight's opponent / home / rest / records).
    player_latest = pd.read_parquet(LATEST)
    tonight = player_latest[player_latest["is_skeleton"].fillna(False).astype(bool)].copy()
    if tonight.empty:
        print(f"[{ts}] No games on today's slate. Nothing to predict.")
        return

    for k, p in model_spec.predict_bundle(bundle, tonight).items():
        tonight[f"p_ge{k}"] = p
    tonight["expected_sog"] = model_spec.predict_mean(bundle, tonight).round(3)
    tonight["model_version"] = MODEL_VERSION

    # --- write output ---
    today_str = datetime.now().strftime("%Y%m%d")
    out_path = paths.PREDICTIONS / f"preds_{today_str}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_cols = ["game_id", "player_id", "player_name", "team", "opponent", "is_home",
                "p_ge2", "p_ge3", "p_ge4", "p_ge5", "expected_sog", "model_version"]
    tonight[out_cols].to_csv(out_path, index=False)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[{ts}] Predicted {len(tonight)} players in {tonight['game_id'].nunique()} games. Saved to {out_path}")


if __name__ == "__main__":
    main()
