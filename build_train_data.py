from datetime import datetime
import traceback
import time
from functools import partial

from sog import paths
from pathlib import Path

from sog.features.new_data import main as new_data
from sog.features.encode_categorical import main as encode_categorical
from sog.features.feat_eng_player import main as feature_engineering_player
from sog.features.team_strength_wins import main as team_strength_wins
from sog.features.team_strength_goals import main as team_strength_goals
from sog.features.misc_feats import main as misc_feats


def ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def run_step(name: str, func) -> None:
    print(f"[{ts()}] Starting step: {name}...")
    start = time.time()
    try:
        func()
        duration = time.time() - start
        print(f"[{ts()}] Completed step: {name} ({duration:.2f}s).")
    except Exception:
        print(f"[{ts()}] ERROR in step: {name}")
        traceback.print_exc()
        raise
    
    
TRAIN_DIR = paths.FEATURES_TRAIN


def main(out_dir: Path = TRAIN_DIR, pp_mode: str | None = None) -> None:
    """Build the full-history feature table for training/evaluation.

    Runs the same feature steps as the daily job (so training and serving rows
    are computed by the same code), but keeps every season and writes to
    data/features/train instead of data/features/daily. Don't run it while the 08:30 cron
    job is running: both use data/intermediate/ for step-to-step files.
    """
    run_step("New Data Collection", partial(new_data, mode="train", pp_mode=pp_mode))
    run_step("Categorical Encoding", encode_categorical)
    run_step("Feature Engineering - Player", feature_engineering_player)
    run_step("Team Strength - Wins", team_strength_wins)
    run_step("Team Strength - Goals", team_strength_goals)
    run_step("Miscellaneous Features", partial(misc_feats, out_dir=out_dir))

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(TRAIN_DIR), help="output dir (default data/features/train)")
    ap.add_argument("--pp-mode", choices=["legacy", "corrected"], default=None,
                    help="PP convention; default model_spec.PP_MODE")
    a = ap.parse_args()
    main(Path(a.out), a.pp_mode)