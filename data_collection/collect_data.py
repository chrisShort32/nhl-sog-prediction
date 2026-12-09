from .the_big_loop import process_all_games as fetch_game_data
from .parse_box_score import main as parse_box_scores
from .parse_play_by_play import main as parse_play_by_plays
from .get_todays_games import get_games as get_todays_games
from .get_lines import main as fetch_betting_lines
from .aggregate_lines import main as aggregate_betting_lines


def run_step(name, func, *args, critical=True, failures=None):
    """Run one collection step.

    Critical steps (game data, today's slate) record the failure so main() can
    stop the job: predicting on stale data silently is worse than not running.
    Non-critical steps (betting lines) only warn; predictions are still useful
    without them.
    """
    print(f"\n--- {name} ---")
    try:
        func(*args)
    except Exception as e:
        level = "ERROR" if critical else "WARNING"
        print(f"{level} during {name}: {type(e).__name__}: {e}")
        if critical and failures is not None:
            failures.append(name)


def main():
    playoffs = False ## flip when playoffs start
    failures = []

    run_step("Processing yesterdays game data", fetch_game_data, playoffs, failures=failures)

    run_step("Parsing boxscore data", parse_box_scores, playoffs, failures=failures)

    run_step("Parsing play-by-play data", parse_play_by_plays, playoffs, failures=failures)

    run_step("Getting today's games", get_todays_games, failures=failures)

    run_step("Fetching betting lines", fetch_betting_lines, critical=False)

    run_step("Aggregating betting lines", aggregate_betting_lines, critical=False)

    if failures:
        raise RuntimeError(f"Data collection failed in: {', '.join(failures)}")

    print("\nData collection and processing complete.")

if __name__ == "__main__":
    main()
