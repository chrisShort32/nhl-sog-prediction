from .collector import daily as collect_games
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
    failures = []

    # Every final regular-season or playoff game from the last 14 days that isn't
    # stored yet -> raw store -> staged tables. No playoffs switch needed.
    run_step("Collecting final games (schedule-driven, with backfill)", collect_games, failures=failures)

    run_step("Getting today's games", get_todays_games, failures=failures)

    run_step("Fetching betting lines", fetch_betting_lines, critical=False)

    run_step("Aggregating betting lines", aggregate_betting_lines, critical=False)

    if failures:
        raise RuntimeError(f"Data collection failed in: {', '.join(failures)}")

    print("\nData collection and processing complete.")

if __name__ == "__main__":
    main()
