#!/usr/bin/env bash
# Cron runs this hourly (08:30-22:30). It does real work once a day: the first attempt after
# 08:30, or the first one after the machine wakes up if it was off/asleep at 08:30.
# A success writes logs/daily_done_YYYYMMDD; failures retry next hour, at most 3 attempts a day.
set -euo pipefail

# Ensure correct working directory
cd /home/blumpkin/pipeline

today=$(date +%Y%m%d)
done_marker="logs/daily_done_${today}"
attempts_file="logs/daily_attempts_${today}"
[[ -e "$done_marker" ]] && exit 0
attempts=$(cat "$attempts_file" 2>/dev/null || echo 0)
if (( attempts >= 3 )); then
  if (( attempts == 3 )); then
    echo "[$(date +%Y%m%d_%H%M%S)] Daily job failed 3 times today; giving up until tomorrow."
    echo 4 > "$attempts_file"
  fi
  exit 0
fi
echo $((attempts + 1)) > "$attempts_file"

# Load env vars (API keys)
source /home/blumpkin/.bashrc

# Activate venv
source /home/blumpkin/venv/bin/activate

# Run pipeline
python -u daily_run.py
touch "$done_marker"
# keep the last ~60 marker files
find logs \( -name 'daily_done_*' -o -name 'daily_attempts_*' -o -name 'pregame_fetched_*' \) | sort | head -n -60 | xargs -r rm -f
