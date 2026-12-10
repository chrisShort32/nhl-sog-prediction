#!/usr/bin/env bash
# Hourly cron entry: pre-game betting lines (does real work once a day, 2h before first puck).
set -euo pipefail
cd /home/blumpkin/pipeline
source /home/blumpkin/.bashrc
source /home/blumpkin/venv/bin/activate
python -u pregame_lines.py
