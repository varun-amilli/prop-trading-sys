# ~/Documents/PycharmProjects/QTS/scripts/run_daily_update.sh

#!/bin/bash
# QTS Daily Update Wrapper
# Run this via cron after market close

# Change to project directory
cd /home/mills/Documents/PycharmProjects/QTS

# Activate virtual environment and run update
source jupyter-env/bin/activate  # or venv/bin/activate
python scripts/daily_update.py >> logs/cron_daily_update.log 2>&1

# Exit with Python's exit code
exit $?
