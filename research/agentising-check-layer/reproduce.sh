#!/usr/bin/env bash
# Fetch data, run both configurations, print the summary, time one-sample scoring, redraw figures.
set -euo pipefail
cd "$(dirname "$0")"
[ -d data/skab ] || ./fetch_data.sh
python3 run_all.py > /dev/null
COMBINED=1 python3 run_all.py > /dev/null
python3 report.py
python3 bench.py
python3 figs2.py > /dev/null && echo "figures written to ./figures"
