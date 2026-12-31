#!/usr/bin/env bash
# Builds the Nordschleife from the survey's data and puts it into the game: build.sh [first script to run, e.g. rails.py]
# About a quarter of an hour on four cores, once the data is here (download.py: 7 GB from a slow server).
# Data and libraries go into work/, which git ignores; set PYTHON to use your own environment. npm install has to have run once.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work/sheets
if [ -z "${PYTHON:-}" ]; then
  PYTHON="$PWD/work/venv/bin/python"
  if [ ! -x "$PYTHON" ]; then
    python3 -m venv work/venv
    "$PYTHON" -m pip install -q -r requirements.txt
  fi
fi
export OMP_NUM_THREADS=1
steps=("download.py" "course.py" "kerbs.py" "relief.py" "verge.py" "land.py" "rails.py" "forest.py" "lines.py" "sheet.py" "things.py"
  "paved.py" "built.py read" "built.py" "plants.py" "woods.py" "ground.py" "shine.py" "wet.py" "coarse.py" "insight.py" "lawns.py"
  "beams.py" "paint.py sheet" "paint.py find" "paint.py" "passing.py" "squeeze.py" "write.py")
from="${1:-download.py}"
for step in "${steps[@]}"; do
  [ "${step%% *}" = "$from" ] && from=""
  [ -n "$from" ] && continue
  echo "== $step"
  # shellcheck disable=SC2086
  "$PYTHON" $step
done
[ -z "$from" ] || { echo "there is no $from"; exit 1; }
