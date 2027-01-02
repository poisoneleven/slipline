#!/usr/bin/env bash
# Builds a car from the scripts in its folder and writes the game model (about 30 s on four cores).
#   build.sh <audi|zafira|e46|f82> [model.glb]
# Tested with Python 3.13. The libraries go into work/, which git ignores; set PYTHON to use your own environment.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
car="${1:?which car: audi, zafira, e46 or f82}"
id="$(sed -n 's/^ID = "\(.*\)"$/\1/p' "$here/$car/car.py")"
out="$(realpath -m "${2:-$here/../../unity/Assets/Slipline/Resources/Slipline/Cars/$id.glb}")"
if [ -z "${PYTHON:-}" ]; then
  PYTHON="$here/work/venv/bin/python"
  if [ ! -x "$PYTHON" ]; then
    mkdir -p "$here/work"
    python3 -m venv "$here/work/venv"
    "$PYTHON" -m pip install -q -r "$here/requirements.txt"
  fi
fi
mkdir -p "$here/work/$car"
cd "$here/work/$car"
export PYTHONSAFEPATH=1 PYTHONPATH="$here/$car:$here"   # the car's own scripts first, then the shared ones
"$PYTHON" "$here/$car/cutbody.py" 0.012   # outer panels, cut along the measured lines
pids=()
for part in shell front rear sides inside wheel; do
  NUMBA_NUM_THREADS=1 "$PYTHON" "$here/$car/$part.py" &   # six at once: one thread each
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$PYTHON" "$here/assemble.py" "$out" 2048
"$PYTHON" "$here/check.py" "$out"
node "$here/drive.mjs" "$out" "${out%.glb}-drive.bytes"   # how the car is drawn while driving; needs "npm ci" in the project
