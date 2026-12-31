#!/usr/bin/env bash
# Builds the town described in place.json, works out what can be seen from where and how the light falls, and puts it all into
# the game (about 25 minutes on four cores).
# The map data and the libraries go into work/, which git ignores; set PYTHON to use your own environment.
set -euo pipefail
cd "$(dirname "$0")"
out="$PWD/../../unity/Assets/Slipline/Resources/Slipline/Town"
test -f place.json || { echo "place.json is missing: see README.md"; exit 1; }
mkdir -p work/tex
if [ -z "${PYTHON:-}" ]; then
  PYTHON="$PWD/work/venv/bin/python"
  if [ ! -x "$PYTHON" ]; then
    python3 -m venv work/venv
    "$PYTHON" -m pip install -q -r requirements.txt
  fi
fi
for file in {building,segment,infrastructure,land,land_use,water}.geojson towers.json; do
  [ -s "work/$file" ] || { "$PYTHON" fetch.py; break; }
done
"$PYTHON" textures.py work/tex & textures=$!
"$PYTHON" atlas.py work/tex/atlas.png & atlas=$!
wait $textures; wait $atlas
"$PYTHON" base.py                                          # the lap, the streets, the ground, which houses there are
if [ -s work/fronts/fronts.json ]; then "$PYTHON" fronts.py; fi # street photos of house fronts, if there are any
"$PYTHON" build.py
"$PYTHON" sight.py work/town.bytes work/sight.npz 1       # what can be seen from the lap …
"$PYTHON" sight.py work/town.bytes work/sight.npz 2       # … and once more from other places
"$PYTHON" light.py work/town.bytes work/sight.npz work/tex work/light.npz
"$PYTHON" foliage.py work/town.bytes work/tex work/foliage.npz
"$PYTHON" chapters.py work/town.bytes work/sight.npz work/light.npz work/foliage.npz work/tex "$out/town.bytes"
"$PYTHON" grass.py work/town.bytes work/light.npz "$out/grass.bytes"
"$PYTHON" water.py work/town.bytes work/light.npz "$out/water.png"
"$PYTHON" air.py work/town.bytes work/tex "$out/air.bytes"
"$PYTHON" beside.py work/town.bytes work/tex work/light.npz "$out/beside.png" "$out/beside-far.png"
cp work/tex/{atlas,atlas-relief,leaf,surfaces,surfaces-relief,trees}.png "$out/"
echo "Now run the game's own checks: dotnet run -c Release --project unity/CoreTests"
