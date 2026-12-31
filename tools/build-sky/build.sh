#!/usr/bin/env bash
# Calculates the evening sky and puts it into the game, and its light into the numbers that the other workshops use.
#   PYTHON=... bash tools/build-sky/build.sh        about 10 minutes on four cores, 8 GB of memory
# Needs the four simulated puffs of tools/build-smoke (its build.sh leaves them in its folder "work").
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; game="$here/../../unity/Assets/Slipline"; work="$here/work"; python="${PYTHON:-python3}"
export PUFFS="${PUFFS:-$here/../build-smoke/work}"
mkdir -p "$work"
"$python" "$here/sky.py" "$work" 4096 3
"$python" "$here/pack.py" "$work" "$work"
"$python" "$here/brightness.py" "$work" "$here/evening.json" "$game/Core/Look/Evening.Generated.cs"
"$python" "$here/show.py" "$work" "$work/preview.png" 248,16,60 338,16,60 68,16,60 158,16,60
cp "$work/sky-clouds.png" "$work/sky-air.png" "$game/Resources/Slipline/Look/"
echo "the light of Sulzbach and of the ring has to be worked out again now: tools/build-town/build.sh, tools/build-ring/build.sh"
