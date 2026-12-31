#!/usr/bin/env bash
# Simulates four puffs of smoke, lights them and puts them into the game.
#   PYTHON=... bash tools/build-smoke/build.sh        about 4 minutes on four cores; needs 2 GB of memory per puff
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; game="$here/../../unity/Assets/Slipline"; work="$here/work"; python="${PYTHON:-python3}"
mkdir -p "$work"
for seed in 11 5 42 23; do
  [ -f "$work/$seed.npz" ] || OMP_NUM_THREADS=1 "$python" "$here/sim.py" "$work/$seed.npz" 192 $seed radius=0.113 &
done
wait
"$python" "$here/light.py" "$work/sheet" 256 "$work/11.npz:0" "$work/5.npz:0" "$work/42.npz:1" "$work/23.npz:1"
"$python" "$here/shapes.py" "$work/sheet/smoke.png" "$game/Core/Look/SmokeShapes.Generated.cs"
"$python" "$here/preview.py" "$work/sheet" "$work/preview.png"
cp "$work/sheet/smoke.png" "$game/Resources/Slipline/Look/smoke-puffs.png"
