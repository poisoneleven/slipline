#!/bin/bash
# build.sh [size] [samples]: paints all app icons into work/out.
# PYTHON      a Python with Blender's module (pip install bpy scipy pillow)
# CAR_PYTHON  the Python that builds the car models (see ../build-car/README.md)
set -e
size=${1:-1024}
samples=${2:-72}
here=$(cd "$(dirname "$0")" && pwd)
work=$here/work
PYTHON=${PYTHON:-python3}
CAR_PYTHON=${CAR_PYTHON:-python3}
mkdir -p "$work/out"

# the game's Audi without the maker's rings: icons stay free of other people's signs
if [ ! -f "$work/audi.glb" ]; then
  car=$work/car/tools/build-car
  mkdir -p "$car" "$work/car/unity/Assets/Slipline/Resources/Slipline"
  cp -r "$here"/../build-car/*.py "$here"/../build-car/*.sh "$here"/../build-car/audi "$car/"
  cp -r "$here"/../../unity/Assets/Slipline/Resources/Slipline/Fonts "$work/car/unity/Assets/Slipline/Resources/Slipline/"
  sed -i 's/^BADGES = True/BADGES = False/' "$car/kit.py"
  PYTHON=$CAR_PYTHON bash "$car/build.sh" audi "$work/plain.glb"
  (cd "$car/work/audi" && PYTHONSAFEPATH=1 PYTHONPATH="$car/audi:$car" "$CAR_PYTHON" "$car/assemble.py" "$work/audi.glb" 2048 embed)
fi

cd "$here"
for scene in drift tyre_marks burnout flames; do
  "$PYTHON" "$scene.py" "$size" "$samples" "$scene.png" > "$work/$scene.log" 2>&1 || { tail -n 20 "$work/$scene.log"; exit 1; }
done
node s_sign.mjs

o=$work/out
"$PYTHON" finish.py "$o/drift.png" "$o/icon-1-drift.png" 0.40 0.14 0.6
"$PYTHON" finish.py "$o/tyre_marks.png" "$o/icon-2-tyre-marks.png" 0 0.06
"$PYTHON" finish.py "$o/burnout.png" "$o/icon-3-burnout.png" 0.20 0.12 0.4
"$PYTHON" finish.py "$o/flames.png" "$o/icon-4-flames.png" 0.55 0.22
"$PYTHON" s_background.py
node overview.mjs "$o/overview.png"
echo "icons are in $o"
