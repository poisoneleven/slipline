# App icons

`build.sh` paints the app icons that the owner can choose from. The finished pictures (1024 × 1024) are in
`branding/icon-options/`.

| Icon | Script | What it shows |
| --- | --- | --- |
| 1 Drift | `drift.py` | the car sliding towards the viewer in front of its own smoke |
| 2 Tyre marks | `tyre_marks.py` | the car from above; its tyre marks draw the S |
| 3 Burnout | `burnout.py` | the smoking rear wheel, close up |
| 4 Flames | `flames.py` | the car at night, with flames out of the exhaust |
| 5 S dark, 6 S coral | `s_sign.mjs`, `s_background.py` | the S of the game's title, cut by the slip line |

- `base.py` holds what the 3D scenes share: the game's car, its paint, lights, smoke and camera. The scenes are
  rendered with Blender's Cycles.
- `s_path.txt` is the outline of the title's S, fitted to the title picture (at most 0.7 of its pixels off).
- `finish.py` adds the glow around lights and a little contrast; `overview.mjs` shows all icons side by side.
- The car is built without the maker's rings, so the icons carry no other company's sign.

```
PYTHON=<python with bpy, scipy, pillow> CAR_PYTHON=<python for the car models> bash tools/build-icons/build.sh
```

`build.sh 128 4` makes a quick small test. A full run takes about 15 minutes on four cores.

The game uses icon 5. `use.py icon-5-s-dark` puts an icon from `branding/icon-options/` into the game, in every
place and size: the web page (iPhone, Android, browser tab), the iPhone app projects and the Three.js page.
`icon-5-s-dark-android.png` has more room around the sign, because Android cuts icons into circles.
