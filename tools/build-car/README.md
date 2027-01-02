# The game's own car models

Scripts that build the three cars of the Unity game. The other cars come from the web game's parametric builder
(`npm run export-cars`); these have their own shape, cabin, lamps and wheels.

| Folder | Car | Model |
|---|---|---|
| `audi/` | Audi A4 B5, a mid-nineties saloon | `osprey-95.glb` |
| `zafira/` | Opel Zafira B 1.6, facelift, seven seats | `zafira-b.glb` |
| `e46/` | BMW 330Ci (E46), facelift, coupé with the M Sport package | `bmw-e46.glb` |

```bash
tools/build-car/build.sh audi     # writes the model and its pictures to unity/Assets/Slipline/Resources/Slipline/Cars
tools/build-car/build.sh zafira   # about 40 s on four cores
tools/build-car/build.sh e46      # about 50 s
```

**The shape** of a car is in its `shape.json`: smooth surfaces and the outlines of windows, lamps and panel gaps, in metres.
They were fitted to published dimensions and to points measured in photographs (the Audi in a few, the Opel in twelve,
whose cameras were worked out first, so that one point seen in two photographs has one place in space; the BMW like the Opel).
The Opel's windscreen was solved once more on its own, edges and cameras together (`pane` and `clear` in its `shape.json`).
No photograph is in this folder. The Audi's rear window is the one part that differs on purpose: the real glass is bowed by
20 cm, which looks bent from the game's high camera, so the owner wanted it straight (`rearscreen` in `audi/surfaces.py`).

**Names and badges:** the garage shows the real model names, and the makers' signs are on the cars (the Audi's rings; the
Opel's flash on grille, tailgate, wheel covers and steering wheel, and the lettering on its tailgate; the BMW's roundel on bonnet,
boot lid, wheels and steering wheel, and its lettering), because the owner wants them (private project). They are trademarks:
before the game is sold or put in a store, set `BADGES = False` in `kit.py`, take the lettering out of `zafira/rear.py` and `e46/rear.py`, build the models again, and give the cars their own names in `src/cars/cars.ts`.

Shared scripts:

| Script | Does |
|---|---|
| `geo.py`, `mesh.py`, `kit.py`, `onbody.py`, `splines.py` | tools: geometry, meshing, simplifying, tubes, boxes, edges, parts that lie on the body |
| `turned.py` | tyres, rims and other parts turned around an axis |
| `cabin.py` | seats, headrests and other cabin parts |
| `charts.py` | divides the paint of a big panel into a few pieces, each seen straight on, with borders away from the drawn lines (`VIEWS` in `car.py`) |
| `textures.py`, `glb.py` | plate and tyre pictures; the .glb writer |
| `assemble.py` | joins everything, bakes panel gaps and soft shading into the paint texture, writes the model and its pictures |
| `check.py` | checks the finished file (normals, winding, texture positions) |
| `drive.mjs` | makes the version of the car that is drawn while driving (below); needs `npm ci` in the project's folder |

In each car's folder:

| Script | Builds |
|---|---|
| `surfaces.py` (the Audi also `raised.py`) | the outer shape as smooth functions, from `shape.json` |
| `cutbody.py` | the outer panels, cut along the measured lines |
| `screen.py` (Opel and BMW) | the windscreen, the BMW also its rear window: opening, glass with its black border, seal, the black panel in front of it |
| `shell.py` | painted panels with rounded edges, wheel arches, floor |
| `front.py`, `rear.py`, `sides.py`, `inside.py` | lamps and grille, tail and exhaust, windows and mirrors, cabin |
| `wheel.py` | tyre, rim or wheel cover, brake disc, caliper |
| `car.py` | its name, wheelbase, track and wheel height; the lines drawn into the paint; the picture of the tail lamps |

**What the game expects:** nodes `Body` and `WheelFL/FR/RL/RR`, each wheel with a child `Spin`; a material whose name
starts with `Paint` (garage colours) and one that starts with `TailLight` (brighter when braking). Pictures are files of
their own next to the model, named after it and the material (`osprey-95-Paint.png`; `-glow` at the end for its light),
because Unity compresses only those. To open the complete car in another program, build it with the pictures inside:
`cd work/audi && PYTHONPATH=../../audi:../.. python ../../assemble.py car.glb 2048 embed`.

**Lighter versions of each car:** the model stands in the garage, with every detail. While driving, the game shows
`<model>-drive.bytes`: `drive.mjs` looks at the model from about 500 places, leaves out what is never seen, and simplifies the
rest by less than a pixel. 123,000 to 147,000 triangles become 57,000 to 63,000, and 31 draw calls become 8, shadow included.
From the driving camera, at an iPhone's full resolution, at most one pixel of the car in a hundred differs visibly.
The same file holds what the wet road mirrors: the car seen from below the road, 8,000 to 11,000 triangles.
And it holds the ghost, the see-through car of a recorded run: only the outermost skin, windows and lamp covers included,
9,000 to 10,000 triangles in a single piece.
The dipped headlamps are always on: `Beam` and `BeamRim` in `assemble.py`, in the colour each `car.py` gives (`BEAM`). Where the light
comes from, and its colour on the road, stand in `src/cars/cars.ts` (`headlamp`, `headlight`).
After changing a model, make this file again (`build.sh` does); the tests and the build notice when it is too old.

**Few parts, few draw calls:** all materials without a picture (chrome, trim, lamps, rims, cabin) are one material, `Parts`,
with three tiny tables for colour, surface (red: how much of a plain surface's shine it has, little for grained plastic;
green: roughness; blue: metal) and light. The second texture coordinate of `Parts` says how much of the
surroundings a place sees (the wheels: on average while they turn), so that rims, grilles and wheel arches are dark
inside; the paint has the same in its picture. The whole car is 18 parts; as separate materials it was 45. The origin is on the
ground below the centre of mass: `REAR` in `car.py` says how far behind the front axle, as a share of the wheelbase (0.46; the
BMW 0.49). Together with `frontWeight` in `src/cars/cars.ts` it must make 1.

The game draws only the front of every surface. After a change, look at the model with back faces hidden: a surface that
faces the wrong way is invisible in the game, even if it looks fine in a 3D program.
