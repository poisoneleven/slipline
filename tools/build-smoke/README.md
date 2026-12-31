# The tyre smoke

Scripts that make the pictures of the tyre smoke: `Resources/Slipline/Look/smoke-puffs.png` and `Core/Look/SmokeShapes.Generated.cs`.

```bash
pip install numpy scipy numba pillow scikit-image
bash tools/build-smoke/build.sh        # about 4 minutes on four cores; look at work/preview.png afterwards
```

| Script | Does |
|---|---|
| `sim.py` | simulates a puff in 3D: turbulent air (Navier-Stokes, 192 × 192 × 192 cells) that carries the smoke along, keeps 16 moments |
| `light.py` | lights every moment from six sides, with light that is scattered in the smoke again and again, and writes one sheet: four puffs with 16 moments each |
| `shapes.py` | finds the smallest eight-cornered shape around each picture, so that the graphics card has less empty space to draw |
| `preview.py` | shows the sheet as the game lights it |

**In the game**, `Core/Look/TyreSmoke.cs` decides where puffs are born, how they are carried along, grow, thin out and end, and
lists those in the picture from the farthest to the nearest. `Runtime/Look/TyreEffects.cs` hands them to the graphics card as one
mesh, and `Shaders/Smoke.hlsl` lights them: sun and sky from the right sides, bluish where they are thin, in the shade of houses
and trees, with soft ends at the road and the car, and with a shadow on the road. `CoreTests` (`--smoke` for these alone) checks
that the trail has no gaps at any frame rate, that it never hides the car, and how much work it is.

**What it was measured against:** photos of real drift cars (free licences, not part of this project): how bright dense smoke is
next to asphalt, how blue thin smoke is, and how a trail widens. How it moves in the game was tuned by eye.
