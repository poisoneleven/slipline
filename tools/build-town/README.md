# The town

Scripts that build the game's map, `Town/town.bytes` and its textures, from open map data and official survey data: the
streets, houses, trees, fences, waters, railways and heights of a real town, and a closed lap through it.

```bash
tools/build-town/build.sh     # downloads the map data once, then builds (about 25 minutes on four cores)
```

**The place** is described in `place.json`, which stays out of the repository because it says where the owner lives. Without
it the finished map in the game still works; only rebuilding needs it.

| Key | Meaning |
|---|---|
| `origin` | longitude, latitude of the middle of the map |
| `bbox` | west, south, east, north of the area to download |
| `loop` | points of the lap (longitude, latitude), in driving order; the lap follows the streets between them |
| `start` | where the lap starts, in metres after the first point |
| `old_town` | longitude, latitude, radius (m): half-timbered houses and old lamps here |
| `slow` | names of streets in a 30 km/h zone |
| `title` | name on the start gantry and on the town sign |
| `towers` | names of buildings on the horizon that have a shape of their own: `tv`, `pyramid` or `mast` |
| `notes` | credits for the map data; the game shows them under Settings, Credits |
| `survey` | optional: where the state survey keeps its data: `dgm1`, `dom1` and `dop`: `[address, name]` of a web coverage; `lod2`: `[address of the list of downloads, name, name, …]` |

| Script | Does |
|---|---|
| `fetch.py` | downloads the free map (Overture Maps, made from OpenStreetMap and others) |
| `fetch_official.py` | downloads the state survey's houses, heights and aerial photos (see "Survey data") |
| `streets.py`, `space.py`, `regions.py` | the smooth lap, wide enough for drifting; moves houses aside where that needs room |
| `terrain.py`, `heights_official.py`, `ground.py` | heights, smooth along and across the streets; kerbs; streets on bridges go on from one end to the other |
| `solids_free.py`, `solids_official.py`, `houses.py` | shapes of the houses, their roofs, windows, doors and chimneys |
| `depth.py`, `openings.py` | windows, doors, sills, shutters, balconies, gutters … stand in or out of the walls near the lap (see "Depth") |
| `fronts.py` | puts the photographed house fronts onto pages: `StreamingAssets/town/front0.bytes` … (see "Photographed fronts") |
| `photo_official.py`, `trees_official.py` | colours of the roofs, from the aerial photos; where the trees stand, from the surface model |
| `layout.py`, `yards.py`, `trees.py` | gardens, driveways, fields, hedges, fences, walls, trees |
| `street.py`, `props.py` | markings, signs, lamps, bus stops, parked cars, barriers across the side streets |
| `horizon.py` | what can be seen beyond the town: the hills and the towers of the next city, in their true directions |
| `room.py` | how far the car and the camera can go beside the road |
| `textures.py`, `atlas.py` | paints all textures; nothing is copied from photographs |
| `export.py`, `mesh.py`, `read.py` | the whole town as a file of the workshop, `work/town.bytes` |
| `sight.py` | what can be seen from the lap, for every 8 m of it |
| `sight_check.py` | checks the lists of `sight.py` as the game reads them, with cameras of its own |
| `rays.py`, `light.py` | where the sun gets to (the light map), and what comes from the sky and all around, over three bounces |
| `foliage.py` | the light in the crowns of the trees, and pictures of the trees for the distance |
| `chapters.py`, `pack.py`, `eac.py` | what the game loads: `Town/town.bytes`; the reader is `Core/Town/TownFile.cs` |
| `grass.py` | where grass stands up along the lap: `Town/grass.bytes`; the reader is `Core/Town/GrassFile.cs`, the blades grow in `Shaders/Grass.hlsl` |
| `water.py` | where the road is still wet and where water stands on it: `Town/water.png`; what it mirrors is drawn by `Runtime/Town/RoadMirror.cs` |
| `air.py` | how high up the air next to the lap lies in the shade: `Town/air.bytes`; the reader is `Core/Town/AirFile.cs`, the beams of light are drawn by `Runtime/Town/SunAir.cs` |
| `beside.py` | what the car mirrors as it drives past: `Town/beside.png` (colours) and `Town/beside-far.png` (distances); `Shaders/Beside.hlsl` reads them |
| `look.py` | pictures of the result without Unity |
| `preview/shot.js` | pictures of the workshop's file without Unity, without the light |

## How the game draws it

The town has 1.3 million triangles that can be seen from somewhere on the lap, and phones cannot draw all of that. The work is
done here instead of on the phone:

- **Only what can be seen (occlusion culling).** The lap is divided into chapters of 64 m. For each, `sight.py` looks with millions
  of rays from everywhere the camera can be. Whatever none of them meets is not drawn there; what is never met is not even in the
  file. While the camera looks along the road, only the part ahead is drawn (frustum culling).
- **Few draw calls (batching).** Everything drawn in the same way lies in one to four large meshes. A chapter is a list of
  triangles in each of them, so the town takes about fifteen draw calls. The four surface textures are layers of one stack.
- **Far trees are pictures (level of detail, billboard impostors).** From ten times its height on, but no closer than 40 m, a
  tree is two triangles that show it from the side from which it is seen.
- **Photographed fronts come later.** `town.bytes` holds a small copy of every page, so the game can start with it. The pages
  themselves (2.5 MB each, compressed for the graphics chip) are fetched one after the other while the game already runs.
- **The light is ready (light baking).** Nothing in the town moves, so its shadows and the light that surfaces throw onto each
  other are worked out once. Only the car casts a live shadow. Sun and sky are those of `tools/build-sky/evening.json`
  (`evening.py` reads it): after a change there, the town has to be built again.

**What is real and what is not:** with the survey data, the walls, heights and roof shapes of all houses, the colours of their
roofs, the ground, and place and height of every tree above 2.6 m are real. So are streets, waters, railways, bus stops and
crossings. Where street photos show a house, its front is real too. The other windows and doors, how deep they lie, balconies,
gutters, chimneys, most colours of the walls, hedges, fences, bushes and parked cars are made up to suit each kind of house,
because no open data knows them. The lap is 8.2 m wide, up to 10.2 m in corners, which is more than most of the
real streets have: the houses and trees beside it are moved aside for that, few are left out, and all side streets are closed.
Without survey data, the free map gives only the outlines of the houses and some of the trees; the rest is made up as well.

Bridges stand on banks of earth, because the ground of the game has only one height at every place; what goes under them ends
there.

**Heights of the houses.** On a slope the survey's lowest point of a house can lie metres below the street. A house therefore
stands as high above the ground beside its street as in the survey, and its walls go down as far as the ground does.

**Barriers** across closed streets have a material of their own (`barrier`, painted with the atlas): the game lets them
dissolve where they stand between the camera and the car. Everything else beside the road is kept out of the camera's way by
`room.py`.

**Survey data:** the German state surveys publish 3D houses, heights and aerial photos. `fetch_official.py` downloads what
`survey` in `place.json` names; files that were downloaded by hand work as well. Each kind is used if its folder is there:

| Folder | Holds | Gives |
|---|---|---|
| `work/lod2/` | houses (LoD2) in CityGML | walls, heights and roofs of the houses (`solids_official.py`) |
| `work/dgm1/` | terrain model (DGM1), .xyz, .asc or .tif | the ground; the free height tiles only where it ends (`heights_official.py`) |
| `work/dop/` | aerial photos (DOP20) | one colour for every roof, without the haze and light of the day (`photo_official.py`) |
| `work/dom1/` | surface model (DOM1), as DGM1 | the trees: what stands above the ground, is no house and looks green in the photos (`trees_official.py`) |

No picture itself ends up in the game.

## Photographed fronts

Walls along the lap can wear street photos of themselves. `fronts.py` takes them from `work/fronts/`, which
`tools/build-fronts` fills from Mapillary's public photos; without that folder all fronts are made up. After a change of the
pictures alone, `fronts.py` and `chapters.py` are enough, as long as the same walls have one.

- `fronts.json` lists the walls (what is in it stands in `fronts.py`), with one picture for each, seen straight on.
- Each picture is made only as fine as it is ever seen from behind the car: walls along the road appear at a slant, so they need
  far fewer texels along the road than upwards. 238 walls fit on 7 pages.
- The other walls of a photographed house get the colour of its plaster.
- The game tells by a check sum whether a page belongs to this `town.bytes`. If one is missing, its small copy stays.

## Depth

The survey knows the walls of a house only as flat faces. On every house within 60 m of the lap, `depth.py` cuts holes into them:
windows and doors go to the back of their recesses, sills, shutters and signs stand out, front doors get steps and canopies,
shops their awnings. Gutters with downpipes hang along the eaves. Further away all of this stays painted.

- **Walls made of the atlas:** `atlas.py` writes down where it painted what (`work/tex/atlas.json`), so a hole fits the painting exactly.
  The sides of a hole show what the wall shows right beside it. About three in five painted balconies stand in front of the
  wall, if there is room; the others are cut into it.
- **Photographed walls:** the windows were marked by hand on the finished pictures: `openings.txt`, one line for each of 197 walls. It is
  the only place where the marks are, and nothing makes it again. A photo taken from one side shows one side of a
  recess and hides as much of the window on the other. The hidden strip gets the mirror image of the opposite one, and both
  sides of the recess get the one that can be seen. A window that the photo hardly shows gets the pane of another window of
  the same house. Dark parts of a pane mirror the sky, as glass does (`FrontFragment` in `Shaders/Town.hlsl`).
- **All measures into the depth are made up** to suit the kind of house: recesses of 5 to 20 cm, canopies of up to 1.3 m, and so on. On
  the photographed walls they were estimated from how much of a recess can be seen.
- **Light in the rooms:** about every second house is at home, and then most of its rooms have light; so have most shops (`Face.light`). Which
  ones is made up, but always the same. `build.py` writes down these panes (`work/lit.npz`), and `chapters.py` marks their
  triangles for the game (`TownInside` in `Shaders/Town.hlsl`). It changes no triangle, so the light need not be calculated
  again: `build.py` and `chapters.py` are enough.
- What stands out at the height of the camera leaves it at least 2.5 m beside the asphalt (`Face.jut`).
- Pieces of wall next to each other have exactly the same corners along their common edge (`Bag.weld`), also where two houses
  touch, or the sky would glint through between them. The light beside a sill or a shutter is measured 10 cm in front of the wall (`RELIEF` in `light.py`): right at the
  corner it is always dark, and a triangle would carry that darkness across the wall.

**Licences:** the map data is under the ODbL: © OpenStreetMap contributors, Overture Maps Foundation. The survey data used here
is under dl-de/zero-2-0, which allows everything and asks for no credit; other states ask for one. The heights further away are the
Terrain Tiles on AWS (Mapzen), produced using Copernicus data and information funded by the European Union (EU-DEM layers). `town.bytes` is a database
made from them, so it is under the ODbL as well. The street photos
on the house fronts are by robffm, tmka and miguel_andrade on Mapillary, under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): straightened, put together, cleaned of cars, plants and
writing. The pages made from them, `StreamingAssets/town/front*.bytes`, their small copies in `town.bytes`, and the marks on them
(`openings.txt`) are under the same licence. The credits in `notes` have to stay visible in the game.
