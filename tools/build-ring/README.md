# The Nordschleife

Scripts that build the game's largest map, `unity/Assets/StreamingAssets/ring.bytes`, from the survey data of the state of
Rhineland-Palatinate and the free map: 20.8 km of track with its bends, slopes, banking and kerbs, the woods, rails, bridges and
houses around it, and the light on all of that.

```bash
tools/build-ring/build.sh            # downloads 7 GB once, then builds (about a quarter of an hour on four cores)
tools/build-ring/build.sh rails.py   # only from this script on
```

The scripts share a lot with the town's (`tools/build-town`): houses, rays, light, water, pictures of trees and the packing of
meshes come from there. No two scripts in both folders may have the same name, except for `ground.py`.

| Script | Does |
|---|---|
| `download.py` | fetches the free map (Overture Maps) and the survey's terrain, surface, aerial photos and houses |
| `survey.py` | reads all of that |
| `course.py`, `kerbs.py`, `lap.py` | where the track lies and how wide it is, from its edges in the aerial photo; its red and white kerbs |
| `relief.py`, `verge.py`, `lines.py` | heights and banking; colours of asphalt, grass and gravel; where the white lines are worn off |
| `land.py`, `forest.py`, `woods.py`, `plants.py` | the land around; where the trees stand and how tall they are; which tree of the game stands there; the trees themselves |
| `rails.py`, `things.py`, `kit.py`, `sheet.py` | guard rails, walls of tyres, fences, bridges, the stand, boards; their textures |
| `paved.py`, `built.py` | roads and car parks beside the track; houses and the castle |
| `paint.py` | what fans have painted on the track |
| `ground.py`, `coarse.py` | the ground as triangles, near and far |
| `shine.py`, `wet.py`, `lawns.py`, `beams.py` | sunlight and light from the sky (those of `tools/build-sky/evening.json`); wet places; where grass stands up; how high up the air lies in the shade |
| `insight.py` | what can be seen from each 64 m of the lap: nothing else is drawn |
| `passing.py` | what the car mirrors as it drives past (`tools/build-town/beside.py`) |
| `squeeze.py`, `write.py` | textures as graphics cards read them; everything into one file |

`write.py` also writes `Resources/Slipline/Ring/ring.txt`: the number of the file that belongs to this version of the game, and the
credits. The file is not part of the game's start: `Runtime/Town/RingWorld.cs` fetches it when the map is chosen. Every version of
it adds 25 MB to the repository, so commit it seldom.

## What is measured and what is not

**From the survey and the free map:** course, width, heights and banking of the track (its lap is 20,766 m long, officially
20,832 m); kerbs; the terrain, in steps of 1 m near the track; where guard rails, fences and walls of tyres stand; how much light
the asphalt gives back; houses (walls, heights, roofs); how tall the woods are everywhere; every single tree whose top can be told
from its neighbours (one tall tree in six; the others are filled in as densely as such a wood grows); where the track is painted
on, how large, in which direction and which colour.

**Made up:** the words and drawings on the track (the photo is too coarse to read them); how many beams a rail has; the looks of
the bridges, the stand and the gantry; all boards; the order of colours in the walls of tyres; windows, doors and colours of the
houses; which places are wet; the widths of the roads beside the track.

**Put right by hand** (`HAND` in `course.py`, the lists in `rails.py`, `things.py` and `paint.py`): the edges of four places where
other asphalt joins the track, where walls of tyres begin and end, bridges, and lines that are not at the edges.

## Data

| Data | From | Licence |
|---|---|---|
| Terrain (DGM1), surface (DOM1), aerial photos (DOP20), houses (LoD2) | © GeoBasis-DE / LVermGeoRP 2025, www.lvermgeo.rlp.de [data edited] | [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0) |
| Rails, fences, walls, roads, names | © OpenStreetMap contributors, Overture Maps Foundation | ODbL |
| Hills beyond the survey's tiles | terrain tiles by Mapzen (SRTM and others) | see `NOTES` in `write.py` |

The game shows these credits under Settings, Credits. "Nürburgring" and "Nordschleife" are names of the circuit's owner; the map carries its
name at the wish of this game's owner (a private project). For a public release ask the circuit, or rename the map
(`Runtime/Game/Map.cs`, `NOTES` in `write.py`, the banner in `sheet.py`). No sponsor's or car maker's sign is shown.
