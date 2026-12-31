# Real house fronts out of street photos

The walls along the town's lap get their pictures from photos that people have taken in the street and published on
Mapillary. Every photo is put exactly where it was taken, every wall is cut out of all photos that show it, and what
hides it (cars, posts, plants) is taken away. The result goes to the town's workshop (`../build-town`), which puts it into the game.

The photos themselves don't belong here, nor do the names of the drives they come from: they lead to the place.

## Before the first run

- The town's workshop must have its data (`../build-town/README.md`), because the houses, their heights and the ground are
  what the photos are measured against.
- `pip install -r requirements.txt`
- A free client token of Mapillary in `MAPILLARY_TOKEN` (an account and "Register application" there), unless the network
  adds it by itself.
- For `network.py` the two files `disk.onnx` and `disk_lightglue_fused_cpu.onnx` of
  [LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX) in `work/lg` (LightGlue is under Apache 2.0).
- `work/drives.json`: which drives to use, see `photos.py`. The first list shows them.

## Order

| Script | What it does |
|---|---|
| `photos.py list`, `photos.py fetch` | the photos along the lap, what was recognised on them, their point clouds |
| `official.py`, `surfaces.py` | the official walls, roofs and ground along the lap |
| `clouds.py` | moves each point cloud onto the official walls |
| `icp2.py`, `chain.py`, `icp3.py`, `chain.py fits2.pkl` | each photo on its own; along a drive the corrections must go together |
| `poses.py`, `snap2.py` | pulls each photo onto the edges of the houses it shows |
| `sift.py`, `match.py` | which photos show the same things |
| `grow2.py` | from the photos that are known outwards to their neighbours |
| `network_pairs.py` | which photos show the same things once more, with a neural network that finds more |
| `grow3.py`, `grow3.py joint3.pkl` | everything together, with one lens for each phone |
| `tie.py joint3.pkl tie1.pkl`, `tie.py tie1.pkl tie2.pkl` | photos without a known neighbour: along the drive as a chain, then onto the walls |
| `solve3.py tie2.pkl joint4.pkl` | once more all together; what doesn't sit well is dropped |
| `which.py` | the walls that can be seen from the road |
| `tone.py`, `tones.py joint4.pkl` | what two photos show of the same wall gets the same colour |
| `walls.py [from to]` | one clean picture of each wall |
| `give.py` | the chosen ones go to `../build-town/work/fronts` |

`cam.py`, `masks.py`, `snap.py`, `net.py`, `net3.py`, `joint.py`, `joint2.py`, `starts.py`, `sfmload.py`, `front.py` and
`compose.py`, `network.py` are used by the others. `byhand.py` holds what was decided by eye.

## What is real in the pictures

What a photo shows stays as it is. Where nothing shows the wall, it gets the wall's own colour at that height, or the same
piece from another place of the same wall if its edges fit. The strip right under the roof, where photos from below show the
gutter, becomes wall in the shade. A wall is left out if less than 30 % of it can be seen or if the picture shows something
else; its house keeps the windows and doors that the town's workshop makes up.

Faces, number plates, names on shop signs, posters and plaques must not be readable: signs that were recognised are blurred
by themselves, the rest by hand (`SOFT` in `byhand.py`). Look at every picture before it goes into the game.
`DROP` in the same file takes out what is not the wall (cars, roofs, half a window), `PATCH` puts a piece of the wall somewhere else in
its picture (bricks, a plinth, a second window like the first).

## Licence

The photos are under CC BY-SA 4.0. The pictures made from them are, too, and the photographers must be named; `give.py`
prints who they are, and the credit belongs into `notes` of the town's `place.json`, which the game shows in its settings.
