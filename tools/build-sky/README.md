# The evening sky

Scripts that calculate the sky over all maps and the light it gives. Nothing in it is a photo.

```bash
pip install numpy scipy numba pillow
bash tools/build-smoke/build.sh        # its simulated puffs of smoke are what the clouds are heaped up from
bash tools/build-sky/build.sh          # about 10 minutes on four cores; look at work/preview.png afterwards
```

| Script | Does |
|---|---|
| `atmosphere.py` | how sunlight goes through air, haze and ozone: colour of the sun, and how bright the clear sky is in every direction |
| `clouds.py` | one cumulus cloud in 3D: a heap of simulated puffs with a flat foot, and the light inside it after many scatterings |
| `sky.py` | puts 32 kinds of clouds into the sky in groups, adds high streaks of ice, and draws everything as seen from the ground all around |
| `pack.py` | makes the two pictures the game uses: `sky-clouds.png` (clouds) and `sky-air.png` (clear air) |
| `brightness.py` | the light of that sky in numbers: `evening.json` for the other workshops, `Core/Look/Evening.Generated.cs` for the game |
| `show.py` | shows the sky as the game's camera sees it |

**The sun** stands 15 degrees high in the west-south-west. That is low enough for long shadows and warm light, and high enough that
the sun still reaches about half of the driving lane in Sulzbach's streets. It is a little weaker, and the sky a little stronger,
than in reality, as in photos: otherwise the shade would be black.

**In the game**, `Shaders/Sky.hlsl` puts both pictures together and adds the sun and the glow around it. The clouds stand still.
`Shaders/Haze.hlsl` takes the haze's colour from the same sky, brighter towards the sun. The light on streets, houses and trees is
calculated beforehand from `evening.json` (`tools/build-town/light.py`, `tools/build-ring/shine.py`), so both have to be run again
whenever the sky changes.
