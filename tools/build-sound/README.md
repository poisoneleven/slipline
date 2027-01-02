# The cars' sounds

Scripts that build the sound banks of the garage's cars, one file each in `Slipline/Sound/`:

- `biturbo-v6.bytes`, the Audi: a twin-turbo V6 with a loud exhaust, its pops and bangs, and its turbos
- `opel-16v.bytes`, the Opel: a small four-cylinder without any of that
- `bmw-i6.bytes`, the BMW E46: a straight six that breathes without a turbo, with an exhaust that pops and bangs
- `biturbo-i6.bytes`, the BMW M4: a twin-turbo straight six, its pops and bangs, and its turbos

```bash
pip install numpy scipy soundfile
python tools/build-sound/build.py audi --fetch     # downloads the recordings once, then builds (about 15 seconds)
python tools/build-sound/build.py opel --fetch     # (3 seconds)
python tools/build-sound/build.py bmw --fetch      # (50 MB to download, then 8 seconds)
python tools/build-sound/build.py m4 --fetch       # (from the same recordings, 15 seconds)
```

| Script | Does |
|---|---|
| `cycles.py` | reads the engine's speed out of a recording and cuts it into working cycles (two turns of the crankshaft) |
| `engine.py` | Audi: steady loops at 8 speeds under load and 7 off the throttle, each a walk through real cycles, all beginning at the same crank angle |
| `exhaust.py` | Audi: crackles and the burst of an upshift out of the same recording; bangs from explosions sent through a tail pipe |
| `turbo.py` | Audi: five releases of a real blow-off valve, freed from the car around them; whistle and compressor flutter, made of filtered noise. M4: softer ones |
| `opel.py` | Opel: loops at 9 speeds under load and 9 off the throttle, made of the cycles of an engine recorded at three speeds without load |
| `bmw.py` | E46: loops at 8 speeds under load and 8 off the throttle, made like the Audi's |
| `m4.py` | M4: loops at 9 speeds under load and 9 off the throttle, from the same cycles, which it sends through two turbochargers |
| `bmw_exhaust.py` | both BMWs: pops, bangs and upshifts from the same explosions and crackles as the Audi's; the E46's smaller and in shorter pipes, each car's in the colour of its engine |
| `bank.py` | writes the file; `Core/Audio/SoundBank.cs` reads it |

**In the game** `CarSoundModel` works out from the car's motion what the engine does (revs, gear, throttle, boost, when it pops),
`CarVoices` and `EngineMix` pick and mix the recordings for it, and `SoundOut` plays them. `CoreTests` checks the bank and a whole
drive; `dotnet run -c Release -- --wav drive.wav` in `unity/CoreTests` renders one to listen to.

**What was measured** in the recording and copied in `CarSoundModel`: off the throttle the exhaust pops about 25 times a second,
half of the pops within 31 ms of each other (11 to 90 ms), spread over 17 dB; an upshift is a burst of about 8 pops, 10 ms apart.
The microphone sat in a wind shield close to the exhaust, which swallows 7 to 11 dB between 0.8 and 7 kHz; `SHIELD` gives that back.

**How the Opel's other speeds are made.** Its recordings are of an idling engine and of 2300 and 2600 rpm, standing still. Played
faster as a whole, a car turns into a toy: its body and pipes do not get smaller. So the lowest overtones follow the crankshaft, and
above about 300 Hz the sound of each single firing stays as it is and only comes more often. What an open throttle and high revs do
to the balance of the overtones was measured on another small four-cylinder that is revved up twice in a free recording
([BigSoundBank 0291](https://bigsoundbank.com/car-engine-2-s0291.html), CC0; nothing of it is in the game): `FREE` and `PULLING` in
`opel.py`. The Opel goes half to two thirds of the way there and keeps the rest of its own voice.

**The E46's recording** is of a BMW M3 on an airstrip, with the microphone fixed to the car. That it is the straight six and not the
later V8 was checked: under load all its overtones lie at sixths of the firing's, none at eighths. The loops are made of 2,300
of its working cycles, from 27 pulls through the gears, nine stretches of coasting and one of idling. Two things were changed: a
hollow around 500 Hz that stays there at all revs, so it comes from the microphone's place, was filled, and the wind was taken out
(below 230 Hz only what repeats from one cycle to the next is kept).

**The E46's pops and bangs** are not in that recording: it was searched for them, and off the throttle this engine only hums. They
were asked for, so they are put together: the explosions and the RS4's crackles, played 10 to 50 % faster (a smaller bang), in
shorter pipes, and filtered with the balance of overtones measured at the M3's exhaust at 6700 rpm (`SIX`). An upshift is a row of
nine cracks, one at every second or third cylinder. Beside the Audi's they are shorter and sit higher (1.2 to 2.1 kHz instead of
0.6 to 1.2 kHz for the bangs).

**The M4 is not a recording of an M4.** No free one was found. Its sound begins with the same cycles as the E46's, because that M3 has
the same kind of engine: six cylinders in a row, nearly the same size, the same firing order. `m4.py` then adds what the M4 has and that M3
has not: two turbines with three cylinders each, whose pipes are not equally long (a growl between the overtones); the steep pressure
waves of a loud exhaust (a rasp); half of the difference in balance that was measured between the M3 and the RS4, which has two turbos; the
hiss of hot gas. Its bangs are bigger than the E46's and sit between the two other cars'; when its double-clutch gearbox changes up, nearly every
second cylinder goes off. Its blow-off valves blow back into the intake, so they only sigh. Lengths of pipes, the whistle's pitch and how much of
each was added are assumptions, checked by measurements only.

## What the surroundings send back

`around.py` works out for every second metre of a lap what walls, bridges and trees send back of the car's own sound, from which side
and how much later, and where the road is wet. It follows the sound through the same houses, rails and trees that the game draws, so the
workshops of both maps have to have run before. The game's files are `Slipline/Sound/around-town.bytes` and `around-ring.bytes`.

```bash
pip install numpy scipy pillow embreex
python tools/build-sound/around.py town unity/Assets/Slipline/Resources/Slipline/Sound/around-town.bytes     # half a minute at most
python tools/build-sound/around.py ring unity/Assets/Slipline/Resources/Slipline/Sound/around-ring.bytes
python tools/build-sound/around.py town - 1230 3600          # only tells what these metres sound like
```

`Surroundings` reads the file and says how loud each part is where the car is; `EchoBank` makes the tones of a house front, a street,
woods and the underside of a bridge; `SliplineAudio.jslib` sends the car's sound through them. Nobody has to drive to hear or to measure it:
the tests let a robot drive, and `listen.mjs` plays that drive through the game's own sound player in a browser without a window.

```bash
dotnet unity/CoreTests/bin/Release/net8.0/CoreTests.dll --echo /tmp/drive town 3050 30 bmw-f82     # from metre 3050, 30 seconds
node tools/build-sound/listen.mjs /tmp/drive          # /tmp/drive/with.wav
node tools/build-sound/listen.mjs /tmp/drive dry      # /tmp/drive/dry.wav: the car alone
```

**What is measured, what is assumed.** Walls, distances, heights and trees are those of the maps. How much a wall, a hedge or a lawn
swallows and how rough it is are usual values, not measured ones; small things like parked cars or signs are not in it. The ear is taken to
be where the camera is. The street's rumble and the woods are played louder than worked out, or the engine would drown them.

## Sources

| What | Recording | By | Licence |
|---|---|---|---|
| Engine, crackles, upshift; also both BMWs' crackles | [Audi RS4 with Milltek exhaust](https://commons.wikimedia.org/wiki/File:Audi_RS4_with_Milltek_exhaust_-_engine_and_exhaust_sound_(YouTube_ujv2iRp8MYw).opus) ([video](https://www.youtube.com/watch?v=ujv2iRp8MYw)): a tuned RS4 with a V6 biturbo | RAUDI TT Racing | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Blow-off valve, of the Audi and the M4 | [Peugeot 406 Turbo with an HKS valve](https://commons.wikimedia.org/wiki/File:Peugeot_406_Turbo_(turbocharged,_HKS_blow-off_valve)_-_engine_and_exhaust_sound_(YouTube_kx0Tvu4_K04).opus) | nick7100 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| The Opel's engine | [Car Engine Loop 96kHz, 4s](https://opengameart.org/content/car-engine-loop-96khz-4s) (also [Freesound 147242](https://freesound.org/s/147242/)): an Opel Astra 1.6 16V at 2600 rpm | qubodup | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| The Opel's engine | [Car Engine Ignition Running and Turn Off](https://freesound.org/s/147243/), of the same car: idle and 2300 rpm, as cut for [ascii-racer](https://github.com/eiwe/ascii-racer) | qubodup | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| The engine of both BMWs | [BMWM3_02.wav](https://freesound.org/s/415275/): a BMW M3 at full throttle, coasting and idling; the original file, as used in [a game of GMTK Jam 2021](https://github.com/boateye/GMTKJam2021-JoinedTogether) | ikbenraar | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Raw material of the bangs (Audi and both BMWs) | [Freesound 117615](https://freesound.org/s/117615/), as cut for [ESC-50](https://github.com/karolpiczak/ESC-50) | soundmary | CC0 |

All but the last ask for credit, which the game gives in its credits (`EngineProfile.credits`). All were cut, filtered and rearranged.
The recordings themselves stay out of the repository.
