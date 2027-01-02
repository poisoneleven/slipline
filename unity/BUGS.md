# Bugs, risks and unfinished work (Unity rebuild)

Updated with every milestone. Newest first within each section.

## Open: needs verification

- **iPhone Safari is untested.** Verified only in headless Chromium at iPhone 13 size (software rendering, 2–3
  FPS there): the build loads, the scene runs, and a touch drag on the lower half steers (steer 1.00, drift
  starts). Real FPS, Safari's WebGL and touch behaviour need a phone.
- **`SuspendError: trying to suspend without WebAssembly.promising` on touchstart/touchend** (Chromium, Unity
  6.7 web runtime). It comes from Unity's own touch handler, not project code, and the game keeps running and
  steering. Safari has no native JSPI, so it may not occur there. Watch for it on the phone.
- **The web build is 44 MB uncompressed** (WebGL compression is off because GitHub Pages can't send the
  headers). First load on mobile data is slow; Safari caches it afterwards.

## Game modes, menus and scoring (22 Dec 2026)

- Main menu (with the car driving behind it), garage (car and paint; browsing and stats appear as soon
  as the catalogue holds more than one car, unlocks as soon as one of them costs points), settings,
  records (top 10), pause and results screens. Built from code in `Runtime/UI`.
- A run goes on lap after lap until a crash (`DriftRun`). There was a second mode, one lap from start to finish against the
  clock; it was removed at the owner's request on 26 Dec 2026 and is in the history up to `c63080d`.
- Drift scoring with multiplier and chains (`DriftScorer`, ported from the web game). Rules and generator are covered by `CoreTests`.
- Unverified on a real iPhone: the pause-on-background behaviour.

## Graphics upgrade (22 Dec 2026)

- **The garage holds four cars: Audi A4 B5, Opel Zafira B, BMW E46 Coupé and BMW M4 F82** (owner's requests, 25, 27 and 28 Dec 2026 and
  2 Jan 2027). The six parametric
  cars of the web game were in it before; to bring one back, add it to `GARAGE` in `tools/export-cars/export.ts` and run
  `npm run export-cars`. Models are glTF, imported by glTFast. At load time every glTF material is converted to the car's own shader (`MaterialLibrary.FromGltf`,
  see "Car material"): glTFast's own shaders drew nothing in the first web build.
- **Rim styles and rim finishes from the web garage are not in Unity yet.** The model has one rim. Paint colours
  work (dev HUD: Paint).
- **Smoke and skid marks use URP Particles/Unlit** (transparent, vertex-coloured) from Resources materials.
  Unverified on a phone.
- The picture is drawn at most about 1700 px high on phones and enlarged from there. Real-device FPS is unmeasured.

## Audi A4 B5, id `osprey-95` (25 Dec 2026)

- **Own model, built by scripts** (`tools/build-car`, about 106k triangles): a nineties sports sedan with the proportions
  and lines of a real German sedan of that time, measured from photographs and published dimensions. The photographs are not
  in the repository.
- **Name and badge.** The garage calls it by its real name, and the maker's rings are on the grille, the boot lid and the wheel
  caps, both at the owner's request (private project). They are trademarks: before a public release or a store entry set `BADGES = False`
  in `tools/build-car/kit.py`, build the car again and rename it in `src/cars/cars.ts`.
- **Rear window (26 Dec 2026).** Its edges used to follow the bulge of the body and looked bent from behind (up to 10 cm off a
  straight line). It is now a pane of its own with straight edges, as on the real car (within 3 cm).
- Heavier than the web game's cars (35k triangles). It is drawn as 18 parts instead of 45 since 26 Dec 2026, and its four
  pictures are compressed files of their own (they took 30 MB of the build inside the model, half of everything). Unmeasured
  on a phone.
- The rim, exhaust and lowered ride height are this car's own; the cabin is simplified (no instruments).

## Opel Zafira B, id `zafira-b` (27 Dec 2026)

- **Own model, built by scripts** (`tools/build-car/zafira`, about 130k triangles): the facelift of 2008 with the 1.6 petrol engine.
  Its lines were traced from free photographs and fitted to them in 3D, its size is the published one. The photographs are not
  in the repository. The cabin is simplified (no instruments), the underside plain.
- **The windscreen is a pane of its own since 27 Dec 2026** (owner: it looked off and wobbly). It used to be cut out of the body's
  skin, which was too flat across: the measured edges came out wavy, and the black border had kinks. Now its edges are smooth
  curves, fitted to seven photographs at once (about a pixel off), the glass bows as much as the side view shows, and border,
  mirror patch, seal, wipers and the black panel in front of it follow the glass (`tools/build-car/zafira/screen.py`).
- Left as it is: up close and in strong light the reflections are a little uneven on the bonnet beside the lamps and along the
  roof's rear edge.
- **Name, badge and lettering are trademarks**, there at the owner's request (private project); `BADGES` in `tools/build-car` takes
  them off, see its README.
- **Data sheet:** 115 PS, 1503 kg, front-wheel drive. The game's handling law has no driven axles: next to the Audi the Opel
  accelerates less, turns in a little lazier and is braked less by a slide. A real one would push straight on instead of drifting.
- **Its engine is a relative's:** no free recording of a Zafira B was found, so its sound is made from recordings of an Opel Astra
  1.6 16V (idle, 2300 and 2600 rpm, without load). Higher revs and the open throttle are made of the same real cycles, after what
  was measured on another small car (`tools/build-sound/opel.py`). Judged by measurements only, never by ear.

## BMW E46 Coupé, id `bmw-e46` (28 Dec 2026)

- **Own model, built by scripts** (`tools/build-car/e46`, about 148k triangles): the 330Ci after the facelift of 2003, with the
  M Sport bumpers and sills and the 18-inch double-spoke wheels. Its lines were traced from free photographs of that car and of its
  sister, the M3, whose doors, roof and windows are the same, and fitted to them in 3D; its size is the published one. The
  photographs are not in the repository. The cabin is simplified, the underside plain, and all four wheels are alike (the real rear
  tyres are 3 cm wider).
- **Name, badge and lettering are trademarks**, there at the owner's request (private project), like those of the other two.
- **Data sheet:** 231 PS, 1430 kg, rear-wheel drive, 51 % of the weight in front. In the game's handling law it is closest to the car
  that was measured in Drifto: nothing pulls it through a slide, so deep drifts cost it more speed than the other two.
- **Its engine is a relative's:** no free recording of a 330Ci could be had, so its sound is made of the real working cycles of a
  BMW M3's straight six, recorded on the car at full throttle, coasting and idling (`tools/build-sound/bmw.py`). The M3 revs to
  7,800, the 330Ci to 6,500; only cycles up to there are used. No turbo. Judged by measurements only, never by ear.
- **Pops and bangs** were added at the owner's request (28 Dec 2026); a standard car has none, and neither has the M3's recording.
  They are made of real explosions and real exhaust cracks in the colour of the straight six (`tools/build-sound/bmw_exhaust.py`).
  The flames come out on the left only, where this car has both its pipes.
- **The back was reshaped** after the owner saw it wobble in black from above (28 Dec 2026): the boot lid now meets the rear window
  and the wings without dents, its lip runs over the full width, and a hidden bend across the roof and the dips beside both windows
  are gone. Against four photographs the back's outline lies within 2 cm, mostly within 1; a fifth, whose viewpoint could not be
  pinned down well, differs by up to 5 cm at the bumper.

## BMW M4 F82, id `bmw-f82` (2 Jan 2027)

- **Own model, built by scripts** (`tools/build-car/f82`, about 169k triangles, 66k while driving): the coupé before its facelift, with
  the carbon roof, the domed bonnet, the air outlets in the wings, black five-spoke double wheels and blue brakes. Length, width, height and
  wheelbase are the published ones; the lines were traced from free photographs of M4s and, for the parts they share, of the saloon M3
  (F80) and the plain 4 Series (F32), and fitted to them in 3D. The photographs are not in the repository. The cabin is simplified, the
  underside plain, and all four wheels are alike (the real rear tyres are 2 cm wider).
- **Not certain:** nose and rear bumper may be 1 to 2 cm off, because the photographs contradict each other there. The roof's dome comes from
  its outline in four photographs, held to the published height. Estimated: depth and fins of the diffuser, wheel offsets, the rear
  track, where the third brake light sits, the wipers' place, most of the cabin.
- **Name, badge and lettering are trademarks**, there at the owner's request (private project), like those of the other cars.
- **Data sheet:** 431 PS, 1537 kg with the double-clutch gearbox, rear-wheel drive; 52 % of the weight in front is assumed. In the game it is
  the quickest of the four: 4.6 s to 100 km/h (Audi 5.6, E46 5.9, Opel 7.3), and a lap of Sulzbach takes the test driver about ten
  seconds less. It holds the most grip and steers the quickest into a slide.
- **Its sound is no recording of an M4:** no free one was found. It is made of the real cycles of an older M3's straight six, sent
  through what two turbochargers do to an exhaust, with pops and bangs of real explosions and the sigh of a real blow-off valve
  (`tools/build-sound/m4.py`, and its README for what is assumed). Judged by measurements only, never by ear.

## Sound of the Audi (26 Dec 2026)

- **The engine, its pops and bangs are real recordings now** (a tuned RS4 with a V6 biturbo; sources and licences in
  `tools/build-sound/README.md`), played as loops at 15 speeds that stay in step with each other. So is the
  hiss and whistle of the blow-off valve (an HKS valve on another car; the air below 1.5 kHz is added, the car covers it there).
  The turbo's whistle and flutter are still made from noise: no free recording was found that has them without an engine on top.
- The driving is unchanged. The game holds the throttle open all the time, so the sound lifts where a driver would: flicking the
  car into a slide, swinging it over, catching it (`CarSoundModel`).
- Judged by measurements only (loudness, tone, timing against the RS4 recording), never by ear, and not on a phone.
- The car no longer runs through the compressor it shared with music and effects, where each bang would have pushed the music down.

## Fixed (first Unity build, 22 Dec 2026)

- **First compile:** the project compiled and built for WebGL in the cloud with no errors (one CS0162 warning
  in SliderSteering, from the input-system branch). Headless Personal licence activation works once the Unity
  account has a real password. The URP version and `UniversalRenderPipelineAsset.Create` were fine.
- **Camera put the car below the screen:** the aim point was 10 m ahead and the camera 11 m back from it, so
  the camera sat almost above the car. The camera now sits behind the car and solves its pitch so the car is
  at a set screen height (`carScreenY`). Presets were raised so the portrait view shows the full road width.
- **"Can't add component because class 'CapsuleCollider' doesn't exist!":** engine-code stripping removed
  the collider classes `CreatePrimitive` adds. `Assets/link.xml` keeps them.

- **Touch in the browser (WebGL):** the slider reads `Touchscreen.primaryTouch`. Behaviour in iOS Safari is
  unverified until the first WebGL build.

## Crash at start right after an update (24 Dec 2026, iPhone)

- Seen as a screen full of `2362@wasm-function[2362]` lines. The function numbers belong to the previous build: the
  phone ran its code with the new build's data file. Every build used the same file names, GitHub Pages lets browsers
  keep files for 10 minutes, and Unity re-checks only the data file.
- Fixed when publishing (`tools/place-unity-build.sh`): each build gets a folder of its own, and the previous build
  stays online beside it. The page also reloads itself once if starting fails, and shows errors as one line.
- A cancelled or failed Unity build used to publish the site without the game (offline 15:05-15:15 UTC that day).
  Now only complete sites are published. `.github/workflows/restore.yml` puts an earlier build back online.
- On 27 Dec 2026 a release passed every check and then failed at the very last step: GitHub did not find the site package it had
  stored a second before. The same workflow helps there too: start `restore.yml` with the number of that same run.

## Nothing glowed in builds (24 Dec 2026)

- Ceiling lamps, headlights, tail lights and the banner over the finish line use the emissive material templates, but Unity 6.7
  removed the `_EMISSION` keyword from them: URP now keeps it only with `RealtimeDirectEmission` set, and
  `ProjectSetup` set no flag. Found by reading the materials in the published `WebGL.data`.
- Fixed in `ProjectSetup`; the build now stops if the templates lose the keyword.

## Handling, camera and steering rebuilt from Drifto recordings (24 Dec 2026)

- The tyre-model car is gone. `DriftVehicleSim` now runs the handling law measured in the owner's recordings
  (docs/drifto-reference.md); CoreTests replays the recorded thumb movements and compares. What is measured and what
  is our own addition is listed at the end of that document.
- `SteerBot` is new: it plans 2.5 s ahead with the car's own law. In CoreTests it reacts 0.1 s late, like a quick
  player, and must finish the lap.
- Not yet judged by a person: the spin guard beyond 57° of drift, how the other five cars feel, and whether the
  corners suit a player as well as they suit the bot.
- Lifting the thumb centres the steering. Whether Drifto does this is unknown.

## Unfinished by design (later stages)

- **Placeholder car (fallback only now):** box body, cylinder wheels; used only if a car model fails to load.
- **UI uses uGUI's legacy Text** with the built-in font: crisp enough on phones, but no custom typeface.
- No iOS signing or TestFlight pipeline (Stage 8; needs an Apple Developer account).

## Sound

- Effects and clicks are generated in code at startup (`Core/Audio/SynthBank.cs`, `SynthSfx.cs`, `SynthUi.cs`); the engine and the
  menu's song are recordings (see below).
- Engines: one `EngineProfile` per car (cylinders, exhaust resonances, rasp, V-engine burble, rev range,
  turbo, pops). The Audi A4 B5 has a tuned twin-turbo V6.
- `CarSoundModel`: 5-speed gearbox in each car's rev range, squeal from the drift angle, gravel off
  the tarmac, road and wind with speed.
- **Turbo, pops and bangs (25 Dec 2026).** The game holds the throttle open all the time, so there is no lift
  for a turbo to dump or an exhaust to pop on. The sound lifts where a driver would, read from the car's
  motion: flicking it in, swinging it over, catching it. Whistle while the boost builds, blow-off and a bang
  on upshifts, compressor flutter and a run of crackles on lifts, with flames (`ExhaustFlames`). It is sound and
  light only; the driving is unchanged. The balance was set by measuring a rendered drive, not by ear.
- `GameSfx`: countdown beeps and GO, multiplier ticks rising up a scale, banked-drift chimes (bigger at x5+ or
  5,000+), pot-lost tone, close-call whoosh, finish fanfare, crash.
- `dotnet run -- --wav out.wav` in CoreTests renders every car plus the effects for listening.
- Music: the song "Iceman Drizzy" by TheTrappLab (`Assets/StreamingAssets/menu-theme.mp3`) in the main menu and its screens, from
  its beginning each time; none from the start of a run until the player is back in the menu (owner's wishes, 26 and 27 Dec 2026).
  The page fetches it after the game has started, so it does not lengthen loading, and it is only unpacked while it plays.
  The owner supplied the song and says we may use it. Nothing else in this project gives anybody the right to pass it on; get that
  permission in writing before the game is sold or put in a store. `MusicPlayer.Credits` names its maker in the credits.
- Menu buttons click (confirm for Play/Retry/Resume/Select, a lower note for Back/Menu).
- Settings: Music and Sound, each Off / Quiet / Full.
- Walls and kerbs: a thud, and a scraping loop as long as the car rubs along a wall.
- iPhones let a page make sound only after it has been touched, also when it is opened from the Home Screen. The page
  makes the sound's context before the game loads, so a touch during loading is enough and the music is there when the
  menu appears. Browsers that allow sound (Chrome from the home screen, many computers) start it without a touch.
  Only a real iPhone app can start by itself.

## Sound playback in the web build (after "sounds buggy: cuts in and out, unrealistic", Home Screen app)

- Unity's web audio muted and restarted quiet looping sources and stepped volume/pitch once per frame.
  The web build now plays everything through `Plugins/WebGL/SliplineAudio.jslib` (own AudioContext,
  continuous loops, setTargetAtTime glides, a limiter, resume on the next touch after iOS interrupts audio).
  `Runtime/Audio/SoundOut.cs` is the C# side; outside WebGL it uses AudioSources with the same smoothing.
- Engine: a low-pass tone filter that opens with revs and throttle; warmer loops (less rasp). Tyre squeal
  lower and rougher.
- Safe area: `Plugins/WebGL/SliplinePage.jslib` reads CSS env(safe-area-inset-*) for the UI.
- Not verified on an iPhone yet.

## UI style (purple/coral overhaul)

- Font: Montserrat (SIL Open Font Licence, `Assets/Slipline/ThirdParty/Montserrat/OFL.txt`), Light/Medium/Bold
  cut from the variable font and subset to Latin; in `Resources/Slipline/Fonts`. The developer overlay keeps
  Unity's built-in font (it uses Greek letters).
- Style inspired by a reference screenshot of a commercial menu pack; nothing from the pack itself is used.
- Score digits are proportional in Montserrat, so a counting score shifts slightly sideways.

## "SuspendError: Suspending function called outside of a promising() context" on first tap (iOS 26 Safari)

- Unity 6.7's web runtime uses JS Promise Integration when the browser has it; touch handlers call into the
  game outside the promising entry point, which Safari rejects (Chrome logs it too). The page hides
  WebAssembly.promising/Suspending before the runtime loads, so Unity uses its own fallback. Checked in
  Chrome on the live build: 12 errors without, 0 with, taps work.

## The town map (26 Dec 2026, shorter lap with real house fronts since 31 Dec 2026)

- A closed lap of 4.7 km through a real town, rebuilt from open map data and official survey data by `tools/build-town` (read its
  README for what is real and what is made up): 7,700 houses with their measured walls, heights and roofs, the colours of the roofs,
  the ground, and 8,700 trees where they really stand. It replaced the four generated levels at the owner's request; their code is
  in the history up to `ff5e317`.
- **Real house fronts (asked for by the owner, 30 Dec 2026).** 238 walls along the lap wear street photos of themselves, put
  together from 640 public photos (Mapillary, CC BY-SA 4.0, credited under Settings, Credits). The lap was shortened from 6.1 km to where
  such photos exist, and one street without photos was kept at the owner's wish. **Known:** what cars, hedges or other houses
  hide on the photos is filled in with the colour of the wall; houses without photos have made-up windows and doors; the light
  on the photos is that of the day they were taken, evened out; writing, faces and number plates are unreadable on purpose.
- **Real depth (asked for by the owner, 1 Jan 2027).** On every house within 60 m of the lap, windows and doors lie in recesses; sills,
  shutters, balconies, canopies, awnings, gutters, downpipes and steps stand out; panes mirror the sky. See "Depth" in
  `tools/build-town/README.md`. **Made up:** how deep everything is, and all balconies, canopies, gutters and steps that no photo shows. On
  photographed walls the windows were marked by hand; the strip of a window that its recess hides on the photo is the mirror
  image of the other side; which parts of a pane are glass is guessed from how dark they are. Writing and things painted on
  a photo stay flat where nobody marked them. It costs about a tenth more triangles a frame (187,000–293,000 on the lap) and one
  or two more draw calls.
- **Known:** the light from all around is stored per corner of a wall. Where a wall has few corners and something big stands out of
  it, a canopy for example, the shade beside it runs across the wall as a soft wedge. There is less of that than before the depth:
  strong differences on 27 % of the walls' area beside the road, 30 % before.
- The photographed fronts are 17.5 MB in seven files, which are fetched after the start. Until then the walls show small copies
  that are part of the map.
- Houses on slopes used to stand up to 3 m too high: the survey's lowest point of a house was put on the ground. Now they stand
  as high above the ground beside their street as in reality.
- The lap crosses a railway on a bridge. It is a bank of earth, because the ground has only one height at every place.
- Records start afresh with every new lap; those of the earlier ones stay in the save file, unseen.
- **Walls stop the car.** Every metre of the lap knows the distance to the first wall, hedge, post or house on both sides
  (`roomL/R`, at most 6 m). Brushing along one costs speed and the current drift; hitting one hard (`DriveSession.CrashSpeed`) is a crash: the end of
  the run.
- The lap takes no street twice. Before 31 Dec 2026 it did, and barriers opened and closed behind the player's back
  (`TownWorld.LookFrom`, still there for laps that need it).
- The camera swings out less where a house or tree is in the way (`CameraArm`). It never goes into a house in the tests. Barriers and
  leaves dissolve where they stand between the camera and the car.
- Apart from the photographs the town is one file (20.4 MB) of meshes that lie in memory ready to draw since 28 Dec 2026 (see
  "Speed" below).
- `CoreTests` drives six whole laps, two of them with a driver who reacts in 0.18 s.
- Trees beside the lap keep their crowns out of the camera's way (`yards.real_trees`): with the smallest change that is enough they
  step back, are slimmer, or stand above or below the camera. Without that it was turned aside for 31 % of a wild lap, now 23 %
  (22 % with the made-up trees before).
- **Known and accepted:** less than 60 FPS in Safari on the owner's iPhone 16 Pro Max (no number yet; 60 on a Samsung Galaxy). The owner
  decided on 27 Dec 2026 to keep the full quality: no lighter car, no lower resolution, no cheaper shadows for Safari's sake.
  A native iPhone app, which would run without Safari, was offered and left for now (28 Dec 2026).
- Not measured: memory, and how the walls feel in the hand.

## The Nordschleife (30 Dec 2026)

- The whole lap of 20.8 km, built from the official survey of the state and the free map by `tools/build-ring`. Its README says what
  is measured, what is made up, and what was put right by hand.
- **It is fetched when it is chosen** (`StreamingAssets/ring.bytes`, 25 MB; `RingWorld.Load`), so the game starts as quickly as
  before. The first time that needs the internet; the loading screen says so if it fails, and offers to try again. The game asks for the
  file by the number in `ring.txt`, and the build stops if the two do not belong together (`ProjectSetup.CheckRing`).
- A lap takes 12 to 14 minutes. Three cars and eight more drivers get round in `CoreTests` (`-- --ring --laps` lists where drivers crash:
  the slower half of them scrapes along a rail about twenty times a lap and crashes about once in two laps).
- Same handling as everywhere. Slopes push and hold the car (`slopeGravity`), but the car does not jump, and its grip does not depend on
  the banking.
- The camera follows the slope of the road, not its banking.
- Records are kept per map.
- **Unmeasured on a phone:** frame rate and memory. In each view about as many triangles are drawn as in the town.
- Unfinished: no cones, marshals' boxes, gates or cars beside the track; the pit lane and the Grand Prix track are only seen from the
  Nordschleife, not driven on. The gravel trap at 15.3 km is grass.

## Graphics, step by step (28 Dec 2026)

Asked for by the owner, one after the other: procedural instancing, PBR textures, planar reflections, emissive bloom, volumetric
light, color grading.

1. **Grass (procedural instancing).** Every lawn next to the lap has real blades, with daisies and dandelions here and there. The
   graphics card grows them itself: the game only lists which squares of lawn are in view (0.03 ms, nothing thrown away), and one
   to three draw calls draw a tuft of 64 blades up to 1,536 times. About 29,000 triangles on average, 84,000 at the most. Blades
   get fewer with the distance and shrink away at 46 m, so none pops up. They are lit by the baked light; the car's shadow falls
   on them. "Graphics" in the settings makes them thinner (medium 60 %, low 30 %). `grass.bytes` adds 1.5 MB to the download.
2. **Relief and roughness (PBR textures).** Asphalt, paving, roof tiles and everything in the picture of the houses now also say
   which way each place faces and how rough it is (`surfaces-relief.png`, `atlas-relief.png`). The painters in
   `tools/build-town` know the shape of what they paint: chippings, rounded paving stones, waves of tiles, windows in their
   reveals, slats, beams, bricks, plaster. The light is physically based: the sun mirrored in rough surfaces (GGX) and the sky or
   the street mirrored in smooth ones. No pane hangs quite straight, so windows flash one after the other. The colours are the
   same as before. Costs one more texture for each pixel of the ground and the houses, and no more draw calls.
3. **Wet road (planar reflections).** A tenth of the road is under water, half of it is still damp: in hollows, ruts and along the
   kerbs, less in the sun and on slopes (`tools/build-town/water.py`; where it is wet is made up). Around the car the road is taken
   for a plane, and everything above it is drawn once more as it looks from below: houses, trees, hedges, fences and the car, which
   has a version of its own for that (`Runtime/Town/RoadMirror.cs`). Puddles mirror that sharply, damp asphalt blurred. This is the
   first step that costs a lot: 13 more draw calls and 60,000 to 90,000 more triangles a frame, in a quarter of the picture's
   pixels. So it depends on "Graphics" in the settings: high draws it at half the picture's size, medium at two fifths, low not at
   all (then puddles only mirror the sky). **Known:** the plane fits near the car; far puddles on hills mirror slightly shifted.
   Smoke, marks and grass are not mirrored.
4. **Glow (emissive bloom).** What is brighter than white glows in its own colour: exhaust flames, lamps, the sun in puddles,
   panes, paint and chrome. White walls in the sun stay below that, so no haze lies over the picture. Of the lamps at the back
   only the brake lights ever shine: during the countdown before a run (owner's wish, 29 Dec), and since 31 Dec while the player
   really brakes; that has stayed so with the headlights on (2 Jan). The surfaces put away how bright they really are in values just above 1 (`Shaders/Shine.hlsl`), so edges stay as smooth as they were. The glow is
   one pass of our own (`Runtime/Look/FinalPicture.cs`), not Unity's: it also takes over the last step of the pipeline, which
   copies the picture to the screen. Costs 9 more draw calls in a tenth of the picture's pixels, and one more texture for each
   pixel of the last step. Not drawn when "Graphics" is on low.
5. **Light in the air (volumetric light).** Where the sun gets between houses and trees, the morning haze shines; behind them it
   doesn't, and that makes beams. Which part of the air lies in the shade was worked out beforehand for every ray of the sun that
   one can look through while driving (0.6 MB). Cost: a small picture of 192 x 256 for each frame (three passes, one look into it
   for each pixel of the town) and one draw call for the sky. The beams get no brighter than a third of white, so that the road
   towards the sun stays visible, and those next to the camera are left out, because they would flicker past. The car and the smoke
   do not show them. Off at the lowest quality.
6. **Colours (color grading).** The last step sets the colours of the finished picture like a film lab: what is bright gets white
   slowly instead of all at once, a little more contrast and colour, cooler shadows, warmer light, corners up to a fifth darker
   (`Graded` in `Shaders/Picture.hlsl`). It is only arithmetic in a step that every picture goes through anyway: no more draw calls,
   no more textures. So it is on at every setting of "Graphics". The display and the menus lie on top and keep their colours; the
   garage is graded too.

## Gas and brake with the steering thumb (31 Dec 2026)

Pulled down a little, the thumb that steers takes the car off the gas; further down it brakes, the harder the further. At its
usual height the car has full gas and drives exactly as before. This is the owner's idea: Drifto has neither (see
`docs/drifto-reference.md`). A switch in the settings, "Pull down to brake", turns it off. Also ↓ or S on a keyboard and the left
trigger of a gamepad.

- **Telling a pull from steering** (`Core/Driving/ThumbPedal.cs`) is the hard part, because a thumb turns round its joint and so
  goes up and down while it only steers. The pedal learns the line along which this thumb steers and measures pulls from there;
  going down while going mostly sideways counts as steering; and the usual height follows a thumb that slowly wanders. On an
  iPhone 16 Pro Max the gas starts to fade 4.5 mm below the usual height and is gone after 8.5 mm, the brakes start at 10 mm and
  are full on at 20 mm. A thumb that rests low on the screen has a shorter way, so that it can always brake fully.
- **Tested with made-up thumbs** (`CoreTests/PedalTests.cs`, `--pedal`): their way sideways is the owner's own, read off his recordings
  of Drifto; how high his thumb was at the time was never recorded, so level, slanted and swinging ones are made up, which
  tremble, wander and sink. In 15 minutes of steering each, they come off the gas by mistake for 0.0 to 0.3 % of the time and never
  brake; 97 of 100 small pulls and 99 of 100 long ones are felt, after about a tenth of a second. **Known:** somebody with a strongly
  slanted thumb who changes hands in the middle of a run is misread for about a second, until the other thumb's line is learnt.
  How it feels under a real thumb is for the owner to say.
- **The car:** off the gas it slows by 1.6 m/s² (105 to 70 km/h in 6 s), the brakes by up to 8 more (in 1.1 s, 27 m). In a slide the angle
  stays when the gas goes, and the bend gets tighter as the speed drops. Off the gas a car that has stopped stays where it is, also
  on a hill. Stopping doesn't end a run any more; being on the gas and getting nowhere still does. The speed that a long stretch
  without drifting adds only grows on the gas.
- **The sound:** the turbo lets go and the exhaust pops when the player lifts off, not when the game guesses that a driver would. For a
  player who never lifts, or hasn't for 8 s, it goes on guessing as before.
- **On the screen:** the steering bar fades off the gas, a red strip grows along it while braking, and its knob goes down with the thumb.
  The brake lights shine. The first three runs begin with a line that explains it.

## Choice of map (1 Jan 2027)

- **The map "Test"**, a flat surface without a road, is gone, as the owner wished, with everything that was only there for it. Its
  number in the records, 5, stays unused. The browser check now tries steering, gas and brake on a long straight of the town.
- **Each card shows the course of its lap**, north up, with a dot at the finishing line. The lines have few corners (Sulzbach 46,
  Nordschleife 142) and are made from the maps themselves: `dotnet run --project unity/CoreTests -- --lines` writes
  `Core/Track/MapLines.Generated.cs`. `CoreTests` stops a release if a lap changes and its line does not.

## The ghost car (1 Jan 2027)

The best run on a map drives along in the next one, as a see-through car in pale blue. "Best" is what the records go by as well:
the most points. A switch in the settings, "Ghost car", turns it off; also in the middle of a run, from the pause menu.

- **What is kept** (`Core/Game/GhostRun.cs`): ten times a second the place, the heading and the front wheels, 2.6 KB a minute; in
  between the car goes along a smooth curve through them, never more than about a centimetre beside where it really was
  (`CoreTests/GhostTests.cs`, `--ghost`). One file for each map in the game's own folder, which the browser stores
  (`autoSyncPersistentDataPath` in the page's template). Clearing the records clears them too.
- **Scores from before 1 January 2027 have no ghost**, because those runs were never recorded. So the first ghost comes from the first run
  after that with any points at all, and gives way to every better one.
- **On the road** (`Runtime/Cars/GhostCar.cs`): both start with "GO". It is the car the run was driven with, leans and steers as it did then,
  touches nothing, and throws no shadow, smoke or reflection. Within 4.5 m of the own car and 6.5 m of the camera it fades, so that it
  never hides the road; at the start, where both stand in the same place, there is nothing to be seen of it. In the last 0.8 s of
  its run it fades away.
- **Its shape** is one of its own in each car's `-drive.bytes` (`tools/build-car/drive.mjs`, "ghost"): only the outermost skin, windows closed,
  about 9,500 triangles in one piece. It is drawn twice, first its depth and then its colour, so that the far side never
  shows through (`Resources/Slipline/Car/Ghost.shader`).
- How it looks and when it fades is this game's own design; Drifto has no ghost that we know of.

## Reflections on the car (31 Dec 2026)

Asked for by the owner. On both maps houses, trees, rails and the road now glide over paint, chrome and windows as the car drives
past them; before, it kept mirroring one picture taken at the start of the run. In the garage that has stayed.

- **How:** a phone cannot draw the surroundings again for every picture. So the lap was recorded beforehand as a scroll
  (`tools/build-town/beside.py`, `tools/build-ring/passing.py`): column by column, what is seen from 1 m above the middle of the
  road, straight across it and all around. A second picture says how far away that is. `Shaders/Beside.hlsl` follows each mirrored
  ray to its place in the scroll in three steps; behind it are the real clouds. Sulzbach 4 rows of 256 texels (3.4 texels a metre
  along the road), Nordschleife 11 rows of 128 (2.1 a metre). About 1 MB more to download for the town, 1.4 MB for the ring, and 2 MB
  each on the graphics chip.
- **What is not exact:** everything is seen straight across the road. What stands far ahead or behind is mirrored in the right place,
  but from the side; narrow gaps between houses close when one looks along the road. The distances are evened out over 9 m, or
  thin lines would dance on the paint. Other cars, smoke, and the car's own shadow on the road are not in it (tried: hardly to be seen).
- **Found on the way:** while the garage was open, the paint still got the shade of the place in the street where the car had been.

## Headlights, and light in the windows (2 Jan 2027)

Asked for by the owner. Each car drives with dipped headlamps, on both maps and in the menus.

- **Two beams** (`Shaders/Lamps.hlsl`, set for each frame by `Runtime/Look/Headlamps.cs`): wide and low, with the sharp upper edge that
  lamps for driving on the right have, which rises a little to the right. So they light up the road for some 50 m, and
  walls, hedges, rails and trees up to the height of the lamps. They turn, nod and lean with the body. The light is added to what
  the surfaces get from sun and sky, in the same pass: no more draw calls.
- **Stronger than in reality.** In the sun of this evening one would hardly see real headlamps on the road; here one should. In the
  shade they are seen best. **Known:** nothing throws a shadow in this light, and puddles do not mirror the lamps themselves.
- **The lamps of the cars** (`Beam` in `tools/build-car/assemble.py`): the Audi's and the E46's outer lens, bluish white as xenon is, the M4's, white as light-emitting diodes are, and the
  Opel's outer reflector, yellowish as halogen is. They shine in the garage as well. High beams, fog lamps and the rear lamps stay off, the
  ghost car has no lights.
- **Light in the houses:** 3,600 window panes in the town have a lit room behind them, in about every other house and most shops. Who is at home is made up
  (`Face.light` in `tools/build-town/depth.py`), always the same. Curtains glow, and the wet road mirrors it. It costs no
  triangle and no draw call. Houses further than 60 m from the lap and those along the Nordschleife have painted windows, which stay dark.

## Sound that answers the surroundings (2 Jan 2027)

Asked for by the owner. What the car sounds like depends on what stands beside the road, on both maps, at every metre.

- **Houses and walls** throw engine, pops and bangs back, louder on the side where they are close, later the farther away they are. In
  the narrow streets a bang rings on for half a second and the engine is 2 to 5 dB louder, on the open road nothing comes back. **Bridges**
  boom, **woods** answer softly and without bright tones. All of it is worked out beforehand from the maps' own houses, rails and trees
  (`tools/build-sound/around.py`, 0.4 MB for both maps); while driving, the game only looks up 14 numbers per picture.
- **Wet patches:** where the road shines the tyres hiss, hum less and squeal less.
- **The car's own sound is the same as before**, only what comes back is added. Nothing is switched: each part glides, and what is already on
  its way sounds out. Measured on drives of 30 s through the game's own sound player (`tools/build-sound/listen.mjs`): no clicks, no hollow
  tone, both sides equally loud on average, 31 s of sound worked out in 2 s. **Judged by measurements only, never by ear.**
- **Known:** it takes headphones to hear on which side a wall stands; the speakers of a phone held upright hardly tell left from right.
  Crashes, chimes and music do not echo. Small things (parked cars, signs) are not
  in the calculation. Only the web build has it: the Unity editor and a future native app play the car without surroundings
  (`SoundOut.Around`).

## Evening light and clouds (31 Dec 2026)

Asked for by the owner. The sun stands 15 degrees high in the west-south-west, in both maps and in the menus.

- **Sky:** clear air, streaks of ice and a field of cumulus clouds, calculated once as light goes through them
  (`tools/build-sky`), in one picture for all directions (5 MB on the graphics chip). Drawing it costs two looks into pictures per pixel
  of the sky. Puddles and the car mirror the same clouds. **Known:** the clouds stand still.
- **Pictures that Unity does not compress:** it leaves those whose sides are no powers of two as they are, without a word: the
  clouds took 33 MB and the Opel's tail lamps 10 MB. The build now scales such pictures up (`Editor/GameTextures.cs`) and stops if
  one is still not compressed.
- **Light on the maps:** calculated again for the low sun (`light.py`, `shine.py`). About half of the driving lane lies in the sun.
  Shadows are up to 3.7 times as long as things are tall, so the car's own shadow now reaches 8.5 m.
- **Shade on the car:** a low ray that meets the roof comes down behind the next house. So the car now asks for the sun at two
  heights, on the road and 1.1 m above it (`carsun.py`, `CarShade` in `Shaders/Car.hlsl`).
- **Found on the way, on the Nordschleife:** a piece of the distant fields lay across half of the track at kilometre 9 (the ground
  far away is made of large triangles, and one of them cut through a hollow); and the concrete slabs of the Karussell stood up to
  25 cm above the height at which the car drives, so its wheels sank in. `tools/build-ring/ground.py` now presses the distant
  ground under everything near the track, and the height the car feels is taken from the road as it is drawn (`write.py`).
- **Not measured:** frames per second on phones. The new light needs no more draw calls than the old one.

## Speed: less to draw, the same picture (28 Dec 2026)

Asked for by the owner: frustum culling, occlusion culling, draw call batching, level of detail, billboard impostors, light baking,
object pooling. Measured at fifteen places of the lap:

| | before | now |
|---|---|---|
| Draw calls a frame | 143–264 | 28–36 |
| Triangles a frame | 470,000–1,109,000 | 114,000–169,000 |

- **Frustum and occlusion culling:** the lap is cut into chapters of 64 m. For each the file knows what can be seen from there
  (`tools/build-town/sight.py`); the rest isn't drawn. A check with 2,880 cameras of its own (`sight_check.py`) misses 0.0015 % of
  the pixels, 0.07 % in the worst picture.
- **Batching:** everything that stands still and shares a material is one draw call. Asphalt, paving, grass and roofs share one
  material with a stack of textures.
- **Level of detail and impostors:** trees become simpler and, farther away, one flat picture drawn from eight sides. They change
  over in a soft dissolve. The cars have a version for driving with half the triangles in 7 draw calls instead of 18, plus 1
  instead of 13 for the shadow. Menus and the garage show the full model.
- **Baked light:** the shadows of houses, trees and fences and the light between the houses are worked out beforehand, with three
  bounces of light. Only the car's shadow is computed while driving. **Known:** the crowns still sway in the wind, but their
  shadows on the ground now stand still.
- **Pooling:** smoke, skid marks, flames and the texts over the car are made once and used again.
- **Found on the way:** the first version of the lighter cars had its pictures upside down (number plate, lamps, dark places in the
  paint): glTF counts the height in a picture from the top, Unity from the bottom, and the comparison outside of Unity made the
  same mistake twice. `CoreTests` now reads the number plates.
- **Not measured:** frames per second on the owner's iPhone. "Show FPS" in the settings tells.

## Garage (26 Dec 2026)

- The car stands still in a dark photo studio (`Runtime/Showroom.cs`, `Shaders/Studio.hlsl`) and is turned with a finger. A drag
  across the screen is half a turn, a push runs out softly, pulling down shows the car from above, two fingers zoom to the place
  between them. How it turns is engine-free (`Core/Driving/Turntable.cs`) and covered by `CoreTests`, which also check that the
  whole car is in the picture from every side.
- The town is switched off meanwhile. The studio has lamps that only the paint reflects, a light and shadow of its own, and a floor
  with a faint mirror image (a second copy of the car, upside down: twice the triangles of the car, but nothing else is drawn).
- Black paint was 70 % metal and looked grey; it is lacquer now. Silver was 85 % metal and looked dark; it is 60 % now.

## Car material (26 Dec 2026)

- **White dots and jagged edges on chrome** (wheels, rings, exhaust tips, bumper edges), all over the game: Unity's Lit shader
  gives a thin curved part a highlight so narrow that it changes from pixel to pixel between lamp-white and black. The car has
  its own shader now (`Shaders/Car.hlsl`): the same light formulas, but highlights get wider where a surface turns quickly within
  a pixel, and nothing gets much brighter than white. It also gives the paint a clear coat and lights the mirror image in the
  garage like the car itself.
- It has no switches (keywords) of its own, so the material templates that kept Lit's variants in the build are gone, and with
  them the reason why nothing glowed (see "Nothing glowed in builds").
- **Tone mapping, colour grading and bloom never ran in any build.** A renderer made by a script has no post-process data
  (`UniversalRendererData.postProcessData`), and Unity then skips all of it without a message. All colours were judged on
  pictures from real builds, so they are right as they are; the settings that did nothing are removed. (28 Dec: glow and
  colour grading have come back as a pass of our own, see "Graphics, step by step".)
- The garage's lamps fade out towards their edges: windows showed the old, evenly bright ones as flat grey plates.
- **A rim glowed under the car** in the floor's reflection, and the grille looked flat: only the paint knew where the car hides
  the light. Now all parts do (see `tools/build-car/README.md`), and the mirror image has no glaring spots.
- **The black pillars between the side windows looked light grey** when the garage's main light hit them: satin plastic shone as
  much as a smooth surface. The model now says how much of that shine each material has (red channel of its surface table).

## Shadows (26 Dec 2026)

- **Edges looked like stairs** since the first build: a render pipeline asset made by a script has soft shadows switched off
  (`m_SoftShadowsSupported`), and the lights' own setting is ignored then. `ProjectSetup` switches them on.
- The first of the two shadow pictures now covers only the 17 m round the car, and is larger in High graphics (4096).

## Browser check (26 Dec 2026)

- Every build is played by a real browser before it goes online (`tools/check-build.mjs`, job `browser-check`): it drives, opens the
  menus, turns the car in the garage, and fails on any error message, on a picture that does not change or on text that does not fit.
  The part `ghost` ends a run with points, looks for the ghost in the next one, loads the page again, and looks once more.
  Each further car has a part of its own (`cars:1`, `cars:2`, …; add one to `deploy.yml` with every new car). They run side by
  side, because all cars in one part came too close to the 15 minutes a part may take.
  The pictures are in the job's log; `node tools/check-build.mjs --from-log <log> <folder>` takes them out.
  The same check plays a game that is already online: `node tools/check-build.mjs <address> <folder> screens`.
- A build of another branch runs the same checks and more pictures, but is not published:
  `gh workflow run deploy.yml --ref <branch>`.
- It uses a computer's browser with software rendering: it says nothing about speed or about Safari.

## Menu car (24 Dec 2026, rebuilt on 1 Jan 2027)

- The owner wished for drifts that begin slowly and smoothly. `Core/Driving/ShowDriver.cs` used to swing the car to the angle a
  bend needs as soon as it came: in 0.3 to 0.5 s, with the nose turning at up to 111 degrees per second.
- Now it plans the next four seconds with the handling law itself and looks for the gentlest steering that keeps the car on its
  road ("iLQR", twenty times a second, one step of improvement each time). A drift takes 1.2 to 1.6 s to build up, the nose never
  swings faster than 29 degrees per second, and small kinks of the road are driven straight instead of drifted. For that the car
  leaves the middle of the road by up to 2.6 m; its body always stays at least 0.7 m away from the kerbs.
- `Core/Town/ShowReel.cs` shows the six long drifts of the lap, each from about two seconds before the car starts to slide, with a
  fade between them. Behind the other screens the car goes on round the lap. `CoreTests` check all this with every car;
  `dotnet run --project unity/CoreTests -- --scenes` looks for such scenes, `--scenes 3610:3750` looks at one.
- `ShowDriver` only suits flowing roads. The run-out after a finish and the overlay's Bot still use `SteerBot`.
