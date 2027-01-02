// Plays a drive through the game's own sound player in a browser without a window, to listen to and to measure.
//
//   dotnet unity/CoreTests/bin/Release/net8.0/CoreTests.dll --echo <folder> <town|ring> <first metre> <seconds> [car] [samples a second]
//   node tools/build-sound/listen.mjs <folder> [dry]
//
// writes <folder>/with.wav (or dry.wav: the car without its surroundings), stereo, 32 bit. The browser's offline player stops for each
// picture of the drive and is told then, by the same calls as in the game, how loud the echoes are.
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const [folder, how] = process.argv.slice(2);
const here = dirname(fileURLToPath(import.meta.url));
const code = await readFile(join(here, "../../unity/Assets/Plugins/WebGL/SliplineAudio.jslib"), "utf8");
const about = JSON.parse(await readFile(join(folder, "about.json"), "utf8"));
const data = {};
for (const name of ["drive", "frames", "answers"]) data[name] = (await readFile(join(folder, name + ".f32"))).toString("base64");

const browser = await chromium.launch();
const page = await browser.newPage();
page.on("console", (m) => console.log("page:", m.text()));
page.on("pageerror", (e) => { console.error(e); process.exitCode = 1; });
await page.goto("about:blank");
const out = await page.evaluate(async ({ code, about, data, dry }) => {
  const floats = (text) => { const b = atob(text), a = new Uint8Array(b.length); for (let i = 0; i < a.length; i++) a[i] = b.charCodeAt(i); return new Float32Array(a.buffer); };
  const drive = floats(data.drive), frames = floats(data.frames), answers = floats(data.answers);
  const seconds = drive.length / about.rate + 1;
  const ctx = (window.slipAudio = new OfflineAudioContext(2, Math.ceil(seconds * about.player), about.player));
  // what the library finds around it in the game
  const memory = new ArrayBuffer(4 * (Math.max(drive.length, answers.length) + 1024));
  Object.assign(window, { HEAPF32: new Float32Array(memory), HEAP32: new Int32Array(memory), LibraryManager: { library: {} }, mergeInto: Object.assign, autoAddDeps() {} });
  (0, eval)(code + "\nwindow.SA = SliplineAudio.$SA;");
  const game = window.LibraryManager.library;
  const put = (a) => { (a instanceof Int32Array ? window.HEAP32 : window.HEAPF32).set(a); return 0; };
  const clip = game.SlipAudio_Clip(put(drive), drive.length, about.rate);
  if (game.SlipAudio_Rate() !== about.player) throw new Error("the player runs at " + game.SlipAudio_Rate());
  let at = 0;
  const ids = about.answers.map((n) => { const id = game.SlipAudio_Clip(put(answers.subarray(at, at + n)), n, about.player); at += n; return id; });
  window.HEAP32.set(ids); window.HEAPF32.set(about.later, 64);
  if (!dry) game.SlipAudio_Echo(0, 256, about.later.length);
  const src = ctx.createBufferSource();
  src.buffer = window.SA.clips[clip]; src.connect(window.SA.buses[0]); src.start(0);
  const row = about.row, parts = row - 4;
  const tell = (i) => game.SlipAudio_Around(put(frames.subarray(i * row + 4, (i + 1) * row)), parts, 0.04);
  tell(0);
  for (let i = 1; i * row < frames.length; i++) ctx.suspend(frames[i * row]).then(() => { tell(i); ctx.resume(); });
  const began = performance.now(), sound = await ctx.startRendering(), took = (performance.now() - began) / 1000;
  const both = new Float32Array(sound.length * 2), l = sound.getChannelData(0), r = sound.getChannelData(1);
  for (let i = 0; i < l.length; i++) { both[2 * i] = l[i]; both[2 * i + 1] = r[i]; }
  const bytes = new Uint8Array(both.buffer); let text = "";
  for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
  return { sound: btoa(text), seconds, took };
}, { code, about, data, dry: how === "dry" });
await browser.close();

const sound = Buffer.from(out.sound, "base64"), head = Buffer.alloc(44);
head.write("RIFF", 0); head.writeUInt32LE(36 + sound.length, 4); head.write("WAVEfmt ", 8); head.writeUInt32LE(16, 16);
head.writeUInt16LE(3, 20); head.writeUInt16LE(2, 22); head.writeUInt32LE(about.player, 24); head.writeUInt32LE(about.player * 8, 28);
head.writeUInt16LE(8, 32); head.writeUInt16LE(32, 34); head.write("data", 36); head.writeUInt32LE(sound.length, 40);
const file = join(folder, how === "dry" ? "dry.wav" : "with.wav");
await writeFile(file, Buffer.concat([head, sound]));
console.log(`${file}: ${out.seconds.toFixed(0)} s of sound, worked out in ${out.took.toFixed(1)} s`);
