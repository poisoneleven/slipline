using System;
using System.Collections.Generic;
using System.Linq;
using Slipline.Core;

/// <summary>
/// The sounds: the recorded engine, its pops, bangs and turbos, what the car's motion makes of them, and everything
/// that is generated in code. Preview renders a drive to listen to.
/// </summary>
static class SoundTests
{
    const float Dt = DriveSession.Dt;
    const int Rate = SynthBank.Rate;

    static SoundBank Bank(string name)
    {
        using var s = typeof(SoundTests).Assembly.GetManifestResourceStream(name + ".bytes");
        var b = new byte[s.Length];
        for (int at = 0; at < b.Length;) at += s.Read(b, at, b.Length - at);
        return SoundBank.Read(b);
    }

    public static void Run(VehicleParams p, Action<string, bool, string> check)
    {
        foreach (var (id, engine) in EngineProfile.All)
        {
            var car = Car.All.First(c => c.id == id);
            void Check(string name, bool ok, string detail) => check(car.name + ": " + name, ok, detail);
            var bank = Bank(engine.sounds);
            Recordings(bank, engine, Check);
            Revs(bank, engine, Check);
            Gearbox(car.handling, engine, Check);
            if (engine.pops > 0f) Exhaust(p, engine, bank, Check);
            Quiet(p, engine, Check);
        }
        Tyres(p, check);
        Generated(check);
        Answers(check);
        Around(check);
    }

    // ---- what is in the files ----

    static float Peak(float[] b) => b.Max(v => MathF.Abs(v));
    static float Rms(float[] b) => MathF.Sqrt(b.Average(v => v * v));
    static float Db(float v) => 20f * MathF.Log10(v + 1e-9f);

    /// <summary>Whether a loop's end runs into its beginning like any other step in it.</summary>
    static bool Seamless(float[] b)
    {
        float typical = 0f, seam = MathF.Abs(b[0] - b[^1]);
        for (int i = 1; i < b.Length; i++) typical += MathF.Abs(b[i] - b[i - 1]);
        return seam < 8f * typical / (b.Length - 1) + 0.03f;
    }

    static bool Sane(float[] b, float limit) => b.All(v => !float.IsNaN(v) && MathF.Abs(v) <= limit);

    /// <summary>The average working cycle of an engine loop, as 720 points.</summary>
    static float[] Cycle(SoundBank.Clip c)
    {
        const int points = 720;
        var row = new float[points];
        double step = c.samples.Length / (double)c.cycles / points;
        for (int k = 0; k < c.cycles * points; k++)
        {
            double at = k * step; int i = (int)at;
            row[k % points] += c.samples[i % c.samples.Length] + (float)(at - i) * (c.samples[(i + 1) % c.samples.Length] - c.samples[i % c.samples.Length]);
        }
        float mean = row.Average(), size = MathF.Sqrt(row.Sum(v => (v - mean) * (v - mean)));
        return row.Select(v => (v - mean) / size).ToArray();
    }

    static void Recordings(SoundBank bank, EngineProfile engine, Action<string, bool, string> check)
    {
        var loops = bank.All("load ").Concat(bank.All("lift ")).Concat(bank.All("spool")).ToArray();
        var broken = bank.clips.Where(c => !Sane(c.samples, 1f)).Concat(loops.Where(c => !Seamless(c.samples))).Select(c => c.name).ToList();
        Check("recordings are in range and loop without a seam", broken.Count == 0 && loops.Length > 10 && bank.All("spool").Length == (engine.turbo > 0f ? 1 : 0), $"{bank.clips.Count} clips, {bank.clips.Sum(c => c.seconds):F0} s {string.Join(", ", broken)}");

        // loops of neighbouring speeds have to begin at the same crank angle, or fading between them would sound like two engines
        string log = ""; bool ok = true;
        foreach (string row in new[] { "load ", "lift " })
        {
            var set = bank.All(row).OrderBy(c => c.rpm).ToArray();
            for (int i = 1; i < set.Length; i++)
            {
                float[] a = Cycle(set[i - 1]), b = Cycle(set[i]);
                float here = a.Zip(b).Sum(v => v.First * v.Second), best = Enumerable.Range(0, 720).Max(k => Enumerable.Range(0, 720).Sum(j => a[j] * b[(j + k) % 720]));
                if (set[i - 1].rpm > 1800f) ok &= here > 0.7f * best && here > 0.3f; // slower than that it only turns for a moment, when the car stops
                log += $" {set[i - 1].rpm:F0}-{set[i].rpm:F0}: {here:F2}";
            }
        }
        Check("engine loops turn in step", ok, "alike" + log);

        if (engine.pops <= 0f) return;
        // a bang hits at once, and then dies away; a crackle is over sooner
        float Hit(SoundBank.Clip c) { float top = Peak(c.samples); return Array.FindIndex(c.samples, v => MathF.Abs(v) > 0.7f * top) * 1000f / c.rate; }
        var kinds = engine.turbo > 0f ? new[] { "pop ", "bang ", "shift ", "blowoff ", "flutter " } : new[] { "pop ", "bang ", "shift " };
        var shots = kinds.ToDictionary(k => k, k => bank.All(k));
        float slowest = shots["pop "].Concat(shots["bang "]).Max(Hit);
        bool ends = shots.Values.SelectMany(x => x).All(c => c.samples.Skip(c.samples.Length - 60).All(v => MathF.Abs(v) < 0.05f));
        float Median(IEnumerable<float> x) { var s = x.OrderBy(v => v).ToArray(); return s[s.Length / 2]; }
        float pop = Median(shots["pop "].Select(c => DecayMs(c.samples, c.rate))), bang = Median(shots["bang "].Select(c => DecayMs(c.samples, c.rate)));
        check("bangs hit at once and die away", slowest < 6f && ends && bang > 2f * pop && shots.Values.All(x => x.Length > 0),
            $"{string.Join(", ", shots.Select(x => $"{x.Value.Length} {x.Key.Trim()}"))}; loudest after {slowest:F1} ms at most, pops last {pop:F0} ms, bangs {bang:F0} ms");

        void Check(string name, bool good, string detail) => check(name, good, detail);
    }

    /// <summary>Time until a sound has lost 99% of its energy.</summary>
    static float DecayMs(float[] b, int rate)
    {
        float all = b.Sum(v => v * v), sum = 0f;
        for (int i = 0; i < b.Length; i++) if ((sum += b[i] * b[i]) >= 0.99f * all) return i * 1000f / rate;
        return 0f;
    }

    // ---- how they are played ----

    /// <summary>Plays a car's voices the way the game's sound player does, without its tone filter and its rounded ceiling.</summary>
    sealed class Mixer
    {
        readonly CarVoices voices;
        readonly double[] at;
        readonly float[] volume, pitch;
        double turboAt; float turboVol;
        readonly List<(CarVoices.Play play, double at)> shots = new List<(CarVoices.Play, double)>();
        public readonly List<float> engine = new List<float>(), exhaust = new List<float>(), turbo = new List<float>();

        public Mixer(CarVoices v) { voices = v; at = new double[v.loops.Length]; volume = new float[v.loops.Length]; pitch = (float[])v.engine.pitches.Clone(); }

        static float Read(SoundBank.Clip c, double i)
        {
            int n = c.samples.Length, a = (int)i; float f = (float)(i - a);
            return c.samples[a % n] * (1f - f) + c.samples[(a + 1) % n] * f;
        }

        public void Play(float seconds, float turboPitch)
        {
            foreach (var s in voices.plays) shots.Add((s, -s.delay * voices.clips[s.clip].rate * s.pitch));
            int n = (int)MathF.Round(seconds * Rate);
            float k = 1f - MathF.Exp(-1f / (0.02f * Rate));
            for (int i = 0; i < n; i++)
            {
                float e = 0f, x = 0f;
                for (int l = 0; l < at.Length; l++)
                {
                    var c = voices.clips[voices.loops[l]];
                    volume[l] += (voices.engine.volumes[l] - volume[l]) * k; pitch[l] += (voices.engine.pitches[l] - pitch[l]) * k;
                    if (volume[l] > 1e-4f) e += Read(c, at[l]) * volume[l];
                    at[l] = (at[l] + pitch[l] * c.rate / Rate) % c.samples.Length;
                }
                for (int s = shots.Count - 1; s >= 0; s--)
                {
                    var (play, pos) = shots[s]; var c = voices.clips[play.clip];
                    if (pos >= 0) x += Read(c, pos) * play.volume;
                    pos += play.pitch * c.rate / Rate;
                    if (pos < c.samples.Length - 1) shots[s] = (play, pos); else shots.RemoveAt(s);
                }
                engine.Add(e); exhaust.Add(x);
                if (voices.turbo < 0) { turbo.Add(0f); continue; }
                turboVol += (voices.turboVol - turboVol) * k * 0.5f;
                var t = voices.clips[voices.turbo];
                turbo.Add(Read(t, turboAt) * turboVol);
                turboAt = (turboAt + turboPitch * t.rate / Rate) % t.samples.Length;
            }
        }
    }

    /// <summary>One slow sweep through the revs: no speed may stand out, and nothing may jump where one loop takes over from the next.</summary>
    static void Revs(SoundBank bank, EngineProfile engine, Action<string, bool, string> check)
    {
        string log = ""; bool ok = true;
        foreach (float open in new[] { 1f, 0f })
        {
            var v = new CarVoices(bank);
            var m = new CarSoundModel(engine) { open = open, engineVol = 1f, rpm = 1400f };
            v.Update(m);
            var mix = new Mixer(v);
            const float seconds = 6f;
            for (float t = 0f; t < seconds; t += Dt) { m.rpm = 1400f * MathF.Pow((engine.redlineRpm - 50f) / 1400f, t / seconds); v.Update(m); mix.Play(Dt, 0f); }
            var level = new List<float>();
            int w = Rate / 5;
            for (int i = w; i + w <= mix.engine.Count; i += w / 2) level.Add(Db(Rms(mix.engine.GetRange(i, w).ToArray())));
            float spread = level.Max() - level.Min(), step = level.Zip(level.Skip(1)).Max(x => MathF.Abs(x.Second - x.First));
            ok &= spread < 4.5f && step < 2.5f;
            log += $"{(open > 0f ? "under load" : ", off the throttle")} {level.Average():F1} dB, spread {spread:F1}, largest step {step:F1}";
        }
        check("engine is even all through its revs", ok, log);
    }

    /// <summary>Gearbox: the revs climb with the speed and shift up, inside the engine's range; the turbo blows off on shifts.</summary>
    static void Gearbox(VehicleParams p, EngineProfile engine, Action<string, bool, string> check)
    {
        var m = new CarSoundModel(engine);
        var car = new DriftVehicleSim(p);
        var ses = new DriveSession(car, TestCourse.Create());
        ses.Respawn(5f, 0f);
        int shifts = 0, last = 1, blowOffs = 0, bursts = 0; float max = 0f;
        for (int i = 0; i < (int)(14f / Dt); i++)
        {
            ses.StepOnce(VehicleInput.Auto(0f));
            if (i % 2 == 0)
            {
                m.Update(Dt * 2, car, 1f, false, true);
                blowOffs += m.shots.Count(s => s.kind == CarShot.BlowOff); bursts += m.shots.Count(s => s.kind == CarShot.Shift);
            }
            if (m.gear > last) shifts++;
            last = m.gear; max = MathF.Max(max, m.rpm);
        }
        check("engine revs and shifts within its range", shifts >= 2 && max <= m.engine.redlineRpm + 1f && (engine.turbo > 0f ? blowOffs >= 1 : blowOffs == 0) && bursts == (engine.pops > 0f ? shifts : 0),
            $"{shifts} shifts, {bursts} of them with a burst, up to {max:F0} rpm, {blowOffs} blow-offs");
    }

    /// <summary>A robot's drive, 60 pictures a second: through the town from its start, or anywhere else.</summary>
    static void Drive(VehicleParams p, EngineProfile engine, float seconds, Action<float, CarSoundModel, DriveSession> each, TownRoad road = null, float from = 5f, Surroundings around = null)
    {
        var m = new CarSoundModel(engine);
        var car = new DriftVehicleSim(p);
        road ??= TownTests.Road();
        var ses = new DriveSession(car, road.Drive());
        ses.Respawn(from, from > 5f ? 20f : 0f);
        var bot = new SteerBot { style = 1f };
        for (int i = 0; i < seconds / Dt; i++)
        {
            ses.StepOnce(VehicleInput.Auto(bot.Update(car, ses.track, ses.q.s, Dt)));
            if (ses.offRoad) ses.Respawn(ses.q.s, 12f);
            if (i % 2 == 0) { m.Update(Dt * 2, car, 1f, ses.onGrass, true, ses.touching, around == null ? 0f : around.UnderWheels(road.InLap(ses.q.s), ses.q.lateral)); each(i * Dt, m, ses); }
        }
    }

    /// <summary>
    /// Pops and bangs on a drive: when they come, how close together, and whether they stand out. The yardstick is a
    /// recording of a real twin-turbo V6 off the throttle: 25 a second, half of them within 31 ms, spread over 17 dB.
    /// </summary>
    static void Exhaust(VehicleParams p, EngineProfile engine, SoundBank bank, Action<string, bool, string> check)
    {
        const float seconds = 120f;
        int lifts = 0, silent = 0, ups = 0, wrong = 0, last = 1; bool was = false;
        float since = 9f, liftAt = -9f, longest = 0f, limiter = 0f; bool banged = true;
        var count = new int[5];
        var times = new List<float>(); var loud = new List<float>(); var wait = new List<float>();
        CarVoices v = new CarVoices(bank); Mixer mix = null;
        Drive(p, engine, seconds, (t, m, car) =>
        {
            if (m.lifting && !was) { if (!banged) silent++; lifts++; liftAt = t; banged = m.rpm < 0.45f * m.engine.redlineRpm; }
            was = m.lifting;
            if (m.gear > last) { ups++; liftAt = t; }
            since = m.lifting || m.gear != last ? 0f : since + Dt * 2;
            if (m.rpm > m.engine.redlineRpm - 40f) limiter += Dt * 2;
            last = m.gear;
            foreach (var s in m.shots)
            {
                count[(int)s.kind]++;
                if (s.kind > CarShot.Shift) continue;
                if (since > 1f && m.open > 0.5f) wrong++; // on the limiter the ignition is off for moments as well
                if (s.kind == CarShot.Bang) banged = true;
                if (s.kind != CarShot.Pop) continue;
                if (times.Count > 0) longest = MathF.Max(longest, t + s.delay - times[^1]);
                times.Add(t + s.delay); loud.Add(Db(s.strength));
            }
            v.Update(m);
            if (t > 40f) return; // enough to measure how loud they are
            mix ??= new Mixer(v);
            mix.Play(Dt * 2, m.turboPitch);
        });
        times.Sort(); loud.Sort();
        var gaps = times.Zip(times.Skip(1)).Select(x => x.Second - x.First).Where(g => g < 0.15f).OrderBy(g => g).ToList();
        float median = gaps[gaps.Count / 2] * 1000f, range = loud[loud.Count * 95 / 100] - loud[loud.Count / 20];
        check("volleys of pops with a real bang at every lift", wrong == 0 && silent == 0 && lifts > 30 && count[1] >= lifts * 9 / 10 && count[0] > lifts * 5 && median > 20f && median < 45f && range > 10f && longest < 30f,
            $"in {seconds:F0} s: {lifts} lifts, {ups} upshifts, {count[0]} pops, {count[1]} bangs, {count[2]} shift bursts, {count[3]} blow-offs, {count[4]} flutters; half the pops within {median:F0} ms, {range:F0} dB between loud and soft, longest pause {longest:F0} s, {limiter:F0} s on the limiter");

        // loudness in slices of 40 ms: the engine runs on, and the bangs have to tower above it
        var slices = Enumerable.Range(1, mix.engine.Count / (Rate / 25) - 2).Select(i => (engine: Rms(mix.engine.GetRange(i * Rate / 25, Rate / 25).ToArray()),
            exhaust: Rms(mix.exhaust.GetRange(i * Rate / 25, Rate / 25).ToArray()), turbo: Rms(mix.turbo.GetRange(i * Rate / 25, Rate / 25).ToArray()))).Skip(50).ToList();
        float running = Db(slices.Select(s => s.engine).OrderBy(x => x).ElementAt(slices.Count / 2)), bangs = Db(slices.Select(s => s.exhaust).OrderBy(x => x).ElementAt(slices.Count * 98 / 100));
        float whistle = Db(slices.Max(s => s.turbo));
        bool turbo = engine.turbo > 0f ? whistle < running - 3f && whistle > running - 22f : whistle < -120f;
        check("bangs tower above the engine, the turbo stays below it", bangs - running > 6f && bangs - running < 16f && turbo, $"engine {running:F1} dB, bangs {bangs:F1} dB, turbo at most {whistle:F1} dB");
    }

    /// <summary>No pops without a reason: standing, after a crash, on a straight road, in a held slide.</summary>
    static void Quiet(VehicleParams p, EngineProfile engine, Action<string, bool, string> check)
    {
        int heard = 0;
        var car = new DriftVehicleSim(p) { speed = 25f };
        var m = new CarSoundModel(engine);
        void Go(float seconds, float throttle, bool active, bool count)
        {
            for (int i = 0; i < seconds / Dt; i++) { m.Update(Dt, car, throttle, false, active); if (count) heard += m.shots.Count; }
        }
        Go(4f, 1f, true, false); Go(6f, 1f, true, true);
        car.slipAngle = 0.6f;
        Go(2f, 1f, true, false); Go(6f, 1f, true, true);
        Go(0.05f, 0f, false, false); Go(5f, 0f, false, true);
        check("no pops while standing, cruising or holding a slide", heard == 0, $"{heard}");
    }

    static void Tyres(VehicleParams p, Action<string, bool, string> check)
    {
        var m = new CarSoundModel();
        var car = new DriftVehicleSim(p) { speed = 20f };
        m.Update(0.016f, car, 1f, false, true);
        float grip = m.screechVol;
        car.slipAngle = 30f * MathF.PI / 180f;
        m.Update(0.016f, car, 1f, false, true);
        check("tyres screech when sliding, not when gripping", grip < 0.01f && m.screechVol > 0.4f, $"{grip:F2} gripping, {m.screechVol:F2} at 30°");
    }

    // ---- what is made in code ----

    static readonly (string name, Func<float[]> make)[] Effects =
    {
        ("mult", () => SynthBank.MultTick()), ("bank", () => SynthBank.BankChime(false)), ("bank big", () => SynthBank.BankChime(true)), ("fail", () => SynthBank.FailTone()),
        ("whoosh", () => SynthBank.Whoosh()), ("beep", () => SynthBank.Beep(false)), ("go", () => SynthBank.Beep(true)),
        ("crash", () => SynthBank.Crash()), ("thud", () => SynthBank.Thud()),
    };

    static void Generated(Action<string, bool, string> check)
    {
        var loops = new[] { ("screech", SynthBank.Screech()), ("gravel", SynthBank.Gravel()), ("road", SynthBank.Road()), ("scrape", SynthBank.Scrape()), ("spray", SynthBank.Spray()) };
        var broken = loops.Where(x => !Sane(x.Item2, 0.9f) || !Seamless(x.Item2)).Select(x => x.Item1).ToList();
        check("tyre and road loops are clean and seamless", broken.Count == 0, $"{loops.Length} loops {string.Join(", ", broken)}");

        // one-shots: finite, in range, and they fade out (no click at the end)
        var bad = Effects.Select(x => (x.name, buf: x.make())).Where(x => !Sane(x.buf, 0.9f) || x.buf.Skip(x.buf.Length - 200).Any(v => MathF.Abs(v) > 0.05f)).Select(x => x.name).ToList();
        check("effects are in range and fade out", bad.Count == 0, $"{Effects.Length} effects {string.Join(", ", bad)}");

        var clicks = Enumerable.Range(0, 3).Select(i => SynthBank.UiClick(i)).ToArray();
        check("button clicks are short and clean", clicks.All(c => c.Length < Rate / 4 && MathF.Abs(c[^1]) < 0.01f && Sane(c, 0.5f)), string.Join(", ", clicks.Select(c => $"{c.Length * 1000 / Rate} ms")));
    }

    // ---- what comes back from the surroundings ----

    static byte[] Resource(string name)
    {
        using var s = typeof(SoundTests).Assembly.GetManifestResourceStream(name);
        var b = new byte[s.Length];
        for (int at = 0; at < b.Length;) at += s.Read(b, at, b.Length - at);
        return b;
    }

    /// <summary>The answers of walls, street, woods and bridge: as loud as what goes in, dying away, no two ears alike.</summary>
    static void Answers(Action<string, bool, string> check)
    {
        string log = ""; bool ok = true;
        foreach (int rate in new[] { 44100, 48000 })
        {
            var all = EchoBank.All(rate); var again = EchoBank.All(rate);
            for (int k = 0; k < all.Length; k++)
            {
                var a = all[k]; float loud = MathF.Sqrt(a.Sum(v => v * v)), end = a.Skip(a.Length - a.Length / 50 - 2).Max(v => MathF.Abs(v)), top = Peak(a);
                ok &= Sane(a, 1.5f) && loud > 0.2f && loud < 1.05f && end < 0.06f * top && a.SequenceEqual(again[k]);
                if (k % 2 == 1) { float same = a.Zip(all[k - 1]).Sum(v => v.First * v.Second) / (loud * MathF.Sqrt(all[k - 1].Sum(v => v * v))); ok &= same < 0.9f; if (rate == 48000) log += $" {new[] { "front", "street", "woods", "bridge" }[k / 2]} {a.Length * 1000 / rate} ms {Db(loud):F1} dB, ears alike {same:F2};"; }
            }
        }
        check("echoes are as loud as they should be and die away", ok, log.Trim().TrimEnd(';'));
    }

    /// <summary>What the two maps answer: loud between the houses, next to nothing in the open, a boom under the bridges, and never a jump.</summary>
    static void Around(Action<string, bool, string> check)
    {
        foreach (var (name, road) in new[] { ("town", TownTests.Road()), ("ring", RingTests.Road()) })
        {
            var around = Surroundings.Read(Resource("around-" + name + ".bytes"));
            var parts = new float[Surroundings.Parts]; var before = new float[Surroundings.Parts];
            float Walls(float s, float left) { around.At(s, left, parts); float e = 0f; for (int k = 0; k < 2 * Surroundings.Times; k++) e += parts[k] * parts[k]; return e; }
            float Loud(float from, float to) { float e = 0f; int n = 0; for (float s = from; s < to; s += 2f, n++) e += Walls(s, 0f); return 10f * MathF.Log10(e / n + 1e-9f); }
            // 50 m/s and 60 pictures a second: how much any part changes from one to the next
            float jump = 0f, most = 0f, where = 0f; bool sane = true; int wet = 0, metres = 0, under = 0;
            for (float s = 0f; s < road.Lap; s += 50f / 60f, metres++)
            {
                (before, parts) = (parts, before);
                float left = 2f * MathF.Sin(s * 0.03f);
                around.At(s, left, parts);
                for (int k = 0; k < parts.Length; k++)
                {
                    sane &= parts[k] >= 0f && parts[k] < 2f;
                    most = MathF.Max(most, parts[k]);
                    if (metres > 0 && MathF.Abs(parts[k] - before[k]) > jump) { jump = MathF.Abs(parts[k] - before[k]); where = s; }
                }
                if (parts[Surroundings.Under] > 0.15f) under++;
                if (around.UnderWheels(s, left) > 0.15f) wet++;
            }
            // one lap is as good as the next, and whoever turns round has the other side on the left
            around.At(0.5f, 0f, before); around.At(0.5f + road.Lap, 0f, parts);
            bool Same(float a, float b) => MathF.Abs(a - b) < 1e-3f;
            bool round = before.Zip(parts).All(v => Same(v.First, v.Second));
            around.At(700f, 1f, before); around.At(700f, 1f, parts); Surroundings.Face(parts, -1f);
            bool turned = Enumerable.Range(0, Surroundings.Times).All(k => Same(parts[Surroundings.Left + k], before[Surroundings.Right + k]) && Same(parts[Surroundings.Right + k], before[Surroundings.Left + k])) && Same(parts[Surroundings.Woods], before[Surroundings.Woods + 1]);
            Surroundings.Face(parts, 1f); turned &= Same(parts[Surroundings.Left], before[Surroundings.Right]);
            bool later = Enumerable.Range(1, Surroundings.Times - 1).All(k => around.later[k] > around.later[k - 1]) && around.later[0] > 0.005f && around.later[^1] < 0.2f;
            check($"surroundings of the {name}: whole lap, no jumps", around.length == road.Lap && sane && round && turned && later && jump < 0.35f,
                $"{around.length} m, loudest part {most:F2}, largest step {jump:F2} at metre {where:F0}, wet wheels on {100 * wet / metres} %");
            float close = name == "town" ? Loud(3200f, 3700f) : Loud(4008f, 4022f), open = name == "town" ? Loud(1500f, 2900f) : Loud(5600f, 6000f);
            check($"surroundings of the {name}: loud between walls, quiet in the open", close > open + 8f && (name == "town" ? under == 0 : under > 8 && under < 50), $"{close:F0} dB {(name == "town" ? "between the old houses" : "under the bridge")}, {open:F0} dB in the open, something overhead for {under * 50 / 60} m");
        }
    }

    // ---- to listen to ----

    /// <summary>One of the loops made in code, its volume and speed gliding as in the game's sound player.</summary>
    sealed class Loop
    {
        readonly float[] b; double at; float volume, pitch = 1f;
        public Loop(float[] b) { this.b = b; }

        public void Add(float[] to, float toVolume, float toPitch, float glide)
        {
            float k = 1f - MathF.Exp(-1f / (glide * Rate));
            for (int i = 0; i < to.Length; i++)
            {
                volume += (toVolume - volume) * k; pitch += (toPitch - pitch) * k;
                int a = (int)at; float f = (float)(at - a);
                to[i] += (b[a] * (1f - f) + b[(a + 1) % b.Length] * f) * volume;
                at = (at + pitch) % b.Length;
            }
        }
    }

    /// <summary>
    /// A robot's drive for tools/build-sound/listen.mjs, which plays it through the game's own sound player: the car alone (drive.f32, mono),
    /// for each picture the time, the metre of the lap, the wetness and what the surroundings answer (frames.f32), and the answers themselves.
    /// Arguments: folder, town or ring, first metre, seconds, car, samples a second of the player.
    /// </summary>
    public static void Echo(string[] args)
    {
        string folder = args[0], map = args[1], id = args.Length > 4 ? args[4] : "osprey-95";
        float from = float.Parse(args[2]), seconds = float.Parse(args[3]); int rate = args.Length > 5 ? int.Parse(args[5]) : 48000;
        var road = map == "town" ? TownTests.Road() : RingTests.Road();
        var around = Surroundings.Read(Resource("around-" + map + ".bytes"));
        var engine = EngineProfile.For(id);
        var v = new CarVoices(Bank(engine.sounds)); Mixer mix = null;
        Loop screech = new Loop(SynthBank.Screech()), gravel = new Loop(SynthBank.Gravel()), hum = new Loop(SynthBank.Road()), scrape = new Loop(SynthBank.Scrape()), spray = new Loop(SynthBank.Spray());
        var drive = new List<float>(); var frames = new List<float>(); var parts = new float[Surroundings.Parts];
        Drive(Car.All.First(c => c.id == id).handling, engine, seconds, (t, m, ses) =>
        {
            v.Update(m); mix ??= new Mixer(v); int at = mix.engine.Count; mix.Play(Dt * 2, m.turboPitch);
            var b = Enumerable.Range(at, mix.engine.Count - at).Select(i => mix.engine[i] + mix.exhaust[i] + mix.turbo[i]).ToArray();
            screech.Add(b, m.screechVol * CarVoices.Screech, m.screechPitch, 0.06f); gravel.Add(b, m.gravelVol * CarVoices.Gravel, m.gravelPitch, 0.06f);
            hum.Add(b, m.roadVol * CarVoices.Road, m.roadPitch, 0.1f); scrape.Add(b, m.scrapeVol * CarVoices.Scrape, m.scrapePitch, 0.05f); spray.Add(b, m.sprayVol * CarVoices.Spray, m.sprayPitch, 0.03f);
            drive.AddRange(b);
            float metre = road.InLap(ses.q.s);
            around.At(metre, ses.q.lateral, parts); Surroundings.Face(parts, MathF.Cos(MathF.Atan2(ses.car.vy, ses.car.vx) - ses.q.heading));
            frames.AddRange(new[] { t, metre, ses.car.speed, around.UnderWheels(metre, ses.q.lateral) }); frames.AddRange(parts);
        }, road, from, around);
        System.IO.Directory.CreateDirectory(folder);
        void Write(string name, IEnumerable<float> x) { var a = x.ToArray(); var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); System.IO.File.WriteAllBytes(System.IO.Path.Combine(folder, name), b); }
        var answers = EchoBank.All(rate);
        Write("drive.f32", drive); Write("frames.f32", frames); Write("answers.f32", answers.SelectMany(a => a));
        System.IO.File.WriteAllText(System.IO.Path.Combine(folder, "about.json"), "{\"rate\":" + Rate + ",\"player\":" + rate + ",\"row\":" + (4 + Surroundings.Parts) + ",\"later\":[" + string.Join(",", around.later) + "],\"answers\":[" + string.Join(",", answers.Select(a => a.Length)) + "]}");
        Console.WriteLine($"{drive.Count / (float)Rate:F0} s from metre {from:F0} to {frames[^(3 + Surroundings.Parts)]:F0} of the {map} in {folder}");
    }

    /// <summary>24 s of driving in each car, then the effects in a row.</summary>
    public static void Preview(string path)
    {
        var sound = new List<float>();
        foreach (var (id, engine) in EngineProfile.All)
        {
            var v = new CarVoices(Bank(engine.sounds)); Mixer mix = null;
            Drive(Car.All.First(c => c.id == id).handling, engine, 24f, (t, m, car) => { v.Update(m); mix ??= new Mixer(v); mix.Play(Dt * 2, m.turboPitch); });
            sound.AddRange(mix.engine.Select((e, i) => Ceiling(e + mix.exhaust[i] + mix.turbo[i])));
        }
        void Add(string name, float gain, float pitch = 1f, float gap = 0.25f)
        {
            var b = Effects.First(x => x.name == name).make();
            for (double k = 0; k < b.Length - 1; k += pitch) sound.Add(b[(int)k] * gain);
            sound.AddRange(new float[(int)(gap * Rate)]);
        }
        Add("beep", 0.5f, 1f, 0.78f); Add("beep", 0.5f, 1f, 0.78f); Add("beep", 0.5f, 1f, 0.78f); Add("go", 0.6f, 1f, 0.6f);
        foreach (var st in new[] { 0, 2, 4, 5, 7, 9, 11, 12, 14 }) Add("mult", 0.55f, MathF.Pow(2f, st / 12f), 0.05f);
        Add("bank", 0.6f, 1f, 0.4f); Add("bank big", 0.8f, 1.06f, 0.5f); Add("fail", 0.65f, 1f, 0.4f);
        Add("whoosh", 0.5f, 1f, 0.4f); Add("crash", 1f, 1f, 0.5f);
        WriteWav(path, sound);
        Console.WriteLine($"rendered {sound.Count / (float)Rate:F0} s to {path}");
    }

    /// <summary>The rounded ceiling of the game's sound player.</summary>
    static float Ceiling(float x)
    {
        float a = MathF.Abs(x);
        return a <= 0.5f ? x : MathF.Sign(x) * (0.5f + 0.45f * MathF.Tanh((a - 0.5f) / 0.45f));
    }

    static void WriteWav(string path, List<float> data)
    {
        using var fs = System.IO.File.Create(path);
        using var w = new System.IO.BinaryWriter(fs);
        int bytes = data.Count * 2;
        w.Write("RIFF".ToCharArray()); w.Write(36 + bytes); w.Write("WAVE".ToCharArray());
        w.Write("fmt ".ToCharArray()); w.Write(16); w.Write((short)1); w.Write((short)1); w.Write(Rate); w.Write(Rate * 2); w.Write((short)2); w.Write((short)16);
        w.Write("data".ToCharArray()); w.Write(bytes);
        foreach (var v in data) w.Write((short)(MathF.Max(-1f, MathF.Min(1f, v)) * 32000f));
    }
}
