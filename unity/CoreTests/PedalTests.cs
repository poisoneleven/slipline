using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Slipline.Core;

/// <summary>
/// Gas and brake with the steering thumb: that nobody brakes by accident while steering, that a pull is felt at once, and what
/// lifting off and braking do to the car, the run and the engine's sound.
/// </summary>
static class PedalTests
{
    const float Dt = DriveSession.Dt;
    /// <summary>The screen of an iPhone 16 Pro Max: its width, and the height of the steering bar above its bottom edge (mm).</summary>
    const float Wide = 72.9f, Bar = 31.7f;

    public static void Run(VehicleParams p, Action<string, bool, string> check)
    {
        Thumbs(check);
        Places(check);
        Driving(p, check);
        Hill(p, check);
        Sound(p, check);
    }

    // ---------------------------------------------------------------------------------------
    // The thumb. How far the owner's went sideways was read off his recordings of Drifto; how high it was at the time was not.
    // So thumbs of several kinds are made up for it, which tremble, wander and sink a little.

    /// <summary>How high a thumb is at a place beside the middle of the bar (mm).</summary>
    static float Shape(string kind, float x)
    {
        float Joint(float share, float px, float py) { float r = MathF.Sqrt(px * px + py * py); return share * (py + MathF.Sqrt(MathF.Max(0f, r * r - (x - px) * (x - px)))); }
        return kind switch
        {
            "slanted 20 degrees" => x * MathF.Tan(20f * MathF.PI / 180f),
            "slanted 30 degrees" => x * MathF.Tan(30f * MathF.PI / 180f),
            "half round its joint" => Joint(0.6f, 35f, -60f),
            "all round its joint" => Joint(1f, 35f, -60f),
            _ => 0f,
        };
    }

    sealed class Tally
    {
        public double time, lifted, braked, wait, back, hard;
        public int pulls, seen, weak, strong;
        public double Share(double t) => 100.0 * t / Math.Max(1e-9, time);
        public void Add(Tally t) { time += t.time; lifted += t.lifted; braked += t.braked; wait += t.wait; back += t.back; hard += t.hard; pulls += t.pulls; seen += t.seen; weak += t.weak; strong += t.strong; }
    }

    /// <summary>One thumb stays on the screen; or it is lifted every 5 s; or both take turns, the right one for right and the left one for left.</summary>
    enum Hold { One, Often, Both }

    static float Ease(float t) { t = Math.Clamp(t, 0f, 1f); return t * t * t * (10f - 15f * t + 6f * t * t); }

    /// <summary>One drive with a thumb of this kind, held like this. It pulls down by so many mm for 0.4 to 2 s, again and again (0: it only steers).</summary>
    static Tally Drive(float[][] rec, string kind, float mm, int seed, int fps, float height, Hold how)
    {
        var dice = new Random(seed); var pedal = new ThumbPedal(); var tally = new Tally();
        float Gauss() => (float)(Math.Sqrt(-2 * Math.Log(1 - dice.NextDouble())) * Math.Cos(2 * Math.PI * dice.NextDouble()));
        float Between(float a, float b) => a + (b - a) * (float)dice.NextDouble();
        float dt = 1f / fps, hand = seed % 2 == 0 ? 1f : -1f, wander = 0f, tremor = 0f, next = Between(2f, 6f), began = -99f, down = 0f, hold = 0f, up = 0f, hardest = -1f, land = 5f, air = 0f, side = 1f;
        bool seen = true, back = true;
        for (int i = 0; i < (int)(rec[^1][0] / dt); i++)
        {
            float t = i * dt, f = Math.Min(t * 30f, rec.Length - 1.001f); int k = (int)f;
            float x = -(rec[k][1] + (rec[k + 1][1] - rec[k][1]) * (f - k)) * 0.447f * Wide * hand;
            wander += -wander * dt / 3f + 1.5f * MathF.Sqrt(2f * dt / 3f) * Gauss();
            tremor += -tremor * MathF.Min(1f, dt / 0.08f) + 0.2f * MathF.Sqrt(MathF.Min(1f, 2f * dt / 0.08f)) * Gauss();
            if (mm > 0f && t > next)
            {
                began = t; down = Between(0.12f, 0.22f); hold = Between(0.4f, 2f); up = Between(0.12f, 0.22f); next = t + down + hold + up + Between(2f, 6f);
                tally.pulls++; seen = back = false; hardest = 0f;
            }
            float since = t - began, pull = since < down ? Ease(since / down) : since < down + hold ? 1f : 1f - Ease((since - down - hold) / up);
            float y = height + Shape(kind, side * x) + wander + tremor - 0.1f * t - pull * mm;
            if (how == Hold.Both && x * side < -3f || how == Hold.Often && t > land && since > down + hold + up) { pedal.Lift(); air = how == Hold.Both ? 0.08f : 0.3f; land = t + 5f; if (how == Hold.Both) side = -side; }
            if (air > 0f) { air -= dt; if (air > 0f) continue; y = height + Shape(kind, side * x) + wander + tremor - 0.1f * t; pedal.Land(x / Wide, y / Wide); }
            else if (i == 0) pedal.Land(x / Wide, y / Wide); else pedal.Move(dt, x / Wide, y / Wide);

            if (since > down + hold + up + 0.25f) { tally.time += dt; if (pedal.Gas < 0.95f) tally.lifted += dt; if (pedal.Brake > 0.05f) tally.braked += dt; }
            if (!seen && since < down + 0.15f && pedal.Gas < 0.5f) { seen = true; tally.seen++; tally.wait += since; }
            if (since > down && since < down + 0.3f) hardest = MathF.Max(hardest, pedal.Brake);
            else if (since > down && hardest >= 0f) { tally.hard += hardest; if (hardest < 0.3f) tally.weak++; if (hardest > 0.6f) tally.strong++; hardest = -1f; }
            if (!back && since > down + hold && pedal.Gas > 0.95f) { back = true; tally.back += since - down - hold; }
        }
        return tally;
    }

    static Tally Drives(string kind, float mm, int fps = 60, float height = Bar, Hold how = Hold.One)
    {
        var recs = new[] { Program.Recording("drifto-long-run.csv"), Program.Recording("drifto-angle-run.csv") };
        var sum = new Tally(); var all = new Tally[2 * 16];
        Parallel.For(0, all.Length, i => all[i] = Drive(recs[i % 2], kind, mm, i / 2, fps, height, how));
        foreach (var t in all) sum.Add(t);
        return sum;
    }

    static void Thumbs(Action<string, bool, string> check)
    {
        foreach (string kind in new[] { "level", "slanted 20 degrees", "slanted 30 degrees", "half round its joint", "all round its joint" })
        {
            Tally only = Drives(kind, 0f), light = Drives(kind, 9.5f), firm = Drives(kind, 18f);
            check($"pedal, thumb {kind}: steering is not taken for a pull", only.Share(only.lifted) < 1.5 && only.Share(only.braked) < 0.1,
                $"{only.time / 60:0} minutes of the owner's steering: off the gas {only.Share(only.lifted):0.0} % of the time, braking {only.Share(only.braked):0.00} %");
            check($"pedal, thumb {kind}: a small pull lifts off, a long one brakes", light.seen > 0.93f * light.pulls && light.strong < 0.03f * light.pulls && firm.seen > 0.95f * firm.pulls && firm.hard > 0.68f * firm.pulls && firm.weak < 0.03f * firm.pulls,
                $"9.5 mm: off the gas in {100f * light.seen / light.pulls:0} % after {1000 * light.wait / light.seen:0} ms, back on it {1000 * light.back / light.pulls:0} ms after letting go; 18 mm: {100f * firm.seen / firm.pulls:0} % after {1000 * firm.wait / firm.seen:0} ms, brakes at {100 * firm.hard / firm.pulls:0} %");
        }
        string often = ""; bool fine = true;
        foreach (bool both in new[] { false, true })
            foreach (string kind in new[] { "slanted 30 degrees", "all round its joint" })
            {
                Tally only = Drives(kind, 0f, 60, Bar, both ? Hold.Both : Hold.Often), firm = Drives(kind, 18f, 60, Bar, both ? Hold.Both : Hold.Often);
                fine &= only.Share(only.lifted) < 1.5 && only.Share(only.braked) < 0.1 && firm.seen > 0.95f * firm.pulls && firm.hard > 0.68f * firm.pulls;
                often += $"{(both ? "both thumbs" : "lifted often")}, {kind}: off the gas {only.Share(only.lifted):0.0} % of the time, pulls brake at {100 * firm.hard / firm.pulls:0} %; ";
            }
        check("pedal: with thumbs that are often lifted, and with both in turn", fine, often.TrimEnd(' ', ';'));
        string text = ""; bool good = true;
        foreach (int fps in new[] { 120, 30, 20 })
        {
            Tally only = Drives("slanted 20 degrees", 0f, fps), firm = Drives("slanted 20 degrees", 18f, fps);
            good &= only.Share(only.lifted) < 1.5 && firm.seen > 0.95f * firm.pulls && firm.hard > 0.6f * firm.pulls;
            text += $"{fps} pictures a second: {only.Share(only.lifted):0.0} % by mistake, {100f * firm.seen / firm.pulls:0} % of the pulls seen; ";
        }
        check("pedal: the same on slow and fast phones", good, text.TrimEnd(' ', ';'));
    }

    /// <summary>Wherever the thumb rests, it can brake fully before it reaches the edge of the screen; and a pull that is held stays one.</summary>
    static void Places(Action<string, bool, string> check)
    {
        string text = ""; bool good = true; const float dt = 1f / 60f;
        foreach (float height in new[] { 60f, Bar, 20f, 12f })
        {
            var pedal = new ThumbPedal(); pedal.Land(0f, height / Wide); good &= pedal.Gas == 1f && pedal.Brake == 0f;
            float off = 0f, full = 0f, y = height;
            while (y > 0f && full == 0f) { y -= 60f * dt; pedal.Move(dt, 0f, y / Wide); if (off == 0f && pedal.Gas == 0f) off = height - y; if (pedal.Brake > 0.99f) full = height - y; }
            good &= full > 0f && off > 5f && full > off + 3f; text += $"{height:0} mm up: off the gas after {off:0} mm, full brake after {full:0} mm; ";
            for (int i = 0; i < 20 * 60; i++) pedal.Move(dt, 0.02f * MathF.Sin(i * dt * 3f), y / Wide);
            good &= pedal.Brake > 0.99f;
            pedal.Lift(); good &= pedal.Gas == 1f && pedal.Brake == 0f;
        }
        check("pedal: full brake within reach, held for 20 s, and full gas as soon as the thumb is up", good, text.TrimEnd(' ', ';'));

        // a thumb that sinks by and by just rests lower; one that comes back up is on the gas at once
        var slow = new ThumbPedal(); slow.Land(0f, Bar / Wide); float least = 1f, at = Bar;
        for (; at > 18f; at -= 1.2f * dt) { slow.Move(dt, 0f, at / Wide); least = MathF.Min(least, slow.Gas); }
        float wait = 0f; for (; at > 3f; at -= 90f * dt) slow.Move(dt, 0f, at / Wide); float brake = slow.Brake;
        for (; slow.Gas < 1f && wait < 1f; wait += dt) slow.Move(dt, 0f, MathF.Min(18f, at += 90f * dt) / Wide);
        check("pedal: follows a thumb that sinks slowly", least == 1f && brake > 0.8f && wait < 0.2f, $"sinking {Bar - 18f:0} mm in {(Bar - 18f) / 1.2f:0} s leaves the gas at {least:0.00}; a pull from there brakes at {100 * brake:0} %, and full gas is back {1000 * wait:0} ms after moving up");
    }

    // ---------------------------------------------------------------------------------------
    // The car

    /// <summary>Drives straight on from a speed until another; returns the time and the way.</summary>
    static (float seconds, float metres) Slow(VehicleParams p, float from, float to, float gas, float brake)
    {
        var car = new DriftVehicleSim(p); car.Reset(0f, 0f, 0f, from / 3.6f); int i = 0;
        for (; car.speed * 3.6f > to && i < 60 / Dt; i++) car.Step(VehicleInput.Thumb(0f, gas, brake), Dt);
        return (i * Dt, car.x);
    }

    static void Driving(VehicleParams p, Action<string, bool, string> check)
    {
        VehicleInput full = VehicleInput.Thumb(0.3f, 1f, 0f), auto = VehicleInput.Auto(0.3f);
        check("pedal: at the usual height the car drives as it always did", full.steer == auto.steer && full.throttle == auto.throttle && full.brake == auto.brake, $"gas {full.throttle:0}, brake {full.brake:0}");
        var coast = Slow(p, 105f, 70f, 0f, 0f); var half = Slow(p, 105f, 70f, 0f, 0.5f); var hard = Slow(p, 105f, 70f, 0f, 1f); var stop = Slow(p, 100f, 2f, 0f, 1f);
        check("pedal: off the gas the car slows gently, the brakes bite", coast.seconds > 4f && coast.seconds < 8f && half.seconds < 2.5f && hard.seconds < 1.3f && stop.metres > 30f && stop.metres < 60f,
            $"105 to 70 km/h: off the gas {coast.seconds:0.0} s and {coast.metres:0} m, half brake {half.seconds:0.0} s and {half.metres:0} m, full brake {hard.seconds:0.0} s and {hard.metres:0} m; from 100 to a stop in {stop.metres:0} m");

        // lifting off in a slide: it goes on at much the same angle, only slower and tighter
        var car = new DriftVehicleSim(p); car.Reset(0f, 0f, 0f, 95f / 3.6f); float steer = 0f;
        void Slide(float gas, float seconds, bool hold) { for (int i = 0; i < seconds / Dt; i++) { if (hold) steer = Math.Clamp(0.4f + 0.05f * (32f - car.DriftDeg), 0f, 1f); car.Step(VehicleInput.Thumb(steer, gas, 0f), Dt); } }
        Slide(1f, 4f, true); float angle = car.DriftDeg, speed = car.speed * 3.6f;
        Slide(0f, 1.5f, false);
        check("pedal: lifting off in a slide keeps the slide", MathF.Abs(car.DriftDeg - angle) < 6f && car.speed * 3.6f < speed - 12f, $"{angle:0}\u00b0 at {speed:0} km/h, 1.5 s later {car.DriftDeg:0}\u00b0 at {car.speed * 3.6f:0} km/h");

        // the speed that a long stretch without drifting gives is only for those on the gas
        var idle = new DriftVehicleSim(p); idle.Reset(0f, 0f, 0f, 100f / 3.6f); for (int i = 0; i < 8 / Dt; i++) idle.Step(VehicleInput.Thumb(0f, 0f, 0f), Dt);
        check("pedal: no extra speed for rolling", idle.speedBoost == 1f, $"{100f * (idle.speedBoost - 1f):0} % after 8 s off the gas");
    }

    /// <summary>Stopping on the town's steepest climb: the car stays where it is, the run goes on, and with gas it drives off again.</summary>
    static void Hill(VehicleParams p, Action<string, bool, string> check)
    {
        var road = TownTests.Road(); var ses = new DriveSession(new DriftVehicleSim(p), road.Drive());
        float steepest = 0f, from = 0f;
        for (float s = 60f; s < road.Lap - 60f; s += 5f) { float g = ses.track.Grade(s); if (g > steepest) { steepest = g; from = s; } }
        ses.Respawn(from - 45f, 20f); var run = new DriftRun(ses, 5f) { phase = RunPhase.Driving }; var bot = new SteerBot { style = 0f };
        void Go(float seconds, float gas, float brake) { for (int i = 0; i < seconds / Dt; i++) { ses.StepOnce(VehicleInput.Thumb(bot.Update(ses.car, ses.track, ses.q.s, Dt), gas, brake)); run.Step(Dt); } }
        Go(1f, 1f, 0f); float before = run.Distance; Go(5f, 0f, 1f);
        float x = ses.car.x, y = ses.car.y, still = ses.car.speed; Go(10f, 0f, 0f);
        float rolled = MathF.Sqrt((ses.car.x - x) * (ses.car.x - x) + (ses.car.y - y) * (ses.car.y - y)); bool on = !run.Over;
        Go(4f, 1f, 0f);
        check("pedal: a car that stops on a hill stays there, and may drive on", before > 40f && still == 0f && rolled < 0.05f && on && !run.Over && ses.car.speed > 6f,
            $"{100f * steepest:0.0} % climb: {still:0.0} m/s after braking, rolled {rolled:0.00} m in 10 s, then {ses.car.speed * 3.6f:0} km/h after 4 s on the gas; {(run.Over ? run.endReason : "the run goes on")}");
        // but whoever is on the gas and gets nowhere is stuck
        for (int i = 0; i < 2 / Dt && !run.Over; i++) { ses.StepOnce(VehicleInput.Auto(0f)); ses.car.vx = ses.car.vy = 0f; ses.car.speed = 0f; run.Step(Dt); }
        check("pedal: stuck on the gas still ends the run", run.Over, run.endReason);
    }

    // ---------------------------------------------------------------------------------------
    // The sound

    static void Sound(VehicleParams p, Action<string, bool, string> check)
    {
        foreach (var (id, engine) in EngineProfile.All)
        {
            var m = new CarSoundModel(engine); var car = new DriftVehicleSim(p); car.Reset(0f, 0f, 0f, 50f / 3.6f);
            var dice = new Random(3); float t = 0f, lift = -1f, blow = -1f, first = -1f, last = -1f; int pops = 0, guessed = 0, early = 0; bool was = false, own = false;
            void Go(float seconds, Func<float, VehicleInput> drive)
            {
                for (int i = 0; i < seconds * 60f; i++, t += 1f / 60f)
                {
                    var inp = drive(t); car.Step(inp, Dt); car.Step(inp, Dt); m.Update(1f / 60f, car, inp.throttle, false, true);
                    if (m.lifting && !was) { if (inp.throttle > 0.5f) { guessed++; if (own) early++; } else lift = t; }
                    was = m.lifting;
                    foreach (var s in m.shots)
                    {
                        if (lift < 0f || t > lift + 2.5f) continue;
                        if (s.kind == CarShot.BlowOff && blow < 0f) blow = t + s.delay - lift;
                        if (s.kind == CarShot.Pop || s.kind == CarShot.Bang) { pops++; if (first < 0f) first = t + s.delay - lift; last = t + s.delay - lift; }
                    }
                }
            }
            Go(9f, _ => VehicleInput.Auto(0f)); Go(1.6f, _ => VehicleInput.Thumb(0f, 0f, 0f));
            own = true; float again = t; Go(6f, _ => VehicleInput.Auto(0.75f * MathF.Sin((t - again) * 1.9f))); own = false; int soon = early;
            Go(20f, _ => VehicleInput.Auto(0.75f * MathF.Sin((t - again) * 1.9f)));
            string name = Car.All.First(c => c.id == id).name;
            bool turbo = engine.turbo > 0f, popping = engine.pops > 0f;
            check(name + ": the engine answers the player's own lift", lift >= 0f && (!turbo || blow >= 0f && blow < 0.15f) && (!popping || pops >= 8 && first < 0.35f && last > 0.6f) && (popping || pops == 0),
                (turbo ? $"turbo lets go after {1000 * blow:0} ms, " : "") + (popping ? $"{pops} pops and bangs from {1000 * first:0} ms to {last:0.0} s after" : "no pops, as before"));
            // a run begins with a car that waits; that is no lift, and the first slides sound as they always did
            var fresh = new CarSoundModel(engine); car.Reset(0f, 0f, 0f, 60f / 3.6f); int first6 = 0; was = false;
            fresh.Update(1f / 60f, car, 0f, false, false); fresh.Update(1f / 60f, car, 0f, false, true);
            for (int i = 0; i < 360; i++) { var inp = VehicleInput.Auto(0.75f * MathF.Sin(i * 1.9f / 60f)); car.Step(inp, Dt); car.Step(inp, Dt); fresh.Update(1f / 60f, car, 1f, false, true); if (fresh.lifting && !was) first6++; was = fresh.lifting; }
            check(name + ": a run's first slides are not left without lifts", first6 > 0, $"{first6} in 6 s");
            check(name + ": then the sound leaves the gas to the player for a while", soon == 0 && guessed > 0, $"lifts of its own within 6 s: {soon}, in the 20 s after: {guessed}");
        }
    }
}
