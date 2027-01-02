namespace Slipline.Core
{
    /// <summary>
    /// The sound character of one car's engine: its rev range, how loud its turbo is, how much its exhaust pops, and
    /// where its recordings are (see SoundBank and tools/build-sound).
    /// </summary>
    public sealed class EngineProfile
    {
        public string name;
        /// <summary>The car's recordings: a resource under Slipline/Sound.</summary>
        public string sounds;
        /// <summary>Who made them; has to be shown in the game.</summary>
        public string credits;
        public float idleRpm = 850f, redlineRpm = 7400f;
        /// <summary>Seconds without pull on an upshift.</summary>
        public float shiftTime = 0.09f;
        /// <summary>0..1: how loud the turbo is: whistle, blow-off, flutter when the driver lifts (0: the engine has none).</summary>
        public float turbo;
        /// <summary>0..1: how much the exhaust pops when the driver lifts and bangs on upshifts (0: never).</summary>
        public float pops;

        // Audi A4 B5: tuned twin-turbo V6, with bigger turbos and a map that pops and bangs
        static readonly EngineProfile Audi = new EngineProfile
        {
            name = "Tuned twin-turbo V6", sounds = "biturbo-v6",
            credits = "Sounds made from recordings by RAUDI TT Racing (Audi RS4) and nick7100 (blow-off valve), CC BY 3.0, changed",
            idleRpm = 780, redlineRpm = 6800, turbo = 1f, pops = 1f,
        };

        // Opel Zafira B 1.6: a family car's sixteen-valve four with 115 hp and five gears changed by hand: no turbo, no pops
        static readonly EngineProfile Opel = new EngineProfile
        {
            name = "1.6 litre four-cylinder", sounds = "opel-16v",
            credits = "Opel engine made from recordings of an Opel Astra 1.6 16V by qubodup, CC BY 3.0 and 4.0, changed",
            idleRpm = 780, redlineRpm = 6500, shiftTime = 0.24f,
        };

        // BMW 330Ci (E46): three litres, six cylinders in a row, 231 hp and six gears changed by hand: no turbo, but an
        // open exhaust and a map that pops and bangs
        static readonly EngineProfile Bmw = new EngineProfile
        {
            name = "3.0 litre straight six", sounds = "bmw-i6",
            credits = "BMW engine made from a recording of a BMW M3 by ikbenraar, CC BY 4.0, changed", // its crackles: see the Audi's
            idleRpm = 700, redlineRpm = 6500, shiftTime = 0.2f, pops = 1f,
        };

        // BMW M4 (F82): three litres, six cylinders in a row, two turbos, 431 hp up to 7,300 revs and a double-clutch gearbox
        static readonly EngineProfile M4 = new EngineProfile
        {
            name = "3.0 litre twin-turbo straight six", sounds = "biturbo-i6",
            credits = "M4 engine and turbos made from the recordings of the BMW M3 and of the blow-off valve, changed",
            idleRpm = 760, redlineRpm = 7600, shiftTime = 0.08f, turbo = 0.7f, pops = 1f,
        };

        /// <summary>Every engine: the car it is in, and the engine.</summary>
        public static readonly (string car, EngineProfile engine)[] All = { ("osprey-95", Audi), ("zafira-b", Opel), ("bmw-e46", Bmw), ("bmw-f82", M4) };

        public static EngineProfile Default => Audi;

        /// <summary>The engine of a car in the garage.</summary>
        public static EngineProfile For(string carId)
        {
            foreach (var (car, engine) in All) if (car == carId) return engine;
            return Default;
        }
    }
}
