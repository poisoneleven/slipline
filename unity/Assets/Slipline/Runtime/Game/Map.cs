using Slipline.Core;

namespace Slipline
{
    /// <summary>A map to drive on: a closed road, lap after lap until a crash.</summary>
    public sealed class Map
    {
        /// <summary>
        /// Its number in the saved records. Used before: 0 to 3 (generated roads), 4 (the town with another lap), 5 (a flat surface).
        /// </summary>
        public readonly int id;
        public readonly string name, about;
        /// <summary>The course of a lap, for its picture in the choice of map.</summary>
        public readonly short[] course;
        /// <summary>Not part of the game's start: it is fetched when somebody chooses it (<see cref="RingWorld"/>).</summary>
        public readonly bool fetched;

        Map(int id, string name, string about, short[] course, bool fetched = false) { this.id = id; this.name = name; this.about = about; this.course = course; this.fetched = fetched; }

        /// <summary>A town rebuilt from open map data by tools/build-town. The menu shows it, too.</summary>
        public static readonly Map Town = new Map(7, "Sulzbach", "Lap after lap until you crash", MapLines.Town);
        /// <summary>The Nürburgring's Nordschleife, rebuilt from open map data by tools/build-ring.</summary>
        public static readonly Map Ring = new Map(6, "Nordschleife", "The Nürburgring: 20.8 km a lap", MapLines.Ring, fetched: true);
        public static readonly Map[] All = { Town, Ring };
    }
}
