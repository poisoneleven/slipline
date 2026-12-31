namespace Slipline
{
    /// <summary>A map to drive on.</summary>
    public sealed class Map
    {
        /// <summary>Its number in the saved records. 0 to 3 were the generated roads the game had before, 4 the town with another lap.</summary>
        public readonly int id;
        public readonly string name, about;
        /// <summary>
        /// Nothing but flat ground: there is no road to follow and nothing to crash into, so a run lasts until the player leaves,
        /// and has no records.
        /// </summary>
        public readonly bool plain;
        /// <summary>Not part of the game's start: it is fetched when somebody chooses it (<see cref="RingWorld"/>).</summary>
        public readonly bool fetched;

        Map(int id, string name, string about, bool plain = false, bool fetched = false) { this.id = id; this.name = name; this.about = about; this.plain = plain; this.fetched = fetched; }

        /// <summary>A town rebuilt from open map data by tools/build-town. The menu shows it, too.</summary>
        public static readonly Map Town = new Map(7, "Sulzbach", "Lap after lap until you crash");
        /// <summary>The Nürburgring's Nordschleife, rebuilt from open map data by tools/build-ring.</summary>
        public static readonly Map Ring = new Map(6, "Nordschleife", "The Nürburgring: 20.8 km a lap", fetched: true);
        /// <summary>A plain, flat surface for trying things out (<see cref="FlatGround"/>).</summary>
        public static readonly Map Test = new Map(5, "Test", "A plain, flat surface in every direction", plain: true);
        public static readonly Map[] All = { Town, Ring, Test };
    }
}
