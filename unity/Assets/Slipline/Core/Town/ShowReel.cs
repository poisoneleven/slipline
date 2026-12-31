namespace Slipline.Core
{
    /// <summary>
    /// What plays behind the menu: the parts of the lap with the longest chains of drifts, one after another, driven by
    /// the <see cref="ShowDriver"/>.
    /// </summary>
    public static class ShowReel
    {
        /// <summary>Where each scene begins and ends (metre of the lap).</summary>
        public static readonly (float from, float to)[] Scenes =
        {
            (4270f, 4500f), (3642f, 3726f), (3000f, 3180f), (440f, 620f), (2350f, 2460f),
        };

        /// <summary>A scene opens with the car already rolling: as fast as the driver would be there.</summary>
        public static float StartSpeed(VehicleParams p, TrackPath track, int scene) => ShowDriver.SpeedAt(new DriftVehicleSim(p), track, Scenes[scene].from);
    }
}
