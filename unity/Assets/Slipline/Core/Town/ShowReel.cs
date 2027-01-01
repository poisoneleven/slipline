namespace Slipline.Core
{
    /// <summary>
    /// What plays behind the menu: the six long drifts of the lap, one after another, driven by the <see cref="ShowDriver"/>.
    /// Each scene begins about two seconds before the car starts to slide and ends when it is straight again.
    /// </summary>
    public static class ShowReel
    {
        /// <summary>Where each scene begins and ends (metre of the lap).</summary>
        public static readonly (float from, float to)[] Scenes =
        {
            (4310f, 4486f), (3610f, 3750f), (2330f, 2480f), (1360f, 1500f), (2980f, 3112f), (500f, 645f),
        };

        /// <summary>A scene opens with the car already rolling: as fast as the driver would be there.</summary>
        public static float StartSpeed(VehicleParams p, TrackPath track, int scene) => ShowDriver.SpeedAt(new DriftVehicleSim(p), track, Scenes[scene].from);
    }
}
