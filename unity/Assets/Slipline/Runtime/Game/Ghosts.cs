using System;
using System.Collections.Generic;
using System.IO;
using Slipline.Core;
using UnityEngine;

namespace Slipline
{
    /// <summary>
    /// The best run on each map, to drive against (<see cref="GhostCar"/>): a small file for each in the game's own folder. On
    /// the web it is the browser that keeps them (autoSyncPersistentDataPath in the page's template).
    /// </summary>
    public static class Ghosts
    {
        static readonly Dictionary<int, GhostRun> known = new Dictionary<int, GhostRun>();

        static string PathOf(Map map) => Path.Combine(Application.persistentDataPath, $"ghost-{map.id}.bytes");

        /// <summary>The run to drive against on a map, or null if there is none yet.</summary>
        public static GhostRun Of(Map map)
        {
            if (map.plain) return null;
            if (known.TryGetValue(map.id, out var run)) return run;
            try { if (File.Exists(PathOf(map))) run = new GhostRun(File.ReadAllBytes(PathOf(map))); }
            catch (Exception e) { Debug.LogWarning("Slipline: a recorded run can't be read: " + e.Message); }
            return known[map.id] = run;
        }

        /// <summary>Keeps a run that is over, if none before it on this map had as many points.</summary>
        public static void Keep(Map map, GhostRecorder recorder, long score)
        {
            if (map.plain || score <= (Of(map)?.score ?? 0)) return;
            var file = recorder.File(score);
            if (file == null) return;
            known[map.id] = new GhostRun(file);
            try { File.WriteAllBytes(PathOf(map), file); }
            catch (Exception e) { Debug.LogWarning("Slipline: a recorded run can't be stored: " + e.Message); } // it is there until the game is closed
        }

        public static void Clear()
        {
            known.Clear();
            foreach (var map in Map.All)
                try { File.Delete(PathOf(map)); }
                catch (Exception e) { Debug.LogWarning("Slipline: a recorded run can't be removed: " + e.Message); }
        }
    }
}
