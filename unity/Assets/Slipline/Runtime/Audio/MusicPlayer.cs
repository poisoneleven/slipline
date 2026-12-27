using UnityEngine;

namespace Slipline
{
    /// <summary>
    /// The theme behind the main menu and its screens, from its beginning each time the player gets there. Silent from the
    /// start of a run on. The song is Assets/StreamingAssets/menu-theme.mp3, chosen by the owner.
    /// </summary>
    public class MusicPlayer : MonoBehaviour
    {
        /// <summary>Who made the song; shown in the settings.</summary>
        public const string Credits = "Menu theme: Iceman Drizzy by TheTrappLab";

        public bool on;

        SoundOut.Song song;
        bool playing;

        void Update()
        {
            if (on == playing) return;
            playing = on;
            song ??= SoundOut.LoadSong("menu-theme.mp3", SoundOut.Bus.Music); // not before somebody wants music
            song.Set(on ? 0.6f : 0f, on ? 0.35f : 0.2f); // gone within a second, before the countdown ends
        }
    }
}
