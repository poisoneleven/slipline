using Slipline.Core;
using UnityEngine;
#if SLIPLINE_INPUT_SYSTEM && ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace Slipline
{
    /// <summary>
    /// One-thumb analog steering slider, the control scheme documented in docs/drifto-reference.md.
    ///
    /// Touch: put a thumb down anywhere in the lower part of the screen and slide sideways. The
    /// distance from the slider centre sets how fast the car turns, in exact proportion. In Fixed mode (the
    /// default, and Drifto's) the centre is the middle of the screen; in Dynamic mode it is wherever the
    /// thumb first lands. Lifting the thumb centres the steering (unconfirmed against the reference; see the doc).
    ///
    /// The same thumb works the pedals (<see cref="ThumbPedal"/>, our own; Drifto has none): full gas at its usual height,
    /// pulled down a little the car comes off the gas, further down it brakes.
    ///
    /// Also reads keyboard (← → / A D, ramped like a thumb; ↓ / S brakes) and gamepad (left stick, left trigger), so the
    /// game can be driven in the editor or on Steam-style setups.
    ///
    /// Output: <see cref="Steer"/> in -1..1, positive = left (the physics convention), <see cref="Gas"/> and <see cref="Brake"/>.
    /// </summary>
    public class SliderSteering : MonoBehaviour
    {
        public enum SliderMode { Dynamic, Fixed }

        public SliderMode mode = SliderMode.Fixed;
        [Tooltip("Slider half-width as a fraction of screen width: this far from the centre = full steering. 0.447 as measured in Drifto.")]
        [Range(0.08f, 0.8f)] public float halfWidth = 0.447f;
        [Tooltip("Touches starting in the top part of the screen (HUD buttons) do not steer.")]
        [Range(0f, 0.5f)] public float topReserved = 0.18f;
        public bool invert;
        [Tooltip("Keyboard ramp speed (full steering per second), to imitate a thumb.")]
        public float keyRate = 4f;
        [Tooltip("Steering with a key held: a thumb rarely goes further than this either.")]
        [Range(0.2f, 1f)] public float keySteering = 0.5f;

        [Tooltip("Pulling the thumb down takes the car off the gas, and further down brakes. Otherwise always full gas.")]
        public bool pedals = true;

        /// <summary>Steering, -1..1, positive = left.</summary>
        public float Steer { get; private set; }
        /// <summary>Pedals, 0..1 each. Full gas without a thumb on the screen.</summary>
        public float Gas { get; private set; } = 1f;
        public float Brake { get; private set; }
        /// <summary>How far down the thumb is pulled, in screen pixels, for drawing the slider.</summary>
        public float Pulled => pedals && Touching ? pedal.Pulled * Unit : 0f;
        /// <summary>The slant of the line along which this thumb steers, as learnt (degrees).</summary>
        public float Slant => Mathf.Atan(pedal.Slant) * Mathf.Rad2Deg;
        public bool Touching { get; private set; }
        /// <summary>Slider centre and thumb position in screen pixels (for drawing the slider).</summary>
        public Vector2 Origin { get; private set; }
        /// <summary>Where the fixed slider sits: the middle of the screen, 80% of the way down.</summary>
        public static Vector2 FixedCentre => new Vector2(Screen.width * 0.5f, Screen.height * 0.2f);
        public Vector2 Thumb { get; private set; }
        /// <summary>Set false to ignore player input (e.g. bot driving).</summary>
        public bool inputEnabled = true;

        float keySteer, keyPull;
        readonly ThumbPedal pedal = new ThumbPedal();
        /// <summary>What the pedals measure in: the width of a phone's screen, also where the window is wider.</summary>
        static float Unit => Mathf.Max(1f, Mathf.Min(Screen.width, Screen.height * 0.5f));
        const int NoTouch = int.MinValue;
        int trackedId = NoTouch;

        /// <summary>Drops the finger being tracked (e.g. when a menu opens).</summary>
        public void Release()
        {
            trackedId = NoTouch; Touching = false; Steer = 0f; keySteer = keyPull = 0f;
            pedal.Lift(); Gas = 1f; Brake = 0f;
        }

        void Update()
        {
            float raw = 0f; bool any = false;

            // ---- touch / mouse: one finger steers; touches that start on UI buttons never do ----
            var contacts = TouchZones.All();
            bool landed = false;
            if (trackedId != NoTouch)
            {
                bool found = false;
                foreach (var c in contacts)
                {
                    if (c.id != trackedId) continue;
                    found = c.held;
                    if (found) Thumb = c.pos;
                    break;
                }
                if (!found) { trackedId = NoTouch; pedal.Lift(); }
            }
            if (trackedId == NoTouch && inputEnabled)
            {
                foreach (var c in contacts)
                {
                    if (!c.began || !c.held) continue;
                    if (c.pos.y > Screen.height * (1f - topReserved) || TouchZones.IsBlocked(c.pos)) continue;
                    trackedId = c.id;
                    Origin = mode == SliderMode.Dynamic ? c.pos : FixedCentre;
                    Thumb = c.pos;
                    landed = true;
                    break;
                }
            }
            if (trackedId != NoTouch)
            {
                float half = Mathf.Max(1f, Screen.width * halfWidth);
                raw = Mathf.Clamp((Thumb.x - Origin.x) / half, -1f, 1f);
                any = true;
                float x = (Thumb.x - Screen.width * 0.5f) / Unit, y = Thumb.y / Unit;
                if (landed) pedal.Land(x, y); else pedal.Move(Time.unscaledDeltaTime, x, y);
            }
            Touching = trackedId != NoTouch;

            // ---- keyboard / gamepad ----
            float key = ReadKeys() * keySteering;
            float pad = ReadPad();
            keySteer = Mathf.MoveTowards(keySteer, key, keyRate * Time.unscaledDeltaTime);
            if (!any && Mathf.Abs(pad) > 0.05f) { raw = pad * Mathf.Abs(pad); any = true; }
            if (!any && (Mathf.Abs(keySteer) > 0.001f)) { raw = keySteer; any = true; }

            // screen right = steer right = negative in the physics convention
            float s = -raw;
            if (invert) s = -s;
            Steer = inputEnabled ? s : 0f;

            // ---- pedals: the thumb, or a key or trigger pulled down as far ----
            keyPull = Mathf.MoveTowards(keyPull, ReadBrakeKey() ? 1f : 0f, keyRate * Time.unscaledDeltaTime);
            float pull = Mathf.Max(keyPull, ReadTrigger());
            bool on = pedals && inputEnabled;
            Gas = on ? Mathf.Min(pedal.Gas, 1f - Mathf.Clamp01(pull / 0.4f)) : 1f;
            Brake = on ? Mathf.Max(pedal.Brake, Mathf.Clamp01((pull - 0.5f) / 0.5f)) : 0f;
        }

        static bool ReadBrakeKey()
        {
#if SLIPLINE_INPUT_SYSTEM && ENABLE_INPUT_SYSTEM
            var k = Keyboard.current;
            return k != null && (k.downArrowKey.isPressed || k.sKey.isPressed);
#elif ENABLE_LEGACY_INPUT_MANAGER
            return Input.GetKey(KeyCode.DownArrow) || Input.GetKey(KeyCode.S);
#else
            return false;
#endif
        }

        static float ReadTrigger()
        {
#if SLIPLINE_INPUT_SYSTEM && ENABLE_INPUT_SYSTEM
            var g = Gamepad.current;
            if (g != null) return g.leftTrigger.ReadValue();
#endif
            return 0f;
        }

        static float ReadKeys()
        {
            float v = 0f;
#if SLIPLINE_INPUT_SYSTEM && ENABLE_INPUT_SYSTEM
            var k = Keyboard.current;
            if (k != null)
            {
                if (k.leftArrowKey.isPressed || k.aKey.isPressed) v -= 1f;
                if (k.rightArrowKey.isPressed || k.dKey.isPressed) v += 1f;
            }
#elif ENABLE_LEGACY_INPUT_MANAGER
            if (Input.GetKey(KeyCode.LeftArrow) || Input.GetKey(KeyCode.A)) v -= 1f;
            if (Input.GetKey(KeyCode.RightArrow) || Input.GetKey(KeyCode.D)) v += 1f;
#endif
            return v;
        }

        static float ReadPad()
        {
#if SLIPLINE_INPUT_SYSTEM && ENABLE_INPUT_SYSTEM
            var g = Gamepad.current;
            if (g != null) return g.leftStick.ReadValue().x;
#endif
            return 0f;
        }
    }
}
