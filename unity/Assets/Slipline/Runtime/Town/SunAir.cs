using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// Light in the air (volumetric light). Where the morning sun gets between houses and trees, the haze shines; behind them it
    /// doesn't, and that makes beams. Which parts of the air lie in the shade was worked out beforehand (<see cref="AirFile"/>).
    /// The piece of it in front of the camera goes to the graphics card. There the light is added up along the ways into the
    /// picture, for a coarse grid of places on the screen and a few distances (Air.shader), and every surface looks up what lies
    /// in front of it: AirLight in Shaders/Air.hlsl.
    /// </summary>
    public sealed class SunAir
    {
        /// <summary>Tiles of the shade along a side of the piece that is known at a time.</summary>
        const int Tiles = 8;
        /// <summary>Places on the screen, across and up. AIR_X and AIR_Y in Air.hlsl: tiles of the picture, for all distances.</summary>
        const int Wide = 64, High = 128, AirX = 3, AirY = 2;
        /// <summary>The middle of the piece: so far ahead of the camera, and so high above the road (m).</summary>
        const float Ahead = 42f, Up = 5f;
        /// <summary>How much light there is; how much of a beam is seen, against wide and against narrow surroundings; how bright it gets at most.</summary>
        const float Strength = 0.035f, AgainstWide = 3f, AgainstNarrow = 8f, Limit = 0.3f;
        /// <summary>Smoothing towards the sun: places from one look to the next.</summary>
        const float Smooth = 1.5f;
        /// <summary>Colour of the light in the air; alpha: how much of it shows before the sky.</summary>
        static readonly Vector4 Colour = new Vector4(1f, 0.86f, 0.66f, 0.55f);

        static readonly int EyeId = Shader.PropertyToID("_AirEye"), ColourId = Shader.PropertyToID("_AirColour"), InsetId = Shader.PropertyToID("_AirInset"), PictureId = Shader.PropertyToID("_Air"),
            ShadeId = Shader.PropertyToID("_AirShade"), RoughId = Shader.PropertyToID("_AirRough"), SizeId = Shader.PropertyToID("_AirSize"), CornerId = Shader.PropertyToID("_AirCorner"), RightId = Shader.PropertyToID("_AirRight"),
            UpId = Shader.PropertyToID("_AirUp"), WayId = Shader.PropertyToID("_AirWay"), SlantId = Shader.PropertyToID("_AirSlant"), LiesId = Shader.PropertyToID("_AirLies"), MiddleId = Shader.PropertyToID("_AirMiddle"),
            SunId = Shader.PropertyToID("_AirSun"), GainId = Shader.PropertyToID("_AirGain");

        readonly AirFile file;
        readonly Material look;
        readonly CommandBuffer todo = new CommandBuffer { name = "Light in the air" };
        readonly byte[][] piece;
        readonly Texture2D shade;
        readonly Mesh sky;
        readonly RenderParams overSky;
        int west = int.MinValue, south, begin;
        RenderTexture picture, spare;
        bool on;

        /// <summary>How many tiles of the shade are known around the camera (for tests).</summary>
        public int Known { get; private set; }

        public bool On
        {
            get => on;
            set
            {
                on = value && look.shader.isSupported && SystemInfo.SupportsRenderTextureFormat(RenderTextureFormat.ARGBHalf);
                if (!on) Close();
            }
        }

        public SunAir(byte[] data, Shader shader)
        {
            file = new AirFile(data);
            look = new Material(shader) { name = "Light in the air" };
            int side = Tiles * file.texels;
            shade = new Texture2D(side, side, TextureFormat.R8, file.copies, true) { name = "Shade in the air", wrapMode = TextureWrapMode.Repeat, filterMode = FilterMode.Trilinear };
            piece = new byte[file.copies][];
            for (int k = 0; k < piece.Length; k++) piece[k] = new byte[(side >> k) * (side >> k)];
            look.SetTexture(ShadeId, shade);
            look.SetVector(SizeId, new Vector4(Wide, High, 0f, 0f));
            look.SetVector(GainId, new Vector4(AgainstWide, AgainstNarrow, Limit, 0f));
            sky = new Mesh { name = "Sky", vertices = new[] { new Vector3(-1f, -1f), new Vector3(3f, -1f), new Vector3(-1f, 3f) }, triangles = new[] { 0, 1, 2 } };
            sky.UploadMeshData(true);
            overSky = new RenderParams(look) { receiveShadows = false, shadowCastingMode = ShadowCastingMode.Off, reflectionProbeUsage = ReflectionProbeUsage.Off, lightProbeUsage = LightProbeUsage.Off, worldBounds = new Bounds(Vector3.zero, Vector3.one * 20000f) };
            Rest();
        }

        /// <summary>Works out the light for what this camera sees now.</summary>
        /// <param name="sun">Towards the sun; road: the height of the road (m).</param>
        public void Draw(Camera view, Vector3 sun, float road)
        {
            if (!on) return;
            var cam = view.transform; Vector3 eye = cam.position, ahead = cam.forward, right = cam.right, up = cam.up;
            var slant = new Vector2(sun.x, sun.z) / Mathf.Max(sun.y, 0.05f);

            // the piece of the shade that is needed: it moves on tile by tile
            var flat = new Vector2(ahead.x, ahead.z).normalized;
            var middle = new Vector2(eye.x, eye.z) + flat * Ahead - slant * (road + Up - file.level);
            int x = Mathf.FloorToInt(middle.x / file.Side + 0.5f) - Tiles / 2, y = Mathf.FloorToInt(middle.y / file.Side + 0.5f) - Tiles / 2;
            if (x != west || y != south)
            {
                west = x; south = y; begin = file.Begin(road);
                Known = file.Fill(x, y, Tiles, begin, piece);
                for (int k = 0; k < piece.Length; k++) shade.SetPixelData(piece[k], k);
                shade.Apply(false);
            }

            if (picture == null) { picture = Make("Light in the air"); spare = Make("Light in the air, rough"); }
            float high = Mathf.Tan(view.fieldOfView * 0.5f * Mathf.Deg2Rad), wide = high * view.aspect;
            Vector4 corner = ahead - right * wide - up * high; corner.w = Strength;
            look.SetVector(CornerId, corner);
            look.SetVector(RightId, right * (2f * wide));
            look.SetVector(UpId, up * (2f * high));
            look.SetVector(WayId, sun);
            look.SetVector(SlantId, new Vector4(slant.x, slant.y, file.level, road));
            look.SetVector(LiesId, new Vector4(1f / (Tiles * file.Side), file.range, file.low + begin * file.Step, (Tiles - 1) * 0.5f * file.Side));
            look.SetVector(MiddleId, middle);
            float deep = Vector3.Dot(sun, ahead);
            look.SetVector(SunId, new Vector4((Vector3.Dot(sun, right) / wide + deep) * 0.5f, (Vector3.Dot(sun, up) / high + deep) * 0.5f, deep, Smooth));
            Shader.SetGlobalVector(EyeId, eye);
            Shader.SetGlobalVector(ColourId, Colour);
            Shader.SetGlobalVector(InsetId, new Vector4(0.5f / Wide, 0.5f / High, 0f, 0f));

            todo.Clear();
            Pass(0, null, picture); Pass(1, picture, spare); Pass(2, spare, picture);
            todo.SetRenderTarget(BuiltinRenderTextureType.CameraTarget);
            Graphics.ExecuteCommandBuffer(todo);
            Shader.SetGlobalTexture(PictureId, picture);
            Graphics.RenderMesh(overSky, sky, 0, Matrix4x4.identity);
        }

        void Pass(int number, RenderTexture from, RenderTexture to)
        {
            todo.SetRenderTarget(to, RenderBufferLoadAction.DontCare, RenderBufferStoreAction.Store);
            if (from != null) todo.SetGlobalTexture(RoughId, from);
            todo.DrawProcedural(Matrix4x4.identity, look, number, MeshTopology.Triangles, 3);
        }

        static RenderTexture Make(string name) => new RenderTexture(Wide * AirX, High * AirY, 0, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear)
        {
            name = name, filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp, antiAliasing = 1,
        };

        /// <summary>No light in the air until the next picture.</summary>
        public void Rest() => Shader.SetGlobalVector(EyeId, new Vector4(1e9f, 1e9f, 1e9f, 0f));

        public void Close()
        {
            Rest();
            if (picture == null) return;
            Shader.SetGlobalTexture(PictureId, Texture2D.blackTexture);
            foreach (var p in new[] { picture, spare }) { p.Release(); Object.Destroy(p); }
            picture = spare = null;
        }
    }
}
