using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// What the wet road mirrors (planar reflections). Around the car the road is taken for a plane. Everything above it is drawn
    /// a second time as it looks from below, from the camera's place turned upside down at that plane, in plainer light (the
    /// shaders' pass "Mirror") and into a smaller picture, of which ever more blurred copies are made. The ground's shader finds
    /// in it what a wet place mirrors: TownMirrored in Shaders/Town.hlsl.
    /// </summary>
    public sealed class RoadMirror
    {
        const int Copies = 5; // each half as large as the one before
        static readonly int PictureId = Shader.PropertyToID("_Mirror"), ViewId = Shader.PropertyToID("_MirrorView"), EyeId = Shader.PropertyToID("_MirrorEye"),
                            AirId = Shader.PropertyToID("_MirrorAir"), HazeId = Shader.PropertyToID("_MirrorHaze"), CameraId = Shader.PropertyToID("_WorldSpaceCameraPos");

        readonly CommandBuffer todo = new CommandBuffer { name = "Road mirror" };
        RenderTexture picture;
        float scale;

        /// <summary>How large the picture is compared with the screen. 0: there is none, and the road mirrors only the sky.</summary>
        public float Scale
        {
            get => scale;
            set
            {
                scale = value;
                if (scale <= 0f) Close();
            }
        }

        /// <summary>Draw calls and size of the last picture (for tests).</summary>
        public int Calls { get; private set; }
        public Vector2Int Size => picture == null ? Vector2Int.zero : new Vector2Int(picture.width, picture.height);

        /// <summary>Starts the picture for what this camera sees now.</summary>
        /// <param name="at">A place on the road, up: the way the road faces there.</param>
        /// <returns>False if there is none.</returns>
        public bool Begin(Camera view, Vector3 at, Vector3 up)
        {
            if (scale <= 0f) return false;
            int w = Mathf.Max(16, Mathf.RoundToInt(Screen.width * scale)), h = Mathf.Max(16, Mathf.RoundToInt(Screen.height * scale));
            if (picture == null || picture.width != w || picture.height != h) Make(w, h);
            Vector3 eye = view.transform.position;
            Turn(view.worldToCameraMatrix, view.projectionMatrix, at, up, out var from, out var lens, out var see);
            Shader.SetGlobalMatrix(ViewId, see);
            Shader.SetGlobalVector(EyeId, new Vector4(eye.x, eye.y, eye.z, Copies));
            Shader.SetGlobalVector(AirId, RenderSettings.fogColor.linear);
            float clear = 1f / Mathf.Max(1f, RenderSettings.fogEndDistance - RenderSettings.fogStartDistance);
            Shader.SetGlobalVector(HazeId, new Vector4(-clear, RenderSettings.fogEndDistance * clear, 0f, 0f));

            todo.Clear();
            todo.SetRenderTarget(picture);
            todo.ClearRenderTarget(true, true, Color.clear);
            todo.SetViewProjectionMatrices(from, lens);
            todo.SetInvertCulling(true); // upside down, all triangles turn the other way round
            todo.SetGlobalVector(CameraId, eye - 2f * Vector3.Dot(eye - at, up) * up);
            Calls = 0;
            return true;
        }

        public void Draw(Mesh mesh, int part, Material look, int pass, Matrix4x4 place)
        {
            if (pass < 0) return;
            todo.DrawMesh(mesh, place, look, part, pass);
            Calls++;
        }

        /// <summary>The same mesh many times over, each time somewhere else: the shader knows where.</summary>
        public void DrawMany(Mesh mesh, int count, Material look, int pass, MaterialPropertyBlock with)
        {
            if (pass < 0 || count <= 0) return;
            todo.DrawMeshInstancedProcedural(mesh, 0, look, pass, count, with);
            Calls++;
        }

        public void End(Camera view)
        {
            todo.SetInvertCulling(false);
            todo.SetGlobalVector(CameraId, view.transform.position);
            todo.GenerateMips(picture);
            todo.SetRenderTarget(BuiltinRenderTextureType.CameraTarget);
            Graphics.ExecuteCommandBuffer(todo);
        }

        /// <summary>The camera as it looks from below the road.</summary>
        /// <param name="from">From the world to the camera, lens: from there to the picture, with nothing nearer than the road.</param>
        /// <param name="see">From the world to a place in the picture, 0 to 1.</param>
        public static void Turn(Matrix4x4 view, Matrix4x4 projection, Vector3 at, Vector3 up, out Matrix4x4 from, out Matrix4x4 lens, out Matrix4x4 see)
        {
            float d = -Vector3.Dot(up, at);
            var turn = Matrix4x4.identity;
            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 3; c++) turn[r, c] -= 2f * up[r] * up[c];
                turn[r, 3] = -2f * d * up[r];
            }
            from = view * turn;
            // The near plane is laid into the road (Eric Lengyel, "Oblique View Frustum Depth Projection and Clipping")
            var way = from.MultiplyVector(up);
            var cut = new Vector4(way.x, way.y, way.z, d - Vector3.Dot(way, new Vector3(from.m03, from.m13, from.m23)));
            var far = new Vector4((Mathf.Sign(cut.x) + projection.m02) / projection.m00, (Mathf.Sign(cut.y) + projection.m12) / projection.m11, -1f, (1f + projection.m22) / projection.m23);
            cut *= 2f / Vector4.Dot(cut, far);
            lens = projection;
            lens.m20 = cut.x; lens.m21 = cut.y; lens.m22 = cut.z + 1f; lens.m23 = cut.w;
            var half = Matrix4x4.identity;
            half.m00 = half.m11 = half.m03 = half.m13 = 0.5f;
            see = half * projection * from;
        }

        void Make(int w, int h)
        {
            Close();
            picture = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB)
            {
                name = "Road mirror", useMipMap = true, autoGenerateMips = false, filterMode = FilterMode.Trilinear, wrapMode = TextureWrapMode.Clamp, antiAliasing = 1,
            };
            Shader.SetGlobalTexture(PictureId, picture);
        }

        /// <summary>No picture any more: the road mirrors only the sky.</summary>
        public void Close()
        {
            Shader.SetGlobalVector(EyeId, new Vector4(1e9f, 1e9f, 1e9f, 0f));
            if (picture == null) return;
            Shader.SetGlobalTexture(PictureId, Texture2D.blackTexture);
            picture.Release();
            Object.Destroy(picture);
            picture = null;
        }
    }
}
