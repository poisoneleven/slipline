using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// The grass along the lap (procedural instancing). There is one small mesh, a tuft of 64 blades, and one picture with what
    /// is known of every square of lawn. A frame draws the tuft some 500 times over in one to three draw calls, and the shader
    /// works out for each blade where it grows, how tall it is, which way it leans and how the wind moves it. Blades get fewer
    /// with the distance and shrink away at its end, so none ever pops up.
    /// </summary>
    public sealed class Grass
    {
        const int Across = 1024;              // width of the picture (texels)
        const int PerDraw = 512, Draws = 3;   // tufts per draw call: their list has to fit into every phone's shader registers
        static readonly int ListId = Shader.PropertyToID("_GrassList");

        /// <summary>How dense the grass is: 1 is all of it, 0 none.</summary>
        public float density = 1f;
        /// <summary>Tufts drawn in the last frame (for tests).</summary>
        public int Shown { get; private set; }

        readonly GrassFile file;
        readonly Mesh tuft;
        readonly float[] list = new float[PerDraw * Draws];
        readonly Vector4[] packed = new Vector4[PerDraw / 4];
        readonly MaterialPropertyBlock[] blocks = new MaterialPropertyBlock[Draws];
        RenderParams how;

        public Grass(byte[] data, Shader shader)
        {
            file = new GrassFile(data);
            int texels = file.count * (GrassFile.Stride / 4);
            var picture = new Texture2D(Across, (texels + Across - 1) / Across, TextureFormat.RGBA32, false, true)
                { name = "Lawns", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
            var raw = picture.GetRawTextureData<byte>();
            Unity.Collections.NativeArray<byte>.Copy(data, file.start, raw, 0, file.count * GrassFile.Stride);
            picture.Apply(false, true);

            var m = new Material(shader) { name = "Grass" };
            m.SetTexture("_Lawns", picture);
            m.SetVector("_GrassLow", new Vector4(file.lowX, file.lowZ, file.lowY, 0f));
            how = new RenderParams(m) { receiveShadows = true, shadowCastingMode = ShadowCastingMode.Off, reflectionProbeUsage = ReflectionProbeUsage.Off, lightProbeUsage = LightProbeUsage.Off };
            for (int i = 0; i < Draws; i++) { blocks[i] = new MaterialPropertyBlock(); blocks[i].SetVectorArray(ListId, packed); }

            // the tuft: number of the blade, side (-1, 1; 0 at the tip), height
            var corners = new Vector3[GrassFile.Tuft * 3]; var triangles = new ushort[GrassFile.Tuft * 3];
            for (int i = 0; i < corners.Length; i++) { corners[i] = new Vector3(i / 3, i % 3 == 0 ? -1f : i % 3 == 1 ? 1f : 0f, i % 3 == 2 ? 1f : 0f); triangles[i] = (ushort)i; }
            tuft = new Mesh { name = "Tuft", indexFormat = IndexFormat.UInt16, vertices = corners };
            tuft.SetIndices(triangles, MeshTopology.Triangles, 0, false);
            tuft.bounds = new Bounds(Vector3.zero, Vector3.one * 100f);
            tuft.UploadMeshData(true);
        }

        /// <summary>What a camera sees, in the files' axes: z up.</summary>
        public static GrassView Sees(Camera view)
        {
            var t = view.transform; Vector3 p = t.position, f = t.forward, r = t.right, u = t.up;
            float high = Mathf.Tan(view.fieldOfView * 0.5f * Mathf.Deg2Rad);
            return new GrassView
            {
                x = p.x, y = p.z, z = p.y, forwardX = f.x, forwardY = f.z, forwardZ = f.y, rightX = r.x, rightY = r.z, rightZ = r.y, upX = u.x, upY = u.z, upZ = u.y,
                wide = high * view.aspect, high = high,
            };
        }

        /// <param name="metre">Metre of the lap next to the camera.</param>
        public void Draw(Camera view, int metre)
        {
            Shown = 0;
            if (density <= 0f) return;
            float dense = density;
            int n = Shown = file.List(metre, Sees(view), ref dense, list);
            if (n == 0) return;
            how.material.SetVector(SeeId, new Vector4(dense, 0f, 0f, 0f));
            how.camera = view; // the picture that the car's paint mirrors does without
            how.worldBounds = new Bounds(view.transform.position, Vector3.one * (2f * GrassFile.Reach + 4f));
            for (int d = 0; d * PerDraw < n; d++)
            {
                int from = d * PerDraw, some = Mathf.Min(PerDraw, n - from);
                for (int i = 0; i < some; i += 4) packed[i / 4] = new Vector4(list[from + i], list[from + i + 1], list[from + i + 2], list[from + i + 3]);
                blocks[d].SetVectorArray(ListId, packed);
                how.matProps = blocks[d];
                Graphics.RenderMeshPrimitives(how, tuft, 0, some);
            }
        }

        static readonly int SeeId = Shader.PropertyToID("_GrassSee");
    }
}
