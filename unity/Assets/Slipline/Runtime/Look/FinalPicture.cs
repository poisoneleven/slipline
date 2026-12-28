#if SLIPLINE_URP
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

namespace Slipline
{
    /// <summary>
    /// The last steps of every picture. What is brighter than white (lamps, flames, the sun in puddles and panes) gets a glow
    /// (emissive bloom), then the colours are set (color grading), and the picture goes to the screen. That takes the place of the
    /// pipeline's own last step, which only enlarges the picture. What the steps do is in Shaders/Picture.hlsl.
    /// </summary>
    public sealed class FinalPicture : ScriptableRenderPass
    {
        public const string ShaderPath = "Slipline/Look/Picture";
        const int Sizes = 5; // of the glow: from a quarter of the picture's size on, each half as large as the one before
        enum Pass { Glow, Down, Up, Picture }

        static readonly int GlowId = Shader.PropertyToID("_Glow"), GlowingId = Shader.PropertyToID("_Glowing"), ScreenId = Shader.PropertyToID("_Screen");
        static readonly string[] Names = { "Glow 1", "Glow 2", "Glow 3", "Glow 4", "Glow 5" };

        /// <summary>What the graphics chip has to know for its part of the work.</summary>
        sealed class Work
        {
            public Material material;
            public TextureHandle picture, screen;
            public readonly TextureHandle[] glow = new TextureHandle[Sizes];
        }

        readonly Material material;

        /// <summary>Without the glow, only the last step is left.</summary>
        public bool glowing = true;
        /// <summary>How strong the glow is in the picture, and how much of it is wide rather than narrow (0 to 1).</summary>
        public float strength = 0.32f, wide = 0.85f;

        FinalPicture(Material material)
        {
            this.material = material;
            renderPassEvent = RenderPassEvent.AfterRenderingPostProcessing;
            requiresIntermediateTexture = true;
        }

        /// <returns>Null if the shader is missing; then the pipeline does its own last step.</returns>
        public static FinalPicture Create()
        {
            var shader = Resources.Load<Shader>(ShaderPath);
            if (shader == null || !shader.isSupported) { Debug.LogWarning("Slipline: no glow, " + (shader == null ? "the shader is missing." : "this device can't draw it.")); return null; }
            return new FinalPicture(new Material(shader) { name = "Picture" });
        }

        public override void RecordRenderGraph(RenderGraph graph, ContextContainer frame)
        {
            var data = frame.Get<UniversalResourceData>();
            if (data.isActiveTargetBackBuffer) return; // it is on the screen already
            var camera = frame.Get<UniversalCameraData>();
            var size = camera.cameraTargetDescriptor;
            material.SetVector(GlowingId, new Vector4(glowing ? strength : 0f, wide, 0f, 0f));
            material.SetVector(ScreenId, new Vector4(Display.main.requiresSrgbBlitToBackbuffer ? 1f : 0f, 0f, 0f, 0f));

            var glow = glowing ? Glow(graph, data.activeColorTexture, size) : graph.defaultResources.blackTexture;
            using (var step = graph.AddRasterRenderPass<Work>("Slipline picture", out var work))
            {
                work.material = material;
                work.picture = data.activeColorTexture;
                work.screen = data.backBufferColor;
                work.glow[0] = glow;
                step.UseTexture(work.picture, AccessFlags.Read);
                step.UseTexture(glow, AccessFlags.Read);
                step.SetRenderAttachment(work.screen, 0, AccessFlags.WriteAll);
                step.SetRenderFunc(static (Work w, RasterGraphContext context) =>
                {
                    bool turned = context.GetTextureUVOrigin(in w.picture) != context.GetTextureUVOrigin(in w.screen); // the screen counts from the top on some devices
                    w.material.SetTexture(GlowId, (RTHandle)w.glow[0]);
                    Blitter.BlitTexture(context.cmd, (RTHandle)w.picture, turned ? new Vector4(1f, -1f, 0f, 1f) : new Vector4(1f, 1f, 0f, 0f), w.material, (int)Pass.Picture);
                });
            }
            data.SwitchActiveTexturesToBackbuffer(); // so the pipeline knows that this was the last step
        }

        /// <summary>What glows, in a quarter of the picture's size.</summary>
        TextureHandle Glow(RenderGraph graph, TextureHandle picture, RenderTextureDescriptor size)
        {
            using (var step = graph.AddUnsafePass<Work>("Slipline glow", out var work))
            {
                work.material = material;
                work.picture = picture;
                step.UseTexture(work.picture, AccessFlags.Read);
                for (int i = 0; i < Sizes; i++)
                {
                    work.glow[i] = graph.CreateTexture(new TextureDesc(Mathf.Max(2, size.width >> (i + 2)), Mathf.Max(2, size.height >> (i + 2)))
                    {
                        name = Names[i], format = size.graphicsFormat, filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp, msaaSamples = MSAASamples.None,
                    });
                    step.UseTexture(work.glow[i], AccessFlags.ReadWrite);
                }
                step.SetRenderFunc(static (Work w, UnsafeGraphContext context) =>
                {
                    Draw(context.cmd, w.material, w.picture, w.glow[0], Pass.Glow);
                    for (int i = 1; i < Sizes; i++) Draw(context.cmd, w.material, w.glow[i - 1], w.glow[i], Pass.Down);
                    for (int i = Sizes - 1; i > 0; i--) Draw(context.cmd, w.material, w.glow[i], w.glow[i - 1], Pass.Up, i > 1); // the largest one only holds the result: by itself it would show its pixels
                });
                return work.glow[0];
            }
        }

        static void Draw(UnsafeCommandBuffer cmd, Material material, TextureHandle from, TextureHandle to, Pass pass, bool add = false)
        {
            cmd.SetRenderTarget((RTHandle)to, add ? RenderBufferLoadAction.Load : RenderBufferLoadAction.DontCare, RenderBufferStoreAction.Store);
            if (pass == Pass.Up && !add) cmd.ClearRenderTarget(false, true, Color.clear);
            Blitter.BlitTexture(cmd, (RTHandle)from, new Vector4(1f, 1f, 0f, 0f), material, (int)pass);
        }
    }
}
#endif
