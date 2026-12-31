using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;
#if SLIPLINE_URP
using UnityEngine.Rendering.Universal;
#endif

namespace Slipline
{
    /// <summary>
    /// Light and air over the town, set up from code: an evening in September, with the sun low in the west, clouds that catch
    /// its light, haze that glows towards it, and long shadows. The sky was calculated beforehand (tools/build-sky), and so were
    /// the numbers for all this (<see cref="Evening"/>). What paint and glass mirror on the maps was recorded beforehand, too
    /// (Shaders/Beside.hlsl); on the flat ground a reflection probe takes a picture of it.
    ///
    /// Mobile budget: the light in the town was worked out beforehand (tools/build-town/light.py), only the car casts a live
    /// shadow; the probe renders once at start. The only effects over the finished picture are the glow of what is brighter than
    /// white, except at the lowest quality, and the setting of the colours (FinalPicture.cs). Whoever changes sun or sky has to
    /// bake town and ring again.
    /// </summary>
    [DefaultExecutionOrder(1100)] // after the camera and all that draws
    public class SceneLook : MonoBehaviour
    {
        /// <summary>The sky's shader and its two pictures: the clouds, and the air behind them.</summary>
        public const string SkyShader = "Slipline/Look/Sky", Clouds = "Slipline/Look/sky-clouds", Air = "Slipline/Look/sky-air";
        /// <summary>How much of the sunlight a shadow takes away (SUN_LEAK in Shaders/Haze.hlsl is the rest).</summary>
        const float ShadowStrength = 0.95f;

        public float fogStart = 150f, fogEnd = 620f;

        public Light Sun { get; private set; }
        Material sky;
        ReflectionProbe probe;
        int probeFrames;

        public void Apply(Camera cam)
        {
            // sun
            Sun = FindAnyObjectByType<Light>();
            if (Sun == null || Sun.type != LightType.Directional)
                Sun = new GameObject("Sun").AddComponent<Light>();
            Sun.type = LightType.Directional;
            Sun.shadows = LightShadows.Soft;
            Sun.shadowBias = 0.05f;
            Sun.shadowNormalBias = 0.4f;
            RenderSettings.sun = Sun;

            // sky and haze (Shaders/Sky.hlsl, Haze.hlsl)
            sky = new Material(Resources.Load<Shader>(SkyShader)) { name = "Sky" };
            Shader.SetGlobalTexture("_SkyClouds", Resources.Load<Texture2D>(Clouds));
            Shader.SetGlobalTexture("_SkyAir", Resources.Load<Texture2D>(Air));
            float up = Evening.Height * Mathf.Deg2Rad, way = Evening.Azimuth * Mathf.Deg2Rad;
            Shader.SetGlobalVector("_HazeWay", new Vector4(Mathf.Sin(way), Mathf.Cos(way), Mathf.Sin(up), Mathf.Cos(up)));
            Shader.SetGlobalVector("_HazeAway", Linear(Evening.HazeAway));
            Shader.SetGlobalVector("_HazeSun", Linear(Evening.HazeTowards));
            Shader.SetGlobalVector("_TownSky", Linear(Evening.Sky));
            Shader.SetGlobalVector("_TownZenith", Linear(Evening.Zenith));
            if (cam != null) cam.clearFlags = CameraClearFlags.Skybox;

            RenderSettings.ambientIntensity = 1f;
            for (int c = 0; c < 3; c++)
                for (int i = 0; i < 9; i++) around[c, i] = Evening.Around[c * 9 + i];

            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Linear;
            RenderSettings.fogColor = Linear(Evening.HazeAway).gamma;
            Day();

            // reflections on the flat ground: one realtime probe covering the whole world, rendered once by Reflect()
            probe = new GameObject("SkyReflections").AddComponent<ReflectionProbe>();
            probe.transform.SetParent(transform, false);
            probe.mode = ReflectionProbeMode.Realtime;
            probe.refreshMode = ReflectionProbeRefreshMode.ViaScripting;
            probe.timeSlicingMode = ReflectionProbeTimeSlicingMode.NoTimeSlicing;
            probe.resolution = 128;
            probe.hdr = true;
            probe.size = new Vector3(1e6f, 1e4f, 1e6f); // on the flat map one can drive as far as one likes
            probe.boxProjection = false;
            probe.importance = 0;
            probe.nearClipPlane = 1f;
            probe.farClipPlane = 800f;
            probe.clearFlags = ReflectionProbeClearFlags.Skybox;

            this.cam = cam;
#if SLIPLINE_URP
            final = FinalPicture.Create();
            if (final != null) RenderPipelineManager.beginCameraRendering += AddFinal;
#endif
        }

#if SLIPLINE_URP
        FinalPicture final;

        void AddFinal(ScriptableRenderContext context, Camera which)
        {
            if (which != cam) return;
            final.glowing = Quality > 0;
            which.GetUniversalAdditionalCameraData().scriptableRenderer.EnqueuePass(final);
        }

        void OnDestroy() => RenderPipelineManager.beginCameraRendering -= AddFinal;
#endif

        static Color Linear(float[] c) => new Color(c[0], c[1], c[2], 1f);

        SphericalHarmonicsL2 around; // the light from all around on a car between houses

        /// <summary>The evening over the town: at the start, and after the garage, which has its own light.</summary>
        public void Day()
        {
            Color light = Linear(Evening.Sunlight);
            Sun.intensity = light.maxColorComponent;
            Sun.color = (light / light.maxColorComponent).gamma;
            Sun.transform.rotation = Quaternion.Euler(Evening.Height, Evening.Azimuth - 180f, 0f); // north is +z
            Sun.shadowStrength = ShadowStrength;
            RenderSettings.skybox = sky;
            RenderSettings.ambientMode = AmbientMode.Custom;
            RenderSettings.ambientProbe = around;
            RenderSettings.fogStartDistance = fogStart;
            RenderSettings.fogEndDistance = fogEnd;
            TownShadows();
        }

        /// <summary>How far one can see: where the haze begins, where it hides everything, and how far cameras look (m).</summary>
        public void Haze(float from, float to, float farthest)
        {
            fogStart = from; fogEnd = to;
            RenderSettings.fogStartDistance = from;
            RenderSettings.fogEndDistance = to;
            if (cam != null) cam.farClipPlane = farthest;
            if (probe != null) probe.farClipPlane = farthest + 100f;
        }

        /// <summary>One picture, just large enough for the car and its shadow in front of the camera.</summary>
        void TownShadows() => SetShadows(1, 21f, 1f, Quality == 2 ? 2048 : 1024);

        /// <summary>
        /// For the garage: how far shadows are drawn (m), and how far the first and sharper of two shadow pictures reaches.
        /// </summary>
        public void SetShadowRange(float distance, float sharp) => SetShadows(2, distance, sharp / distance, Quality == 2 ? 4096 : 2048);

        void SetShadows(int pictures, float distance, float sharp, int size)
        {
#if SLIPLINE_URP
            if (!(GraphicsSettings.currentRenderPipeline is UniversalRenderPipelineAsset urp)) return;
            if (urp.shadowCascadeCount != pictures) urp.shadowCascadeCount = pictures;
            if (urp.mainLightShadowmapResolution != size) urp.mainLightShadowmapResolution = size;
            urp.shadowDistance = distance;
            if (pictures == 2) urp.cascade2Split = Mathf.Clamp(sharp, 0.02f, 0.98f);
#endif
        }

        /// <summary>Takes the picture that paint, glass and chrome reflect: from here, in a few frames.</summary>
        public void Reflect(Vector3 at)
        {
            if (probe == null) return;
            probe.transform.position = at;
            probeFrames = 3;
        }

        void LateUpdate()
        {
            if (probe != null && probeFrames > 0 && --probeFrames == 0) probe.RenderProbe();
        }

        Camera cam;
        public int Quality { get; private set; } = 2;
        /// <summary>How large the picture is that gets drawn, compared with the screen.</summary>
        public float Scale { get; private set; } = 1f;

        /// <summary>
        /// 0 low (no shadows, 65% resolution), 1 balanced (80%), 2 high. Phones report
        /// 3x pixel ratios, so the resolution is first capped at about 1700 px tall.
        /// </summary>
        public void SetQuality(int q)
        {
            Quality = Mathf.Clamp(q, 0, 2);
            if (Sun != null) Sun.shadows = Quality == 0 ? LightShadows.None : LightShadows.Soft;
#if SLIPLINE_URP
            if (GraphicsSettings.currentRenderPipeline is UniversalRenderPipelineAsset urp)
            {
                float cap = 1f;
#if !UNITY_EDITOR
                cap = Mathf.Clamp(1700f / Mathf.Max(1, Screen.height), 0.5f, 1f);
#endif
                urp.renderScale = Scale = cap * (Quality == 2 ? 1f : Quality == 1 ? 0.8f : 0.65f);
                TownShadows();
            }
            if (cam != null)
                cam.GetUniversalAdditionalCameraData().renderShadows = Quality > 0;
#endif
        }
    }
}
