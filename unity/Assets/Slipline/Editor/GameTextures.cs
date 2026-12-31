using UnityEditor;
using UnityEngine;

namespace Slipline.EditorTools
{
    /// <summary>
    /// Import settings for the textures of the town (made by tools/build-town) and of the cars (tools/build-car), so that no
    /// .meta files are needed: compressed for phones, with smaller copies for the distance, and sharp at the flat angle at
    /// which a driver sees the street. The picture of the town's four surfaces, which lie side by side in it, becomes a stack
    /// of four textures, so that everything made of them can be drawn at once. The pictures of the trees hold light and shape
    /// instead of colours, the reliefs ("-relief") which way each place faces and how rough it is,
    /// water.png how wet the road is, and the pictures of the smoke (made by tools/build-smoke) light and thickness. The evening's
    /// sky (tools/build-sky) is two pictures: the clouds, and the air behind them, whose slow changes no compression may touch.
    /// What the car mirrors beside the town's road is two pictures as well: colours, and distances (Shaders/Beside.hlsl).
    /// </summary>
    public sealed class GameTextures : AssetPostprocessor
    {
        public const string Town = ProjectSetup.Root + "/Resources/Slipline/Town/", Cars = ProjectSetup.Root + "/Resources/Slipline/Cars/", Look = ProjectSetup.Root + "/Resources/Slipline/Look/";
        public const string Smoke = Look + "smoke-puffs.png", Clouds = Look + "sky-clouds.png", Air = Look + "sky-air.png";
        public const string Beside = Town + "beside.png", BesideFar = Town + "beside-far.png";
        /// <summary>Asphalt, paving, grass, roof tiles, from left to right.</summary>
        public const string Surfaces = Town + "surfaces.png", Reliefs = Town + "surfaces-relief.png";
        const int Layers = 4;
        /// <summary>The platforms the game is built for, as the importer calls them.</summary>
        static readonly string[] Platforms = { "WebGL", "iPhone" };

        public override uint GetVersion() => 10;

        static bool Stack(string path) => path == Surfaces || path == Reliefs;
        static bool Relief(string path) => path.EndsWith("-relief.png");
        static bool Water(string path) => path == Town + "water.png";
        /// <summary>Read only as they are, never from far away.</summary>
        static bool Whole(string path) => path == Air || path == BesideFar;

        /// <summary>
        /// The car's paint has thin panel gaps and soft shading; the town's atlas and leaves have fine edges and an alpha
        /// channel; the others are plain surfaces.
        /// </summary>
        static TextureImporterFormat Format(string path) =>
            Water(path) || path == BesideFar ? TextureImporterFormat.R8 : // the shores of the puddles are lines of equal value in it
            path == Air ? TextureImporterFormat.RGBA32 :
            path.StartsWith(Cars) || path.EndsWith("/trees.png") ? TextureImporterFormat.ASTC_5x5 :
            path.EndsWith("/atlas.png") || path.EndsWith("/leaf.png") || Relief(path) || path == Smoke || path == Clouds ? TextureImporterFormat.ASTC_6x6 : TextureImporterFormat.ASTC_8x8;

        void OnPreprocessTexture()
        {
            if (!assetPath.StartsWith(Town) && !assetPath.StartsWith(Cars) && !assetPath.StartsWith(Look)) return;
            var t = (TextureImporter)assetImporter;
            bool trees = assetPath.EndsWith("/trees.png"), smoke = assetPath == Smoke, sky = assetPath == Clouds || assetPath == Air, beside = assetPath == Beside || assetPath == BesideFar, leaves = trees || assetPath.EndsWith("/leaf.png");
            t.textureType = TextureImporterType.Default;
            t.sRGBTexture = !trees && !Relief(assetPath) && !Water(assetPath) && !smoke && assetPath != BesideFar;
            t.alphaSource = TextureImporterAlphaSource.FromInput;
            t.alphaIsTransparency = false; // the colours under the holes are already painted
            t.mipmapEnabled = !Whole(assetPath);
            t.mipmapFilter = TextureImporterMipFilter.KaiserFilter;
            t.mipMapsPreserveCoverage = leaves; // or trees and fences would thin out in the distance
            t.alphaTestReferenceValue = 0.5f;
            t.wrapMode = trees || smoke || sky || Water(assetPath) ? TextureWrapMode.Clamp : TextureWrapMode.Repeat;
            // Unity only compresses pictures whose sides are powers of two. Where a place is counted in texels, nothing may be moved.
            t.npotScale = Water(assetPath) ? TextureImporterNPOTScale.None : TextureImporterNPOTScale.ToLarger;
            t.filterMode = FilterMode.Trilinear;
            t.anisoLevel = smoke || sky || beside ? 1 : leaves ? 2 : 8;
            int size = assetPath == Clouds || assetPath == Beside ? 4096 : 2048;
            if (Stack(assetPath))
            {
                size = 8192; // the limit might count for the whole picture
                t.textureShape = TextureImporterShape.Texture2DArray;
                var sheet = new TextureImporterSettings();
                t.ReadTextureSettings(sheet);
                sheet.flipbookColumns = Layers;
                sheet.flipbookRows = 1;
                t.SetTextureSettings(sheet);
            }
            t.maxTextureSize = size;
            foreach (var platform in Platforms)
                t.SetPlatformTextureSettings(new TextureImporterPlatformSettings
                {
                    name = platform, overridden = true, maxTextureSize = size, format = Format(assetPath), compressionQuality = 100,
                });
        }

        /// <summary>Stops the build if a texture is missing, cannot be imported with these settings, or was not compressed.</summary>
        public static void Check(string path)
        {
            if (!Fits(path)) AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceUpdate);
            if (!Fits(path)) throw new System.InvalidOperationException("Slipline: " + path + " is missing or has the wrong import settings.");
            string name = System.IO.Path.GetFileName(path);
            if (Stack(path))
            {
                var a = AssetDatabase.LoadAssetAtPath<Texture2DArray>(path);
                if (a == null || a.depth != Layers || a.width != 1024 || a.height != 1024 || a.mipmapCount < 11)
                    throw new System.InvalidOperationException($"Slipline: {name} is no stack of {Layers} textures: {(a == null ? "none" : $"{a.width}x{a.height}x{a.depth}, {a.mipmapCount} mip level(s)")}");
                Compressed(path, a.format);
                Debug.Log($"Slipline: textures {name} {a.width}x{a.height}x{a.depth} {a.format}, {a.mipmapCount} mip level(s)");
                return;
            }
            var t = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
            Compressed(path, t.format);
            Debug.Log($"Slipline: texture {name} {t.width}x{t.height} {t.format}, {t.mipmapCount} mip level(s)");
        }

        /// <summary>What Unity cannot compress it leaves as it is, and that takes ten times the room.</summary>
        static void Compressed(string path, TextureFormat format)
        {
            bool raw = format == TextureFormat.RGBA32 || format == TextureFormat.ARGB32 || format == TextureFormat.RGB24;
            if (ForPhones() && raw && Format(path) != TextureImporterFormat.RGBA32)
                throw new System.InvalidOperationException($"Slipline: {System.IO.Path.GetFileName(path)} should be {Format(path)}, but it is {format}.");
        }

        static bool ForPhones() => EditorUserBuildSettings.activeBuildTarget == BuildTarget.WebGL || EditorUserBuildSettings.activeBuildTarget == BuildTarget.iOS;

        /// <summary>Whether a texture has been imported with these settings, for the platform being built.</summary>
        static bool Fits(string path)
        {
            if (!(AssetImporter.GetAtPath(path) is TextureImporter t) || t.mipmapEnabled == Whole(path)) return false;
            if (Stack(path) && t.textureShape != TextureImporterShape.Texture2DArray) return false;
            if (!ForPhones()) return true;
            var s = t.GetPlatformTextureSettings(EditorUserBuildSettings.activeBuildTarget == BuildTarget.iOS ? "iPhone" : "WebGL");
            return s.overridden && s.format == Format(path);
        }
    }
}
