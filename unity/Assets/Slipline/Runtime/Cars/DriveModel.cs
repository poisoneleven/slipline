using System.Collections.Generic;
using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// The car as it is drawn while driving. It has less than half the triangles of the model in the garage, which nobody can
    /// see from where the camera is, and it is all in one mesh: the shader moves the wheels and the body (Shaders/Car.hlsl,
    /// CAR_IN_PARTS). So it takes one draw call for each of its materials and one for its shadow, a simpler shell. A third,
    /// lighter one is what the wet road mirrors, and a fourth is the see-through car of a recorded run (<see cref="GhostCar"/>).
    /// </summary>
    public class DriveModel : MonoBehaviour
    {
        const string ShaderPath = "Slipline/Car/CarDrive";
        const MeshUpdateFlags Quiet = MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontRecalculateBounds | MeshUpdateFlags.DontNotifyMeshUsers | MeshUpdateFlags.DontResetBoneBounds;
        static readonly int PartId = Shader.PropertyToID("_CarPart"), GhostPartId = Shader.PropertyToID("_GhostPart");
        static readonly VertexAttributeDescriptor[] Corner =
        {
            new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.SNorm16, 4),  // and the part
            new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.SNorm16, 2), // direction
            new VertexAttributeDescriptor(VertexAttribute.TexCoord1, VertexAttributeFormat.UNorm16, 2), // place in the picture
        };

        readonly Vector4[] rows = new Vector4[DriveFile.Parts * 3]; // where each part is, as the upper three rows of a matrix
        readonly Vector3[] wheels = new Vector3[4];
        readonly List<Mesh> meshes = new List<Mesh>();
        Mesh mirrored;    // what the wet road mirrors
        Material[] looks; // of each piece of that mesh
        int mirror;       // and the pass of their shader for it
        readonly Dictionary<string, Material> materials = new Dictionary<string, Material>();
        float metres;
        int partId = PartId; // the shader's name for those rows

        /// <param name="like">The materials of the car's full model, by name.</param>
        /// <returns>Null if the car has no such version.</returns>
        public static DriveModel Create(Transform car, CarEntry entry, IEnumerable<Material> like)
        {
            var shader = Resources.Load<Shader>(ShaderPath);
            var model = Open("Drive", car, entry, out var file);
            if (model == null) return null;
            foreach (var m in like)
            {
                var own = new Material(shader) { name = m.name };
                own.CopyPropertiesFromMaterial(m);
                own.renderQueue = m.renderQueue; // glass comes after everything solid
                model.materials[m.name] = own;
            }
            model.Add("Seen", file, file.seen, ShadowCastingMode.Off);
            model.Add("Shadow", file, file.shadow, ShadowCastingMode.ShadowsOnly);
            model.mirrored = model.Make("Mirrored", file, file.mirrored, out model.looks);
            model.mirrored.UploadMeshData(true);
            model.mirror = model.looks[0].FindPass("Mirror");
            model.Pose(Quaternion.identity, 0f, 0f, 0f);
            return model;
        }

        /// <summary>The car as a ghost: only its outermost skin, all in one piece, drawn once with each of these materials.</summary>
        public static DriveModel CreateGhost(Transform car, CarEntry entry, params Material[] looks)
        {
            var model = Open("Ghost", car, entry, out var file);
            if (model == null) return null;
            model.partId = GhostPartId;
            var mesh = model.Fill("Ghost", file, file.ghost);
            mesh.subMeshCount = looks.Length;
            for (int i = 0; i < looks.Length; i++) mesh.SetSubMesh(i, new SubMeshDescriptor(0, file.ghost.indices), Quiet);
            model.Show(mesh, looks, ShadowCastingMode.Off, false);
            model.Pose(Quaternion.identity, 0f, 0f, 0f);
            return model;
        }

        static DriveModel Open(string name, Transform car, CarEntry entry, out DriveFile file)
        {
            var asset = Resources.Load<TextAsset>(entry.ModelPath + "-drive");
            if (asset == null) { Debug.LogWarning($"Slipline: {entry.id} has no version for driving."); file = null; return null; }
            file = new DriveFile(asset.bytes);
            var model = new GameObject(name).AddComponent<DriveModel>();
            model.transform.SetParent(car, false);
            model.metres = file.metres;
            for (int i = 0; i < 4; i++) model.wheels[i] = new Vector3(file.wheels[i * 3], file.wheels[i * 3 + 1], file.wheels[i * 3 + 2]);
            return model;
        }

        /// <summary>A mesh with the corners and triangles of a shape, without its pieces.</summary>
        Mesh Fill(string name, DriveFile file, DriveFile.Shape shape)
        {
            var mesh = new Mesh { name = name };
            mesh.SetVertexBufferParams(shape.corners, Corner);
            mesh.SetVertexBufferData(file.bytes, shape.cornersAt, 0, shape.corners * DriveFile.CornerBytes, 0, Quiet);
            mesh.SetIndexBufferParams(shape.indices, IndexFormat.UInt16);
            mesh.SetIndexBufferData(file.bytes, shape.indicesAt, 0, shape.indices * 2, Quiet);
            mesh.bounds = new Bounds(new Vector3(0f, 0.9f, 0f), new Vector3(2.8f, 2.6f, 5.6f)); // with everything turned and leaning
            meshes.Add(mesh);
            return mesh;
        }

        Mesh Make(string name, DriveFile file, DriveFile.Shape shape, out Material[] used)
        {
            var mesh = Fill(name, file, shape);
            mesh.subMeshCount = shape.pieces.Length;
            used = new Material[shape.pieces.Length];
            for (int i = 0; i < used.Length; i++)
            {
                var p = shape.pieces[i];
                mesh.SetSubMesh(i, new SubMeshDescriptor(p.first, p.count), Quiet);
                used[i] = materials[DriveFile.Materials[p.material]];
            }
            return mesh;
        }

        void Add(string name, DriveFile file, DriveFile.Shape shape, ShadowCastingMode shadow)
        {
            var mesh = Make(name, file, shape, out var used);
            Show(mesh, used, shadow, shadow == ShadowCastingMode.Off);
        }

        void Show(Mesh mesh, Material[] used, ShadowCastingMode shadow, bool shaded)
        {
            mesh.UploadMeshData(true);
            var go = new GameObject(mesh.name);
            go.transform.SetParent(transform, false);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            var r = go.AddComponent<MeshRenderer>();
            r.sharedMaterials = used;
            r.shadowCastingMode = shadow;
            r.receiveShadows = shaded;
            r.lightProbeUsage = LightProbeUsage.Off;
        }

        /// <summary>The driving version's own copy of one of the car's materials (null if it has none).</summary>
        public Material Copy(string material) => materials.TryGetValue(material, out var m) ? m : null;

        /// <summary>How the body leans, and the wheels steer and turn (degrees; positive: to the right, ahead).</summary>
        public void Pose(Quaternion body, float steer, float frontSpin, float rearSpin)
        {
            Set(0, Vector3.zero, body);
            for (int w = 0; w < 4; w++)
            {
                var steered = w < 2 ? Quaternion.AngleAxis(steer, Vector3.up) : Quaternion.identity;
                Set(1 + w, wheels[w], steered);
                Set(5 + w, wheels[w], steered * Quaternion.AngleAxis(w < 2 ? frontSpin : rearSpin, Vector3.right));
            }
            Shader.SetGlobalVectorArray(partId, rows);
        }

        /// <summary>Draws the car into the picture that the wet road mirrors.</summary>
        public void Mirror(RoadMirror road)
        {
            for (int i = 0; i < looks.Length; i++) road.Draw(mirrored, i, looks[i], mirror, transform.localToWorldMatrix);
        }

        void Set(int part, Vector3 at, Quaternion turn)
        {
            var m = Matrix4x4.TRS(at, turn, new Vector3(metres, metres, metres));
            for (int i = 0; i < 3; i++) rows[part * 3 + i] = m.GetRow(i);
        }

        void OnDestroy()
        {
            foreach (var m in meshes) Destroy(m);
            foreach (var m in materials.Values) Destroy(m);
        }
    }
}
