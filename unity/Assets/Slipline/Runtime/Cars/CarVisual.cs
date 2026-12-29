using System.Collections.Generic;
using UnityEngine;

namespace Slipline
{
    /// <summary>
    /// The detailed car model: loads a car's glTF model (imported by glTFast), finds its parts by name
    /// and animates them from the simulation (body roll and pitch, steered front wheels, rolling tyres).
    /// It also owns the paint, so the garage can recolour the car without new materials per frame.
    ///
    /// The models of the garage's cars come from build scripts of their own (tools/build-car); the web game's parametric
    /// builder (tools/export-cars) makes them the same way. Part names:
    /// Body (rolls and pitches), WheelFL / WheelFR / WheelRL / WheelRR (steer), each with a child Spin
    /// (rolls); material names: Paint, TailLight. The model's origin is the physics centre of mass
    /// on the ground, facing +Z.
    ///
    /// Rotation axes are measured once against the car root rather than assumed, because the glTF
    /// import converts handedness and the wheel nodes on the left side are mirrored.
    ///
    /// While driving, a version of the car with fewer triangles and draw calls takes the place of the model
    /// (<see cref="DriveModel"/>); see <see cref="Full"/>.
    /// </summary>
    public class CarVisual : MonoBehaviour
    {
        struct Part
        {
            public Transform t;
            public Quaternion rest;
            public Vector3 axisA, axisB; // car axes expressed in the part's parent space
        }

        public CarEntry Entry { get; private set; }
        public int PaintIndex { get; private set; }
        /// <summary>Rear wheel pivots (for smoke and skid marks); may be empty for a broken model.</summary>
        public readonly List<Transform> RearWheels = new List<Transform>();

        Transform root;
        Part body;
        bool hasBody;
        readonly List<Part> steerParts = new List<Part>();
        readonly List<Part> frontSpin = new List<Part>();
        readonly List<Part> rearSpin = new List<Part>();
        readonly Material[] paints = new Material[2], tails = new Material[2]; // of the model and of the version for driving
        Color tailEmission;
        DriveModel drive;
        bool full = true;
        int shining = -1; // whether the brake lights shine: 0, 1 or not known yet

        /// <summary>
        /// Whether the car is shown with every detail, as it stands in the garage, or as it is drawn while driving.
        /// </summary>
        public bool Full
        {
            get => full;
            set
            {
                full = value || drive == null;
                shining = -1; // the lamps change with it
                gameObject.SetActive(full);
                if (drive != null) drive.gameObject.SetActive(!full);
            }
        }

        /// <summary>Loads the car's model under <paramref name="carRoot"/>. Returns null if it is missing.</summary>
        public static CarVisual Create(Transform carRoot, CarEntry entry, int paint)
        {
            var prefab = Resources.Load<GameObject>(entry.ModelPath);
            if (prefab == null)
            {
                Debug.LogWarning($"Slipline: car model Resources/{entry.ModelPath} not found.");
                return null;
            }
            // keep the prefab's own root transform: it holds the turn that points the model along +Z
            var go = Instantiate(prefab, carRoot, false);
            go.name = "Model";
            var v = go.AddComponent<CarVisual>();
            v.Setup(carRoot, entry);
            v.SetPaint(paint);
            v.Full = false;
            return v;
        }

        void Setup(Transform carRoot, CarEntry entry)
        {
            root = carRoot;
            Entry = entry;
            var all = GetComponentsInChildren<Transform>(true);
            Transform Find(string n) { foreach (var t in all) if (t.name == n) return t; return null; }

            var b = Find("Body");
            if (b != null) { body = MakePart(b, Vector3.forward, Vector3.right); hasBody = true; }

            foreach (var name in new[] { "WheelFL", "WheelFR", "WheelRL", "WheelRR" })
            {
                var pivot = Find(name);
                if (pivot == null) { Debug.LogWarning($"Slipline: {entry.id} has no {name}."); continue; }
                bool front = name[5] == 'F';
                if (front) steerParts.Add(MakePart(pivot, Vector3.up, Vector3.up));
                else RearWheels.Add(pivot);
                foreach (var t in pivot.GetComponentsInChildren<Transform>(true))
                    if (t.name == "Spin") (front ? frontSpin : rearSpin).Add(MakePart(t, Vector3.right, Vector3.right));
            }

            // Convert every glTF material to the game's own (MaterialLibrary.FromGltf), once per source material.
            // "Paint" and "TailLight" stay single shared instances so the garage and the brake lights can drive them.
            var converted = new Dictionary<Material, Material>();
            foreach (var r in GetComponentsInChildren<Renderer>(true))
            {
                var mats = r.sharedMaterials;
                for (int i = 0; i < mats.Length; i++)
                {
                    var src = mats[i];
                    if (src == null) continue;
                    if (!converted.TryGetValue(src, out var m))
                    {
                        m = MaterialLibrary.FromGltf(src, entry.ModelPath + "-");
                        converted[src] = m;
                        // too small to show in the car's shadow
                        if (src.name == "Plate" || src.name == "LampGlass") m.SetShaderPassEnabled("ShadowCaster", false);
                        if (src.name.StartsWith("Paint") && paints[0] == null)
                        {
                            paints[0] = m;
                            m.SetFloat("_Coat", 1f);
                        }
                        if (src.name.StartsWith("TailLight") && tails[0] == null)
                        {
                            tails[0] = m;
                            tailEmission = GetColor(m, "_EmissionColor");
                        }
                    }
                    mats[i] = m;
                }
                r.sharedMaterials = mats;
                bool blob = r.name.Contains("ShadowBlob");
                bool inside = r.name == "Caliper"; // of a wheel
                r.shadowCastingMode = blob || inside ? UnityEngine.Rendering.ShadowCastingMode.Off : UnityEngine.Rendering.ShadowCastingMode.On;
                r.receiveShadows = !blob;
                // the models' soft shadow blob is off: in the game its quad showed as a faint rectangle under
                // the car, and the sun already casts the car's real shadow
                if (blob) r.enabled = false;
            }
            drive = DriveModel.Create(carRoot, entry, converted.Values);
            if (drive == null) return;
            if (paints[0] != null) paints[1] = drive.Copy(paints[0].name);
            if (tails[0] != null) tails[1] = drive.Copy(tails[0].name);
        }

        Part MakePart(Transform t, Vector3 carAxisA, Vector3 carAxisB)
        {
            var parent = t.parent;
            return new Part
            {
                t = t,
                rest = t.localRotation,
                axisA = parent.InverseTransformDirection(root.TransformDirection(carAxisA)).normalized,
                axisB = parent.InverseTransformDirection(root.TransformDirection(carAxisB)).normalized,
            };
        }

        public void SetPaint(int index)
        {
            if (Entry.paints == null || Entry.paints.Length == 0) return;
            PaintIndex = ((index % Entry.paints.Length) + Entry.paints.Length) % Entry.paints.Length;
            var p = Entry.paints[PaintIndex];
            foreach (var m in paints)
            {
                if (m == null) continue;
                SetColor(m, p.color, "_BaseColor");
                SetFloat(m, p.metallic, "_Metallic");
                SetFloat(m, p.smoothness, "_Smoothness");
            }
        }

        /// <summary>
        /// Pose the parts. Roll/pitch in degrees (roll: positive = body leans right); steer in degrees of
        /// yaw (positive = right); spins in degrees of wheel rotation (positive = rolling forward).
        /// The lamps at the back are dark unless the brake lights shine.
        /// </summary>
        public void Animate(float rollDeg, float pitchDeg, float steerDeg, float frontSpinDeg, float rearSpinDeg, bool brakeLights)
        {
            if (!full)
                drive.Pose(Quaternion.AngleAxis(pitchDeg, Vector3.right) * Quaternion.AngleAxis(-rollDeg, Vector3.forward), steerDeg, frontSpinDeg, rearSpinDeg);
            else
            {
                if (hasBody)
                    body.t.localRotation = Quaternion.AngleAxis(pitchDeg, body.axisB) * Quaternion.AngleAxis(-rollDeg, body.axisA) * body.rest;
                foreach (var p in steerParts) p.t.localRotation = Quaternion.AngleAxis(steerDeg, p.axisA) * p.rest;
                foreach (var p in frontSpin) p.t.localRotation = Quaternion.AngleAxis(frontSpinDeg, p.axisA) * p.rest;
                foreach (var p in rearSpin) p.t.localRotation = Quaternion.AngleAxis(rearSpinDeg, p.axisA) * p.rest;
            }
            if (shining == (brakeLights ? 1 : 0)) return;
            shining = brakeLights ? 1 : 0;
            foreach (var m in tails) if (m != null) SetColor(m, brakeLights ? tailEmission * 14f : Color.black, "_EmissionColor");
        }

        /// <summary>Draws the car into the picture that the wet road mirrors.</summary>
        public void Mirror(RoadMirror road)
        {
            if (!full) drive.Mirror(road);
        }

        static void SetColor(Material m, Color c, params string[] props)
        {
            foreach (var p in props) if (m.HasProperty(p)) m.SetColor(p, c);
        }

        static void SetFloat(Material m, float v, params string[] props)
        {
            foreach (var p in props) if (m.HasProperty(p)) m.SetFloat(p, v);
        }

        static Color GetColor(Material m, params string[] props)
        {
            foreach (var p in props) if (m.HasProperty(p)) return m.GetColor(p);
            return Color.red;
        }
    }
}
