// The car: metal, glass, rubber, lamps, and paint under a clear coat, in sunlight with soft shadows, light from the sky, and
// a picture of the surroundings (reflection probe). Same light formulas as Unity's Lit shader, with five differences:
//  - where a surface turns quickly from pixel to pixel (rings, spokes, exhaust tips), its highlights get wider; otherwise
//    thin chrome flickers between white and black;
//  - nothing gets much brighter than white, so that the edges of highlights are smoothed like all others (Shine.hlsl);
//  - places that see little of the surroundings (inside the rims, behind the grille, gaps) neither get much light from the
//    sky nor mirror much. The model says how much they see: the paint in its picture, all plain parts at their corners;
//  - the town's shadows, which were worked out beforehand, fall on the car as well (CarShade);
//  - the car's mirror image in the garage, a copy upside down, is lit like the car it shows, but without glaring spots.
// While driving, the whole car is one mesh (CAR_IN_PARTS): a number at every corner says which part it belongs to.
#ifndef SLIPLINE_CAR_INCLUDED
#define SLIPLINE_CAR_INCLUDED

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
#include "Assets/Slipline/Shaders/Shine.hlsl"
#include "Assets/Slipline/Shaders/Haze.hlsl"

CBUFFER_START(UnityPerMaterial)
    half4 _BaseColor;
    half4 _EmissionColor;
    half _Metallic;
    half _Smoothness;
    half _Coat;
    half _SeenInUv;
CBUFFER_END

TEXTURE2D(_BaseMap);
SAMPLER(sampler_BaseMap);
TEXTURE2D(_SurfaceMap); // roughness in green, metal in blue, as in glTF; in red how much of a plain surface's shine it has
SAMPLER(sampler_SurfaceMap);
TEXTURE2D(_EmissionMap);
SAMPLER(sampler_EmissionMap);

// On a large map the car can be kilometres away from the origin. Numbers that large are too coarse for what lies only a
// millimetre before something else, like the number plate. So the car's own place, the same for all its corners, is added last.
float4 CarToHClip(float3 at)
{
    return mul(UNITY_MATRIX_VP, float4(mul((float3x3)unity_ObjectToWorld, at), 0.0)) + mul(UNITY_MATRIX_VP, float4(unity_ObjectToWorld._m03, unity_ObjectToWorld._m13, unity_ObjectToWorld._m23, 1.0));
}

#ifdef CAR_IN_PARTS
struct Attributes
{
    float4 corner : POSITION;     // a share of the car's size; the part, as a share of 32767
    float2 direction : TEXCOORD0; // of the surface, folded out from an octahedron
    float2 uv : TEXCOORD1;
};

float4 _CarPart[27]; // where each of the parts is (DriveModel.Pose): three rows of a matrix

void CarCorner(Attributes v, out float3 at, out float3 normal)
{
    int part = int(v.corner.w * 32767.0 + 0.5) * 3;
    float4 x = _CarPart[part], y = _CarPart[part + 1], z = _CarPart[part + 2], p = float4(v.corner.xyz, 1.0);
    at = float3(dot(x, p), dot(y, p), dot(z, p));
    float3 n = float3(v.direction.x, 1.0 - abs(v.direction.x) - abs(v.direction.y), v.direction.y);
    float under = max(-n.y, 0.0);
    n.xz += float2(n.x >= 0.0 ? -under : under, n.z >= 0.0 ? -under : under);
    normal = normalize(float3(dot(x.xyz, n), dot(y.xyz, n), dot(z.xyz, n)));
}
#else
struct Attributes
{
    float4 positionOS : POSITION;
    float3 normalOS : NORMAL;
    float2 uv : TEXCOORD0;
};

void CarCorner(Attributes v, out float3 at, out float3 normal)
{
    at = v.positionOS.xyz;
    normal = v.normalOS;
}
#endif

struct Varyings
{
    float4 positionCS : SV_POSITION;
    float2 uv : TEXCOORD0;
    float3 positionWS : TEXCOORD1;
    float3 normalWS : TEXCOORD2;
};

Varyings CarVertex(Attributes v)
{
    Varyings o;
    float3 at, normal;
    CarCorner(v, at, normal);
    o.positionWS = TransformObjectToWorld(at);
    o.positionCS = CarToHClip(at);
    o.normalWS = TransformObjectToWorldNormal(normal);
    o.uv = v.uv;
    float up = GetOddNegativeScale(); // -1 in the mirror image: from here on it is where the car is
    o.positionWS.y *= up;
    o.normalWS.y *= up;
    return o;
}

// The light map of the town (TownWorld.ShadeCar): where the car is in it and how much of it a metre along the road is; where
// the car is in the world, and how far to the left of the middle of the road; the way the road goes there, how much it bends,
// and how much of the light map a metre to the left is. All zero where there is no town.
TEXTURE2D(_TownLight);
SAMPLER(sampler_TownLight);
float4 _TownStrip, _TownStripAt, _TownStripWay;
// The same for the picture that says how much sun there is CAR_UP metres above the road (tools/build-town/carsun.py): where the car
// is in it, how much of it a metre along the road is, and how much a metre to the left.
TEXTURE2D(_CarSun);
SAMPLER(sampler_CarSun);
float4 _CarSunAt;
#define CAR_UP 1.1

// Metres along the road and to the left of its middle, for a place as far away from the car as d (east, north)
float2 CarPlace(float2 d)
{
    float2 way = _TownStripWay.xy;
    float along = dot(d, way), left = _TownStripAt.w + d.y * way.x - d.x * way.y - 0.5 * _TownStripWay.z * along * along;
    return float2(along / max(1.0 - _TownStripWay.z * left, 0.5), left);
}

// How much sun the town lets through to a place on the car, "up" metres above the road: as much as reaches the spot where the same
// ray comes down on the road. The evening's sun is low: a ray that meets the roof comes down behind the next house; so for the
// upper half of the car it is the spot where the ray is CAR_UP metres above the road.
half CarShade(float3 positionWS, float up)
{
    float3 l = _MainLightPosition.xyz;
    float2 d = positionWS.xz - _TownStripAt.xz, sun = l.xz / max(l.y, 0.1), low = CarPlace(d - sun * up), high = CarPlace(d + sun * (CAR_UP - up));
    float inner = clamp(low.y, -6.0, 6.0); // farther out the light map is coarser (light.py)
    float2 place = _TownStrip.xy + float2(low.x * _TownStrip.z, (inner + (low.y - inner) * 0.625) * _TownStripWay.w);
    half road = LightMapSun(SAMPLE_TEXTURE2D_LOD(_TownLight, sampler_TownLight, place, 0).r);
    half above = SAMPLE_TEXTURE2D_LOD(_CarSun, sampler_CarSun, _CarSunAt.xy + float2(high.x, clamp(high.y, -7.7, 7.7)) * _CarSunAt.zw, 0).r;
    return half(lerp(1.0, lerp(road, above, smoothstep(0.2, 0.7, up)), _TownStrip.w));
}

half CarShade(float3 positionWS) { return CarShade(positionWS, positionWS.y - _TownStripAt.y); }

half CarShadow(float3 positionWS)
{
    half s = MainLightRealtimeShadow(TransformWorldToShadowCoord(positionWS));
    return min(lerp(s, half(1.0), GetMainLightShadowFade(positionWS)), SUN_LEAK + (1.0h - SUN_LEAK) * CarShade(positionWS));
}

// Roughness of a surface that turns by "spread" within a pixel (Tokuyoshi and Kaplanyan 2019)
float CarRough(float rough, float spread)
{
    float a = rough * rough;
    return sqrt(sqrt(saturate(a * a + spread)));
}

// Highlight of the sun: see DirectBRDFSpecular in URP's BRDF.hlsl
half CarGlint(float3 n, float3 v, float3 l, float rough)
{
    float3 h = SafeNormalize(l + v);
    float noh = saturate(dot(n, h)), loh = saturate(dot(l, h));
    float a = max(rough * rough, 0.0078), a2 = a * a, d = noh * noh * (a2 - 1.0) + 1.00001;
    return half(min(a2 / (d * d * max(0.1, loh * loh) * (a * 4.0 + 2.0)), 100.0));
}

half3 CarSurroundings(half3 direction, half rough)
{
    half4 c = SAMPLE_TEXTURECUBE_LOD(unity_SpecCube0, samplerunity_SpecCube0, direction, PerceptualRoughnessToMipmapLevel(rough));
    return half3(DecodeHDREnvironment(c, unity_SpecCube0_HDR));
}

// How much of what a surface mirrors is not hidden by the car, if it sees a share "seen" of all directions (Lagarde and
// de Rousiers 2014)
half CarFree(float seen, float nov, float rough)
{
    return half(saturate(pow(nov + seen, exp2(-16.0 * rough * rough - 1.0)) - 1.0 + seen));
}

half4 CarFragment(Varyings i, FRONT_FACE_TYPE face : FRONT_FACE_SEMANTIC) : SV_Target
{
    half4 map = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv), tint = map * _BaseColor;
    half4 surface = SAMPLE_TEXTURE2D(_SurfaceMap, sampler_SurfaceMap, i.uv);
    half metal = _Metallic * surface.b;
    float3 n = normalize(i.normalWS) * IS_FRONT_VFACE(face, 1.0, -1.0);
    float3 eye = _WorldSpaceCameraPos;
    eye.y *= GetOddNegativeScale();
    float3 v = normalize(eye - i.positionWS), l = _MainLightPosition.xyz;
    half3 r = half3(reflect(-v, n));

    float3 du = ddx(i.normalWS), dv = ddy(i.normalWS);
    float spread = min(0.5 * (dot(du, du) + dot(dv, dv)), 0.4);
    float rough = CarRough((1.0 - _Smoothness) * surface.g, spread), rough2 = rough * rough;

    half3 sun = _MainLightColor.rgb * (CarShadow(i.positionWS) * half(saturate(dot(n, l))));
    float nov = saturate(dot(n, v));
    half away = 1.0h - half(nov), away2 = away * away, edge = away2 * away2;
    half into = 0.96h * (1.0h - metal); // this share of the light gets into the surface and comes out in its colour
    half3 shiny = lerp((0.04h * surface.r).xxx, tint.rgb, metal);

    float open = lerp(1.0, i.uv.y, _SeenInUv);          // the share of the sky's light that gets here; the paint's picture
    float seen = lerp(open, saturate(map.r * 1.05), _Coat); // is already darker in such places

    half3 gleam = shiny * sun * CarGlint(n, v, l, rough);
    gleam /= max(1.0h, max(gleam.r, max(gleam.g, gleam.b)) * _Coat); // a whole boot lid that glows would be too much: only the sun in the clear coat does
    half3 c = tint.rgb * (into * tint.a) * (sun + half3(SampleSH(half3(n))) * half(open)) // of glass only the tint fades, not what it reflects
            + gleam
            + CarSurroundings(r, half(rough)) * lerp(shiny, half(saturate(2.0 - rough - into)).xxx, edge) * (half(1.0 / (1.0 + rough2 * rough2)) * CarFree(seen, nov, rough));

    if (_Coat > 0.0h)
    {
        float thin = CarRough(0.08, spread);
        half f = _Coat * (0.04h + 0.96h * edge * away);
        c = c * (1.0h - f) + (CarSurroundings(r, half(thin)) * CarFree(seen, nov, thin) + sun * CarGlint(n, v, l, thin)) * f;
    }
    c += SAMPLE_TEXTURE2D(_EmissionMap, sampler_EmissionMap, i.uv).rgb * _EmissionColor.rgb;
    if (GetOddNegativeScale() < 0.0) c *= 0.5h / max(0.5h, max(c.r, max(c.g, c.b))); // glaring spots get darker, not paler
    return half4(Shine(c), tint.a);
}

// ---- as the wet road mirrors it (RoadMirror.cs): plain light, glass that one can't look through. The model is open from below
// here and there: the insides of its sheets are drawn, too, all black.

half4 CarMirrorFragment(Varyings i, FRONT_FACE_TYPE face : FRONT_FACE_SEMANTIC) : SV_Target
{
    half4 tint = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv) * _BaseColor;
    half metal = _Metallic * SAMPLE_TEXTURE2D(_SurfaceMap, sampler_SurfaceMap, i.uv).b;
    half3 n = half3(normalize(i.normalWS)), v = half3(normalize(_WorldSpaceCameraPos - i.positionWS)), r = reflect(-v, n);
    half away = 1.0h - saturate(dot(n, v)), away2 = away * away;
    half3 c = tint.rgb * tint.a * (1.0h - metal) * (_MainLightColor.rgb * (CarShade(i.positionWS) * saturate(dot(n, half3(_MainLightPosition.xyz)))) + _TownSky.rgb * (0.7h + 0.3h * n.y));
    half3 sky = lerp(half3(0.12, 0.12, 0.12), TownHeaven(r), smoothstep(-0.1h, 0.25h, r.y));
    c += sky * lerp((0.04h + 0.96h * away2 * away2 * away).xxx, tint.rgb, metal);
    c += SAMPLE_TEXTURE2D(_EmissionMap, sampler_EmissionMap, i.uv).rgb * _EmissionColor.rgb;
    return half4(min(c, 1.9h) * IS_FRONT_VFACE(face, 0.5h, 0.004h), 1.0h);
}

// ---- shadows

float3 _LightDirection;

float4 CarShadowVertex(Attributes v) : SV_POSITION
{
    float3 at, normal;
    CarCorner(v, at, normal);
    float4 p = TransformWorldToHClip(ApplyShadowBias(TransformObjectToWorld(at), TransformObjectToWorldNormal(normal), _LightDirection));
#if UNITY_REVERSED_Z
    p.z = min(p.z, UNITY_NEAR_CLIP_VALUE);
#else
    p.z = max(p.z, UNITY_NEAR_CLIP_VALUE);
#endif
    return p;
}

// ---- depth only (used when something asks for the depth of the scene)

float4 CarDepthVertex(Attributes v) : SV_POSITION
{
    float3 at, normal;
    CarCorner(v, at, normal);
    return CarToHClip(at);
}

half4 CarNothing() : SV_Target { return 0; }
#endif
