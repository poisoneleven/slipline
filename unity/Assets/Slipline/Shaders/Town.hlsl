// The town's materials: a texture, tinted per corner, with a relief, in sunlight and in light from all around, and haze.
//
// The light was worked out beforehand by tools/build-town (light baking). Where the sun gets to is in a picture, the light map;
// what comes from the sky and from everything around, over three bounces and in colour, is written at the corners. Only the car
// casts a live shadow, and only surfaces next to the car look for it.
//
// Used by TownGround.shader (streets, pavements, meadows and roofs, whose textures lie on top of each other in one stack, so
// that all of them can be drawn at once), Town.shader (houses), TownBarrier.shader (barriers, never in the way), TownLeaf.shader
// (trees, hedges and railings, cut out by the texture) and TownTree.shader (pictures of trees in the distance).
// Nothing in the town ever moves but leaves in the wind: its corners are places in the world.
#ifndef SLIPLINE_TOWN_INCLUDED
#define SLIPLINE_TOWN_INCLUDED

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

CBUFFER_START(UnityPerMaterial)
    float _UvScale;
CBUFFER_END

TEXTURE2D(_BaseMap);
SAMPLER(sampler_BaseMap);
TEXTURE2D(_LightMap); // red: how much of the sun gets there
SAMPLER(sampler_LightMap);
TEXTURE2D(_Relief);         // which way each place of the houses' picture faces, and how rough it is
SAMPLER(sampler_Relief);
TEXTURE2D_ARRAY(_Surfaces); // asphalt, paving, grass, roof tiles
SAMPLER(sampler_Surfaces);
TEXTURE2D_ARRAY(_Reliefs);  // and theirs
SAMPLER(sampler_Reliefs);

// set by SceneLook for the whole scene (linear colours)
half4 _TownSky;    // light from above
half4 _TownZenith; // colour of the sky straight above, for reflections
float4 _TownCar;   // where the car is (set by GameManager)

#define TOWN_SHADE 0.15h         // this share of the sunlight gets into the shade as well (Sun.shadowStrength in SceneLook.cs)
#define TOWN_RANGE 1.6h          // the brightest light from around that a corner can hold (light.py)
#define TOWN_CAR_SHADOW 5.5      // the car's shadow lies within this distance of it (m)
#define TOWN_LAWN float3(0.80, 0.97, 0.50) // lawns are a little greener than their texture and their tint
#define TOWN_FADE 6.0            // over this distance a tree turns into its picture (m; chapters.py)

struct Attributes
{
    float3 at : POSITION;     // in the world (m)
    half4 normal : NORMAL;    // w: how much the wind moves it; of the ground: which surface it is and how its texture lies, / 127
    half4 color : COLOR;      // tint; alpha: how much of the sky it sees; of leaves: how far away a picture takes over (2 m)
    float4 uv : TEXCOORD0;    // place in the texture, place in the light map
    half4 light : TEXCOORD1;  // light from around (square root); alpha: how much of the sun the surroundings let through
};

struct Varyings
{
    float4 positionCS : SV_POSITION;
    float4 uv : TEXCOORD0;
    float3 positionWS : TEXCOORD1;
    half3 normalWS : TEXCOORD2;
    half4 tint : TEXCOORD3;
    half4 light : TEXCOORD4;
};

float3 TownPosition(float3 p, half sway)
{
    float t = _Time.y;
    float2 gust = sin(t * float2(1.3, 1.1) + p.xz * 0.23 + p.zx * 0.11) + 0.35 * sin(t * float2(4.3, 3.7) + p.zx * 0.9 + p.y);
    p.xz += gust * (sway * 0.16);
    return p;
}

half3 TownLinear(half3 c) { return pow(max(c, 0.001h), 2.2h); }

Varyings TownVertex(Attributes v)
{
    Varyings o;
    o.positionWS = v.at;
    o.positionCS = TransformWorldToHClip(o.positionWS);
    o.normalWS = v.normal.xyz;
    o.uv = float4(v.uv.xy * _UvScale, v.uv.zw);
    o.tint = half4(TownLinear(v.color.rgb), v.color.a);
    o.light = v.light;
    return o;
}

half3 TownFog(half3 color, float distance)
{
    return lerp(half3(unity_FogColor.rgb), color, half(saturate(distance * unity_FogParams.z + unity_FogParams.w)));
}

// Nothing may stand between the camera and the car: 0 = cut away, 1 = to be seen.
half TownSeen(float3 positionWS)
{
    float2 way = _TownCar.xz - _WorldSpaceCameraPos.xz, d = positionWS.xz - _WorldSpaceCameraPos.xz;
    float to = max(length(way), 0.01);
    way /= to;
    float along = dot(d, way), across = abs(d.x * way.y - d.y * way.x);
    return half(max(smoothstep(to - 3.4, to - 1.9, along), smoothstep(2.2, 3.4, across)));
}

// How much sunlight reaches a place: what the light map says, but no more than the car lets through.
half TownSun(float3 positionWS, float2 place, half share)
{
    half sun = TOWN_SHADE + (1.0h - TOWN_SHADE) * share * SAMPLE_TEXTURE2D(_LightMap, sampler_LightMap, place).r;
#if defined(MAIN_LIGHT_CALCULATE_SHADOWS)
    float2 d = positionWS.xz - _TownCar.xz;
    UNITY_BRANCH if (dot(d, d) < TOWN_CAR_SHADOW * TOWN_CAR_SHADOW) sun = min(sun, MainLightRealtimeShadow(TransformWorldToShadowCoord(positionWS)));
#endif
    return sun;
}

half3 TownAround(half3 root) { return root * root * TOWN_RANGE; }

// The way a place faces that has a relief, from the way its triangle faces and how the texture lies on it (Christian Schüler,
// "Normal mapping without precomputed tangents"). relief: red, green: right and up in the texture, 128 = flat; blue: roughness
half3 TownFacing(float3 p, half3 n, float2 uv, half3 relief)
{
    half2 bump = (relief.rg - 0.50196h) * 2.0h;
    float3 px = ddx(p), py = ddy(p), across = cross(py, n), along = cross(n, px);
    float2 ux = ddx(uv), uy = ddy(uv);
    float3 right = across * ux.x + along * uy.x, up = across * ux.y + along * uy.y;
    float size = max(max(dot(right, right), dot(up, up)), 1e-20) , turn = dot(cross(px, py), n) < 0.0 ? -1.0 : 1.0;
    float3 slope = (right * bump.x + up * bump.y) * (turn / sqrt(size));
    return half3(normalize(slope + n * sqrt(max(1.0 - dot(bump, bump), 0.05))));
}

#define TOWN_BASE 0.04h // how much stone, plaster, clay and paint mirror when one looks straight at them

// What the eye gets from a place of this colour, facing this way, as rough as this: light that is scattered, the sun mirrored in
// it (GGX), and what stands and shines around mirrored in it (after Brian Karis, "Physically based shading on mobile").
// glass: how much of the place is a window pane
half4 TownLight(Varyings i, half3 albedo, half3 n, half rough, half glass)
{
    float3 eye = _WorldSpaceCameraPos - i.positionWS;
    float d = length(eye);
    half3 v = half3(eye / d);

    half3 l = half3(_MainLightPosition.xyz);
    half3 sun = _MainLightColor.rgb * TownSun(i.positionWS, i.uv.zw, i.light.a);
    half open = i.tint.a;
    half nl = saturate(dot(n, l)), nv = saturate(abs(dot(n, v)) + 0.001h);
    // the light from around was worked out for the triangle; what leans upwards gets more of it
    half3 around = TownAround(i.light.rgb) * (1.0h + 0.6h * (n.y - normalize(i.normalWS).y));
    half3 c = albedo * (sun * nl + around);

    half3 h = normalize(l + v), r = reflect(-v, n);
    float a = max(rough * rough, 0.04), a2 = a * a, nh = saturate(dot(n, h)), q = nh * nh * (a2 - 1.0) + 1.0;
    half lh = 1.0h - saturate(dot(l, h)), lh2 = lh * lh;
    half glint = half(a2 / (q * q) * 0.5 / lerp(2.0 * nl * nv, nl + nv, a)) * (TOWN_BASE + (1.0h - TOWN_BASE) * lh2 * lh2 * lh) * nl;

    half4 k = rough * half4(-1.0, -0.0275, -0.572, 0.022) + half4(1.0, 0.0425, 1.04, -0.04);
    half edge = min(k.x * k.x, exp2(-9.28h * nv)) * k.x + k.y;
    half mirror = TOWN_BASE * (k.z - 1.04h * edge) + (k.w + 1.04h * edge);
    half3 sky = lerp(half3(unity_FogColor.rgb), _TownZenith.rgb, pow(max(r.y, 0.001h), 0.55h));
    half3 there = lerp(around * 0.35h, sky, smoothstep(-rough, rough, r.y) * open); // the street below, or the sky as far as it is open
    c += (sun * glint + there * mirror) * (1.0h - glass);

    if (glass > 0.01h) // panes show the sky, or the dark street
    {
        half edge2 = (1.0h - nv) * (1.0h - nv), fresnel = edge2 * edge2 * (1.0h - nv);
        half3 seen = r.y > 0.0h ? lerp(half3(0.16, 0.17, 0.17), sky, smoothstep(0.02h, 0.3h, r.y)) : half3(0.12, 0.12, 0.12);
        half spark = pow(saturate(dot(r, l)), 400.0h) * 6.0h;
        c = lerp(c, c * 0.6h + seen * ((0.24h + 0.92h * fresnel) * open) + sun * spark, glass);
    }
    return half4(TownFog(c, d), 1.0h);
}

half4 TownFragment(Varyings i) : SV_Target
{
    half4 t = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv.xy);
    // the atlas says in its alpha channel what a place is made of: wall (takes the colour of the house),
    // frames and doors (keep their own), or glass
    half wall = smoothstep(0.55h, 0.95h, t.a), glass = 1.0h - smoothstep(0.12h, 0.42h, t.a);
    half3 relief = SAMPLE_TEXTURE2D(_Relief, sampler_Relief, i.uv.xy).rgb;
    half3 n = TownFacing(i.positionWS, normalize(i.normalWS), i.uv.xy, relief);
    return TownLight(i, t.rgb * lerp(half3(1, 1, 1), i.tint.rgb, wall), n, relief.b, glass);
}

// Barriers dissolve where they stand between the camera and the car. Their shadows, which come and go with them, are flat dark
// shapes on the ground: of those the light's alpha says how much they cover.
half4 BarrierFragment(Varyings i) : SV_Target
{
    half seen = TownSeen(i.positionWS) * i.light.a;
    clip(seen - 0.02h);
    i.light.a = 1.0h;
    return half4(TownFragment(i).rgb, seen);
}

// ---- the ground and the roofs

// How the textures lie, mostly: metres per picture, and by how much it is turned (LAID in chapters.py)
static const float4 TownLaid[8] = // along x: x east, y north; along y: the same
{
#define LAID(metres, c, s) float4(c, s, -(s), c) / (metres)
    LAID(8.0, 1, 0), LAID(2.4, 1, 0), LAID(3.0, 1, 0), LAID(2.4, 0.8253356149, 0.5646424734), LAID(7.0, 1, 0), LAID(2.6, 1, 0), LAID(5.0, 1, 0), LAID(9.0, 1, 0)
};

struct GroundVaryings
{
    Varyings v;
    half surface : TEXCOORD5; // which one: the same at all three corners
};

GroundVaryings GroundVertex(Attributes v)
{
    GroundVaryings o;
    int kind = int(round(v.normal.w * 127.0)), which = kind & 3, way = kind >> 2;
    o.v = TownVertex(v);
    if (way > 0)
    {
        float4 lies = TownLaid[way - 1];
        o.v.uv.xy = float2(dot(v.at.xz, lies.xy), dot(v.at.xz, lies.zw));
    }
    o.surface = which;
    if (which == 2) o.v.tint.rgb *= half3(TOWN_LAWN);
    return o;
}

half4 GroundFragment(GroundVaryings i) : SV_Target
{
    half which = round(i.surface);
    half3 t = SAMPLE_TEXTURE2D_ARRAY(_Surfaces, sampler_Surfaces, i.v.uv.xy, which).rgb;
    half3 relief = SAMPLE_TEXTURE2D_ARRAY(_Reliefs, sampler_Reliefs, i.v.uv.xy, which).rgb;
    half3 n = TownFacing(i.v.positionWS, normalize(i.v.normalWS), i.v.uv.xy, relief);
    return TownLight(i.v, t * i.v.tint.rgb, n, relief.b, 0.0h);
}

// ---- trees, hedges, railings

Varyings LeafVertex(Attributes v)
{
    v.at = TownPosition(v.at, v.normal.w);
    Varyings o = TownVertex(v);
    // a tree dissolves when its picture stands in for it (TreeVertex); hedges have no picture
    float turns = v.color.a * 510.0;
    o.tint.a = turns > 0.0 ? half(saturate((turns + TOWN_FADE - distance(v.at.xz, _WorldSpaceCameraPos.xz)) / TOWN_FADE)) : 1.0h;
    return o;
}

// An edge as sharp as the picture allows, softened over one pixel by the multisampling
half TownCover(half a) { return saturate((a - 0.5h) / max(half(fwidth(a)), 0.01h) + 0.5h); }

half4 LeafFragment(Varyings i) : SV_Target
{
    half4 t = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv.xy);
    half cover = TownCover(t.a) * TownSeen(i.positionWS) * i.tint.a;
    clip(cover - 0.02h);
    half3 sun = _MainLightColor.rgb * TownSun(i.positionWS, i.uv.zw, i.light.a);
    half facing = dot(normalize(i.normalWS), half3(_MainLightPosition.xyz));
    half3 c = t.rgb * i.tint.rgb * (sun * (saturate(facing) + 0.25h * saturate(-facing)) + TownAround(i.light.rgb)); // some light shines through
    return half4(TownFog(c, length(_WorldSpaceCameraPos - i.positionWS)), cover);
}

// ---- pictures of trees (foliage.py)
// Each kind of tree was drawn from eight sides. The picture stands at the foot of the tree, turns with the camera, and shows a
// blend of the two sides next to the one from which it is seen. It holds how much sun (red) and light from the sky (green) the
// tree sends back, and what is wood (blue); the colours come from the tree itself.

#define TOWN_VIEWS 8.0
#define TOWN_TALL (1.08 / 128.0 * 2048.0) // width of the whole sheet, in heights of the tree
#define TOWN_FOOT 0.04                    // the picture begins this far below the foot, in heights
#define TOWN_AIR half3(0.4434, 0.5358, 0.6873) // colour of the light from the sky as leaves get it (AIR in foliage.py)

half4 _TownBarks[7], _TownLeaves[7]; // linear colours of the kinds

struct TreeVaryings
{
    float4 positionCS : SV_POSITION;
    float4 uv : TEXCOORD0;    // place in the two pictures
    half4 leaf : TEXCOORD1;   // colour of the leaves; how much of the picture is to be seen
    half4 wood : TEXCOORD2;   // colour of the wood; how much of the second picture to take
    half3 light : TEXCOORD3;  // sun, light from the sky, clearness of the air
};

TreeVaryings TreeVertex(Attributes v)
{
    TreeVaryings o = (TreeVaryings)0;
    float2 way = v.at.xz - _WorldSpaceCameraPos.xz;
    float far = max(length(way), 0.01), height = v.uv.y * (65535.0 / 200.0);
    way /= far;
    half shown = half(saturate((far - v.color.a * 510.0) / TOWN_FADE + 1.0));

    float side = atan2(way.y, way.x) * (TOWN_VIEWS / 6.28318531) + TOWN_VIEWS, first = floor(side);
    float up = v.normal.y > 0.5h ? 1.0 : 0.0;
    float3 p = v.at;
    p.y += ((1.0 + 2.0 * TOWN_FOOT) * up - TOWN_FOOT) * height;
    p = TownPosition(p, v.normal.w * half(up));
    p.xz += float2(way.y, -way.x) * (sign(v.normal.x) * 0.5 * v.uv.x * TOWN_TALL * height);
    o.positionCS = shown > 0.0h ? TransformWorldToHClip(p) : float4(0, 0, 0, 1); // nearer trees need no picture: all corners in one spot

    float2 views = float2(first, first + 1.0);
    views -= TOWN_VIEWS * floor(views / TOWN_VIEWS);
    o.uv = float4(v.uv.z + views.x * v.uv.x, v.uv.w, v.uv.z + views.y * v.uv.x, v.uv.w);

    int kind = int(round(v.light.a * 255.0));
    o.leaf = half4(TownLinear(v.color.rgb) * _TownLeaves[kind].rgb, shown);
    o.wood = half4(_TownBarks[kind].rgb, smoothstep(0.3, 0.7, side - first));
    // what leaks into the shade is already in the picture, but the more of the tree lies in the shade, the more it counts
    o.light = half3(0.24h + 0.76h * lerp(v.light.r, v.light.g, half(up)), v.light.b * v.light.b, saturate(far * unity_FogParams.z + unity_FogParams.w));
    return o;
}

half4 TreeFragment(TreeVaryings i) : SV_Target
{
    half4 t = lerp(SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv.xy), SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv.zw), i.wood.a);
    half cover = TownCover(t.a) * i.leaf.a;
    clip(cover - 0.02h);
    half3 c = lerp(i.leaf.rgb, i.wood.rgb, t.b) * (_MainLightColor.rgb * (t.r * t.r * i.light.x) + TOWN_AIR * (t.g * t.g * i.light.y));
    return half4(lerp(half3(unity_FogColor.rgb), c, i.light.z), cover);
}
#endif
