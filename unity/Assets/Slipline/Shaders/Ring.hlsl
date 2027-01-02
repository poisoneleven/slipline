// The Nordschleife: what is not drawn as in the town (Town.hlsl).
//
// All ground is one mesh, drawn at once: the track with its kerbs and white lines, the concrete of the Karussell, the verges, and
// the land with its woods up to the horizon, and the roofs. What a triangle is made of stands at its corners (tools/build-ring/ground.py), and
// next to the track a picture, laid out like the light map, says per metre how wet the track is, how worn and where grass grows.
// The trees near the camera are drawn many at a time from one picture that holds all fifty thousand of them.
#ifndef SLIPLINE_RING_INCLUDED
#define SLIPLINE_RING_INCLUDED

#include "Assets/Slipline/Shaders/Town.hlsl"

#define RING_ASPHALT 0
#define RING_VERGE 1
#define RING_KERB 2
#define RING_CONCRETE 3
#define RING_LAND 4
#define RING_TILES 5
#define RING_FLAT 6

struct RingVaryings
{
    Varyings v;             // uv.xy: see ground.py
    half kind : TEXCOORD5;  // the same at all three corners
};

RingVaryings RingVertex(Attributes v)
{
    RingVaryings o;
    o.v = TownVertex(v);
    o.kind = half(round(v.normal.w * 127.0));
    return o;
}

// How much of a pixel lies between a and b, if it is w wide and its middle at x.
half RingBetween(float x, float w, float a, float b) { return half(saturate((min(x + w * 0.5, b) - max(x - w * 0.5, a)) / w)); }

// How much of a pixel falls on the first half of each whole number.
half RingBlocks(float x, float w)
{
    float2 e = float2(x - w * 0.5, x + w * 0.5), s = floor(e) * 0.5 + min(frac(e), 0.5);
    return half((s.y - s.x) / w);
}

// What a place on the ground is made of: its colour, its relief, and how much of the relief counts. track: from the picture;
// at: where the place lies in its texture (m).
half3 RingStuff(RingVaryings i, half4 track, bool plain, out half3 relief, out half bump, out float2 at)
{
    int kind = int(i.kind + 0.5h);
    at = i.v.positionWS.xz;
    if (kind == RING_TILES) // rows of tiles run along the eaves
    {
        float3 n = normalize(i.v.normalWS);
        float slope = max(length(n.xz), 0.05);
        at = float2(dot(at, float2(-n.z, n.x)), i.v.positionWS.y) / slope;
    }
    float2 dx = ddx(at), dy = ddy(at);
    bool green = kind == RING_VERGE || kind == RING_LAND, wood = kind == RING_LAND && i.v.uv.y > 0.5;
    if (kind == RING_VERGE) // grass and gravel meet in a ragged line
    {
        half lump = half(0.5 + 0.5 * sin(at.x * 1.9 + 1.7 * sin(at.y * 1.3)) * sin(at.y * 2.3 + 1.9 * sin(at.x * 1.1)));
        green = track.b + (lump - 0.5h) * 0.55h < 0.5h;
    }
    half layer = kind == RING_TILES ? 3.0h : kind == RING_FLAT ? 1.0h : green ? 2.0h : 0.0h;
    float scale = kind == RING_TILES ? 1.0 / 4.0 : kind == RING_FLAT ? 1.0 / 2.4 : wood ? 1.0 / 13.0 : green ? 1.0 / 3.0 : kind == RING_VERGE ? 1.0 / 2.6 : 1.0 / 8.0;
    half3 t = SAMPLE_TEXTURE2D_ARRAY_GRAD(_Surfaces, sampler_Surfaces, at * scale, layer, dx * scale, dy * scale).rgb;
    relief = plain ? half3(0.5h, 0.5h, 0.8h) : SAMPLE_TEXTURE2D_ARRAY_GRAD(_Reliefs, sampler_Reliefs, at * scale, layer, dx * scale, dy * scale).rgb;
    bump = wood ? 2.4h : green ? 1.0h : 1.0h;
    half grain = t.g; // before it is tinted: chippings are brighter than what holds them
    t *= i.v.tint.rgb;
    if (green) t *= lerp(half3(TOWN_LAWN), half3(1.0h, 0.94h, 0.80h), kind == RING_LAND ? half(i.v.uv.x) : 0.0h); // the land: fields, paths
    else if (kind == RING_VERGE) t *= half3(0.70h, 0.66h, 0.58h); // earth and gravel, darker than any road
    if (kind == RING_ASPHALT)
    {
        t *= track.g * 2.0h;
        float e = i.v.uv.x * 16.0, w = max(fwidth(e), 1e-4); // metres from the edge
        half paint = RingBetween(e, w, 0.09, 0.21) * half(i.v.uv.y) * saturate(0.55h + 1.1h * grain);
        t = lerp(t, half3(0.60, 0.60, 0.575), paint * 0.86h);
    }
    else if (kind == RING_KERB)
    {
        float q = i.v.uv.x * 64.0;
        half red = RingBlocks(q, max(fwidth(q), 1e-4));
        half worn = saturate(0.40h + 1.25h * grain) * lerp(0.70h, 1.0h, smoothstep(0.0h, 0.4h, half(i.v.uv.y)));
        t = lerp(half3(0.62, 0.61, 0.57), half3(0.42, 0.035, 0.025), red) * worn;
        bump = 0.7h;
    }
    else if (kind == RING_CONCRETE)
    {
        float q = i.v.uv.x * (1024.0 / 3.1), w = max(fwidth(q), 1e-4);
        half slab = half(frac(sin(floor(q) * 12.9898) * 43758.5453));
        half joint = RingBetween(frac(q + 0.5) - 0.5, w, -0.006, 0.006);
        t *= (0.86h + 0.24h * slab) * (1.0h - 0.6h * joint) * (track.g * 1.2h + 0.4h);
        bump = 0.5h;
    }
    return t;
}

// What the eye sees of a place on the ground that is made of this; hard: water stands on it if the picture says so.
half4 RingLit(RingVaryings i, half4 track, half3 t, half3 relief, half bump, float2 at, bool wood, bool hard)
{
    half3 facet = normalize(i.v.normalWS), n = TownFacing(i.v.positionWS, facet, at, half3((relief.rg - 0.50196h) * bump + 0.50196h, relief.b));
    UNITY_BRANCH if (wood) // the roof of a wood: crowns are balls that the sun lights from one side, nothing shines
    {
        half3 L = half3(_MainLightPosition.xyz);
        float3 way = i.v.positionWS - _WorldSpaceCameraPos;
        half behind = -half(dot(way, L) / max(length(way), 0.01)); // 1: the sun is behind the eye, so it sees the balls' bright sides
        half ball = 0.2122h + behind * (0.3333h + behind * 0.1212h), face = dot(facet, L);
        half bright = (ball * 1.15h + (dot(n, L) - face) * 0.55h) * smoothstep(-0.16h, 0.20h, face); // on a slope that turns away, each crown stands in the shade of the next
        half3 sun = _MainLightColor.rgb * (TownSun(i.v.positionWS, i.v.uv.zw, i.v.light.a) * max(bright, 0.0h));
        return half4(TownFog(t * (sun + TownAround(i.v.light.rgb)), length(way), i.v.positionCS, TownHaze(way.xz)), 1.0h);
    }
    half rough = relief.b, level = track.r * _WaterLies.x;
    half4 mirrored = TOWN_UNKNOWN;
    UNITY_BRANCH if (level > 0.0h && hard) // as in GroundFragment
    {
        level += (rough - 0.72h) * 0.16h * saturate(level * 8.0h);
        half film = smoothstep(0.02h, 0.46h, level), pool = smoothstep(0.495h, 0.525h, level);
        t *= 1.0h - 0.34h * film - 0.20h * pool;
        rough = lerp(lerp(rough, 0.38h, film), 0.05h, pool);
        n = normalize(lerp(n, facet, max(film * 0.55h, pool * 0.97h)));
        UNITY_BRANCH if (film > 0.02h && distance(_MirrorEye.xyz, _WorldSpaceCameraPos) < 0.05) mirrored = TownMirrored(i.v.positionWS, n, rough);
    }
    return TownLight(i.v, t, n, rough, 0.0h, 0.0h, mirrored);
}

half4 RingTrack(RingVaryings i) { return SAMPLE_TEXTURE2D(_Water, sampler_Water, float2(i.v.uv.z, i.v.uv.w * _WaterLies.y)); }

half4 RingFragment(RingVaryings i) : SV_Target
{
    half4 track = RingTrack(i);
    half3 relief; half bump; float2 at;
    half3 t = RingStuff(i, track, false, relief, bump, at);
    return RingLit(i, track, t, relief, bump, at, i.kind > 3.5h && i.kind < 4.5h && i.v.uv.y > 0.5, i.kind < 0.5h || i.kind > 1.5h && i.kind < 3.5h);
}

half4 RingMirrorFragment(RingVaryings i) : SV_Target
{
    half3 relief; half bump; float2 at;
    return MirrorTone(RingStuff(i, half4(0, 0.5, 0, 0), true, relief, bump, at) * MirrorLight(i.v), i.v.positionWS);
}

// ---- what fans have painted on the road (tools/build-ring/paint.py): it lies on the triangles of the road, a centimetre above them

#define RING_PAINT float2(2048, 1024) // size of the sheet: its alpha says where paint is, softly at the edges

half4 RingPaintFragment(RingVaryings i) : SV_Target // kind: how worn the paint is, 0 to 127
{
    float2 at = i.v.positionWS.xz, texel = i.v.uv.xy * RING_PAINT, across = ddx(texel), along = ddy(texel);
    half shape = SAMPLE_TEXTURE2D_GRAD(_BaseMap, sampler_BaseMap, i.v.uv.xy, across / RING_PAINT, along / RING_PAINT).a;
    half steep = half(length(float2(ddx(shape), ddy(shape)))), size = half(sqrt(max(dot(across, across), dot(along, along))));
    // near by, edges are as sharp as the screen shows them; far away the smaller copies of the sheet know how much paint there is
    shape = lerp(saturate((shape - 0.5h) / max(steep, 0.02h) + 0.5h), shape, smoothstep(2.5h, 6.0h, size));
    float2 q = at / 8.0, dx = ddx(q), dy = ddy(q);
    half grain = SAMPLE_TEXTURE2D_ARRAY_GRAD(_Surfaces, sampler_Surfaces, q, 0, dx, dy).g; // chippings stand out of the road: paint stays on them longest
    half3 relief = SAMPLE_TEXTURE2D_ARRAY_GRAD(_Reliefs, sampler_Reliefs, q, 0, dx, dy).rgb;
    half worn = i.kind / 127.0h;
    half spots = half(0.5 + 0.28 * sin(at.x * 2.3 + 2.1 * sin(at.y * 1.7)) * sin(at.y * 2.9 + 1.9 * sin(at.x * 1.3)) + 0.22 * sin(at.x * 7.9 + 1.3 * sin(at.y * 6.1)) * sin(at.y * 8.3));
    half left = saturate(1.12h - worn * 1.05h + (grain - 0.36h) * (0.9h + 1.6h * worn) + (spots - 0.5h) * worn * 1.1h) * 0.9h;
    half gone = half(saturate((190.0 - distance(_WorldSpaceCameraPos.xz, at)) / 40.0)); // it is drawn only close by
    half3 t = i.v.tint.rgb * (0.86h + 0.35h * grain);
    return half4(RingLit(i, RingTrack(i), t, half3(relief.rg, relief.b * 0.88h), 0.65h, at, false, true).rgb, shape * left * gone);
}

// ---- trees near the camera

TEXTURE2D(_RingTrees);     // two texels for each tree (RingFile.TreeTexels)
float4 _RingList[128];     // the numbers of the trees to draw
float _RingCrown;          // the light in a crown stands in the picture once for each way a tree can stand; from one to the next

struct RingTreeAttributes
{
    float3 at : POSITION;     // of a tree 64 m high
    half4 normal : NORMAL;    // w: more than 0 for leaves
    half4 color : COLOR;
    float4 uv : TEXCOORD0;
    half4 light : TEXCOORD1;
    uint number : SV_InstanceID;
};

float3 RingThree(float v) // three small numbers in one
{
    float b = floor(v / 65536.0), g = floor((v - b * 65536.0) / 256.0);
    return float3(v - b * 65536.0 - g * 256.0, g, b);
}

Varyings RingTreeVertex(RingTreeAttributes a)
{
    int n = int(_RingList[a.number >> 2][a.number & 3] + 0.5);
    int3 place = int3((n & 255) * 2, n >> 8, 0);
    float4 p = LOAD_TEXTURE2D_LOD(_RingTrees, place.xy, 0), q = LOAD_TEXTURE2D_LOD(_RingTrees, place.xy + int2(1, 0), 0);
    float3 tint = RingThree(q.x) / 255.0, lit = RingThree(q.y) / 255.0, stands = RingThree(q.z);
    float2 turn = stands.y < 0.5 ? float2(1, 0) : stands.y < 1.5 ? float2(0, 1) : stands.y < 2.5 ? float2(-1, 0) : float2(0, -1); // cosine, sine
    float size = p.w / 64.0, up = saturate(a.at.y / 64.0);

    Attributes v;
    v.at = p.xyz + float3((turn.x * a.at.x - turn.y * a.at.z) * size * q.w, a.at.y * size, (turn.y * a.at.x + turn.x * a.at.z) * size * q.w);
    v.normal = half4(turn.x * a.normal.x - turn.y * a.normal.z, a.normal.y, turn.y * a.normal.x + turn.x * a.normal.z, up * up * min(1.0, p.w / 12.0));
    v.color = half4(a.normal.w > 0.004h ? a.color.rgb * half3(tint) : a.color.rgb, stands.x / 255.0);
    v.uv = float4(a.uv.xyz, a.uv.w + stands.y * _RingCrown);
    v.light = half4(a.light.rgb * half(lit.z), lerp(lit.x, lit.y, saturate(up * 2.0 - 0.5)));
    return LeafVertex(v);
}

// Cards of leaves are not seen from their edge: they would look like boards.
half RingSeen(float3 p)
{
    float3 n = cross(ddx(p), ddy(p)), way = _WorldSpaceCameraPos - p;
    return half(saturate(abs(dot(n, way)) / max(length(n) * length(way), 1e-9) * 5.0 - 0.6));
}

half4 RingTreeFragment(Varyings i) : SV_Target
{
    UNITY_BRANCH if (i.normalWS.y > -9.0) i.tint.a *= RingSeen(i.positionWS);
    return LeafFragment(i);
}
#endif
