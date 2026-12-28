// How the picture holds what is brighter than white: lamps, flames, the sun in paint, panes and puddles.
//
// On the screen it is all just white. But it glows (Picture.hlsl), so the picture has to say how bright it really is, and it does
// so with values just above 1: 1.1 stands for one and two thirds, 1.2 for three times as bright as white, 1.4 for the sun itself.
// So the edges of bright things stay as smooth as all others: the average of a few very bright and a few dark samples would be
// white, and the edge jagged.
#ifndef SLIPLINE_SHINE_INCLUDED
#define SLIPLINE_SHINE_INCLUDED

half3 Shine(half3 c) // everything that can be brighter than white ends with this
{
    half3 over = max(c - 1.0h, 0.0h);
    return min(c, 1.0h) + 0.4h * over / (over + 2.0h);
}

half3 Bright(half3 c) // and back: how bright it really is, up to seven times as bright as white
{
    half3 y = clamp((c - 1.0h) * 2.5h, 0.0h, 0.75h);
    return saturate(c) + 2.0h * y / (1.0h - y);
}

half3 Shining(half3 c) // the part of its light that is too much for white, in its own colour
{
    c = Bright(c);
    return c * (1.0h - 1.0h / max(1.0h, max(c.r, max(c.g, c.b))));
}

#endif
