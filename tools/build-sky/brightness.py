"""The light of the calculated sky in a few numbers, for the game and for the workshops that work out its light beforehand.

    brightness.py <folder with sky.npz, sky.json, sky-air.png> <evening.json> <Evening.Generated.cs>

Units as in the game: 1 is what a white wall would have to give off to look white. The sun is made a little weaker than it is and
the sky a little stronger, as film and eyes do: shade would be black otherwise.
"""

import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

SUN_SHARE, SKY_SHARE = 0.64, 1.30
FARTHEST = 1.6  # the sky around the sun counts as no brighter than about this: the rest belongs to the sun
POWER = 6  # how fast the haze gets brighter towards the sun: Shaders/Haze.hlsl
HOUSES, ROAD = np.array([0.26, 0.23, 0.19]), np.array([0.17, 0.165, 0.16])  # how much of the light these send back, on average


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def table(folder):
    """The sky's light by direction: nine rows of 10 degrees, from the horizon up; 36 columns, from north clockwise."""
    Z = np.load(folder + "/sky.npz")
    C, A = Z["clouds"], Z["clear"]
    h, w = C.shape[:2]
    up = Z["up"]
    e = np.interp((np.arange(h) + 0.5) / h * (len(up) - 1), np.arange(len(up)), up)
    az = (np.arange(w) + 0.5) / w * 360
    Y, X = np.meshgrid((np.arange(h) + 0.5) / h * (A.shape[0] - 1), (np.arange(w) + 0.5) / w * A.shape[1], indexing="ij")
    clear = np.stack([map_coordinates(A[..., i], [Y, X], order=1, mode="grid-wrap") for i in range(3)], -1)
    light = (clear * (1 - C[..., 3:]) + C[..., :3]) * float(Z["expose"]) * SKY_SHARE
    light = light / (1 + (light.max(-1, keepdims=True) / FARTHEST) ** 2) ** 0.4
    area = np.cos(e) * np.gradient(e)
    row, col = np.clip((np.degrees(e) / 10).astype(int), 0, 8), (az / 10).astype(int) % 36
    out = np.zeros((9, 36, 3))
    for r in range(9):
        q = row == r
        over = np.einsum("y,yxc->xc", area[q], light[q]) / area[q].sum()
        for c in range(36):
            out[r, c] = over[col == c].mean(0)
    return out, Z["sun"] * float(Z["expose"]) * SUN_SHARE, Z["S"]


def main(folder, numbers, code):
    P = json.load(open(folder + "/sky.json"))
    sky, sun, way = table(folder)
    e, a = np.radians(np.arange(9) * 10 + 5), np.radians(np.arange(36) * 10 + 5)
    # x east, y up, z north, as in the game
    D = np.stack([np.sin(a)[None] * np.cos(e)[:, None], np.repeat(np.sin(e)[:, None], 36, 1), np.cos(a)[None] * np.cos(e)[:, None]], -1)
    solid = np.repeat((np.diff(np.sin(np.radians(np.arange(10) * 10))) * np.radians(10))[:, None], 36, 1)
    level = (sky * (D[..., 1] * solid)[..., None]).sum((0, 1)) / np.pi  # what level ground gets under the open sky
    print("sunlight", sun.round(3), "level ground: sky", level.round(3), "sun", (sun * way[2]).round(3))

    # the car stands between houses: they hide much of the lowest sky, and what they and the road send back comes from below
    free = np.clip((np.degrees(e) - 4) / 22, 0.15, 1)[:, None, None]
    front = HOUSES * (0.35 * sun * 0.6 + 0.6 * level)
    road = ROAD * (0.5 * sun * way[2] + 0.8 * level)
    n = np.random.default_rng(1).normal(size=(400, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    cosine = np.maximum(np.einsum("ij,rcj->irc", n, D), 0) * solid[None]
    got = np.einsum("irc,rcq->iq", cosine, sky * free + front * (1 - free)) / np.pi + road * ((1 - n[:, 1]) / 2)[:, None]
    basis = lambda x, y, z: np.stack([np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], -1)
    around = np.linalg.lstsq(basis(*n.T), got, rcond=None)[0]
    for name, d in (("above", (0, 1, 0)), ("west", (-1, 0, 0)), ("east", (1, 0, 0)), ("below", (0, -1, 0))):
        print("car, light from %s:" % name, (basis(*np.array(d, float)) @ around).round(3))

    # the haze has the colour of the sky low above the horizon in the same direction
    air = lin(np.asarray(Image.open(folder + "/sky-air.png"), float)[::-1] / 255)
    low = air[:6].mean(0)
    g = ((1 + np.cos((np.arange(len(low)) + 0.5) / len(low) * np.pi)) / 2) ** POWER
    M = np.stack([1 - g, g], 1)
    haze = np.linalg.lstsq(M, low, rcond=None)[0]
    top = air[-6:].mean((0, 1))
    print("haze away", haze[0].round(3), "towards", haze[1].round(3), "off by at most %.3f" % np.abs(M @ haze - low).max(), "straight above", top.round(3))

    r = lambda v, q=4: np.round(np.asarray(v, float), q).tolist()
    keep = dict(height=P["height"], azimuth=P["azimuth"], sunlight=r(sun), level=r(level), sky=r(sky, 3), haze=r(haze), zenith=r(top), around=r(around.T))
    json.dump(keep, open(numbers, "w"), separators=(",", ":"))
    f = lambda v: ", ".join("%.4ff" % x for x in np.ravel(v))
    open(code, "w").write("""namespace Slipline.Core
{
    // Written by tools/build-sky/brightness.py from the calculated evening sky. Linear colours; x points east, y up, z north.
    public static class Evening
    {
        /// <summary>How high the sun stands, and in which direction (degrees; from north, clockwise).</summary>
        public const float Height = %.1ff, Azimuth = %.1ff;
        /// <summary>What a white wall that faces the sun gives off.</summary>
        public static readonly float[] Sunlight = { %s };
        /// <summary>What level ground under the open sky gets from it.</summary>
        public static readonly float[] Sky = { %s };
        /// <summary>The sky straight above.</summary>
        public static readonly float[] Zenith = { %s };
        /// <summary>The haze: its colour with the sun behind, and towards the sun (what is in between: Shaders/Haze.hlsl).</summary>
        public static readonly float[] HazeAway = { %s }, HazeTowards = { %s };
        /// <summary>Light on a car between houses from all around, as Unity's SphericalHarmonicsL2 holds it: red, green, blue.</summary>
        public static readonly float[] Around =
        {
            %s,
            %s,
            %s
        };
    }
}
""" % (P["height"], P["azimuth"], f(sun), f(level), f(top), f(haze[0]), f(haze[1]), f(around[:, 0]), f(around[:, 1]), f(around[:, 2])))


if __name__ == "__main__":
    main(*sys.argv[1:4])
