"""The evening's sun and sky, as tools/build-sky worked them out. x east, y north, z up; linear colours as the game counts them."""

import json
import os

import numpy as np

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build-sky", "evening.json")
_E = json.load(open(FILE))
_h, _a = np.radians([_E["height"], _E["azimuth"]])
SUN = np.array([np.sin(_a) * np.cos(_h), np.cos(_a) * np.cos(_h), np.sin(_h)])  # the way to the sun
SUNLIGHT = np.array(_E["sunlight"])  # what a white wall that faces the sun gives off
SKY = np.array(_E["level"])  # what a place under the open sky gets from it
HAZE = np.array(_E["haze"])  # with the sun behind, and towards the sun
_TABLE = np.array(_E["sky"], np.float32)  # nine rows of 10 degrees, from the horizon up; 36 columns, from north clockwise
_GROUND = np.array([0.17, 0.165, 0.16])  # how much of the light the ground sends back, on average


def heaven(d):
    """The sky's light from the directions d (…, 3); below the horizon lies the ground far away."""
    d = np.asarray(d, np.float32)
    e = np.clip(np.degrees(np.arcsin(np.clip(d[..., 2], 0, 1))) / 10 - 0.5, 0, 7.999)
    a = (np.degrees(np.arctan2(d[..., 0], d[..., 1])) / 10 - 0.5) % 36
    i, j = e.astype(np.int32), a.astype(np.int32) % 36
    e, a = (e - i)[..., None], (a - np.floor(a))[..., None]
    k = (j + 1) % 36
    c = (_TABLE[i, j] * (1 - a) + _TABLE[i, k] * a) * (1 - e) + (_TABLE[i + 1, j] * (1 - a) + _TABLE[i + 1, k] * a) * e
    return np.where(d[..., 2:] < -0.01, c * 0.4, c)


def open_air(normal):
    """What a surface in the open gets from the sky and from the ground (not from the sun). normal: (n, 3)"""
    e, a = np.radians(np.arange(2.5, 90, 5)), np.radians(np.arange(5, 360, 10))
    d = np.stack([np.sin(a) * np.cos(e)[:, None], np.cos(a) * np.cos(e)[:, None], np.repeat(np.sin(e)[:, None], 36, 1)], -1).reshape(-1, 3)
    size = np.repeat(np.cos(e) * np.radians(5) * np.radians(10), 36)
    n = np.atleast_2d(np.asarray(normal, float))
    up = _GROUND * (0.5 * SUNLIGHT * SUN[2] + 0.8 * SKY)
    return (np.maximum(n @ d.T, 0) * size) @ heaven(d) / np.pi + up * (1 - n[:, 2:]) / 2


# light that comes to a tree or a hedge in the open from the sides (the mean of all) and from below
SIDES = open_air([(np.sin(v), np.cos(v), 0) for v in np.arange(0, 6.28, 0.35)]).mean(0)
BELOW = open_air([(0, 0, -1.0)])[0]
AIR = 0.6 * SKY + 0.4 * SIDES  # colour of the light from the sky as leaves get it (TOWN_AIR in Town.hlsl)

if __name__ == "__main__":
    print("sun", SUN.round(4), "sunlight", SUNLIGHT, "sky", SKY, "check", heaven(np.array([[0, 0, 1.0]])), open_air([(0, 0, 1.0)])[0].round(3))
    print("sides", SIDES.round(4), "below", BELOW.round(4), "air", AIR.round(4))
