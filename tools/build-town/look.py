"""Draws what the driving camera sees with the baked light, to judge it without building the game.

    look.py work/town.bytes work/tex work/light.npz out.png 1200 [2500 ...]     metres of the lap
"""
import glob
import sys

import numpy as np
from PIL import Image, ImageDraw

import rays
from evening import HAZE, SKY, SUN, SUNLIGHT, heaven
from export import STEP
from light import RANGE, _linear
from mesh import MATERIALS
from rays import LEAF
from read import Town, uv_steps



def haze(d):
    """The haze in the directions d (Haze.hlsl)."""
    x = (d[:, :2] @ (SUN[:2] / np.hypot(*SUN[:2])) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6) * 0.5 + 0.5)[:, None]
    return HAZE[0] + (HAZE[1] - HAZE[0]) * x**6


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def picture(t, uv, wrap):
    """Bilinear lookup; uv up."""
    h, w = t.shape[:2]
    x, y = uv[..., 0] * w - 0.5, (1 - uv[..., 1]) * h - 0.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    f, g = (x - i)[..., None], (y - j)[..., None]
    at = (lambda a, b: t[b % h, a % w]) if wrap else (lambda a, b: t[np.clip(b, 0, h - 1), np.clip(a, 0, w - 1)])
    return (at(i, j) * (1 - f) + at(i + 1, j) * f) * (1 - g) + (at(i, j + 1) * (1 - f) + at(i + 1, j + 1) * f) * g


class Look:
    def __init__(self, source, textures, light):
        self.town = T = Town(source)
        self.tex = {m: np.asarray(Image.open("%s/%s.png" % (textures, "atlas" if m == "barrier" else m)).convert("RGBA"), np.float32) / 255 for m in MATERIALS if m != "front"}
        self.pages = [np.asarray(Image.open(f).convert("RGB"), np.float32) / 255 for f in sorted(glob.glob(textures + "/front*.png"), key=lambda f: int(f.split("front")[-1][:-4]))]
        self.light = L = {k: v for k, v in np.load(light).items()}
        self.map = L["picture"][::-1, :, None].astype(np.float32) / 255
        self.R, self.ids, self.owner = rays.of_town(T, np.arange(len(T.trees)), self.tex["leaf"][..., 3] > 0.5)
        self.row = np.full(len(T.solid.tri), -1)
        self.row[L["tri"]] = np.arange(len(L["tri"]))
        self.leaves = np.flatnonzero(T.solid.material == LEAF)
        c = T.solid.pos[T.solid.tri[self.ids]].astype(float)
        self.face = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])

    def draw(self, s, size=(440, 956), over=2, height=3.84, back=8.34, pitch=20.15, fov=63.2, side=0.0):
        T, (w, h) = self.town, (size[0] * over, size[1] * over)
        i = int(s) % T.length
        a = T.lap["heading"][i]
        f, r = np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a), -np.cos(a), 0])
        p = np.radians(pitch)
        eye = np.array([T.lap["x"][i], T.lap["y"][i], T.lap["z"][i] + height]) - f * back + r * side
        look, up = f * np.cos(p) - np.array([0, 0, np.sin(p)]), f * np.sin(p) + np.array([0, 0, np.cos(p)])
        k = np.tan(np.radians(fov / 2))
        x, y = np.meshgrid(((np.arange(w) + 0.5) / w * 2 - 1) * k * w / h, (1 - (np.arange(h) + 0.5) / h * 2) * k)
        d = look + x[..., None] * r + y[..., None] * up
        d = (d / np.linalg.norm(d, axis=2, keepdims=True)).reshape(-1, 3).astype(np.float32)
        out = np.concatenate(rays.share(lambda a, b: self.shade(eye, d[a:b]), len(d), 50000))
        im = srgb(out).reshape(h, w, 3).reshape(size[1], over, size[0], over, 3).mean((1, 3))
        return Image.fromarray((im * 255).astype(np.uint8))

    def shade(self, eye, d):
        """What is seen from the places eye (one, or one for each) in the directions d."""
        out, met, _ = self.seen(eye, d)
        out[~met] = heaven(d[~met])
        return out

    def seen(self, eye, d):
        """The same without the sky: colour, whether anything is there, and how far away (m)."""
        T, S, L = self.town, self.town.solid, self.light
        eye = np.broadcast_to(np.asarray(eye, np.float32), d.shape)
        what, far = self.R.first(eye, d, 900.0)
        for _ in range(6):  # like the game it shows surfaces from their front only, and none that a driver never gets to see: these have no light
            q = np.flatnonzero((what >= 0) & (what < len(self.ids)))
            q = q[((self.face[what[q]] * d[q]).sum(1) > 0) | (self.row[self.ids[what[q]]] < 0)]
            if not len(q):
                break
            w, f = self.R.first(eye[q] + d[q] * (far[q] + 0.002)[:, None], d[q], 900.0)
            what[q], far[q] = w, far[q] + 0.002 + f
        out, mist = np.zeros((len(d), 3)), haze(d)
        P = eye + d * far[:, None]
        for leaf in (False, True):
            q = np.flatnonzero((what <= -2) if leaf else (what >= 0) & (what < len(self.ids)))
            n = -2 - what[q] if leaf else what[q]
            if leaf:
                own = n < len(self.leaves)
                self.tree(out, q[~own], n[~own], P, d, far)
                q, n = q[own], n[own]
            t = self.leaves[n] if leaf else self.ids[n]
            row = self.row[t]
            c = S.pos[S.tri[t]] * STEP
            v0, v1, v2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0], P[q] - c[:, 0]
            a, b, e = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
            g, h = (v2 * v0).sum(1), (v2 * v1).sum(1)
            m = np.maximum(a * e - b * b, 1e-12)
            y, z = (e * g - b * h) / m, (a * h - b * g) / m
            bary = np.stack([1 - y - z, y, z], 1)[..., None]
            at = lambda v: (v * bary).sum(1)
            normal = at(S.normal[S.tri[t]] / 127.0)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            share = picture(self.map, at(L["place"][row]) * [1, 1], False)[:, 0]
            around = at(L["around"][row]) ** 2 * RANGE
            tint = _linear(at(S.colour[S.tri[t]][..., :3] / 255))
            shade = at(S.colour[S.tri[t]][..., 3:] / 255)
            albedo = np.zeros((len(q), 3))
            for m_, name in enumerate(MATERIALS):
                k = S.material[t] == m_
                if not k.any():
                    continue
                uv = at(S.uv[S.tri[t]] / uv_steps(name))[k]
                if name == "front":  # the photographs; the page number is where the colour would be
                    page = S.colour[S.tri[t[k]][:, 0], 0]
                    x = np.zeros((len(uv), 3))
                    for n in np.unique(page):
                        x[page == n] = _linear(picture(self.pages[n], uv[page == n], False))
                    albedo[k] = x
                    continue
                x = picture(self.tex[name], uv, name not in ("atlas", "leaf", "barrier"))
                wall = np.clip((x[:, 3:] - 0.55) / 0.4, 0, 1) if name in ("atlas", "barrier") else 1
                albedo[k] = _linear(x[:, :3]) * (1 - wall + wall * tint[k])
            face = normal @ SUN
            back = 0.25 * np.clip(-face, 0, 1) if leaf else 0
            c = albedo * (SUNLIGHT * (share * (np.clip(face, 0, 1) + back))[:, None] + around * (shade if leaf else 1))
            c[row < 0] = (1, 0, 1)
            fog = np.clip((620 - far[q]) / (620 - 150), 0, 1)[:, None]
            out[q] = mist[q] * (1 - fog) + c * fog
        q = np.flatnonzero(what >= len(self.ids))
        out[q] = 0.05
        return out.astype(np.float32), what != -1, far

    def tree(self, out, q, n, P, d, far):
        """Trees roughly: they get their light in the game's own way."""
        T = self.town
        who = self.owner[n]
        t = T.trees[who]
        c = np.stack([t["x"], t["y"], t["z"] + t["height"] * 0.6], 1)
        N = P[q] - c
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        lit = self.R.free(P[q] + N * 0.02 - d[q] * 0.03, np.broadcast_to(SUN, N.shape), 80.0)
        c = _linear(np.stack([t["r"], t["g"], t["b"]], 1) / 255) * 0.42 * (SUNLIGHT * (lit * np.clip(N @ SUN, 0, 1))[:, None] + SKY * 0.7)
        fog = np.clip((620 - far[q]) / (620 - 150), 0, 1)[:, None]
        out[q] = haze(d[q]) * (1 - fog) + c * fog


if __name__ == "__main__":
    look = Look(*sys.argv[1:4])
    views = [look.draw(float(s)) for s in sys.argv[5:]]
    sheet = Image.new("RGB", (sum(v.width + 6 for v in views), views[0].height))
    for i, v in enumerate(views):
        sheet.paste(v, (i * (v.width + 6), 0))
        ImageDraw.Draw(sheet).text((i * (v.width + 6) + 6, 4), sys.argv[5 + i] + " m", fill="black")
    sheet.save(sys.argv[4])
