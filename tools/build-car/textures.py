# small textures: number plate and tyre; each car paints its own tail lamp (car.py)
import os, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from geo import *

F = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../unity/Assets/Slipline/Resources/Slipline/Fonts/Montserrat-Bold.ttf",
)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def st(d, w=0.5):
    return np.clip(0.5 - d / w, 0, 1)  # 1 inside


def plate(text="SLIPLINE", size=(1024, 256)):
    W, H = 1024, 216
    k = 2
    im = Image.new("RGB", (W * k, H * k), (243, 243, 238))
    d = ImageDraw.Draw(im)
    u = W * k / 520
    d.rounded_rectangle([u * 2, u * 2, W * k - u * 2, H * k - u * 2], u * 6, outline=(24, 24, 26), width=int(u * 2.6))
    d.rounded_rectangle([u * 4.5, u * 4.5, u * 43, H * k - u * 4.5], u * 3, fill=(28, 66, 160))
    f = ImageFont.truetype(F, int(u * 88))
    a, b, c, e = d.textbbox((0, 0), text, font=f)
    t = Image.new("L", (c - a + 20, e - b + 20), 0)
    ImageDraw.Draw(t).text((10 - a, 10 - b), text, font=f, fill=255)
    tw = int(u * 400)
    th = int(u * 76)
    t = t.resize((tw, th), Image.LANCZOS)
    x = int(u * (43 + (520 - 43) / 2) - tw / 2)
    im.paste((18, 18, 20), (x, int(H * k / 2 - th / 2)), t)
    return im.resize(size, Image.LANCZOS)


def tyre(sec, size, wall=0.093, R=0.317, tread=0.064, W=1024, H=512):
    "u around the wheel, v across the section, which is sec metres long; wall: its side wall, R: radius, tread: half its width"
    y = (np.arange(H) + 0.5) / H * sec
    x = (np.arange(W) + 0.5) / W * 2 * np.pi * R
    X, Y = np.meshgrid(x, y)
    base = np.full((H, W), 0.0165)
    e = np.minimum(Y, sec - Y)  # e = distance from the bead
    tr = e > wall + 0.010
    c = Y - sec / 2
    # tread: slanted cuts in the shoulder and middle blocks, fine sipes
    per = 2 * np.pi * R / 64
    cut = lambda q, w: np.clip(1 - np.abs(((q / per + 0.5) % 1) - 0.5) * per / w, 0, 1)
    sh = np.abs(c) > tread - 0.024
    k = np.where(sh, cut(X + np.abs(c) * 0.35, 0.0030), cut(X + c * 0.9, 0.0018) * (np.abs(c) > 0.012))
    base = np.where(tr, 0.021 * (1 - 0.80 * np.clip(k * 1.6, 0, 1)), base)
    g = np.exp(-(((np.abs(c) - tread) / 0.0030) ** 4))
    base = np.where(tr, base * (1 - 0.85 * g), base)
    # side wall: fine rings and lettering
    base = np.where(
        ~tr,
        base
        * (
            1
            + 0.22 * np.cos(2 * np.pi * e / 0.0085) * np.exp(-(((e - 0.028) / 0.014) ** 2))
            + 0.35 * np.exp(-(((e - 0.088) / 0.0022) ** 2))
        ),
        base,
    )
    im = Image.new("L", (W * 2, H * 2), 0)
    d = ImageDraw.Draw(im)
    m = 2 * W / (2 * np.pi * R)
    my = 2 * H / sec
    f = ImageFont.truetype(F, int(0.0215 * my * 1.25))
    for side in (0, 1):
        for q, txt in enumerate(("SLIPLINE", size, "SLIPLINE", size)):
            a, b, c2, e2 = d.textbbox((0, 0), txt, font=f)
            t = Image.new("L", (c2 - a + 4, e2 - b + 4), 0)
            ImageDraw.Draw(t).text((2 - a, 2 - b), txt, font=f, fill=255)
            hh = int((0.0200 if q % 2 == 0 else 0.0130) * my)
            ww = int(t.width * hh / t.height * m / my * 0.92)
            t = t.resize((ww, hh), Image.LANCZOS)
            t = t if side else t.transpose(Image.ROTATE_180)
            yc = (0.060 if side == 0 else sec - 0.060) * my
            im.paste(255, (int((q + 0.5) * W * 2 / 4 - ww / 2), int(yc - hh / 2)), t)
    L = np.asarray(im.resize((W, H), Image.LANCZOS)) / 255.0
    base = base + 0.040 * L
    return img(srgb(np.repeat(base[..., None], 3, 2)))
