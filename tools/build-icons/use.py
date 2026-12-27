"""Put one of the finished icons into the game, in every place and size: python use.py icon-5-s-dark

Phones keep an icon under its address, so the web page's addresses end in the picture's fingerprint."""

import hashlib
import os
import re
import sys

from PIL import Image

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "")
options, page = root + "branding/icon-options/", root + "unity/Assets/WebGLTemplates/Slipline/"
name = sys.argv[1]
icon = Image.open(options + name + ".png").convert("RGB")
android = options + name + "-android.png"  # with more room around the sign, because Android cuts icons into circles
android = Image.open(android).convert("RGB") if os.path.exists(android) else icon
tab = icon.crop((90, 90, 934, 934))  # closer, so that the sign stays readable in a browser tab


def put(picture, size, *files):
    for f in files:
        picture.resize((size, size), Image.LANCZOS).save(f, optimize=True)


put(
    icon,
    1024,
    root + "branding/slipline-icon-1024.png",
    root + "unity/Assets/Slipline/Branding/AppIcon.png",
    root + "ios/App/App/Assets.xcassets/AppIcon.appiconset/AppIcon-512@2x.png",
)
put(icon, 512, page + "TemplateData/icon.png", root + "public/icon-512.png")
put(android, 512, page + "TemplateData/icon-android.png")
put(icon, 180, page + "TemplateData/apple-touch-icon.png", root + "public/apple-touch-icon.png")
put(tab, 32, page + "TemplateData/favicon.png", root + "public/favicon-32.png")


def address(m):
    with open(page + m[1], "rb") as f:
        return '%s?v=%s"' % (m[1], hashlib.md5(f.read()).hexdigest()[:8])


for f in ("index.html", "manifest.webmanifest"):
    with open(page + f, encoding="utf-8", newline="") as h:
        s = h.read()
    s, n = re.subn(r'(TemplateData/[\w-]+\.png)(?:\?v=\w+)?"', address, s)
    with open(page + f, "w", encoding="utf-8", newline="") as h:
        h.write(s)
    print(f, n, "addresses")
