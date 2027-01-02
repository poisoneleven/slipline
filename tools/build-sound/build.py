"""
Builds a car's sound bank from the recordings in work/ (see README.md):

    python build.py audi|opel|bmw|m4 [--fetch] [--out file]

--fetch downloads the recordings first. The result goes straight into the game.
"""
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import soundfile
from scipy.signal import resample_poly

import bank
import bmw
import bmw_exhaust
import engine
import exhaust
import m4
import opel
import turbo
from filters import RATE

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
OUT = os.path.join(HERE, "../../unity/Assets/Slipline/Resources/Slipline/Sound")
LOOP_RATE = 32000  # the engine has nothing to say above 16 kHz

COMMONS = "https://upload.wikimedia.org/wikipedia/commons/transcoded/"
RS4 = "Audi_RS4_with_Milltek_exhaust_-_engine_and_exhaust_sound_%28YouTube_ujv2iRp8MYw%29.opus"
VALVE = "Peugeot_406_Turbo_%28turbocharged%2C_HKS_blow-off_valve%29_-_engine_and_exhaust_sound_%28YouTube_kx0Tvu4_K04%29.opus"
AUDI = {
    "rs4.mp3": f"{COMMONS}0/0b/{RS4}/{RS4}.mp3",
    "p406.mp3": f"{COMMONS}e/e3/{VALVE}/{VALVE}.mp3",
    **{f"explode-{c}.wav": f"https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/2-117615-{c}-48.wav" for c in "ABCDE"},
}
GITHUB = "https://raw.githubusercontent.com/"
OPEL = {
    "astra-fast.wav": f"{GITHUB}raimieltan/pang-daily-desktop/HEAD/assets/audio/raw/engine-loop/engine-loop-1.wav",
    "astra-middle.ogg": f"{GITHUB}eiwe/ascii-racer/HEAD/assets/audio/sfx/engine_mid.ogg",
    "astra-idle.ogg": f"{GITHUB}eiwe/ascii-racer/HEAD/assets/audio/sfx/engine_idle.ogg",
}
BMW = {  # the original file, as a small game of a game jam uses it, and what its pops and bangs are made of
    "m3.wav": "https://media.githubusercontent.com/media/boateye/GMTKJam2021-JoinedTogether/HEAD/"
              "GameShell2D/Assets/Audio/415275__ikbenraar__bmwm3-02.wav",
    **{name: url for name, url in AUDI.items() if name != "p406.mp3"},
}


def fetch(sources):
    os.makedirs(WORK, exist_ok=True)
    for name, url in sources.items():
        path = os.path.join(WORK, name)
        if not os.path.exists(path):
            print("fetching", name)
            ask = urllib.request.Request(url, headers={"User-Agent": "sound-research/1.0"})
            with urllib.request.urlopen(ask, timeout=120) as answer, open(path, "wb") as f:
                f.write(answer.read())
            time.sleep(5)


def load(name):
    """A recording as mono at 44100 Hz."""
    x, rate = soundfile.read(os.path.join(WORK, name), dtype="float64", always_2d=True)
    x = x.mean(1)
    if rate != RATE:
        g = np.gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g)
    return x


def as_loop(y, rate):
    """Another sample rate without a seam."""
    g = np.gcd(rate, RATE)
    three = resample_poly(np.concatenate([y, y, y]), rate // g, RATE // g)
    n = int(round(len(y) * rate / RATE))
    return three[n:2 * n]


def engine_loop(name, cycles, y):
    y = np.clip(as_loop(y, LOOP_RATE), -1, 1)
    return dict(name=name, rate=LOOP_RATE, samples=y, rpm=LOOP_RATE * 120 * cycles / len(y), cycles=cycles)


def audi():
    rs4 = load("rs4.mp3")
    clips = [engine_loop(name, cycles, y * 0.16) for name, _, cycles, y in engine.build(rs4)]
    for name, y in exhaust.build(rs4, lambda c: load(f"explode-{c}.wav")).items():
        clips.append(dict(name=name, rate=RATE, samples=y))
    for name, y in turbo.build(load("p406.mp3")).items():
        loops = name == "spool"
        clips.append(dict(name=name, rate=LOOP_RATE if loops else RATE, samples=np.clip(as_loop(y, LOOP_RATE) if loops else y, -1, 1)))
    return clips


def the_opel():
    loops = opel.build(load("astra-fast.wav"), load("astra-middle.ogg"), load("astra-idle.ogg"))
    return [engine_loop(name, cycles, y) for name, _, cycles, y in loops]


def the_bmw():
    clips = [engine_loop(name, cycles, y) for name, _, cycles, y in bmw.build(load("m3.wav"))]
    shots = bmw_exhaust.build(load("rs4.mp3"), lambda c: load(f"explode-{c}.wav"))
    return clips + [dict(name=name, rate=RATE, samples=y) for name, y in shots.items()]


def the_m4():
    clips = [engine_loop(name, cycles, y) for name, _, cycles, y in m4.build(load("m3.wav"))]
    shots = bmw_exhaust.build(load("rs4.mp3"), lambda c: load(f"explode-{c}.wav"), bmw_exhaust.M4)
    for name, y in {**shots, **turbo.soft(load("p406.mp3"))}.items():
        loops = name == "spool"
        clips.append(dict(name=name, rate=LOOP_RATE if loops else RATE, samples=np.clip(as_loop(y, LOOP_RATE) if loops else y, -1, 1)))
    return clips


CARS = {"audi": ("biturbo-v6", AUDI, audi), "opel": ("opel-16v", OPEL, the_opel), "bmw": ("bmw-i6", BMW, the_bmw),
        "m4": ("biturbo-i6", {**BMW, "p406.mp3": AUDI["p406.mp3"]}, the_m4)}


def main():
    name, sources, build = CARS[sys.argv[1]]
    if "--fetch" in sys.argv:
        fetch(sources)
    clips = build()
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(OUT, name + ".bytes")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    size = bank.write(out, clips)
    print(f"{len(clips)} clips, {sum(len(c['samples']) / c['rate'] for c in clips):.1f} s, {size // 1024} KB")


if __name__ == "__main__":
    main()
