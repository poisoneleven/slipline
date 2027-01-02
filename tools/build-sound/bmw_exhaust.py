"""
The pops and bangs of both BMWs. The E46's standard exhaust has none, and there are none in the recording, so they are made of the
same real explosions and exhaust cracks as the Audi's (see exhaust.py), but smaller and sharper, inside shorter pipes, and they
come out through the colour of the straight six: the overtones its own exhaust lifts and swallows, measured in its recording.

The M4 burns more: its bangs are bigger, its pipes longer, and they have the colour of its own loops (see m4.py). When its
double-clutch gearbox changes up, nearly every second cylinder goes off on its way out, which is one short, hoarse blare.
"""
import numpy as np
from scipy.signal import resample_poly

from engine import SHIELD
from exhaust import CRACKLES, CRACKS, from_front, pipe, sharpest
from filters import RATE, drive, fade_out, full, high_pass, tone

# spectrum of the M3 at 6700 rpm under load against an even slope of 3.2 dB per octave: lean below 180 Hz, rasping at 700 and 2000 Hz
SIX = [(60, -10), (125, -6), (180, -2), (250, 0), (355, 1.4), (500, 1), (710, 3.4), (1000, 1.5), (1400, 3.2), (2000, 6.8), (2800, 2), (4000, 1), (5600, 2), (9000, 0), (15000, -4)]
THUMP = [(f, 0.35 * g if f < 250 else 0.8 * g) for f, g in SIX]  # the big ones keep some of their weight
CRISP = [(60, 0), (400, 0), (1000, 4), (2400, 7), (5000, 8), (9000, 4), (15000, 0)]
# bangs and pops are clips of "Fireworks - explode and fizz" by soundmary: letter, second, length, pipe (m), how much faster (a smaller bang)
E46 = dict(
    colour=SIX, thump=THUMP, firing=60 / 6200 / 3,  # s between two cylinders where it is shifted up
    bangs=[("E", 4.041, 0.50, 0.62, 1.25), ("B", 1.286, 0.46, 0.55, 1.12), ("D", 3.697, 0.50, 0.70, 1.30), ("E", 0.543, 0.46, 0.48, 1.15),
           ("B", 0.333, 0.50, 0.66, 1.32), ("E", 1.271, 0.50, 0.58, 1.18), ("D", 1.991, 0.52, 0.74, 1.28), ("B", 2.521, 0.46, 0.52, 1.10)],
    pops=[("D", 0.628, 0.34, 0.40, 1.35), ("B", 4.151, 0.34, 0.46, 1.42), ("A", 4.650, 0.29, 0.36, 1.30), ("D", 0.211, 0.30, 0.50, 1.45),
          ("E", 0.960, 0.30, 0.43, 1.50), ("C", 3.360, 0.34, 0.38, 1.40), ("D", 4.663, 0.30, 0.48, 1.48), ("E", 3.744, 0.29, 0.41, 1.38)],
    tails=((0.18, 0.44), (0.05, 0.17)), floor=(60, 120), crackle=(1.2, 0.05),
    # an upshift: how loud each crack is, how many cylinders apart they are and how often it is the larger number; length (s)
    blare=(0.75, 1.0, 0.9, 0.95, 0.7, 0.6, 0.42, 0.3, 0.2), apart=(2, 3, 0.45), length=0.17, seed=46,
)
M4_COLOUR = [(60, -8), (125, -4), (180, -1), (250, 0), (355, 2), (500, 3), (710, 2), (1000, 0.5), (1400, 2.5), (2000, 5.5), (2800, 2.5), (4000, 0), (5600, -3), (8000, -8), (15000, -18)]
M4 = dict(
    colour=M4_COLOUR, thump=[(f, 0.2 * g if f < 250 else 0.8 * g) for f, g in M4_COLOUR], firing=60 / 7100 / 3,
    bangs=[("E", 4.041, 0.55, 0.92, 1.06), ("D", 3.697, 0.55, 1.08, 1.10), ("B", 0.333, 0.55, 0.84, 1.14), ("E", 0.543, 0.46, 0.98, 1.02),
           ("D", 1.991, 0.60, 1.16, 1.08), ("B", 1.286, 0.46, 0.88, 1.00), ("E", 1.271, 0.50, 1.02, 1.05), ("C", 3.360, 0.44, 0.80, 1.12)],
    pops=[("B", 2.521, 0.40, 0.62, 1.22), ("D", 0.628, 0.40, 0.70, 1.18), ("B", 4.151, 0.40, 0.55, 1.28), ("E", 0.960, 0.30, 0.66, 1.25),
          ("D", 4.663, 0.30, 0.74, 1.20), ("A", 4.650, 0.29, 0.58, 1.16), ("E", 3.744, 0.29, 0.68, 1.30), ("D", 0.211, 0.30, 0.60, 1.24)],
    tails=((0.24, 0.52), (0.07, 0.22)), floor=(50, 100), crackle=(1.04, 0.04),
    blare=(0.7, 0.85, 1.0, 0.95, 1.0, 0.9, 0.95, 0.85, 0.9, 0.75, 0.8, 0.65, 0.55, 0.45, 0.35, 0.25, 0.18), apart=(2, 1, 0.3), length=0.2, seed=82,
)


def faster(y, times):
    up = int(round(100 / times))
    return resample_poly(y, up, 100)


def build(rs4, clip, car=E46):
    """rs4: the Audi's recording, for its cracks; clip(letter): one of the explosion clips. Returns {name: samples}."""
    out = {}
    cracks = [full(fade_out(tone(high_pass(faster(sharpest(rs4, t, 0.03, 10), 1.22), 900, 3), SHIELD), 0.007, 0.022)) for t in CRACKS]

    def explosion(name, k, letter, second, length, metres, times, mix, loss, bright, floor, crack, amount, tail):
        y = from_front(faster(clip(letter)[int((second - 0.0012) * RATE):][:int(length * RATE)], times))
        y = mix[0] * y + mix[1] * pipe(y, metres, loss, bright)
        y = full(tone(tone(high_pass(y, floor), CRISP), car["thump"] if name == "bang" else car["colour"]))
        c = cracks[(k + (2 if name == "pop" else 0)) % len(cracks)]
        y[:len(c)] += crack * c
        if name == "bang":  # the flame front reaches the second pipe a moment later
            late = int((0.0055 + 0.0013 * (k * 5 % 8)) * RATE)
            c = cracks[(k + 3) % len(cracks)]
            y[late:late + len(c)] += 0.55 * crack * c
        y = drive(full(y), amount)
        end = min(tail[1], len(y) / RATE)
        out[f"{name} {k}"] = full(fade_out(y, min(tail[0], 0.5 * end), end), 0.98)

    for k, b in enumerate(car["bangs"]):
        explosion("bang", k, *b, (0.6, 0.62), 0.74, 2100, car["floor"][0], 0.62, 3.4, car["tails"][0])
    for k, b in enumerate(car["pops"]):
        explosion("pop", k, *b, (0.6, 0.55), 0.62, 3000, car["floor"][1], 0.6, 2.4, car["tails"][1])
    snaps = []
    for k, (second, length) in enumerate(CRACKLES):  # real crackles of an exhaust, more or less higher
        y = tone(tone(high_pass(faster(sharpest(rs4, second, length, 18), car["crackle"][0] + car["crackle"][1] * (k * 3 % 5)), 170), SHIELD), car["colour"])
        n = len(y) / RATE
        y = fade_out(drive(full(y), 1.8), 0.35 * n, n)
        out[f"pop r{k}"] = full(y, 0.95)
        snaps.append(full(y))
    # an upshift under full load: what is left in the pipes goes off with many of the next cylinders
    dice, (near, far, often) = np.random.default_rng(car["seed"]), car["apart"]
    for k in range(3):
        y, at = np.zeros(int(car["length"] * RATE)), 0.0
        for i, loud in enumerate(car["blare"]):
            s = snaps[int(dice.integers(len(snaps)))] * loud * dice.uniform(0.8, 1.1)
            a = int(at * RATE)
            n = min(len(s), len(y) - a)
            y[a:a + n] += s[:n]
            at += car["firing"] * (far if dice.random() < often else near) * dice.uniform(0.93, 1.07)
        out[f"shift {k}"] = full(fade_out(drive(full(y), 1.6), car["length"] - 0.08, car["length"] - 0.01), 0.85)
    return out
