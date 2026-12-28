"""
The BMW's pops and bangs. A standard exhaust has none, and there are none in its recording, so they are made of the same real
explosions and exhaust cracks as the Audi's (see exhaust.py), but smaller and sharper, inside shorter pipes, and they come out
through the colour of the straight six: the overtones its own exhaust lifts and swallows, measured in its recording.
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
# clips of "Fireworks - explode and fizz" by soundmary: letter, second, length, pipe (m), how much faster (a smaller bang)
BANGS = [("E", 4.041, 0.50, 0.62, 1.25), ("B", 1.286, 0.46, 0.55, 1.12), ("D", 3.697, 0.50, 0.70, 1.30), ("E", 0.543, 0.46, 0.48, 1.15),
         ("B", 0.333, 0.50, 0.66, 1.32), ("E", 1.271, 0.50, 0.58, 1.18), ("D", 1.991, 0.52, 0.74, 1.28), ("B", 2.521, 0.46, 0.52, 1.10)]
POPS = [("D", 0.628, 0.34, 0.40, 1.35), ("B", 4.151, 0.34, 0.46, 1.42), ("A", 4.650, 0.29, 0.36, 1.30), ("D", 0.211, 0.30, 0.50, 1.45),
        ("E", 0.960, 0.30, 0.43, 1.50), ("C", 3.360, 0.34, 0.38, 1.40), ("D", 4.663, 0.30, 0.48, 1.48), ("E", 3.744, 0.29, 0.41, 1.38)]
FIRING = 60 / 6200 / 3  # s between two cylinders where it is shifted up


def faster(y, times):
    up = int(round(100 / times))
    return resample_poly(y, up, 100)


def build(rs4, clip):
    """rs4: the Audi's recording, for its cracks; clip(letter): one of the explosion clips. Returns {name: samples}."""
    out = {}
    cracks = [full(fade_out(tone(high_pass(faster(sharpest(rs4, t, 0.03, 10), 1.22), 900, 3), SHIELD), 0.007, 0.022)) for t in CRACKS]

    def explosion(name, k, letter, second, length, metres, times, mix, loss, bright, floor, crack, amount, tail):
        y = from_front(faster(clip(letter)[int((second - 0.0012) * RATE):][:int(length * RATE)], times))
        y = mix[0] * y + mix[1] * pipe(y, metres, loss, bright)
        y = full(tone(tone(high_pass(y, floor), CRISP), THUMP if name == "bang" else SIX))
        c = cracks[(k + (2 if name == "pop" else 0)) % len(cracks)]
        y[:len(c)] += crack * c
        if name == "bang":  # the flame front reaches the second pipe a moment later
            late = int((0.0055 + 0.0013 * (k * 5 % 8)) * RATE)
            c = cracks[(k + 3) % len(cracks)]
            y[late:late + len(c)] += 0.55 * crack * c
        y = drive(full(y), amount)
        end = min(tail[1], len(y) / RATE)
        out[f"{name} {k}"] = full(fade_out(y, min(tail[0], 0.5 * end), end), 0.98)

    for k, b in enumerate(BANGS):
        explosion("bang", k, *b, (0.6, 0.62), 0.74, 2100, 60, 0.62, 3.4, (0.18, 0.44))
    for k, b in enumerate(POPS):
        explosion("pop", k, *b, (0.6, 0.55), 0.62, 3000, 120, 0.6, 2.4, (0.05, 0.17))
    snaps = []
    for k, (second, length) in enumerate(CRACKLES):  # real crackles of an exhaust, a third to a fifth higher
        y = tone(tone(high_pass(faster(sharpest(rs4, second, length, 18), 1.2 + 0.05 * (k * 3 % 5)), 170), SHIELD), SIX)
        n = len(y) / RATE
        y = fade_out(drive(full(y), 1.8), 0.35 * n, n)
        out[f"pop r{k}"] = full(y, 0.95)
        snaps.append(full(y))
    # an upshift under full load: what is left in the pipes goes off with every second or third cylinder
    dice = np.random.default_rng(46)
    for k in range(3):
        y, at = np.zeros(int(0.17 * RATE)), 0.0
        for i, loud in enumerate((0.75, 1.0, 0.9, 0.95, 0.7, 0.6, 0.42, 0.3, 0.2)):
            s = snaps[int(dice.integers(len(snaps)))] * loud * dice.uniform(0.8, 1.1)
            a = int(at * RATE)
            n = min(len(s), len(y) - a)
            y[a:a + n] += s[:n]
            at += FIRING * (3 if dice.random() < 0.45 else 2) * dice.uniform(0.93, 1.07)
        out[f"shift {k}"] = full(fade_out(drive(full(y), 1.6), 0.09, 0.16), 0.85)
    return out
