"""
The M4's engine: a straight six that breathes out through two turbochargers.

There is no free recording of one. Its cycles are those of an older M3's straight six (see bmw.py), which has the same number of
cylinders, size and firing order, and then goes through what the M4 has and the M3 has not:

- two turbines with three cylinders each, every second one in firing order. The pipes behind them are not equally long, so that
  neighbouring firings no longer sound the same: the half orders between the engine's overtones get louder, and it growls;
- a much higher pressure in the exhaust. In so loud a wave the peaks run ahead of the valleys and its fronts grow steep: it rasps;
- the balance of a twin-turbo six with a sports exhaust, as measured against the M3: the recorded RS4's has less of the deepest
  tone, more between 400 and 700 Hz and nothing above 8 kHz. The M4 goes half of the way there;
- exhaust gas that hisses through turbines and valves, louder with every firing.
"""
import numpy as np

import bmw
from filters import RATE

LOAD = [(1700, 0.17, 1.6), (2250, 0.15, 1.6), (2900, 0.13, 1.7), (3650, 0.10, 1.8), (4350, 0.07, 1.9), (5000, 0.06, 2.0), (5650, 0.05, 2.0), (6300, 0.05, 2.0), (6850, 0.045, 2.0)]
LIFT = [(6250, 0.07, 1.6), (5500, 0.07, 1.6), (4800, 0.07, 1.6), (4150, 0.08, 1.6), (3500, 0.09, 1.6), (2850, 0.11, 1.5), (2200, 0.14, 1.5), (1650, 0.16, 1.5)]
LEVEL = ((700, -24.5), (1500, -23), (2500, -21.5), (3500, -20), (4700, -18.5), (6500, -17.8), (7600, -17.5))  # loudness, dB
GAP = -0.05  # where the firing of one cylinder ends and the next one's begins, as a share of a cycle; measured at 5000 rpm
PIPES = (1.10, 1.28)  # m from either turbine to where both meet
TURBO = [(50, 2), (100, 2), (160, 0), (250, -2), (320, 0), (400, 4), (500, 4.5), (630, 2.5), (800, 1), (1260, 1.5), (1600, 2), (2500, 2),
         (4000, 0.5), (5000, -2), (6300, -5), (8000, -10), (12000, -14), (16000, -18)]
HISS = [(300, -30), (1500, -6), (3000, 0), (6000, -3), (9000, -12), (14000, -26)]


def through(y, response):
    """A filter for a loop: what it still does at the end goes on at the beginning."""
    return np.fft.irfft(np.fft.rfft(y) * response(np.fft.rfftfreq(len(y), 1 / RATE)), len(y))


def balance(points):
    """Equaliser through (Hz, dB) points, for through()."""
    hz, db = np.log2([p[0] for p in points]), [p[1] for p in points]
    return lambda f: 10 ** (np.interp(np.log2(np.maximum(f, 1)), hz, db) / 20)


def banks(y, cycles, soft=0.3):
    """The firings of the one and the other three cylinders, which take turns."""
    at = ((np.arange(len(y)) * cycles / len(y) - GAP) * 3) % 1  # one round is two firings
    off = np.abs(at - 0.25)
    first = np.clip((0.25 - np.minimum(off, 1 - off)) / (0.5 * soft) + 0.5, 0, 1)
    first = first * first * (3 - 2 * first)
    return y * first, y * (1 - first)


def pipe(length, later=0.0, back=0.34, dull=1500, speed=560.0):
    """A pipe whose end sends a part of the sound back, high notes less. later: extra way (m); speed: of sound in hot gas (m/s)."""
    def response(f):
        k = 2 * np.pi * f / speed
        r = back / np.sqrt(1 + (f / dull) ** 2)
        return np.exp(-1j * k * later) * (1 - r) / (1 + r * np.exp(-2j * k * length))
    return response


def steepen(y, seconds=0.00022, most=0.8):
    """Lets the loud parts of the wave run ahead of the quiet ones, but never overtake them. seconds: the lead of an average peak."""
    n, u = len(y), y / np.sqrt((y ** 2).mean())
    lead = min(seconds, most / np.percentile(np.gradient(u) * RATE, 99.9))
    at = np.arange(n) - lead * u * RATE
    at, three = np.concatenate([at - n, at, at + n]), np.concatenate([y, y, y])
    order = np.argsort(at)
    return np.interp(np.arange(n), at[order], three[order])


def treat(y, cycles, rpm, load):
    a, b = banks(y, cycles)
    z = through(1.1 * a, pipe(PIPES[0])) + through(0.9 * b, pipe(PIPES[1], PIPES[1] - PIPES[0]))
    z = through(steepen(z, 0.00022 if load else 0.00013), balance(TURBO))
    z = z / np.sqrt((z ** 2).mean())
    beat = through(np.abs(z), lambda f: 1 / (1 + (f / 400) ** 4))
    air = through(np.random.default_rng(int(rpm)).standard_normal(len(z)), balance(HISS))
    return z + (0.05 if load else 0.02) * min(1, rpm / 5000) * air / air.std() * np.clip(beat / beat.mean(), 0.1, 4)


def build(x, log=print):
    """Yields (name, rpm, cycles, samples). x: the M3's recording."""
    yield from bmw.build(x, log, LOAD, LIFT, 760, LEVEL, treat)
