"""
The E46's engine: a straight six, steady loops made of the real working cycles of one. The M4's begins here too, see m4.py.

The recording is of a BMW M3 driven flat out on an airstrip, with the microphone fixed to the car: more than twenty pulls
through the gears, long stretches of coasting, and idling. The loops are built like the Audi's (see engine.py): each is a walk
through real cycles, and all begin at the same crank angle.
"""
import numpy as np

from cycles import RATE, Pull, line_up
from engine import in_step, loop, one_cycle
from filters import high_pass, tone

# The microphone's place swallows something around 500 Hz, at all revs; and the wind hisses at the top.
PLACE = [(40, 0), (230, 0), (330, 2), (430, 6), (560, 8), (720, 6), (950, 2), (1300, 0), (2100, -3), (3500, -2), (6000, -5), (9000, -14), (13000, -26)]
DULL = [(40, 0), (1200, 0), (2500, -4), (6000, -8), (13000, -12)]  # with the throttle shut: more wind, less engine up there

# full throttle: start and end (s), speed at both (rpm)
PULLS = [
    (1.3, 3.45, 1350, 4913), (4.14, 6.77, 3326, 5573), (7.46, 8.72, 3982, 4410), (22.99, 24.0, 5343, 5979),
    (45.0, 46.9, 1330, 5300), (47.69, 49.31, 3810, 5684), (49.82, 51.76, 4079, 4942), (58.27, 59.21, 5154, 6283),
    (60.92, 61.84, 5217, 5812), (62.32, 63.37, 4599, 5002), (98.0, 100.35, 1420, 6672), (101.37, 102.45, 5154, 6650),
    (102.98, 103.93, 4825, 5606), (104.09, 105.32, 5606, 6440), (116.79, 117.72, 5343, 5953), (130.3, 133.04, 3780, 6553),
    (133.62, 134.85, 4655, 5124), (141.45, 142.6, 5343, 6608), (144.48, 146.66, 5343, 6777), (186.32, 188.5, 1519, 6712),
    (191.86, 193.85, 5408, 6712), (204.1, 205.3, 5343, 6171), (232.76, 233.98, 5217, 6931), (234.54, 236.71, 5093, 6475),
    (242.26, 243.44, 5708, 7084), (244.07, 245.84, 5186, 6359), (246.33, 247.1, 4942, 5280),
]
FIRST = (130.3, 133.04)
# throttle shut
FALLS = [
    (24.63, 29.77, 5847, 2648), (118.53, 121.78, 5790, 3920), (148.49, 149.74, 5506, 4913), (150.22, 152.55, 6098, 3427),
    (205.9, 210.25, 5989, 2943), (209.6, 213.6, 3390, 1390), (248.56, 251.55, 5311, 3228), (139.47, 140.61, 6000, 4913),
    (56.14, 57.56, 6665, 5032),
]
IDLE = (79.2, 91.0, 717, 717)
# speed, how far (as a share) its cycles may be from it, seconds
LOAD = [(1700, 0.17, 1.6), (2250, 0.15, 1.6), (2900, 0.13, 1.7), (3650, 0.10, 1.8), (4350, 0.07, 1.9), (5000, 0.06, 2.0), (5650, 0.05, 2.0), (6300, 0.05, 2.0)]
LIFT = [(5700, 0.07, 1.6), (4900, 0.07, 1.6), (4150, 0.08, 1.6), (3500, 0.09, 1.6), (2850, 0.11, 1.5), (2200, 0.14, 1.5), (1650, 0.16, 1.5)]
LEVEL = ((700, -25), (1500, -23.5), (2500, -22), (3500, -20.5), (4700, -19), (6500, -18.3))  # loudness, dB


def clean(rows, rest, below=230, over=9):
    """What repeats from cycle to cycle is the engine. Below 230 Hz only that is kept, above it also a share of the rest."""
    m, n = rows.shape
    mean = np.array([rows[max(0, i - over // 2):i + over // 2 + 1].mean(0) for i in range(m)])
    whole = np.fft.rfft((rows - mean).reshape(-1))
    f = np.fft.rfftfreq(rows.size, 1 / RATE)
    return mean + np.fft.irfft(whole * rest / (1 + (below / np.maximum(f, 1)) ** 6), rows.size).reshape(m, n)


def loudness(y, rate=RATE):
    """How loud it is on a telephone, whose loudspeaker has little below 300 Hz."""
    p, hz = np.abs(np.fft.rfft(y)) ** 2, np.maximum(np.fft.rfftfreq(len(y), 1 / rate), 1)
    return np.sqrt((p / (1 + (300 / hz) ** 4) / (1 + (hz / 9000) ** 4)).sum() * 2) / len(y)


def build(x, log=print, load=LOAD, lift=LIFT, idling=715, level=LEVEL, treat=None):
    """Yields (name, rpm, cycles, samples). treat(samples, cycles, rpm, under load) may turn the engine into another one."""
    pulls = [Pull(x, *p, guide=True) for p in PULLS]
    line_up(pulls, [p[:2] for p in PULLS].index(FIRST))
    falls = [Pull(x, *p, guide=True, window=0.16 if p[3] > 2000 else 0.2, steepest=6000) for p in FALLS]
    cycle, treated = {}, {}

    def finish(name, rpm, runs, seconds, near=(), run=(4, 9), rest=1.0, extra=None):
        y, count = loop([clean(r, rest) for r in runs], seconds, seed=int(rpm), run=run)
        fit = []
        if near:
            y, fit = in_step(y, count, [cycle[n] for n in near])
        cycle[name, rpm] = one_cycle(y, count)
        if treat:
            y = treat(y, count, rpm, name == "load")
            if near:  # that may have moved it against its neighbours
                y, fit = in_step(y, count, [treated[n] for n in near])
            treated[name, rpm] = one_cycle(y, count)
        z = tone(high_pass(np.concatenate([y, y, y]), 42), PLACE)
        if extra:
            z = tone(z, extra)
        z = z[len(y):2 * len(y)]
        log(f"  {name} {rpm} rpm: {sum(len(r) for r in runs)} real cycles from {len(runs)} stretches"
            + "".join(f", {f:.2f} like {n[0]} {n[1]}" for n, f in zip(near, fit)))
        gain = 10 ** (np.interp(rpm, *zip(*level)) / 20) / loudness(z)
        return f"{name} {rpm}", rpm, count, z * min(gain, 0.19 / np.sqrt((z ** 2).mean()))  # but no booming at low revs

    for rpm, width, seconds in sorted(load, reverse=True):
        runs = [r for p in pulls if p.fit > 0.55 for r in p.near(rpm, width)]
        above = [("load", k) for k in [min((s[0] for s in load if s[0] > rpm), default=0)] if k]
        yield finish("load", rpm, runs, seconds, above, run=(7, 12) if rpm < 3200 else (4, 9))  # few cycles: jump less often
    before = []
    for rpm, width, seconds in lift:
        near = [("load", min((s[0] for s in load), key=lambda s: abs(np.log(s / rpm))))] + before
        runs = []
        for p in falls:  # each stretch turned to the common crank angle by itself
            for rows in p.near(rpm, width):
                turned, _ = in_step(rows.reshape(-1), len(rows), [cycle[n] for n in near])
                runs.append(turned.reshape(rows.shape)[:-1])
        yield finish("lift", rpm, runs, seconds, near, run=(3, 7), rest=0.6, extra=DULL)
        before = [("lift", rpm)]
    idle = Pull(x, *IDLE, window=0.3, steepest=900, guide=True)
    yield finish("lift", idling, idle.near(idling, 0.05), 2.6, before, rest=0.5, extra=DULL)
