"""
The Opel's engine: a 1.6 litre four-cylinder, steady loops made of the cycles of a real one.

The recordings are of an idling engine and of two higher speeds, all without load. The other speeds are made of the same cycles:
the lowest overtones are played faster or slower (they belong to the crankshaft), everything above keeps its pitch and only
comes more or less often (it belongs to the body, the pipes and the engine block, which every firing strikes anew). What higher
revs and an open throttle change was measured on another four-cylinder car that was revved up and let go again twice, engine
order by engine order: the firing's overtones catch up with its base note, by 6 to 13 dB more when the engine pulls.
"""
import numpy as np
from scipy.signal import resample_poly

from cycles import POINTS, RATE, flat, follow, marks, turn_between
from filters import high_pass

LOAD = (1400, 1800, 2250, 2750, 3350, 4050, 4850, 5700, 6350)
LIFT = (800, 1300, 1700, 2150, 2650, 3250, 4000, 4900, 5900)
SECONDS = 1.6

# How strong the firing's overtones are, in dB against its base note (order 2), at these revs: off the throttle and pulling.
ORDERS = (4, 6, 8, 10, 12, 14, 16, 20, 24)
FREE = {
    2200: (-20, -18, -22, -26, -26, -27, -30, -34, -33),
    3000: (-18, -18, -20, -21, -24, -26, -28, -29, -29),
    3800: (-9, -13, -13, -15, -18, -19, -18, -21, -26),
    4700: (-3, -6, -8, -11, -14, -14, -13, -20, -22),
    6000: (1, -2, -4, -7, -10, -11, -11, -16, -18),
}
PULLING = {
    2200: (-9, -6, -12, -18, -21, -22, -24, -31, -33),
    3000: (-6, -10, -12, -17, -19, -22, -24, -28, -27),
    3800: (5, -2, -7, -9, -14, -17, -17, -15, -21),
    4700: (8, 4, 1, -3, -8, -10, -8, -10, -17),
    6000: (9, 6, 4, 0, -5, -8, -8, -10, -15),
}
OWN = {False: 0.5, True: 0.35}  # how much of the way there the Opel keeps its own voice
LEVEL = ((800, -26), (1500, -25), (2500, -24), (3500, -22), (4700, -20.5), (6400, -20))  # loudness, dB


class Steady:
    """A stretch at one speed, cut into cycles."""

    def __init__(self, x, rpm, window=0.2):
        t, r = follow(x, rpm * 0.93, rpm * 1.07, window=window, steepest=2000, cylinders=4)
        self.x, self.c, self.turn = x, marks(x, t, r), 0.0  # turn: share of a cycle to the common crank angle
        self.rpm, self.up = RATE * 120 / np.diff(self.c)[1:-1].mean(), resample_poly(x, 4, 1)

    def mean(self):
        return flat(self.x, self.c, 1, len(self.c) - 2, POINTS).mean(0)

    def match(self, other):
        self.turn = int(turn_between(other.mean(), self.mean()).argmax()) / POINTS

    def usable(self):
        return len(self.c) - 4

    def walk(self, count, seed, run=(5, 12)):
        """Which cycle follows which: mostly the recorded order, with a jump now and then, all used about equally often."""
        rng, used, order = np.random.default_rng(seed), np.zeros(self.usable()), []
        while len(order) < count:
            start = int(np.argmin(used + rng.random(len(used)) * 0.5))
            for i in range(start, min(start + int(rng.integers(*run)), len(used), start + count - len(order))):
                order.append(i)
                used[i] += 1
        return order

    def warped(self, order, n):
        """The cycles, each n samples long."""
        k = np.arange(len(self.c))
        rows = flat(self.x, np.interp(k[:-1] + self.turn, k, self.c), 1, len(self.c) - 3, n)
        return np.concatenate([rows[i] for i in order])

    def respaced(self, order, n):
        """The sound of every single firing as it was, but at the new distance from the next one."""
        k = np.arange(len(self.c))
        fire = np.interp(np.arange((len(k) - 1) * 4) / 4 + self.turn, k, self.c)
        half = int(np.diff(fire).mean())
        window, t = np.hanning(2 * half + 1), np.arange(-half, half + 1)
        out = np.zeros(len(order) * n + 4 * half + 8)
        for a, i in enumerate(order):
            for j in range(4):
                to = (a + j / 4) * n + 2 * half
                q = int(to)
                at = np.clip((fire[4 + i * 4 + j] + t - (to - q)) * 4, 0, len(self.up) - 2)
                p = at.astype(int)
                out[q - half:q + half + 1] += (self.up[p] + (at - p) * (self.up[p + 1] - self.up[p])) * window
        y, tail, head = out[2 * half:2 * half + len(order) * n].copy(), out[2 * half + len(order) * n:], out[:2 * half]
        y[:len(tail)] += tail  # the loop closes
        y[-2 * half:] += head
        return y


def smooth_step(x, start, end):
    return np.sin(np.clip((x - start) / (end - start), 0, 1) * np.pi / 2) ** 2


def steepen(y, seconds):
    """Strong waves travel faster at their crests: the harder the engine pulls, the sharper their fronts in the exhaust."""
    u, n = resample_poly(np.concatenate([y, y, y]), 4, 1), len(y) * 4
    ahead = np.clip(seconds * RATE * 4 * u / np.sqrt((u ** 2).mean()), -160, 160)
    i = np.arange(len(u))
    return resample_poly(np.interp(i + ahead, i, u), 1, 4)[len(y):2 * len(y)]


def loop(source, rpm, pulls, seed):
    n = int(round(RATE * 120 / rpm))
    order = source.walk(max(8, int(round(SECONDS * rpm / 120))), seed)
    low, high = np.fft.rfft(source.warped(order, n)), np.fft.rfft(source.respaced(order, n))
    hz = np.fft.rfftfreq(len(order) * n, 1 / RATE)
    at = np.maximum(hz / (rpm / 60), 0.01)  # engine order
    middle = 300 * np.clip(rpm / 2615, 0.35, 1.25)
    share = smooth_step(np.log2(np.maximum(hz, 1) / middle), -0.25, 0.25)
    y = low * (1 - share) + high * share
    if rpm > 1100:
        y *= 10 ** (overtones(np.abs(y) ** 2, at, hz, rpm, pulls) / 20)
    y = np.fft.irfft(y, len(order) * n)
    if pulls:
        y = steepen(y, 0.00005)
    y = high_pass(np.concatenate([y, y, y]), 40)[len(y):2 * len(y)]
    return y * 10 ** (np.interp(rpm, *zip(*LEVEL)) / 20) / loudness(y), len(order)


def overtones(power, at, hz, rpm, pulls):
    """The equaliser (dB) for these revs, on or off the throttle."""
    table = PULLING if pulls else FREE
    aim = [np.interp(rpm, list(table), [row[k] for row in table.values()]) for k in range(len(ORDERS))]
    level = [10 * np.log10(power[np.abs(at - o) < 0.2].sum()) for o in (2, *ORDERS)]
    gain = np.clip([(a - (v - level[0])) * (1 - OWN[pulls]) for a, v in zip(aim, level[1:])], -20, 20)
    # one curve through the overtones; what lies above them, mostly noise, follows less and less
    end = gain[-4:].mean()
    curve = np.interp(np.log2(at), np.log2([1.9, 2.3, *ORDERS, 30]), [0, 0, *gain, end])
    curve *= 1 - 0.7 * smooth_step(np.log2(np.maximum(hz, 1)), 10.5, 13)
    if pulls:
        curve += 3 * smooth_step(np.log2(np.maximum(hz, 1)), 12, 12.8)  # the hiss of the intake
        # the four cylinders fire more evenly: what is not a multiple of the firing steps back
        off = np.abs(at / 2 - np.round(at / 2)) * 2
        curve -= 6 * smooth_step(off, 0.1, 0.4) * (1 - smooth_step(at, 12, 24)) + 6 * (at < 1.6)
    return curve


def loudness(y, rate=RATE):
    """How loud it is on a telephone, whose loudspeaker has little below 300 Hz."""
    p, hz = np.abs(np.fft.rfft(y)) ** 2, np.maximum(np.fft.rfftfreq(len(y), 1 / rate), 1)
    return np.sqrt((p / (1 + (300 / hz) ** 4) / (1 + (hz / 9000) ** 4)).sum() * 2) / len(y)


def build(fast, middle, idle):
    """fast, middle, idle: the three recordings. Yields (name, rpm, cycles, samples)."""
    high, mid, low = Steady(fast, 2615), Steady(middle, 2305), Steady(idle, 780, window=0.4)
    mid.match(high)
    low.match(mid)
    for row, speeds in (("load", LOAD), ("lift", LIFT)):
        for k, rpm in enumerate(speeds):
            source = low if rpm < 1100 else mid if rpm < 2400 else high
            y, cycles = loop(source, rpm, row == "load", 10 * k + len(row))
            yield f"{row} {rpm}", rpm, cycles, y
