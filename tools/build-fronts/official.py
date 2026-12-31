"""The official houses near today's lap and near the new one, in local metres, with true heights: walls1.pkl"""

from photos import *
import sys, pickle, time, numpy as np, shapely, shapely.geometry as sg

import solids_official as so
from common import E0, N0

t = time.time()
new = np.load(WORK + "route.npz")["p"]
line = sg.LineString(np.vstack([new, new[:1]]))
shapely.prepare(line)
b = so.read(lambda g: line.distance(g) < 130)
print(len(b), round(time.time() - t, 1), "s")
pickle.dump(b, open(WORK + "walls1.pkl", "wb"))
g, d = b[0]
print(d.keys(), [r.round(2).tolist() for r in d["walls"][:2]])
