import sys
import numpy as np
from pathlib import Path

base = Path(".")
split = sys.argv[1]
mode = sys.argv[2]


def read(s):
    return np.memmap(base / (split + "." + s), mode="r", dtype="u1")


old = read("blend")
rg = read("bins")
aug = read("aug")
if "v" in mode:
    vol = read("volume")
if "r" in mode:
    ref = np.memmap(base / (split + ".refine"), mode="r", dtype="f2").reshape(-1, 2)
o = np.zeros(len(old), np.uint8)
for j in range(0, len(o), 500000):
    sl = slice(j, j + 500000)
    # Old detector is best calibrated close to the scanner.
    l = (old[sl].astype(float) - np.array([150, 210, 100])[rg[sl]]) / 27
    a = (aug[sl].astype(float) - 160) / 22
    # Permit a strong independent detection to override missing distant echoes.
    w = np.select([rg[sl] == 0, rg[sl] == 1], [0.25, 0.46], default=0.70)
    score = (1 - w) * np.clip(l, -4, 5) + w * np.clip(a, -6, 5)
    if "v" in mode:
        v = (vol[sl].astype(float) - 155) / 22
        score = 0.55 * score + 0.45 * np.clip(v, -5, 5)
    if "r" in mode:
        side, h = ref[sl].astype(float).T
        margin = np.minimum.reduce([0.55 - abs(side), (h - 0.16) * 2, (1.15 - h) * 1.4])
        score += np.clip(margin / 0.20, -2.5, 1.7) * 0.85
    o[sl] = np.clip(np.rint(128 + 25 * score), 0, 255)
o.tofile(base / (split + ".vote" + mode))
