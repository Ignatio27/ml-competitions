from pathlib import Path
import numpy as np, sys

base = Path(".")
split, mode = sys.argv[1:3]


def read(k):
    return np.memmap(base / (split + "." + k), dtype="u1", mode="r")


a = read("votea")
g = read("bins")
aug = read("aug")
sh = read("shape")
if "v" in mode:
    v = read("volume")
if "f" in mode:
    f = read("fg")
o = np.zeros(len(a), np.uint8)
for i in range(0, len(a), 500000):
    sl = slice(i, i + 500000)
    r = g[sl]
    L = (a[sl].astype(float) - np.array([165, 160, 180])[r]) / 28
    if "s" in mode:
        L += 0.27 * np.clip((sh[sl].astype(float) - 160) / 33, -1.8, 1.8)
    if "v" in mode:
        L += 0.36 * np.clip((v[sl].astype(float) - 160) / 30, -2, 2)
    if "f" in mode:
        L += 0.62 * np.clip((f[sl].astype(float) - 170) / 28, -2.5, 2.5)
    o[sl] = np.clip(130 + 26 * L, 0, 255)
o.tofile(base / (split + ".last" + mode))
