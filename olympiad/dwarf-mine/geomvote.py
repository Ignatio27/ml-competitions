from pathlib import Path
import numpy as np, sys

base = Path(".")
split = sys.argv[1]
r = np.memmap(base / (split + ".road"), dtype="f2", mode="r").reshape(-1, 2)
m = np.memmap(base / (split + ".mix"), dtype="u1", mode="r")
b = np.memmap(base / (split + ".bins"), dtype="u1", mode="r")
out = np.zeros(len(m), np.uint8)
for i in range(0, len(m), 1000000):
    sl = slice(i, i + 1000000)
    side, h = r[sl].astype("f4").T
    margin = np.minimum.reduce([(0.55 - abs(side)), (h - 0.16) * 1.8, (1.15 - h) * 1.2])
    # Signed clearance from the estimated walls, roof and floor of the cart envelope.
    out[sl] = np.clip(140 + 220 * margin, 0, 255)
out.tofile(base / (split + ".geom"))
