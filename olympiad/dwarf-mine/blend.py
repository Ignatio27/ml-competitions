from pathlib import Path
import numpy as np, sys

base = Path(".")
split = sys.argv[1]


def read(ext):
    return np.memmap(base / (split + "." + ext), dtype="u1", mode="r")


m = read("mix")
phys = read("phys")
geom = read("geom")
out = np.zeros(len(m), np.uint8)
for i in range(0, len(m), 1000000):
    sl = slice(i, i + 1000000)
    ph = phys[sl].astype(float)
    g = geom[sl].astype(float)
    l = (m[sl].astype(float) - 78) / 26
    # Use the independent geometric estimate as bounded supporting evidence.
    l += 0.7 * np.clip(np.log((ph + 0.5) / (255.5 - ph)), -1.8, 2.8) + 0.65 * np.clip(
        (g - 140) / 42, -1.8, 1.8
    )
    out[sl] = np.clip(65 + 24 * l, 0, 255)
out.tofile(base / (split + ".blend"))
