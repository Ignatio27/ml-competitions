import argparse
from pathlib import Path
import numpy as np

a = argparse.ArgumentParser()
a.add_argument("split")
a.add_argument("key")
a.add_argument("dest", type=Path)
a.add_argument("cuts", nargs=3, type=int)
args = a.parse_args()
root = Path(".")
s = np.fromfile(root / (args.split + "." + args.key), np.uint8)
g = np.fromfile(root / (args.split + ".bins"), np.uint8)
mask = s >= np.array(args.cuts)[g]
buf = np.packbits(mask, bitorder="little")
if args.split == "test":
    assert len(s) == 45167074 and len(buf) == 5645885 and buf[-1] >> 2 == 0
args.dest.parent.mkdir(exist_ok=True, parents=True)
buf.tofile(args.dest)
assert np.array_equal(
    np.unpackbits(np.fromfile(args.dest, np.uint8), count=len(s), bitorder="little"),
    mask,
)
