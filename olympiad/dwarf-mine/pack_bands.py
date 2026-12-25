from pathlib import Path
import zipfile, io, numpy as np

base = Path(".")
workspace = Path(".")
dest = workspace / "v2.bin"
g = np.fromfile(base / "test.bins", np.uint8)
settings = [("lastsf", 180), ("lastv", 135), ("votea", 180)]
mask = np.zeros(len(g), np.uint8)
for i, (key, threshold) in enumerate(settings):
    s = np.memmap(base / ("test." + key), dtype="u1", mode="r")
    assert len(s) == len(g)
    where = g == i
    mask[where] = s[where] >= threshold
packed = np.packbits(mask, bitorder="little")
with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as archive:
    names = sorted(
        n for n in archive.namelist() if n.startswith("test/") and n.endswith(".npz")
    )
    off = [np.load(io.BytesIO(archive.read(n)))["frame_offsets"] for n in names]
assert len(names) == 1000 and all(len(o) == 11 for o in off)
assert sum(o[-1] for o in off) == len(mask) == 45167074
assert len(packed) == 5645885 and packed[-1] >> 2 == 0
dest.parent.mkdir(exist_ok=True)
packed.tofile(dest)
assert np.array_equal(
    mask,
    np.unpackbits(np.fromfile(dest, dtype="u1"), bitorder="little", count=len(mask)),
)
prev = np.unpackbits(
    np.fromfile(workspace / "v1.bin", np.uint8), bitorder="little", count=len(mask)
)
print(
    dest,
    dest.stat().st_size,
    "positive",
    mask.sum(),
    "changed",
    np.count_nonzero(prev != mask),
)
