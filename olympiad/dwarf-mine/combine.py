from pathlib import Path
import numpy as np, io, zipfile, sys

base = Path(".")


def run(split):
    s1 = np.memmap(base / (split + ".scores"), mode="r", dtype="u1")
    s3 = np.memmap(base / (split + "3.scores"), mode="r", dtype="u1")
    cuts = [252, 255, 250]
    bins = np.zeros(len(s1), np.uint8)
    off = 0
    with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as z:
        for f in sorted(
            n for n in z.namelist() if n.startswith(split + "/") and n.endswith(".npz")
        ):
            p = np.load(io.BytesIO(z.read(f)))["points"]
            bins[off : off + len(p)] = np.searchsorted(
                [10, 25], np.linalg.norm(p, axis=1), side="right"
            )
            off += len(p)
    bins.tofile(base / (split + ".bins"))
    mask = s3 >= np.asarray(cuts, np.uint8)[bins]
    path = base / "test3.bin" if split == "test" else base / "vbest.bin"
    np.packbits(mask, bitorder="little").tofile(path)
    # Blend the two votes in log odds space.
    lookup = np.log((np.arange(256) + 0.5) / (255.5 - np.arange(256)))
    out = np.zeros(len(s1), np.uint8)
    for i in range(0, len(out), 1000000):
        sl = slice(i, i + 1000000)
        w = np.where(bins[sl] == 2, 0.56, 0.25)
        L = lookup[s1[sl]] * w + lookup[s3[sl]] * (1 - w)
        out[sl] = np.clip(np.rint((L + 3) * 26), 0, 255)
    out.tofile(base / (split + ".mix"))


run(sys.argv[1])
