from pathmodel import base, sequences
import numpy as np, zipfile, io, sys, joblib
from pathlib import Path
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.ndimage import maximum_filter1d


def features(p, side, height):
    x, y, z = p.T
    m = (abs(side) < 2.8) & (height > -0.65) & (height < 2.3)
    ix = np.flatnonzero(m)
    r = np.rint(8 - np.rad2deg(np.arctan2(z, np.hypot(x, y)))).astype(int)
    c = np.rint((40 - np.rad2deg(np.arctan2(y, x))) * (191 / 80)).astype(int)
    depth = np.zeros((24, 192), np.float32)
    depth[r, c] = x
    # Interpolate isolated beam dropouts; contiguous misses often see beyond the range limit.
    miss = depth == 0
    for j in range(2):
        a = np.roll(depth, 1, axis=1)
        b = np.roll(depth, -1, axis=1)
        depth = np.where((depth == 0) & (a > 0) & (b > 0), (a + b) / 2, depth)
    depth[depth == 0] = 60
    rr = r[ix]
    cc = c[ix]
    xx = x[ix]
    cols = [xx, abs(side[ix]), height[ix], abs(y[ix]), z[ix]]
    for dc in (1, 2, 4, 8):
        a = depth[rr, np.maximum(cc - dc, 0)] - xx
        b = depth[rr, np.minimum(cc + dc, 191)] - xx
        cols.extend([np.minimum(a, b), np.maximum(a, b), abs(a + b)])
    for size in (3, 7, 15):
        a = maximum_filter1d(depth, size, axis=1, origin=size // 2)[rr, cc] - xx
        b = maximum_filter1d(depth, size, axis=1, origin=-(size // 2))[rr, cc] - xx
        cols.extend([np.minimum(a, b), np.maximum(a, b)])
    for dr in (-2, -1, 1, 2):
        cols.append(depth[np.clip(rr + dr, 0, 23), cc] - xx)
    return ix, np.column_stack(cols).astype("f4")


def learn():
    xs = []
    ys = []
    rng = np.random.default_rng(333)
    with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as arc:
        for n in sorted(
            k for k in arc.namelist() if k.startswith("train/") and k.endswith(".npz")
        ):
            d = np.load(io.BytesIO(arc.read(n)))
            p, o, l = d["points"], d["frame_offsets"], d["labels"]
            T = np.load(base / "poses/train" / (Path(n).stem + ".npy"))
            road = T[:, :3, 3] - 0.85 * T[:, :3, 2]
            for f in range(0, len(T) - 3, 2):
                true = (road[f:] - T[f, :3, 3]) @ T[f, :3, :3]
                end = np.flatnonzero(np.diff(true[:, 0]) < -0.05)
                if len(end):
                    true = true[: end[0] + 1]
                true = true[np.r_[True, np.diff(true[:, 0]) > 0.015]]
                if len(true) < 3:
                    continue
                q = p[o[f] : o[f + 1]]
                x, y, z = q.T
                cy = np.interp(x, true[:, 0], true[:, 1])
                cz = np.interp(x, true[:, 0], true[:, 2])
                side = (y - cy) / np.sqrt(
                    1
                    + (
                        np.interp(x + 0.5, true[:, 0], true[:, 1])
                        - np.interp(x - 0.5, true[:, 0], true[:, 1])
                    )
                    ** 2
                )
                # Simulate uncertainty in estimated centerline and floor, growing with range.
                side += rng.normal() * np.minimum(1.2, 0.025 + 0.011 * x)
                height = z - cz + rng.normal() * np.minimum(0.45, 0.015 + 0.005 * x)
                ix, F = features(q, side, height)
                lbl = l[o[f] + ix]
                use = ((lbl > 0) | (rng.random(len(ix)) < 0.05)) & (x[ix] < true[-1, 0])
                if use.any():
                    xs.append(F[use])
                    ys.append(lbl[use])
    m = HistGradientBoostingClassifier(
        max_iter=180,
        max_leaf_nodes=23,
        min_samples_leaf=40,
        early_stopping=False,
        l2_regularization=3,
        random_state=92,
    )
    m.fit(np.concatenate(xs), np.concatenate(ys))
    joblib.dump(m, base / "physical.joblib")


def infer(split):
    m = joblib.load(base / "physical.joblib")
    road = np.memmap(base / (split + ".road"), dtype="f2", mode="r").reshape(-1, 2)
    cursor = 0
    out = []
    for _, p, o in sequences(split):
        scores = np.zeros(len(p), np.uint8)
        rows = []
        ids = []
        for lo, hi in zip(o[:-1], o[1:]):
            side, h = road[cursor + lo : cursor + hi].astype("f4").T
            ix, F = features(p[lo:hi], side, h)
            if len(ix):
                rows.append(F)
                ids.append(lo + ix)
        if rows:
            scores[np.concatenate(ids)] = np.rint(
                255 * m.predict_proba(np.concatenate(rows))[:, 1]
            )
        out.append(scores)
        cursor += len(p)
    np.concatenate(out).tofile(base / (split + ".phys"))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1] == "train":
            learn()
        else:
            infer(sys.argv[1])
