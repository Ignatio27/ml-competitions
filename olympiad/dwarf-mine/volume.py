import io
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from pathmodel import base, clip_cloud, geometry, ticks, gaussian_filter1d
from poses import poses


def track(cloud, R, model):
    estimates = []
    for sign in (-1, 1):
        mult = np.array([1, sign, 1])
        feat, cy, cz = geometry(cloud * mult, R[:, :3, 3] * mult)
        estimates.append(
            [sign * (cy + model[0].predict(feat)), cz + model[1].predict(feat)]
        )
    axis, floor = gaussian_filter1d(np.mean(estimates, axis=0), 1.25, axis=1)
    road = R[:, :3, 3] - 0.85 * R[:, :3, 2]
    w = np.clip((road[-1, 0] + 2 - ticks) / 2, 0, 1)
    axis = (1 - w) * axis + w * np.interp(ticks, road[:, 0], road[:, 1])
    floor = (1 - w) * floor + w * np.interp(ticks, road[:, 0], road[:, 2])
    x, y, z = cloud.T
    side = (y - np.interp(x, ticks, axis)) / np.sqrt(
        1 + np.interp(x, ticks, np.gradient(axis)) ** 2
    )
    return side, z - np.interp(x, ticks, floor)


def voxelize(p, step):
    ijk = np.floor(p / step).astype(np.int32)
    ijk -= ijk.min(axis=0)
    key = np.ravel_multi_index(ijk.T, tuple(1 + ijk.max(axis=0)))
    _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    v = np.column_stack([np.bincount(inv, weights=v) / n for v in p.T])
    return v, inv, n


def descriptors(cloud, side, height):
    v, inv, n = voxelize(cloud, 0.095)
    sv = np.bincount(inv, weights=side) / n
    hv = np.bincount(inv, weights=height) / n
    selected = (abs(sv) < 3.8) & (hv > -0.9) & (hv < 3)
    ids = np.flatnonzero(selected)
    tree = cKDTree(v)
    d, near = tree.query(v[ids], k=80)
    cols = [
        abs(sv[ids]),
        hv[ids],
        v[ids, 0],
        np.log1p(n[ids]),
        abs(v[ids, 1]),
        v[ids, 2],
    ]
    for k in (5, 14, 35, 80):
        delta = v[near[:, :k]] - v[ids, None]
        avg = delta.mean(axis=1)
        centered = delta - avg[:, None]
        cov = np.einsum("nki,nkj->nij", centered, centered) / k
        eig, axes = np.linalg.eigh(cov)
        cols.extend(
            [
                d[:, k - 1],
                *np.abs(avg).T,
                *np.ptp(delta, axis=1).T,
                *np.sqrt(np.maximum(0, eig)).T,
                *abs(axes[:, :, 0]).T,
                delta[:, :, 2].min(axis=1),
                delta[:, :, 2].max(axis=1),
            ]
        )
    # Compare with the lower envelope of the floor in longitudinal and lateral windows.
    pix = np.floor((v[:, :2] - v[:, :2].min(axis=0)) / [0.4, 0.28]).astype(int)
    shape = tuple(pix.max(axis=0) + 1)
    grid = np.full(shape, np.inf, np.float32)
    np.minimum.at(grid, tuple(pix.T), v[:, 2])
    for dims in ((3, 3), (7, 3), (3, 9), (9, 9), (17, 15)):
        f = minimum_filter(grid, size=dims)
        cols.append(v[ids, 2] - f[tuple(pix[ids].T)])
    # A protruding object interrupts the scan. Count occupied voxels on either side
    # of its projected footprint at the same elevation.
    lookup = np.full(len(v), -1, np.int32)
    lookup[ids] = np.arange(len(ids))
    return np.column_stack(cols).astype("f4"), lookup[inv]


def run(split):
    train = split == "train"
    reg = joblib.load(base / "road.joblib")
    if not train:
        model = joblib.load(base / "volmodel")
    X = []
    Y = []
    weights = []
    result = []
    rng = np.random.default_rng(97)
    with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as ar:
        for name in sorted(
            n for n in ar.namelist() if n.startswith(split + "/") and n.endswith(".npz")
        ):
            raw = np.load(io.BytesIO(ar.read(name)))
            p, o = raw["points"], raw["frame_offsets"]
            if train:
                lab = raw["labels"]
                traj = np.load(base / "poses/train" / (Path(name).stem + ".npy"))
            scores = np.zeros(len(p), np.uint8)
            for b in range(0, len(o) - 1, 10):
                off = o[b : b + 11]
                sl = slice(off[0], off[-1])
                T = traj[b : b + 10] if train else poses(p, off)
                cloud, R = clip_cloud(p, off, T)
                side, h = track(cloud, R, reg)
                F, idx = descriptors(cloud, side, h)
                ok = idx >= 0
                if train:
                    counts = np.bincount(idx[ok], minlength=len(F))
                    ratio = (
                        np.bincount(idx[ok], weights=lab[sl][ok], minlength=len(F))
                        / counts
                    )
                    good = ratio > 0.55
                    use = good | (rng.random(len(F)) < 0.065)
                    X.append(F[use])
                    Y.append(good[use])
                    # Equalize the influence of scenes with few distant returns.
                    weights.append(
                        np.where(good[use], 1 + np.clip(F[use, 2], 0, 40) / 9, 1)
                    )
                else:
                    prob = model.predict_proba(F)[:, 1]
                    scores[sl][ok] = np.clip(
                        np.rint(
                            110
                            + 22
                            * np.log(
                                (prob[idx[ok]] + 1e-7) / (1 - prob[idx[ok]] + 1e-7)
                            )
                        ),
                        1,
                        255,
                    )
            if not train:
                result.append(scores)
    if train:
        model = HistGradientBoostingClassifier(
            max_iter=240,
            max_leaf_nodes=28,
            min_samples_leaf=35,
            early_stopping=False,
            l2_regularization=3,
            random_state=97,
        )
        model.fit(
            np.concatenate(X), np.concatenate(Y), sample_weight=np.concatenate(weights)
        )
        joblib.dump(model, base / "volmodel")
    else:
        np.concatenate(result).tofile(base / (split + ".volume"))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(sys.argv[1])
