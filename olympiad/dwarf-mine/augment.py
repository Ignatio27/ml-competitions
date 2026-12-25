import io, sys, zipfile
from pathlib import Path
import numpy as np
import joblib
from scipy.ndimage import maximum_filter1d, median_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from volume import track
from pathmodel import base, clip_cloud


def insert(q, labels, rotations, rng):
    road = rotations[:, :3, 3] - 0.85 * rotations[:, :3, 2]
    # Pick a visible part of the track, with balanced distance and lateral offset.
    dist = rng.uniform(3, 54)
    valid = np.flatnonzero(
        (road[:, 0] > dist - 1)
        & (road[:, 0] < dist + 1)
        & (abs(road[:, 1]) < 0.80 * road[:, 0])
    )
    if len(valid) == 0:
        return
    j = rng.choice(valid)
    basis = rotations[j, :3, :3]
    center = road[j]
    side = rng.uniform(-1.1, 1.1)
    height = rng.uniform(0.05, 0.95)
    size = np.exp(rng.uniform(np.log([0.07, 0.09, 0.08]), np.log([0.85, 0.85, 1.25])))
    if rng.random() < 0.35:
        height = size[2]
    center = center + basis @ np.array([0, side, height])
    projected = q @ basis
    origin = -center @ basis
    direction = projected / np.linalg.norm(q, axis=1)[:, None]
    near = np.linalg.norm(q, axis=1)
    if rng.random() < 0.5:
        with np.errstate(divide="ignore"):
            a = (-size - origin) / direction
            b = (size - origin) / direction
        entry = np.maximum(np.minimum(a, b).max(axis=1), 0.1)
        hit = np.maximum(a, b).min(axis=1) >= entry
    else:
        u = origin / size
        v = direction / size
        A = (v * v).sum(axis=1)
        B = v @ u
        C = u @ u - 1
        delta = B**2 - A * C
        entry = (-B - np.sqrt(np.maximum(0, delta))) / A
        hit = delta > 0
    hit &= (entry > 0) & (entry < near) & (entry < 60)
    if not hit.any():
        return
    local = origin + entry[hit, None] * direction[hit]
    labels[hit] = (
        (abs(local[:, 1] + side) <= 0.55)
        & (local[:, 2] + height >= 0.16)
        & (local[:, 2] + height <= 1.15)
    )
    q[hit] *= ((entry[hit] + rng.normal(0, 0.012, hit.sum())) / near[hit])[:, None]


def desc(q, side, height):
    x, y, z = q.T
    sel = (abs(side) < 3.8) & (height > -0.65) & (height < 2.3)
    ix = np.flatnonzero(sel)
    r = np.rint(8 - np.rad2deg(np.arctan2(z, np.hypot(x, y)))).astype(int)
    c = np.rint((40 - np.rad2deg(np.arctan2(y, x))) * 191 / 80).astype(int)
    depth = np.zeros((24, 192), dtype="f4")
    depth[r, c] = x
    for k in range(2):
        a = np.roll(depth, 1, axis=1)
        b = np.roll(depth, -1, axis=1)
        depth = np.where((depth == 0) & (a > 0) & (b > 0), (a + b) * 0.5, depth)
    depth[depth == 0] = 60
    rr, cc = r[ix], c[ix]
    at = x[ix]
    cols = [abs(side[ix]), height[ix], at, abs(y[ix]), z[ix]]
    # Angular window corresponding to a fixed obstacle width in metres.
    for w in (0.22, 0.52, 1.05, 2.15):
        j = np.clip(np.rint(w / (0.00731 * np.maximum(at, 1))).astype(int), 1, 85)
        a = depth[rr, np.maximum(cc - j, 0)] - at
        b = depth[rr, np.minimum(cc + j, 191)] - at
        cols.extend([np.minimum(a, b), np.maximum(a, b), np.abs(a + b)])
    for size in (3, 7, 15, 31):
        a = maximum_filter1d(depth, size, axis=1, origin=size // 2)
        b = maximum_filter1d(depth, size, axis=1, origin=-(size // 2))
        cols.extend(
            [
                np.minimum(a[rr, cc], b[rr, cc]) - at,
                np.maximum(a[rr, cc], b[rr, cc]) - at,
            ]
        )
    for dr in (-2, -1, 1, 2):
        ri = np.clip(rr + dr, 0, 23)
        a = depth[ri, cc] - at
        b = depth[ri, np.maximum(0, cc - 1)] - at
        c1 = depth[ri, np.minimum(cc + 1, 191)] - at
        cols.extend([a, np.minimum(b, c1), np.maximum(b, c1)])
    # Signed distance to the local lower surface.
    bx = np.clip(np.rint(x).astype(int), 0, 60)
    f = np.full(61, 20.0)
    mask = abs(side) < 2.4
    np.minimum.at(f, bx[mask], z[mask])
    for j in range(1, 61):
        f[j] = min(f[j], f[j - 1] + 0.16)
    for j in range(59, -1, -1):
        f[j] = min(f[j], f[j + 1] + 0.16)
    cols.extend([z[ix] - f[bx[ix]], z[ix] - median_filter(f, 5)[bx[ix]]])
    return ix, np.column_stack(cols).astype("f4")


def run(split):
    train = split == "train"
    X = []
    Y = []
    W = []
    result = []
    reg = joblib.load(base / "road.joblib")
    rng = np.random.default_rng(409)
    if not train:
        model = joblib.load(base / "augmodel")
        road = np.memmap(base / (split + ".road"), mode="r", dtype="f2").reshape(-1, 2)
    cursor = 0
    with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as ar:
        for name in sorted(
            k for k in ar.namelist() if k.startswith(split + "/") and k.endswith(".npz")
        ):
            d = np.load(io.BytesIO(ar.read(name)))
            p, o = d["points"], d["frame_offsets"]
            if train:
                T = np.load(base / "poses/train" / (Path(name).stem + ".npy"))
                labels = d["labels"]
            scores = np.zeros(len(p), np.uint8)
            rows = []
            ids = []
            for b in range(0, len(o) - 1, 10):
                off = o[b : b + 11]
                if train:
                    cloud, R = clip_cloud(p, off, T[b : b + 10])
                    sv, h = track(cloud, R, reg)
                else:
                    sv, h = road[cursor + off[0] : cursor + off[-1]].astype("f4").T
                for f in range(0, 10, 2) if train else range(10):
                    lo, hi = off[f : f + 2]
                    q = p[lo:hi].copy()
                    side = sv[lo - off[0] : hi - off[0]].copy()
                    height = h[lo - off[0] : hi - off[0]].copy()
                    if train:
                        y = labels[lo:hi].copy()
                        future = np.linalg.inv(T[b + f]) @ T[b + f :]
                        if f:
                            for _ in range(10):
                                insert(q, y, future, rng)
                            changed = q[:, 0] != p[lo:hi, 0]
                            if changed.any():
                                # Interpolate the estimated path using the original
                                # scene rather than the injected obstacle.
                                cx, cy, cz = cloud.T
                                bins = np.clip(np.rint(cx).astype(int) + 8, 0, 79)
                                counts = np.bincount(bins, minlength=80)
                                active = counts > 0
                                yy = (
                                    np.bincount(bins, weights=cy - sv, minlength=80)[
                                        active
                                    ]
                                    / counts[active]
                                )
                                zz = (
                                    np.bincount(bins, weights=cz - h, minlength=80)[
                                        active
                                    ]
                                    / counts[active]
                                )
                                nq = q[changed] @ R[f, :3, :3].T + R[f, :3, 3]
                                xx = np.flatnonzero(active) - 8
                                side[changed] = nq[:, 1] - np.interp(nq[:, 0], xx, yy)
                                height[changed] = nq[:, 2] - np.interp(nq[:, 0], xx, zz)
                    ix, F = desc(q, side, height)
                    if train:
                        target = y[ix]
                        use = (target > 0) | (rng.random(len(ix)) < 0.05)
                        wt = np.minimum(4, 1 + q[ix, 0] / 12)
                        X.append(F[use])
                        Y.append(target[use])
                        W.append(np.where(target[use], wt[use], 1.0))
                    else:
                        rows.append(F)
                        ids.append(lo + ix)
            if not train:
                prob = model.predict_proba(np.concatenate(rows))[:, 1]
                scores[np.concatenate(ids)] = np.clip(
                    np.rint(110 + 22 * np.log((prob + 1e-7) / (1 - prob + 1e-7))),
                    1,
                    255,
                )
                result.append(scores)
            cursor += len(p)
    if train:
        model = HistGradientBoostingClassifier(
            max_iter=230,
            max_leaf_nodes=31,
            min_samples_leaf=35,
            early_stopping=False,
            l2_regularization=3,
            random_state=409,
        )
        model.fit(np.concatenate(X), np.concatenate(Y), sample_weight=np.concatenate(W))
        joblib.dump(model, base / "augmodel")
    else:
        np.concatenate(result).tofile(base / (split + ".aug"))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(sys.argv[1])
