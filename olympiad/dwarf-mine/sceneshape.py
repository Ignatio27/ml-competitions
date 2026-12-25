import numpy as np, io, sys, zipfile, joblib
from pathlib import Path
from scipy.ndimage import minimum_filter, maximum_filter1d
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from pathmodel import base, ticks, clip_cloud, gaussian_filter1d
from poses import poses
from volume import voxelize
from refine import initial, anchors, features


def axes(cloud, R, reg, ref):
    axis, floor = initial(cloud, R, reg)
    w, ay, az = anchors(R)
    axis = axis * (1 - w) + ay * w
    floor = floor * (1 - w) + az * w
    ac = []
    fc = []
    for sign in (-1, 1):
        F = features(cloud * [1, sign, 1], axis * sign, floor)
        ac.append(sign * ref[0].predict(F))
        fc.append(ref[1].predict(F))
    axis += (1 - w) * gaussian_filter1d(np.mean(ac, axis=0), 1.1)
    floor += (1 - w) * gaussian_filter1d(np.mean(fc, axis=0), 1.1)
    return axis, floor


def render(cloud, R, off, future, labels, rng):
    origins = np.repeat(R[:, :3, 3], np.diff(off), axis=0)
    vec = cloud - origins
    ranges = np.linalg.norm(vec, axis=1)
    unit = vec / ranges[:, None]
    changed = np.zeros(len(cloud), bool)
    road = future[:, :3, 3] - 0.85 * future[:, :3, 2]
    for target_range in rng.uniform(3, 55, 14):
        candidates = np.flatnonzero(
            (abs(road[:, 0] - target_range) < 1) & (abs(road[:, 1]) < 0.72 * road[:, 0])
        )
        if not len(candidates):
            continue
        j = rng.choice(candidates)
        basis = future[j, :3, :3]
        radius = np.exp(
            rng.uniform(np.log([0.08, 0.09, 0.065]), np.log([0.9, 0.95, 1.1]))
        )
        lateral = rng.uniform(-1.55, 1.55)
        height = radius[2] if rng.random() < 0.52 else rng.uniform(0.02, 1.45)
        center = road[j] + basis @ np.array([0, lateral, height])
        # Cull rays outside a sphere enclosing the primitive.
        delta = center - origins
        along = np.einsum("ij,ij->i", delta, unit)
        norm2 = np.einsum("ij,ij->i", delta, delta)
        idx = np.flatnonzero(
            (along > 0) & (norm2 - along**2 < radius @ radius) & (along < ranges + 2)
        )
        if not len(idx):
            continue
        origin = (origins[idx] - center) @ basis
        direction = unit[idx] @ basis
        if rng.random() < 0.5:
            with np.errstate(divide="ignore"):
                aa = (-radius - origin) / direction
                bb = (radius - origin) / direction
            dist = np.minimum(aa, bb).max(axis=1)
            hit = np.maximum(aa, bb).min(axis=1) >= dist
        else:
            v = direction / radius
            u = origin / radius
            A = (v * v).sum(1)
            B = (v * u).sum(1)
            D = B**2 - A * ((u * u).sum(1) - 1)
            dist = (-B - np.sqrt(np.maximum(D, 0))) / A
            hit = D >= 0
        hit &= (dist > 0) & (dist < ranges[idx]) & (dist < 60)
        if not hit.any():
            continue
        where = idx[hit]
        loc = origin[hit] + dist[hit, None] * direction[hit]
        labels[where] = (
            (abs(loc[:, 1] + lateral) < 0.55)
            & (loc[:, 2] + height > 0.16)
            & (loc[:, 2] + height < 1.15)
        )
        ranges[where] = dist[hit] + rng.normal(0, 0.009 + 0.0002 * dist[hit])
        changed[where] = True
    cloud[changed] = origins[changed] + unit[changed] * ranges[changed, None]
    return ranges


def echo(q, depths):
    x, y, z = q.T
    rr = np.rint(8 - np.rad2deg(np.arctan2(z, np.hypot(x, y)))).astype(int)
    cc = np.rint((40 - np.rad2deg(np.arctan2(y, x))) * 191 / 80).astype(int)
    xx = depths * x / np.linalg.norm(q, axis=1)
    grid = np.zeros((24, 192), np.float32)
    grid[rr, cc] = xx
    a = np.roll(grid, 1, 1)
    b = np.roll(grid, -1, 1)
    grid = np.where((grid == 0) & (a > 0) & (b > 0), (a + b) / 2, grid)
    grid[grid == 0] = 60
    cols = []
    for span in (3, 9, 21):
        left = maximum_filter1d(grid, span, axis=1, origin=span // 2)[rr, cc] - xx
        right = maximum_filter1d(grid, span, axis=1, origin=-(span // 2))[rr, cc] - xx
        cols.extend([np.minimum(left, right), np.maximum(left, right)])
    for dy in (-1, 1):
        cols.append(grid[np.clip(rr + dy, 0, 23), cc] - xx)
    return np.clip(np.column_stack(cols), -12, 16)


def shape(cloud, side, h, echoes, labels, rng):
    v, inv, n = voxelize(cloud, 0.105)

    def avg(a):
        return np.bincount(inv, weights=a) / n

    sv = avg(side)
    hv = avg(h)
    keep = (abs(sv) < 3.0) & (hv > -0.65) & (hv < 2.6)
    if labels is not None:
        fraction = avg(labels)
        keep &= (fraction > 0.01) | (rng.random(len(v)) < 0.052)
    ids = np.flatnonzero(keep)
    d, neighbor = cKDTree(v).query(v[ids], k=40)
    cols = [
        abs(sv[ids]),
        hv[ids],
        v[ids, 0],
        np.log1p(n[ids]),
        abs(v[ids, 1]),
        v[ids, 2],
    ]
    for k in (7, 20, 40):
        q = v[neighbor[:, :k]] - v[ids, None]
        m = q.mean(axis=1)
        centered = q - m[:, None]
        e, V = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered) / k)
        cols.extend(
            [
                d[:, k - 1],
                *abs(m).T,
                *np.ptp(q, axis=1).T,
                *np.sqrt(np.maximum(e, 0)).T,
                *abs(V[:, :, 0]).T,
                q[:, :, 2].min(axis=1),
                q[:, :, 2].max(axis=1),
            ]
        )
    for signal in echoes.T:
        agg = avg(signal)
        cols.extend(
            [agg[ids], agg[neighbor[:, :7]].mean(axis=1), agg[neighbor].mean(axis=1)]
        )
    xy = np.floor((v[:, :2] - v[:, :2].min(axis=0)) / [0.4, 0.25]).astype(int)
    floor = np.full(tuple(xy.max(axis=0) + 1), np.inf)
    np.minimum.at(floor, tuple(xy.T), v[:, 2])
    for window in [(3, 5), (9, 5), (5, 15), (17, 15)]:
        low = minimum_filter(floor, size=window)
        cols.append(v[ids, 2] - low[tuple(xy[ids].T)])
    F = np.column_stack(cols).astype("f4")
    if labels is not None:
        return F, fraction[ids] > 0.50
    lookup = np.full(len(v), -1, np.int32)
    lookup[ids] = np.arange(len(ids))
    return F, lookup[inv]


def run(split):
    train = split == "train"
    X = []
    Y = []
    W = []
    out = []
    rng = np.random.default_rng(493)
    reg = joblib.load(base / "road.joblib")
    ref = joblib.load(base / "refinemodel")
    if not train:
        model = joblib.load(base / "shapemodel")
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
            for b in range(0, len(o) - 1, 10):
                off = o[b : b + 11]
                lo, hi = off[[0, -1]]
                if train and b % 30 == 20:
                    continue
                traj = T[b : b + 10] if train else poses(p, off)
                cloud, R = clip_cloud(p, off, traj)
                axis, floor = axes(cloud, R, reg, ref)
                labels_clip = labels[lo:hi].copy() if train else None
                if train and b % 30 == 10:
                    ranges = render(
                        cloud, R, off, np.linalg.inv(T[b + 4]) @ T[b:], labels_clip, rng
                    )
                else:
                    ranges = np.linalg.norm(p[lo:hi], axis=1)
                x, y, z = cloud.T
                side = (y - np.interp(x, ticks, axis)) / np.interp(
                    x, ticks, np.hypot(1, np.gradient(axis))
                )
                height = z - np.interp(x, ticks, floor)
                echoes = np.concatenate(
                    [
                        echo(p[a:c], ranges[a - lo : c - lo])
                        for a, c in zip(off[:-1], off[1:])
                    ]
                )
                F, idx = shape(cloud, side, height, echoes, labels_clip, rng)
                if train:
                    X.append(F)
                    Y.append(idx)
                    W.append(
                        np.where(idx, 1 + np.minimum(3, np.maximum(F[:, 2], 0) / 12), 1)
                    )
                elif len(F):
                    prob = model.predict_proba(F)[:, 1]
                    s = np.clip(
                        np.rint(110 + 22 * np.log((prob + 1e-7) / (1 - prob + 1e-7))),
                        1,
                        255,
                    )
                    ok = idx >= 0
                    scores[lo:hi][ok] = s[idx[ok]]
            if not train:
                out.append(scores)
    if train:
        m = HistGradientBoostingClassifier(
            max_iter=240,
            max_leaf_nodes=31,
            min_samples_leaf=35,
            early_stopping=False,
            l2_regularization=3,
            random_state=493,
        )
        m.fit(np.concatenate(X), np.concatenate(Y), sample_weight=np.concatenate(W))
        joblib.dump(m, base / "shapemodel")
    else:
        np.concatenate(out).tofile(base / (split + ".shape"))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(sys.argv[1])
