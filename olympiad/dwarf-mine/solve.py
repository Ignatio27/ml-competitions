"""Train on the labeled scans and pack predictions in archive filename order."""

import argparse
import io
import zipfile

import joblib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import maximum_filter1d, median_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


def profile(values, bins, mode):
    low = mode == "min"
    out = np.full(61, np.inf if low else -np.inf)
    (np.minimum.at if low else np.maximum.at)(out, bins, values)
    ok = np.isfinite(out)
    if not ok.any():
        return np.zeros(61)
    return np.interp(np.arange(61), np.flatnonzero(ok), out[ok])


def rail_features(p, depth, rr, cc, idx):
    x, y, z = p.T
    h = np.full_like(depth, -10)
    h[rr, cc] = z
    residual = h - median_filter(h, size=(1, 9))
    bump = residual[rr, cc]
    possible = (bump > 0.025) & (bump < 0.17) & (rr > 8) & (abs(y) < 0.8 + 0.03 * x * x)
    anchors = [(0.0, 0.0, -0.77), (1.0, 0.0, -0.77)]
    for ring in range(23, 8, -1):
        rows = p[possible & (rr == ring)]
        if len(rows) < 2:
            continue
        ax, ay, az = anchors[-1]
        bx, by, bz = anchors[-2]
        slope = (ay - by) / max(ax - bx, 0.5)
        grade = (az - bz) / max(ax - bx, 0.5)
        xx, yy, zz = rows.T
        adj = yy - slope * (xx - ax)
        gauge = adj[:, None] - adj
        dist = abs(xx[:, None] - xx)
        # Each row scans both rail heads at approximately the same range.
        u, v = np.nonzero(
            (abs(gauge - 0.60 * np.hypot(1, slope)) < 0.08)
            & (dist < 0.5 + 0.055 * xx)
            & (abs(zz[:, None] - zz) < 0.075)
        )
        if not len(u):
            continue
        px, py, pz = (rows[u] + rows[v]).T / 2
        delta = px - ax
        lateral = abs(py - ay - slope * delta)
        vertical = abs(pz - az - grade * delta)
        cost = lateral / (0.085 + 0.019 * delta**2) + vertical / (
            0.095 + 0.009 * delta**2
        )
        cost += abs(gauge[u, v] - 0.60 * np.hypot(1, slope)) / 0.10 + dist[u, v] / (
            0.65 + 0.07 * px
        )
        cost[
            (delta < 0.1)
            | (abs(py) > 0.1 + 0.024 * px**2)
            | (abs(pz + 0.77) > 0.12 + 0.008 * px**2)
        ] = 100
        j = cost.argmin()
        if cost[j] < 2.7:
            anchors.append((px[j], py[j], pz[j]))
    px, py, pz = np.asarray(anchors).T
    at = x[idx]
    beyond = np.maximum(0, at - px[-1])
    # A wider baseline stabilizes the tangent for extrapolation.
    j = max(0, np.searchsorted(px, px[-1] - 3) - 1)
    slope = (py[-1] - py[j]) / (px[-1] - px[j])
    grade = (pz[-1] - pz[j]) / (px[-1] - px[j])
    cy = np.interp(at, px, py) + slope * beyond
    cz = np.interp(at, px, pz) + grade * beyond
    return [
        abs(y[idx] - cy),
        z[idx] - cz,
        beyond,
        abs(slope) * beyond,
        abs(y[idx] - (cy + slope / px[-1] * beyond**2 * 0.5)),
        z[idx] - (cz + grade / px[-1] * beyond**2 * 0.5),
    ]


def features(p):
    x, y, z = p.T
    bins = np.clip(np.rint(x).astype(int), 0, 60)
    left = profile(y, bins, "max")
    right = profile(y, bins, "min")
    centre = median_filter((left + right) / 2, size=5)
    inside = np.abs(y - centre[bins]) < 2.4
    floor = profile(z[inside], bins[inside], "min")
    floor[:3] = -0.91
    floor = median_filter(floor, size=3)
    offset = y - np.interp(x, np.arange(61), centre)
    height = z - np.interp(x, np.arange(61), floor)
    keep = (
        (np.abs(y) < 0.9 + 0.022 * x * x)
        & (np.abs(offset) < 6)
        & (z > -1.2 - 0.15 * x)
        & (z < 0.7 + 0.16 * x)
        & ((height > 0.075) | (x < 5) | (x > 14))
        & (height < 4.5)
    )
    idx = np.flatnonzero(keep)
    r = np.rint(8 - np.rad2deg(np.arctan2(z, np.hypot(x, y)))).astype(int)
    c = np.rint((40 - np.rad2deg(np.arctan2(y, x))) * (191 / 80)).astype(int)
    depth = np.zeros((24, 192), dtype=np.float32)
    depth[r, c] = x
    rr, cc = r[idx], c[idx]
    xx = x[idx]
    cols = [
        xx,
        abs(y[idx]),
        z[idx],
        abs(offset[idx]),
        height[idx],
        r[idx],
        abs(y[idx]) / (0.5 + xx**2 * 0.003),
        np.minimum(left[bins[idx]] - y[idx], y[idx] - right[bins[idx]]),
    ]
    for size in (3, 7, 17, 35):
        high = maximum_filter1d(depth, size, axis=1)
        cols.append(high[rr, cc] - xx)
    for shift in (1, 3, 8, 16):
        a = depth[rr, np.maximum(cc - shift, 0)] - xx
        b = depth[rr, np.minimum(cc + shift, 191)] - xx
        cols.extend([np.minimum(a, b), np.maximum(a, b)])
    for shift in (-3, -1, 1, 3):
        cols.append(depth[np.clip(rr + shift, 0, 23), cc] - xx)
    # Compare an echo to the floor range along nearby scan columns.
    for dr in (0, 1, -1):
        row = np.clip(rr + dr, 0, 23)
        a = depth[row, np.maximum(cc - 4, 0)] - xx
        b = depth[row, np.minimum(cc + 4, 191)] - xx
        cols.extend([np.minimum(a, b), np.maximum(a, b)])
    # Estimate local ground elevation even where an obstacle hides the floor.
    terrain = profile(z, bins, "min")
    for k in range(1, 61):
        terrain[k] = min(terrain[k], terrain[k - 1] + 0.18)
    for k in range(59, -1, -1):
        terrain[k] = min(terrain[k], terrain[k + 1] + 0.18)
    cols.extend(
        [
            z[idx] - terrain[bins[idx]],
            height[idx] - z[idx],
            np.maximum(left[bins[idx]] - y[idx], y[idx] - right[bins[idx]]),
            abs(y[idx] - centre[np.maximum(0, bins[idx] - 4)]),
            abs(y[idx] - centre[np.minimum(60, bins[idx] + 4)]),
        ]
    )
    # Group neighboring echoes into surfaces. Bridge missing angular samples
    # only when their ranges are consistent with the same physical surface.
    grid = np.full(depth.shape, -1, dtype=np.int32)
    grid[r, c] = np.arange(len(p))
    sources, dests = [], []
    for dr, dc in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 1), (1, -1)):
        ai = grid[: 24 - dr or None, max(0, -dc) : 192 - max(0, dc)]
        bi = grid[dr:, max(0, dc) : 192 - max(0, -dc)]
        ok = (ai >= 0) & (bi >= 0)
        a, b = ai[ok], bi[ok]
        connected = abs(x[a] - x[b]) < 0.13 + (0.014 * abs(dc) + 0.031 * dr) * x[a]
        sources.append(a[connected])
        dests.append(b[connected])
    a, b = np.concatenate(sources), np.concatenate(dests)
    graph = coo_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(len(p), len(p)))
    n, ids = connected_components(graph, directed=False)
    grp = ids[idx]
    counts = np.bincount(ids)
    cols.append(np.log1p(counts[grp]))
    for v in (x, y, z):
        top = np.full(n, -np.inf)
        bottom = np.full(n, np.inf)
        np.maximum.at(top, ids, v)
        np.minimum.at(bottom, ids, v)
        cols.extend(
            [(top - bottom)[grp], np.minimum(v[idx] - bottom[grp], top[grp] - v[idx])]
        )
    for shift in (1, 2, 4):
        # Curvature along a horizontal scan distinguishes compact objects
        # from a continuous wall at the same distance.
        a = depth[rr, np.maximum(cc - shift, 0)]
        b = depth[rr, np.minimum(cc + shift, 191)]
        cols.append(abs(a + b - 2 * xx))
    cols.extend(rail_features(p, depth, r, c, idx))
    return idx, np.column_stack(cols).astype(np.float32)


def run(args):
    rng = np.random.default_rng(327)
    train = args.split == "train"
    rows, targets, masks = [], [], []
    if not train:
        model = joblib.load(args.model)
    with zipfile.ZipFile(args.archive) as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if n.startswith(args.split + "/") and n.endswith(".npz")
        )
        for name in names:
            with np.load(io.BytesIO(archive.read(name))) as raw:
                p, off = raw["points"], raw["frame_offsets"]
                if train:
                    labels = raw["labels"]
            mask = np.zeros(len(p), np.uint8)
            for f in range(0, len(off) - 1, 3 if train else 1):
                lo, hi = off[f : f + 2]
                idx, X = features(p[lo:hi])
                if train:
                    y = labels[lo + idx]
                    use = (rng.random(len(y)) < 0.08) | (y > 0)
                    rows.append(X[use])
                    targets.append(y[use])
                elif len(idx):
                    prob = model.predict_proba(X)[:, 1]
                    mask[lo + idx] = np.rint(255 * prob).astype(np.uint8)
            if not train:
                masks.append(mask)
        if train:
            model = HistGradientBoostingClassifier(
                max_iter=220,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=2,
                early_stopping=False,
                random_state=327,
            )
            model.fit(np.concatenate(rows), np.concatenate(targets))
            joblib.dump(model, args.model)
        else:
            scores = np.concatenate(masks)
            if args.scores:
                scores.tofile(args.scores)
            np.packbits(scores >= args.threshold, bitorder="little").tofile(args.output)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("archive")
    a.add_argument("split", choices=["train", "val", "test"])
    a.add_argument("--model", default="model.joblib")
    a.add_argument("--scores")
    a.add_argument("--threshold", type=int, default=248)
    a.add_argument("--output", default="predictions.bin")
    with threadpool_limits(limits=2):
        run(a.parse_args())
