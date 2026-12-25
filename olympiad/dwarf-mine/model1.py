"""Train on the labeled scans and pack predictions in archive filename order."""

import argparse
import io
import zipfile

import joblib
import numpy as np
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
            for f in range(0, len(off) - 1, 4 if train else 1):
                lo, hi = off[f : f + 2]
                idx, X = features(p[lo:hi])
                if train:
                    y = labels[lo + idx]
                    use = (rng.random(len(y)) < 0.047) | (y > 0)
                    rows.append(X[use])
                    targets.append(y[use])
                elif len(idx):
                    prob = model.predict_proba(X)[:, 1]
                    mask[lo + idx] = np.rint(255 * prob).astype(np.uint8)
            if not train:
                masks.append(mask)
        if train:
            model = HistGradientBoostingClassifier(
                max_iter=170,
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
