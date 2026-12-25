import sys, zipfile, io
from pathlib import Path
import joblib
import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter1d, gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from pathmodel import base, ticks, clip_cloud, geometry
from poses import poses


def initial(cloud, R, model):
    y = []
    z = []
    for sign in (-1, 1):
        mult = np.array([1, sign, 1])
        F, cy, cz = geometry(cloud * mult, R[:, :3, 3] * mult)
        y.append(sign * (cy + model[0].predict(F)))
        z.append(cz + model[1].predict(F))
    return gaussian_filter1d(np.mean(y, axis=0), 1.25), gaussian_filter1d(
        np.mean(z, axis=0), 1.25
    )


def features(cloud, axis, floor):
    x, y, z = cloud.T
    gain = np.hypot(1, np.gradient(axis))
    side = (y - np.interp(x, ticks, axis)) / np.interp(x, ticks, gain)
    h = z - np.interp(x, ticks, floor)
    i = np.clip(np.rint(x).astype(int) + 6, 0, len(ticks) - 1)
    j = np.clip(np.rint(side / 0.16).astype(int) + 40, 0, 80)
    shape = (len(ticks), 81)
    idx = i * 81 + j
    size = len(ticks) * 81
    lo = np.full(shape, 3.0)
    np.minimum.at(lo, (i, j), np.clip(h, -2, 3))
    low = np.abs(h) < 0.7
    count = np.bincount(idx[low], minlength=size).reshape(shape)
    sums = np.bincount(idx[low], weights=h[low], minlength=size).reshape(shape)
    sq = np.bincount(idx[low], weights=h[low] ** 2, minlength=size).reshape(shape)
    cols = [ticks, axis, floor, np.gradient(axis), np.gradient(floor)]
    for win in (3, 9):
        cnt = uniform_filter1d(count.astype(float), win, axis=0)
        m = uniform_filter1d(sums, win, axis=0) / np.maximum(cnt, 1e-10)
        std = np.sqrt(
            np.maximum(
                0, uniform_filter1d(sq, win, axis=0) / np.maximum(cnt, 1e-10) - m**2
            )
        )
        # Relative height and return density at the predicted rail, ballast and tunnel walls.
        for arr in (minimum_filter(lo, size=(win, 3)), m, std, np.log1p(cnt)):
            cols.extend(
                arr[
                    :,
                    40
                    + np.array(
                        [
                            -34,
                            -25,
                            -18,
                            -12,
                            -8,
                            -5,
                            -3,
                            -2,
                            -1,
                            0,
                            1,
                            2,
                            3,
                            5,
                            8,
                            12,
                            18,
                            25,
                            34,
                        ]
                    ),
                ].T
            )
    return np.column_stack(cols).astype("f4")


def anchors(R):
    road = R[:, :3, 3] - 0.85 * R[:, :3, 2]
    w = np.clip((road[-1, 0] + 2 - ticks) / 2, 0, 1)
    return (
        w,
        np.interp(ticks, road[:, 0], road[:, 1]),
        np.interp(ticks, road[:, 0], road[:, 2]),
    )


def run(split):
    train = split == "train"
    reg = joblib.load(base / "road.joblib")
    if not train:
        models = joblib.load(base / "refinemodel")
    rng = np.random.default_rng(173)
    xs = []
    ys = []
    outputs = []
    with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as ar:
        for name in sorted(
            k for k in ar.namelist() if k.startswith(split + "/") and k.endswith(".npz")
        ):
            d = np.load(io.BytesIO(ar.read(name)))
            p, o = d["points"], d["frame_offsets"]
            if train:
                T = np.load(base / "poses/train" / (Path(name).stem + ".npy"))
                road = T[:, :3, 3] - 0.85 * T[:, :3, 2]
            result = np.zeros((len(p), 2), np.float16)
            for b in range(0, len(o) - 1, 10):
                off = o[b : b + 11]
                traj = T[b : b + 10] if train else poses(p, off)
                cloud, R = clip_cloud(p, off, traj)
                axis, floor = initial(cloud, R, reg)
                w, ay, az = anchors(R)
                axis = axis * (1 - w) + ay * w
                floor = floor * (1 - w) + az * w
                if train:
                    true = (road[b:] - T[b + 4, :3, 3]) @ T[b + 4, :3, :3]
                    end = np.flatnonzero(np.diff(true[:, 0]) < -0.06)
                    if len(end):
                        true = true[: end[0] + 1]
                    true = true[np.r_[True, np.diff(true[:, 0]) > 0.015]]
                    valid = (ticks >= 0) & (ticks < true[-1, 0])
                    if not valid.any():
                        continue
                    for sign in (-1, 1):
                        a = axis * sign
                        r = floor.copy()
                        a += rng.normal() * np.minimum(1.3, 0.05 + 0.018 * abs(ticks))
                        r += rng.normal() * np.minimum(0.6, 0.025 + 0.009 * abs(ticks))
                        F = features(cloud * [1, sign, 1], a, r)
                        target = np.column_stack(
                            [
                                sign * np.interp(ticks, true[:, 0], true[:, 1]) - a,
                                np.interp(ticks, true[:, 0], true[:, 2]) - r,
                            ]
                        )
                        xs.append(F[valid])
                        ys.append(target[valid])
                else:
                    ac = []
                    fc = []
                    for sign in (-1, 1):
                        F = features(cloud * [1, sign, 1], axis * sign, floor)
                        ac.append(sign * models[0].predict(F))
                        fc.append(models[1].predict(F))
                    axis += (1 - w) * gaussian_filter1d(np.mean(ac, axis=0), 1.1)
                    floor += (1 - w) * gaussian_filter1d(np.mean(fc, axis=0), 1.1)
                    x, y, z = cloud.T
                    side = (y - np.interp(x, ticks, axis)) / np.interp(
                        x, ticks, np.hypot(1, np.gradient(axis))
                    )
                    result[off[0] : off[-1]] = np.column_stack(
                        [side, z - np.interp(x, ticks, floor)]
                    )
            if not train:
                outputs.append(result)
    if train:
        X = np.concatenate(xs)
        Y = np.concatenate(ys)
        models = []
        for k in (0, 1):
            m = HistGradientBoostingRegressor(
                max_iter=220,
                max_leaf_nodes=24,
                early_stopping=False,
                loss="absolute_error",
                random_state=173,
            )
            m.fit(X, Y[:, k])
            models.append(m)
        joblib.dump(models, base / "refinemodel")
    else:
        np.concatenate(outputs).tofile(base / (split + ".refine"))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(sys.argv[1])
