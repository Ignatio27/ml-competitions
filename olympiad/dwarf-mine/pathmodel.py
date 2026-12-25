import numpy as np, zipfile, io, sys, joblib
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from poses import poses

base = Path(".")
ticks = np.arange(-6, 63)


def geometry(cloud, ego):
    x, y, z = cloud.T
    bins = np.clip(np.rint(x).astype(int) + 6, 0, len(ticks) - 1)
    order = np.argsort(bins)
    breaks = np.searchsorted(bins[order], np.arange(len(ticks) + 1))
    rows = np.full((len(ticks), 17), np.nan)
    for j, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
        if b - a < 3:
            continue
        ix = order[a:b]
        yy = y[ix]
        zz = z[ix]
        low = np.quantile(zz, 0.07)
        at = zz < (low + 1.15)
        rows[j] = [
            *np.quantile(yy, [0.005, 0.05, 0.2, 0.5, 0.8, 0.95, 0.995]),
            *np.quantile(zz, [0.005, 0.07, 0.25, 0.5, 0.75, 0.98]),
            *np.quantile(yy[at], [0.05, 0.5, 0.95]),
            np.log1p(len(ix)),
        ]
    for k in range(rows.shape[1]):
        ok = np.isfinite(rows[:, k])
        rows[:, k] = np.interp(ticks, ticks[ok], rows[ok, k]) if ok.any() else 0
    horizon = (rows[:, 0] + rows[:, 6]) / 2
    # Infer current curvature and grade change from the observed cart motion.
    dx = ego[-1, 0] - ego[0, 0]
    curv = (ego[0, 1] + ego[-1, 1]) / (0.1 + 0.5 * (ego[0, 0] ** 2 + ego[-1, 0] ** 2))
    pitch = (ego[0, 2] + ego[-1, 2]) / (0.1 + 0.5 * (ego[0, 0] ** 2 + ego[-1, 0] ** 2))
    cols = [ticks, curv * ticks**2, pitch * ticks**2, np.full(len(ticks), dx)]
    for s in (-12, -6, -3, 0, 3, 6, 12):
        reg = rows[np.clip(np.arange(len(ticks)) + s, 0, len(ticks) - 1)]
        cols.extend(reg.T)
    return np.column_stack(cols), horizon, rows[:, 7]


def sequences(split):
    with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as a:
        for name in sorted(
            n for n in a.namelist() if n.startswith(split + "/") and n.endswith(".npz")
        ):
            d = np.load(io.BytesIO(a.read(name)))
            yield Path(name).stem, d["points"], d["frame_offsets"]


def clip_cloud(p, o, T):
    inv = np.linalg.inv(T[4])
    R = inv @ T
    return np.concatenate(
        [
            np.einsum("ij,nj->ni", r[:3, :3], p[lo:hi]) + r[:3, 3]
            for r, lo, hi in zip(R, o[:-1], o[1:])
        ]
    ), R


def train():
    X = []
    Y = []
    for name, p, o in sequences("train"):
        T = np.load(base / "poses/train" / (name + ".npy"))
        road = T[:, :3, 3] - 0.85 * T[:, :3, 2]
        for b in range(0, len(T), 10):
            cloud, R = clip_cloud(p, o[b : b + 11], T[b : b + 10])
            mid = b + 4
            true = (road - T[mid, :3, 3]) @ T[mid, :3, :3]
            true = true[max(0, b - 35) :]
            # Stop before the line of sight folds back on itself.
            end = np.flatnonzero(np.diff(true[:, 0]) < -0.12)
            if len(end):
                true = true[: end[0] + 1]
            true = true[np.r_[True, np.diff(true[:, 0]) > 0.015]]
            if len(true) < 4:
                continue
            keep = (
                (ticks >= true[:, 0].min()) & (ticks < true[:, 0].max()) & (ticks >= 0)
            )
            if not keep.any():
                continue
            for sign in (-1, 1):
                mult = np.array([1, sign, 1])
                feat, cy, cz = geometry(cloud * mult, R[:, :3, 3] * mult)
                target = np.column_stack(
                    [
                        sign * np.interp(ticks, true[:, 0], true[:, 1]) - cy,
                        np.interp(ticks, true[:, 0], true[:, 2]) - cz,
                    ]
                )
                X.append(feat[keep])
                Y.append(target[keep])
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    model = []
    for j in range(2):
        m = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=250,
            min_samples_leaf=30,
            max_leaf_nodes=31,
            early_stopping=False,
            random_state=179,
        )
        m.fit(X, Y[:, j])
        model.append(m)
    joblib.dump(model, base / "road.joblib")


def predict(split):
    model = joblib.load(base / "road.joblib")
    out = []
    for name, p, o in sequences(split):
        sc = np.zeros((len(p), 2), np.float16)
        for b in range(0, len(o) - 1, 10):
            off = o[b : b + 11]
            T = poses(p, off)
            cloud, R = clip_cloud(p, off, T)
            x, y, z = cloud.T
            ys = []
            zs = []
            for sign in (-1, 1):
                mult = np.array([1, sign, 1])
                feat, cy, cz = geometry(cloud * mult, R[:, :3, 3] * mult)
                ys.append(sign * (cy + model[0].predict(feat)))
                zs.append(cz + model[1].predict(feat))
            axis = gaussian_filter1d(np.mean(ys, axis=0), 1.25)
            floor = gaussian_filter1d(np.mean(zs, axis=0), 1.25)
            # Use measured ego poses inside the part of the path traversed in this clip.
            road = R[:, :3, 3] - 0.85 * R[:, :3, 2]
            w = np.clip((road[-1, 0] + 2 - ticks) / 2, 0, 1)
            axis = (1 - w) * axis + w * np.interp(ticks, road[:, 0], road[:, 1])
            floor = (1 - w) * floor + w * np.interp(ticks, road[:, 0], road[:, 2])
            side = (y - np.interp(x, ticks, axis)) / np.sqrt(
                1 + np.interp(x, ticks, np.gradient(axis)) ** 2
            )
            height = z - np.interp(x, ticks, floor)
            sc[off[0] : off[-1]] = np.column_stack([side, height])
        out.append(sc)
    np.concatenate(out).tofile(base / (split + ".road"))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1] == "train":
            train()
        else:
            predict(sys.argv[1])
