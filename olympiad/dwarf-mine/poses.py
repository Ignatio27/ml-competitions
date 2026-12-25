from pathlib import Path
import numpy as np, zipfile, io, sys
from scipy.spatial.transform import Rotation


def grid(p):
    x, y, z = p.T
    r = np.rint(8 - np.rad2deg(np.arctan2(z, np.hypot(x, y)))).astype(int)
    c = np.rint((40 - np.rad2deg(np.arctan2(y, x))) * (191 / 80)).astype(int)
    g = np.zeros((24, 192, 3), np.float32)
    g[r, c] = p
    return g


def normals(g):
    h = g[:, 2:] - g[:, :-2]
    v = g[2:] - g[:-2]
    n = np.cross(h[1:-1], v[:, 1:-1])
    den = np.linalg.norm(n, axis=2)
    valid = (
        (den > 0.0003)
        & (abs(h[1:-1, :, 0]) < 1.8)
        & (abs(v[:, 1:-1, 0]) < 4)
        & (g[1:-1, 1:-1, 0] > 0)
    )
    out = np.zeros_like(g)
    out[1:-1, 1:-1] = n / np.maximum(den, 0.00001)[:, :, None] * valid[:, :, None]
    return out


def register(p, g, n, prior):
    q = p[::4]
    T = prior.copy()
    for i in range(5):
        u = q @ T[:3, :3].T + T[:3, 3]
        x, y, z = u.T
        rr = np.clip(
            np.rint(8 - np.rad2deg(np.arctan2(z, np.hypot(x, y)))).astype(int), 0, 23
        )
        cc = np.clip(
            np.rint((40 - np.rad2deg(np.arctan2(y, x))) * (191 / 80)).astype(int),
            0,
            191,
        )
        dst = g[rr, cc]
        nor = n[rr, cc]
        err = np.einsum("ij,ij->i", dst - u, nor)
        mask = (
            (abs(err) < (0.12 if i > 1 else 0.35))
            & (abs(dst[:, 0] - x) < 2.2)
            & (np.linalg.norm(nor, axis=1) > 0.5)
        )
        u1 = u[mask]
        nn = nor[mask]
        e = err[mask]
        A = np.column_stack((np.cross(u1, nn), nn))
        w = 1 / np.maximum(1, abs(e) / 0.018)
        update = np.linalg.solve(
            (A.T * w) @ A + np.diag([2, 2, 2, 0.8, 1, 1]), (A.T * w) @ e
        )
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(update[:3]).as_matrix()
        D[:3, 3] = update[3:]
        T = D @ T
    return T


def poses(p, o):
    g = grid(p[o[0] : o[1]])
    prior = np.eye(4)
    prior[0, 3] = 0.55
    out = [np.eye(4)]
    for lo, hi in zip(o[1:-1], o[2:]):
        q = p[lo:hi]
        T = register(q, g, normals(g), prior)
        prior = T
        g = grid(q)
        out.append(out[-1] @ T)
    return np.array(out)


if __name__ == "__main__":
    split = sys.argv[1]
    base = Path("./poses") / split
    base.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(Path("dwarf_mine_dataset.zip")) as a:
        for name in sorted(
            n for n in a.namelist() if n.startswith(split + "/") and n.endswith(".npz")
        ):
            dst = base / (Path(name).stem + ".npy")
            if dst.exists():
                continue
            d = np.load(io.BytesIO(a.read(name)))
            T = poses(d["points"], d["frame_offsets"])
            np.save(dst, T)
