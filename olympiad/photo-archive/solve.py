"""Usage: python3 solve.py fragment_album.zip submission.csv
Dependencies: numpy, scipy and Pillow.
"""

import argparse
import csv
import io
import zipfile
from pathlib import PurePosixPath

import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform


def visual_distances(archive, folder, rows):
    features = []
    for row in rows:

        def load(field):
            return Image.open(io.BytesIO(archive.read(folder + "/" + row[field])))

        im = load("image_path").convert("RGB")
        mask = load("mask_path").convert("L")
        box = mask.getbbox() or (0, 0, *im.size)
        im, mask = im.crop(box), mask.crop(box)
        # A fixed grid retains local colour, coarse texture and silhouette.
        rgb = np.asarray(im.resize((12, 12), Image.Resampling.BILINEAR)) / 255
        m = np.asarray(mask.resize((12, 12), Image.Resampling.BILINEAR)) / 255
        fg = np.asarray(im)[np.asarray(mask) > 127]
        if not len(fg):
            fg = np.asarray(im).reshape(-1, 3)
        colors = np.quantile(fg, [0.1, 0.3, 0.5, 0.7, 0.9], axis=0) / 255
        muted = rgb * (0.35 + 0.65 * m[:, :, None]) + colors[2] * 0.65 * (
            1 - m[:, :, None]
        )
        contrast = (muted - muted.mean(axis=(0, 1))) / (0.09 + muted.std())
        # Channel ratios distinguish e.g. leaves from grey upholstery at
        # different exposure levels. Gradient magnitudes describe texture.
        chroma = (colors - colors.mean(axis=1, keepdims=True)) / (
            0.12 + colors.mean(axis=1, keepdims=True)
        )
        gray = muted.mean(axis=2)
        grad = np.r_[
            np.abs(np.diff(gray, axis=0)).ravel(), np.abs(np.diff(gray, axis=1)).ravel()
        ]
        texture = np.quantile(grad, [0.3, 0.6, 0.85, 0.95])
        aspect = [np.log(im.width / im.height)]
        features.append(
            [
                muted,
                contrast,
                m,
                colors,
                chroma,
                texture,
                aspect,
                np.log(np.maximum(im.size, 1)),
            ]
        )
    cols = [np.array(col).reshape(len(rows), -1) for col in zip(*features)]
    distances = [pdist(col, "cityblock") / col.shape[1] for col in cols]
    rgb, contrast, mask, colors, chroma, texture, aspect, size = distances
    return squareform(
        2.3 * rgb
        + 0.19 * contrast
        + 0.66 * mask
        + 1.3 * colors
        + 0.70 * chroma
        + 1.4 * texture
        + 0.16 * np.minimum(aspect, 3)
        + 0.14 * np.minimum(size, 2)
    )


def microgroups(vis, left, right):
    dist = vis.copy()
    dist[left, right] = dist[right, left] = 10000
    tree = linkage(squareform(dist, checks=False), method="complete")
    return fcluster(tree, 0.43, criterion="distance") - 1


def reconstruct(vis, a, b, ds, rng):
    n = len(vis)
    affinity = vis.copy()
    affinity[a, b] = affinity[b, a] = np.inf
    np.fill_diagonal(affinity, np.inf)
    near = np.argsort(affinity, axis=1)[:, : min(n - 1, 10)]
    src = np.repeat(np.arange(n), near.shape[1])
    dst = near.ravel()
    val = affinity[src, dst]
    closest = np.min(affinity, axis=1)
    base = np.minimum(closest[src], closest[dst])
    base = np.where(np.isfinite(base), base, 0)
    weights = np.exp(-2 * val - 4 * np.maximum(0, val - base)) * 0.8
    u, v = np.r_[a, src], np.r_[b, dst]

    def run(start, radius, steps):
        def fun(flat):
            p = flat.reshape(n, 3)
            delta = p[u] - p[v]
            l2 = np.einsum("ij,ij->i", delta, delta)
            lengths = np.sqrt(l2[: len(a)] + 1e-12)
            err = lengths - ds
            s = 1 + l2[len(a) :] / radius**2
            # Saturating visual penalty allows visually identical distant objects.
            cost = 0.5 * (np.sum(err * err) + np.sum(weights * l2[len(a) :] / s))
            force = np.r_[err / lengths, weights / s**2]
            grad = (force[:, None] * delta).T
            diff = np.array(
                [
                    np.bincount(u, weights=x, minlength=n)
                    - np.bincount(v, weights=x, minlength=n)
                    for x in grad
                ]
            ).T
            return cost, diff.ravel()

        res = minimize(
            fun,
            start.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": steps, "ftol": 1e-9},
        )
        return res.x.reshape(n, 3), res.fun

    best_cost = np.inf
    for _ in range(4):
        start = rng.normal(size=(n, 3)) * np.median(ds) / 2
        for radius, steps in [(5, 80), (2, 90), (0.9, 130)]:
            start, cost = run(start, radius, steps)
        if cost < best_cost:
            best, best_cost = start, cost
    # Try other occupied locations for each observation, then relax jointly.
    edges = [[] for i in range(n)]
    for i, j, d in zip(a, b, ds):
        edges[i].append((j, d))
        edges[j].append((i, d))
    springs = [[] for i in range(n)]
    for i, j, w in zip(src, dst, weights):
        if w > 0:
            springs[i].append((j, w))
            springs[j].append((i, w))
    for radius in [1.4, 1.0, 0.75, 0.6]:
        for i in rng.permutation(n):
            if not edges[i] or not springs[i]:
                continue
            js, d = zip(*edges[i])
            ks, w = zip(*springs[i])
            choices = np.r_[i, near[i], rng.integers(n, size=30)]
            p = best[choices]
            pred = np.linalg.norm(p[:, None] - best[list(js)], axis=2)
            diff = p[:, None] - best[list(ks)]
            l2 = np.einsum("ijk,ijk->ij", diff, diff)
            costs = np.sum((pred - d) ** 2, axis=1) + np.sum(
                l2 / (1 + l2 / radius**2) * w, axis=1
            )
            best[i] = p[np.argmin(costs)]
        best, _ = run(best, radius, 120)
    if not np.isfinite(best).all():
        raise ArithmeticError("Reconstructed coordinates must be finite")
    return best


def classify(vis, left, right, distances, seed=27):
    if len(vis) < 2:
        return np.zeros(len(vis), dtype=int)
    if not len(distances):
        return microgroups(vis, left, right)
    reconstructions = [
        pdist(
            reconstruct(
                vis, left, right, distances, np.random.default_rng(seed + offset)
            )
        )
        for offset in (0, 50, 104)
    ]
    geo = squareform(np.median(reconstructions, axis=0))
    score = 0.72 * vis + 0.52 * geo
    # Even after averaging any two disjoint clusters, a measured pair
    # contributes more than the cut threshold.
    score[left, right] = score[right, left] = 2.0 * len(vis) ** 2
    tree = linkage(squareform(score, checks=False), method="average")
    return fcluster(tree, 1.01, criterion="distance") - 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    p.add_argument("output")
    args = p.parse_args()
    with (
        zipfile.ZipFile(args.archive) as archive,
        open(args.output, "w", newline="", encoding="utf-8") as out,
    ):
        writer = csv.writer(out)
        writer.writerow(["scene_id", "crop_id", "object_id"])
        for path in sorted(x for x in archive.namelist() if x.endswith("/crops.csv")):
            folder = str(PurePosixPath(path).parent)

            def rows(name):
                return list(
                    csv.DictReader(
                        io.StringIO(
                            archive.read(folder + "/" + name).decode("utf-8-sig")
                        )
                    )
                )

            crops = rows("crops.csv")
            ids = {row["crop_id"]: i for i, row in enumerate(crops)}
            edges = rows("distances.csv")
            a, b = [
                np.array([ids[e[key]] for e in edges], dtype=int)
                for key in ("crop_id_a", "crop_id_b")
            ]
            d = np.array([float(e["distance_m"]) for e in edges])
            labels = classify(visual_distances(archive, folder, crops), a, b, d)
            assert np.all(labels[a] != labels[b])
            scene = PurePosixPath(folder).name
            writer.writerows(
                (scene, row["crop_id"], int(k)) for row, k in zip(crops, labels)
            )
            print(scene, len(crops), len(set(labels)), flush=True)


if __name__ == "__main__":
    main()
