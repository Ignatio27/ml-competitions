"""Run with: python3 check.py fragment_album.zip submission.csv"""

import argparse
import csv
import io
import zipfile
from pathlib import PurePosixPath

import numpy as np
from scipy.spatial.distance import pdist, squareform

from solve import classify, visual_distances


def pairwise_f1(expected, actual):
    i, j = np.triu_indices(len(expected), 1)
    same = expected[i] == expected[j]
    predicted = actual[i] == actual[j]
    return 2 * np.count_nonzero(same & predicted) / (same.sum() + predicted.sum())


def synthetic(seed, twins, separation):
    rng = np.random.default_rng(seed)
    objects = 9
    labels = np.repeat(np.arange(objects), 7)
    centers = rng.normal(size=(objects, 3)) * 3
    centers[1] = centers[0] + [separation, 0, 0]
    prototypes = rng.normal(size=(objects, 12)) * 0.30
    if twins:
        prototypes[1] = prototypes[0]
    features = prototypes[labels] + rng.normal(size=(len(labels), 12)) * 0.04
    observed = centers[labels] + rng.normal(size=(len(labels), 3)) * 0.1
    i, j = np.triu_indices(len(labels), 1)
    distinct = np.flatnonzero(labels[i] != labels[j])
    chosen = rng.choice(distinct, 2 * len(labels), replace=False)
    a, b = i[chosen], j[chosen]
    distances = np.linalg.norm(observed[a] - observed[b], axis=1)
    result = classify(squareform(pdist(features)), a, b, distances)
    assert np.all(result[a] != result[b])
    return pairwise_f1(labels, result)


def check_synthetic():
    for name, twins, gap in [
        ("distinct", False, 2),
        ("distant twins", True, 5),
        ("nearby twins", True, 0.05),
    ]:
        scores = [synthetic(seed, twins, gap) for seed in range(8)]
        print(f"{name}, 8 seeds: mean F1 = {np.mean(scores):.4f}")

    # Identical images, two observed distances. Both ground truths fit.
    a, b = np.array([0, 2]), np.array([1, 3])
    result = classify(np.zeros((4, 4)), a, b, np.array([2.0, 2.0]))
    scores = [
        pairwise_f1(np.array(labels), result) for labels in ([0, 1, 0, 1], [0, 1, 1, 0])
    ]
    assert min(scores) < 1 and np.all(result[a] != result[b])
    print("Ambiguous example, F1 under the two possible labels:", scores)


def check_archive(archive_path, output_path):
    with open(output_path, encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == ["scene_id", "crop_id", "object_id"]
        result = {}
        for row in reader:
            key = row["scene_id"], row["crop_id"]
            assert key not in result
            label = int(row["object_id"])
            assert 0 <= label < 2**64
            result[key] = label

    edge_count = 0
    withheld = 0
    wrong = 0
    expected = set()
    with zipfile.ZipFile(archive_path) as archive:
        paths = sorted(
            path for path in archive.namelist() if path.endswith("/crops.csv")
        )
        for path in paths:
            folder = str(PurePosixPath(path).parent)
            scene = PurePosixPath(folder).name

            def table(name):
                data = archive.read(folder + "/" + name).decode("utf-8-sig")
                return list(csv.DictReader(io.StringIO(data)))

            crops = table("crops.csv")
            ids = {row["crop_id"]: i for i, row in enumerate(crops)}
            keys = [(scene, crop) for crop in ids]
            expected.update(keys)
            labels = np.array([result[key] for key in keys])
            edges = table("distances.csv")
            a, b = [
                np.array([ids[e[k]] for e in edges], dtype=int)
                for k in ("crop_id_a", "crop_id_b")
            ]
            distances = np.array([float(e["distance_m"]) for e in edges])
            assert np.all(labels[a] != labels[b])
            edge_count += len(edges)
            if int(scene.rsplit("_", 1)[-1]) in (2, 4, 7, 12, 16, 24, 37, 45):
                rng = np.random.default_rng(412)
                test, train = np.split(rng.permutation(len(a)), [len(a) // 5])
                predicted = classify(
                    visual_distances(archive, folder, crops),
                    a[train],
                    b[train],
                    distances[train],
                )
                withheld += len(test)
                wrong += np.count_nonzero(predicted[a[test]] == predicted[b[test]])
        assert set(result) == expected
        print(
            f"{len(paths)} scenes, {len(result)} unique crops, {edge_count} constraints satisfied"
        )
        print(f"Hidden distinct-object pairs incorrectly merged: {wrong}/{withheld}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("output")
    args = parser.parse_args()
    check_synthetic()
    check_archive(args.archive, args.output)
