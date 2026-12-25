import argparse
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from train import map_at_3, rank

HERE = Path(__file__).parent


def read_model(model, selected, classic_pair, suffix, target_rows):
    path = HERE / f"{model}_{suffix}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        if not np.array_equal(target_rows, data["rows"]):
            raise ValueError(f"Unexpected row order in {path}")
        all_epochs = data["outputs"]
        chosen = [i - 1 for i in selected if 1 <= i <= len(all_epochs)]
        if not chosen:
            chosen = [len(all_epochs) - 1]
        output = all_epochs[chosen].mean(axis=0)
        pair = classic_pair.copy()
        pair[:, data["pairs"]] = output[:, 22:]
    return output[:, :22], pair


def mixture(model_predictions, weights, image_name, image_available):
    q = np.zeros_like(model_predictions["classic"][0])
    joint = np.zeros_like(model_predictions["classic"][1])
    image_weight = weights.get(image_name, 0)
    for name, weight in weights.items():
        if weight <= 0:
            continue
        marginal, pair = model_predictions[name]
        if name == image_name:
            adjusted = weight * image_available
        elif name == "classic":
            adjusted = weight + image_weight * (1 - image_available)
        else:
            adjusted = weight
        q += adjusted * marginal
        joint += adjusted * pair
    if weights["classic"] == 0 and image_weight:
        missing = image_available[:, 0] == 0
        classic_q, classic_joint = model_predictions["classic"]
        q[missing] += image_weight * classic_q[missing]
        joint[missing] += image_weight * classic_joint[missing]
    return q.clip(0, 1), joint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--image-model", default="dino", choices=["dino", "deit"])
    p.add_argument("--output", type=Path)
    p.add_argument("--prior", type=float, default=0.0)
    p.add_argument("--pair-strength", type=float, default=1.0)
    p.add_argument("--epochs", nargs=3, default=["4,5,6,7", "3,4,5", "3,4,5,6"])
    p.add_argument(
        "--weights", nargs=4, type=float, metavar=("CLASSIC", "RUBERT", "E5", "DEIT")
    )
    options = p.parse_args()
    models = ["classic", "rubert", "e5", options.image_model]
    with ZipFile(options.archive) as z:
        train = pd.read_csv(z.open("train.csv"))
        test = pd.read_csv(z.open("test.csv"))
    genres = train.columns[4:].to_numpy()
    y = train[genres].to_numpy()
    if options.output:
        suffix = "full"
        training_rows = np.arange(len(y))
        target_rows = np.arange(len(y), len(y) + len(test))
        classic_path = HERE / "full_v3_classic.npz"
    else:
        suffix = str(options.seed)
        training_rows, target_rows = train_test_split(
            np.arange(len(y)),
            test_size=0.20,
            random_state=options.seed,
            stratify=y.sum(axis=1),
        )
        classic_path = HERE / f"validation_v3_classic_{suffix}.npz"
    prior = (
        y[training_rows] / np.minimum(y[training_rows].sum(1, keepdims=True), 3)
    ).mean(0)
    prior_adjustment = (prior / np.median(prior)) ** options.prior
    pair_i, pair_j = np.triu_indices(len(prior), 1)
    pair_adjustment = np.sqrt(prior_adjustment[pair_i] * prior_adjustment[pair_j])
    image_available = np.isfinite(np.load(HERE / "poster.npy")[target_rows, :1]).astype(
        np.float32
    )
    with np.load(classic_path) as classic:
        classic_marginal = 0.35 * classic["nb"] + 0.65 * classic["ridge"]
        classic_pair = classic["pair"]
    predictions = {"classic": (classic_marginal, classic_pair)}
    for name, epochs in zip(models[1:], options.epochs):
        if output := read_model(
            name,
            [int(value) for value in epochs.split(",")],
            classic_pair,
            suffix,
            target_rows,
        ):
            predictions[name] = output
    if options.weights:
        weights = dict(zip(models, options.weights))
        assert np.isclose(sum(weights.values()), 1)
        q, joint = mixture(predictions, weights, options.image_model, image_available)
        q = (q * prior_adjustment).clip(0, 1)
        top_three = rank(q, joint * pair_adjustment, options.pair_strength)
        if options.output:
            tail = q.copy()
            np.put_along_axis(tail, top_three, -np.inf, axis=1)
            next_two = np.argsort(-tail, axis=1, kind="stable")[:, :2]
            picks = np.column_stack([top_three, next_two])
            test[["Id"]].assign(
                Predicted=[" ".join(row) for row in genres[picks]]
            ).to_csv(options.output, index=False)
        else:
            print(
                "Selected blend",
                f"{map_at_3(y[target_rows], top_three):.6f}",
                options.weights,
            )
        return

    for name, (q, joint) in predictions.items():
        score = map_at_3(y[target_rows], rank(q.clip(0, 1), joint, 1.0))
        print(name, f"{score:.6f}")

    statistics = []
    for rw, ew, dw in product(
        (0, 0.15, 0.3, 0.45, 0.60, 0.75, 0.9),
        (0, 0.15, 0.3, 0.45, 0.60, 0.75, 0.9),
        (0, 0.1, 0.2, 0.3),
    ):
        cw = 1 - rw - ew - dw
        if cw < -0.00001:
            continue
        weights = dict(zip(models, [max(0, cw), rw, ew, dw]))
        if any(weights[name] and name not in predictions for name in weights):
            continue
        q, joint = mixture(predictions, weights, options.image_model, image_available)
        score = map_at_3(
            y[target_rows],
            rank(
                (q * prior_adjustment).clip(0, 1),
                joint * pair_adjustment,
                options.pair_strength,
            ),
        )
        statistics.append((score, *weights.values()))
    for score, *weights in sorted(statistics, reverse=True)[:14]:
        print(f"{score:.6f}", [round(weight, 3) for weight in weights])


if __name__ == "__main__":
    main()
