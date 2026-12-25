import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as DecodeError

import numpy as np
from PIL import Image
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import sgemm
from scipy.sparse import hstack
from scipy.spatial.distance import cdist
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, normalize
import re

from train_v2 import (
    calculate_kernels,
    linear_scores,
    map_at_3,
    prepare_features,
    rank,
    read_data,
    ridge_scores,
)

SUFFIX = re.compile(
    r"(?:иями|остью|ствами|явшись|ившись|ывшись|овавшись|ирова[вн]|"
    r"чиками|щиками|никами|ования|ование|ениями|ение|ания|ание|"
    r"иями|ами|ями|ого|ему|ому|ыми|ими|аях|ях|иях|ется|утся|ится|"
    r"атый|ятый|ее|ие|ые|ое|ими|ей|ий|ый|ой|ем|им|ым|ом|"
    r"его|их|ых|ую|юю|ая|яя|ою|ею|ла|на|ете|йте|ют|ет|ишь|ить|"
    r"ать|ять|ил|ыла|ила|ала|ыть|ись|лся|лась|сь|ся|а|е|и|о|у|ы|ь|ю|я|й)$"
)
TOKEN = re.compile(r"(?u)\b[^\W\d_]{2,}\b")
PAIR_REGULARIZATIONS = (1.25, 5.0)


def stems(text):
    tokens = []
    for token in TOKEN.findall(text.lower().replace("ё", "е")):
        match = SUFFIX.search(token)
        if match and match.start() >= 4:
            token = token[: match.start()]
        tokens.append(token)
    return tokens


def image_descriptors(image):
    rgb = (
        np.asarray(
            image.convert("RGB").resize((64, 96), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        / 255.0
    )
    grey = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dy, dx = np.gradient(grey)
    mag = np.hypot(dx, dy)
    angles = np.floor((np.arctan2(dy, dx) % np.pi) * (9 / np.pi)).astype(int).clip(0, 8)
    highpass = (
        grey[1:-1, 1:-1]
        - (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]) / 4
    )
    layout, texture = [], []
    for boxes_y, boxes_x in [(3, 2), (6, 4)]:
        for iy in range(boxes_y):
            for ix in range(boxes_x):
                ys = slice(iy * 96 // boxes_y, (iy + 1) * 96 // boxes_y)
                xs = slice(ix * 64 // boxes_x, (ix + 1) * 64 // boxes_x)
                block = rgb[ys, xs]
                m = mag[ys, xs]
                h = np.bincount(angles[ys, xs].ravel(), weights=m.ravel(), minlength=9)
                h /= np.sqrt(np.sum(h * h)) + 0.001
                if boxes_y == 3:
                    layout.extend(
                        np.concatenate(
                            (block.mean((0, 1)), block.std((0, 1)), [m.mean(), m.std()])
                        )
                    )
                texture.extend(h)
    spectral = (np.abs(np.fft.rfft2(highpass)) ** 2).astype(np.float32)
    spectral = np.log1p(spectral)
    spectral_stats = [
        spectral[lo:hi, :].mean() for lo, hi in [(0, 2), (2, 6), (6, 15), (15, 43)]
    ]
    spectral_stats += [
        spectral[:, lo:hi].mean() for lo, hi in [(0, 2), (2, 6), (6, 15), (15, 32)]
    ]
    entropy = []
    for band in np.array_split(grey, 3, axis=0):
        counts = np.histogram(band, range=(0, 1), bins=16)[0] / band.size
        entropy.append(-counts[counts > 0] @ np.log(counts[counts > 0]))
    return np.array(layout + spectral_stats + entropy, dtype=np.float32), np.array(
        texture, dtype=np.float32
    )


def read_extra_images(archive, row_ids):
    cache = Path(__file__).with_name("extra_posters.npz")
    if cache.exists():
        files = np.load(cache)
        return files["layout"], files["texture"]
    with ZipFile(archive) as zipped:

        def extract(movie_id):
            try:
                with Image.open(
                    BytesIO(zipped.read(f"posters/posters/{movie_id}.jpg"))
                ) as image:
                    return image_descriptors(image)
            except (OSError, KeyError, BadZipFile, DecodeError):
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            outputs = list(pool.map(extract, row_ids))
    reference = next(record for record in outputs if record is not None)
    empty = tuple(np.full_like(values, np.nan) for values in reference)
    layout, texture = map(
        np.asarray, zip(*(empty if record is None else record for record in outputs))
    )
    np.savez(cache, layout=layout, texture=texture)
    return layout, texture


def prepare(data, poster, extra, training):
    original = prepare_features(data, training, poster)
    vectorizer = TfidfVectorizer(
        tokenizer=stems,
        token_pattern=None,
        min_df=2,
        ngram_range=(1, 2),
        sublinear_tf=True,
        dtype=np.float32,
    )
    stem_text = vectorizer.fit([data.Description.iloc[i] for i in training]).transform(
        data.Description
    )
    low_rank = TruncatedSVD(n_components=128, n_iter=6, random_state=17)
    low_rank.fit(stem_text[training])
    latent = normalize(
        low_rank.transform(stem_text) / np.sqrt(low_rank.singular_values_)
    )
    extra_scaled = tuple(
        np.nan_to_num(StandardScaler().fit(arr[training]).transform(arr)).clip(-4, 4)
        for arr in extra
    )
    return original, stem_text, latent, extra_scaled


def nb_logistic(features, training, target, y, weights):
    original, stem_text, _, _ = features
    x = hstack([original[0], stem_text], format="csr").astype(np.float64)
    meta = original[-1][:, original[0].shape[1] :]
    xt, xp = x[training], x[target]
    wt = weights / weights.mean()
    results = []
    for col in y.T:
        pos = col != 0
        p = np.asarray(xt[pos].T @ wt[pos]).ravel() / wt[pos].sum()
        n = np.asarray(xt[~pos].T @ wt[~pos]).ravel() / wt[~pos].sum()
        floor = (p + n) * 0.16 + 0.00065
        ratio = np.abs(np.log((p + floor) / (n + floor)))
        factors = 0.55 + ratio.clip(0, 2.1)
        x_train = hstack([xt.multiply(factors), meta[training]], format="csr")
        x_target = hstack([xp.multiply(factors), meta[target]], format="csr")
        model = LogisticRegression(
            C=3.5,
            solver="liblinear",
            dual=True,
            tol=1e-5,
            max_iter=300,
            random_state=42,
        )
        model.fit(x_train, col, sample_weight=wt)
        results.append(model.predict_proba(x_target)[:, 1] * weights.mean())
    return np.column_stack(results)


def extra_kernel(data, features, training, target, components):
    base_text, meta, topics, visual = components
    _, stem, latent, (layout, texture) = features
    semantic = (stem[target] @ stem[training].T).toarray()
    similarities = sgemm(1.0, latent[target], latent[training], trans_b=True)
    similarities = similarities.clip(0, 1)
    del latent
    layout_sim = cdist(layout[target], layout[training], "sqeuclidean").astype(
        np.float32
    )
    np.exp(-layout_sim / (1.4 * layout.shape[1]), out=layout_sim)
    texture_sim = cdist(texture[target], texture[training], "sqeuclidean").astype(
        np.float32
    )
    np.exp(-texture_sim / (1.6 * texture.shape[1]), out=texture_sim)
    years = data.Year.to_numpy(dtype=np.float32)
    ids = data.Id.to_numpy(dtype=np.float32)
    yd = np.abs(years[target, None] - years[None, training])
    ids = np.log(ids)
    id_delta = np.abs(ids[target, None] - ids[None, training])
    local = np.exp(-id_delta * 15) * (0.42 + 0.58 * np.exp(-yd / 3.0))

    kernel = (
        0.95 * base_text
        + 1.1 * base_text**2
        + 0.27 * meta
        + 0.33 * topics
        + 0.30 * base_text * meta
        + 0.39 * visual
        + 0.25 * base_text * visual
    )
    kernel += (
        0.62 * semantic
        + 0.44 * similarities**2
        + 0.35 * similarities * topics
        + 0.22 * layout_sim
        + 0.23 * texture_sim
        + 0.31 * local
        + 0.28 * local * visual
    )
    return kernel


def weighted_ridge(train_kernel, cross_kernel, y, weights):
    left, right = np.triu_indices(y.shape[1], 1)
    outcomes = np.column_stack((y, y[:, left] * y[:, right])) * weights[:, None]
    averages = outcomes.mean(axis=0)
    centered = (outcomes - averages).astype(np.float32)
    output = 0
    for reg in PAIR_REGULARIZATIONS:
        system = train_kernel.copy(order="F")
        system.flat[:: len(system) + 1] += reg
        coefficients = cho_solve(
            cho_factor(system, overwrite_a=True, check_finite=False),
            centered,
            check_finite=False,
        )
        this_output = sgemm(1.0, cross_kernel, coefficients)
        assert np.isfinite(this_output).all()
        output += (this_output + averages) / len(PAIR_REGULARIZATIONS)
    return output[:, : y.shape[1]], output[:, y.shape[1] :]


def predict(data, poster, extra, y, training, target, cache):
    if cache.exists():
        return dict(np.load(cache))
    weights = 1.0 / np.minimum(y[training].sum(axis=1), 3)
    features = prepare(data, poster, extra, training)
    print("Features ready", flush=True)
    linear = linear_scores(features[0][-1], training, target, y[training], weights)
    print("Original logistic scores ready", flush=True)
    nb = nb_logistic(features, training, target, y[training], weights)
    print("Logistic scores ready", flush=True)
    train_parts = calculate_kernels(features[0], training, training)
    cross_parts = calculate_kernels(features[0], training, target)
    old_ridge, old_pair = ridge_scores(
        train_parts, cross_parts, y[training], weights, True
    )
    print("Original model ready", flush=True)
    train_kernel = extra_kernel(data, features, training, training, train_parts)
    del train_parts
    cross_kernel = extra_kernel(data, features, training, target, cross_parts)
    del cross_parts
    ridge, pair = weighted_ridge(train_kernel, cross_kernel, y[training], weights)
    result = dict(
        old=0.4 * linear + 0.6 * old_ridge,
        old_pair=old_pair,
        nb=nb,
        ridge=ridge,
        pair=pair,
    )
    np.savez(cache, **result)
    return result


def new_picks(scores, v2_fraction, new_ridge_fraction, pair_strength):
    v2 = (1 - new_ridge_fraction) * scores["nb"] + new_ridge_fraction * scores["ridge"]
    marginal = np.clip((1 - v2_fraction) * scores["old"] + v2_fraction * v2, 0, 1)
    pair = (1 - v2_fraction) * scores["old_pair"] + v2_fraction * scores["pair"]
    return rank(marginal, pair, pair_strength)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--blend", nargs=3, type=float, default=[0.7, 0.65, 0.75])
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()
    train, test, data, poster = read_data(args.archive)
    extra = read_extra_images(args.archive, data.Id)
    genres = train.columns[4:].to_numpy()
    y = train[genres].to_numpy()
    if args.output:
        scores = predict(
            data,
            poster,
            extra,
            y,
            np.arange(len(train)),
            np.arange(len(train), len(data)),
            Path(__file__).with_name("full_v2.npz"),
        )
        picks = new_picks(scores, *args.blend)
        test[["Id"]].assign(Predicted=[" ".join(row) for row in genres[picks]]).to_csv(
            args.output, index=False
        )
        print(f"Saved {len(test)} rows to {args.output}", flush=True)
        return
    t, h = train_test_split(
        np.arange(len(train)),
        test_size=0.20,
        random_state=args.seed,
        stratify=y.sum(axis=1),
    )
    scores = predict(
        data,
        poster,
        extra,
        y,
        t,
        h,
        Path(__file__).with_name(f"validation_v2_{args.seed}.npz"),
    )
    old = rank(scores["old"].clip(0, 1), scores["old_pair"], 0.75)
    print(f"Old MAP@3 {map_at_3(y[h], old):.8f}")
    tested = []
    for a in (0.4, 0.7, 1):
        for b in (0.40, 0.65, 0.85):
            for c in (0.5, 0.75, 1):
                picks = new_picks(scores, a, b, c)
                tested.append((map_at_3(y[h], picks), a, b, c))
    for entry in sorted(tested, reverse=True)[:12]:
        print(entry)
    print(
        f"Fixed configuration {args.blend}: {map_at_3(y[h], new_picks(scores, *args.blend)):.8f}"
    )
    print(
        f"NB + stem single: {map_at_3(y[h], rank(scores['nb'].clip(0, 1), None, 0)):.8f}"
    )


if __name__ == "__main__":
    main()
