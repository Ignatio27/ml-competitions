import argparse
import re
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as DecompressionError

import numpy as np
import pandas as pd
from PIL import Image
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import sgemm
from scipy.sparse import csr_matrix, hstack
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor

TOPICS = """
любов влюбл романтическ возлюб обож страст отношен чувств свидан
муж жен брак развод супру супруг замуж любовниц любовник неверност
семь родител дет ребенк ребёнк ребеноч матер материн отц сын доч
брат сестр близнец дяд тет родствен наслед бабуш дедуш
убий убит убив гибел погиб смерт умира мертв покойн труп
врач больниц ранен болен заболев болезн инвалид клиник психиатр
преступ преступл уголов полиц милиц прокурор адвокат расслед детектив сыщик инспектор
банд гангстер мафи преступ кримин нарк граб ограб взлом похищ заложник
оруж пистолет нож выстрел стрел перестрел пират взрыв бомб
опас спас угрож угроз шантаж преслед скрыва плен беглец побег выжи
тайн загад секрет исчез пропаж раскры месть мстит отомст
шпион развед агент секрет заговор диверс спецслужб
рабоч работ началь служащ заработ фирм компани предприним корпора завод
деньг богат бедн миллион миллионер миллионны долг банк кредит бизнес
войн военн солдат баталь фронт арм фаш наци оккуп немец гитлер гарнизон
совет русск россия москов ссср ленинг сталин
револю монарх импер цар корол принц престол дворец рыцар средневек историческ
дик запад ковбо индей шериф вестерн ранч салун техас
чудов монстр ужаса кошмар зомби вампир оборотн призрак демо дьявол проклят ад
волшеб колдун маги заклин сказоч чудес фе волшебник ведьм
космос космич планет робот корабл звездол иноплан марсиан будущ эксперимент мутант
путеше приключ остров джунгл экспедиц пустын океан моряк морск сокровищ
школ студент колледж подрост однокласс учител школь лагер каникул
мальчик девоч малыш игруш говорящ собак кошк звер животн друж
мульт анима рисован куколь
спорт чемпион соревнован матч игрок футбол хокке бокс тренер олимпи
музык певец певиц композитор оркестр опер гитар рок джаз концерт песн танц балет
мюзикл музыкальн бродве репетиц спектакл теат
документ кадр съемк хроник интервью архив исслед повеству
биограф биографическ основан реальн подлинн прожил жизнен карь
комеди юмор смешн забав нелеп весел шут сумасшед недоразум
праздник рождеств свадьб деньрожд
америк ньюйорк вашингтон лосанджел англи париж франц итал япони
книг романа романом пьес писател рассказ заснят экраниза
ферм деревн сельск урож лес природ
эмигр мигрант бежен иностран приеха переез
эрот секс проститут интим соблазн
друг друж приятел компани товарищ
чест совест нрав страда судьб одиноч депрес несчаст разочар
""".strip().splitlines()
TOPIC_PATTERNS = [
    re.compile(r"\b(?:" + "|".join(line.split()) + ")") for line in TOPICS
]


def poster_features(data):
    with Image.open(data) as original:
        width, height = original.size
        rgb = (
            np.asarray(original.convert("RGB").resize((48, 64)), dtype=np.float32) / 255
        )
        hsv = (
            np.asarray(original.convert("HSV").resize((48, 64)), dtype=np.float32) / 255
        )
    f = [np.log(width), np.log(height)]
    for band in (slice(None), slice(0, 20), slice(20, 44), slice(44, None)):
        r, s = rgb[band], hsv[band]
        f.extend(
            np.concatenate(
                [r.mean((0, 1)), r.std((0, 1)), s.mean((0, 1)), s.std((0, 1))]
            )
        )
        for channel in range(3):
            f.extend(
                np.histogram(s[:, :, channel], bins=8, range=(0, 1))[0]
                / s[:, :, channel].size
            )
        grey = r @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        dy, dx = np.gradient(grey)
        mag = np.hypot(dy, dx)
        angles = np.arctan2(dy, dx) % np.pi
        f.extend(
            np.histogram(angles, bins=8, range=(0, np.pi), weights=mag)[0] / mag.size
        )
        f.extend(np.quantile(mag, [0.25, 0.5, 0.75, 0.9, 0.98]))
    return f


def read_data(archive):
    from io import BytesIO

    cache = Path(__file__).with_name("poster.npy")
    with ZipFile(archive) as zip_file:
        train = pd.read_csv(zip_file.open("train.csv"))
        test = pd.read_csv(zip_file.open("test.csv"))
        data = pd.concat([train, test], ignore_index=True)
        if cache.exists():
            return train, test, data, np.load(cache)

        def read_poster(movie_id):
            member = f"posters/posters/{movie_id}.jpg"
            try:
                payload = zip_file.read(member)
                return [np.log(len(payload)), *poster_features(BytesIO(payload))]
            except (BadZipFile, DecompressionError, OSError, KeyError):
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            records = list(pool.map(read_poster, data.Id))
        missing = np.asarray([record is None for record in records])
        print(
            f"Unreadable posters: {missing[: len(train)].sum()} train, {missing[len(train) :].sum()} test",
            flush=True,
        )
        empty = [np.nan] * len(next(record for record in records if record is not None))
        poster = np.asarray(
            [empty if record is None else record for record in records],
            dtype=np.float32,
        )
        np.save(cache, poster)
    return train, test, data, poster


def prepare_features(data, train_rows, poster):
    text = data.Description.str.lower().str.replace("ё", "е", regex=False).tolist()
    vectorizers = [
        (
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=3,
                sublinear_tf=True,
                dtype=np.float32,
            ),
            1.00,
        ),
        (
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                dtype=np.float32,
            ),
            0.85,
        ),
    ]
    text_blocks = []
    for vectorizer, weight in vectorizers:
        vectorizer.fit([text[row] for row in train_rows])
        text_blocks.append(vectorizer.transform(text) * weight)
    sparse_text = hstack(text_blocks, format="csr")

    years = data.Year.to_numpy()
    ids = np.log1p(data.Id.to_numpy())
    topics = np.log1p(
        [[len(pattern.findall(desc)) for pattern in TOPIC_PATTERNS] for desc in text]
    )
    periods = np.exp(-0.5 * ((years[:, None] - np.arange(1920, 2006, 7)) / 8) ** 2)
    id_bands = np.exp(-0.5 * ((ids[:, None] - np.arange(6, 14, 0.7)) / 0.7) ** 2)
    form = np.array(
        [
            [
                np.log1p(len(desc)),
                np.log1p(len(desc.split())),
                np.log1p(len(re.findall(r"[0-9]+", desc))),
                np.log1p(len(re.findall(r"[a-z]+", desc))),
                np.log1p(desc.count("!") + desc.count("?")),
            ]
            for desc in text
        ]
    )
    dense = np.column_stack([periods, id_bands, form]).astype(np.float32)
    poster_scaler = StandardScaler().fit(poster[train_rows])
    scaled_poster = np.nan_to_num(poster_scaler.transform(poster)).clip(-5, 5)
    linear_data = hstack(
        [sparse_text, csr_matrix(0.38 * topics), csr_matrix(0.25 * dense)], format="csr"
    ).astype(np.float64)
    return sparse_text, topics.astype(np.float32), dense, scaled_poster, linear_data


def calculate_kernels(features, training, target):
    text, topics, dense, poster, _ = features
    text_sim = (text[target] @ text[training].T).toarray()
    text_sim /= 1 + 0.85**2
    meta = cdist(dense[target], dense[training], "sqeuclidean").astype(np.float32)
    np.exp(-meta / 4.0, out=meta)
    topic_sim = cdist(topics[target], topics[training], "sqeuclidean").astype(
        np.float32
    )
    np.exp(-topic_sim / 5.0, out=topic_sim)
    visual = cdist(poster[target], poster[training], "sqeuclidean").astype(np.float32)
    np.exp(-visual / (1.1 * poster.shape[1]), out=visual)
    return text_sim, meta, topic_sim, visual


def ridge_scores(components, cross_components, y, weights, with_poster):
    def combine(parts):
        text, meta, topics, visual = parts
        kernel = (
            1.30 * text
            + 1.4 * text**2
            + 0.35 * meta
            + 0.35 * topics
            + 0.45 * text * meta
        )
        if with_poster:
            kernel += 0.29 * visual + 0.28 * text * visual
        return kernel

    groups = y.shape[1]
    left, right = np.triu_indices(groups, 1)
    outcomes = np.column_stack((y, y[:, left] * y[:, right])) * weights[:, None]
    averages = outcomes.mean(axis=0)
    kernel = combine(components)
    cross = combine(cross_components)
    result = 0
    for regularization in (0.7, 3.2):
        system = kernel.copy(order="F")
        system.flat[:: len(system) + 1] += regularization
        coefficients = cho_solve(
            cho_factor(system, overwrite_a=True, check_finite=False),
            (outcomes - averages).astype(np.float32),
            check_finite=False,
        )
        predictions = sgemm(1.0, cross, coefficients) + averages
        if not np.isfinite(predictions).all():
            raise FloatingPointError("Non-finite ridge predictions")
        result += predictions / 2
    return result[:, :groups], result[:, groups:]


def linear_scores(x, training, target, y, weights):
    result = []
    for col in y.T:
        model = LogisticRegression(C=6.0, solver="liblinear", max_iter=250)
        model.fit(x[training], col, sample_weight=weights / weights.mean())
        result.append(model.predict_proba(x[target])[:, 1] * weights.mean())
    return np.column_stack(result)


def rank(marginal, pair, strength):
    order = np.argsort(-marginal, axis=1, kind="stable")
    if strength == 0:
        return order[:, :3]
    left, right = np.triu_indices(marginal.shape[1], 1)
    pairwise = np.zeros((len(marginal), marginal.shape[1], marginal.shape[1]))
    joint = np.clip(pair, 0, np.minimum(marginal[:, left], marginal[:, right]))
    pairwise[:, left, right] = pairwise[:, right, left] = joint

    rows = np.arange(len(order))
    best = np.full(len(rows), -np.inf)
    picks = order[:, :3].copy()
    for p in range(6):
        a = order[:, p]
        for q in range(6):
            if p == q:
                continue
            b = order[:, q]
            third = marginal + strength * (pairwise[rows, a] + pairwise[rows, b])
            third[rows, a] = -np.inf
            third[rows, b] = -np.inf
            c = third.argmax(axis=1)
            score = (
                marginal[rows, a]
                + (marginal[rows, b] + strength * pairwise[rows, a, b]) / 2
                + third[rows, c] / 3
            )
            wins = score > best
            picks[wins] = np.column_stack([a, b, c])[wins]
            best[wins] = score[wins]
    return picks


def map_at_3(y, picks):
    hits = np.take_along_axis(y, picks, axis=1)
    return np.mean(
        (hits * np.cumsum(hits, axis=1) / np.arange(1, 4)).sum(axis=1)
        / np.minimum(y.sum(axis=1), 3)
    )


def predict(data, poster, y, training, target, use_poster_options):
    features = prepare_features(data, training, poster)
    weights = 1.0 / np.minimum(y[training].sum(axis=1), 3)
    linear = linear_scores(features[-1], training, target, y[training], weights)
    print("Linear complete", flush=True)
    components = calculate_kernels(features, training, training)
    cross = calculate_kernels(features, training, target)
    print("Kernels complete", flush=True)
    models = {}
    for use_poster in use_poster_options:
        models[use_poster] = ridge_scores(
            components, cross, y[training], weights, use_poster
        )
        print(f"Ridge complete, poster={use_poster}", flush=True)
    return linear, models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fit", nargs=3, metavar=("POSTER", "RIDGE_WEIGHT", "PAIR_WEIGHT")
    )
    args = parser.parse_args()
    train, test, data, poster = read_data(args.archive)
    genres = train.columns[4:].to_numpy()
    y = train[genres].to_numpy()
    assert all(
        set(labels.split()) == set(genres[row > 0])
        for labels, row in zip(train.labels, y)
    )
    assert np.isclose(map_at_3(np.array([[1, 0, 1, 1]]), np.array([[0, 1, 2]])), 5 / 9)

    if args.fit:
        use_poster = args.fit[0] == "True"
        blend, strength = map(float, args.fit[1:])
        linear, models = predict(
            data,
            poster,
            y,
            np.arange(len(train)),
            np.arange(len(train), len(data)),
            [use_poster],
        )
        ridge, pair = models[use_poster]
        picks = rank(
            np.clip((1 - blend) * linear + blend * ridge, 0, 1), pair, strength
        )
        output = test[["Id"]].assign(Predicted=[" ".join(row) for row in genres[picks]])
        output.to_csv(args.output, index=False)
        print(f"Wrote {len(output)} predictions to {args.output}")
        return

    training, holdout = train_test_split(
        np.arange(len(train)), test_size=0.20, random_state=2026, stratify=y.sum(axis=1)
    )
    linear, models = predict(data, poster, y, training, holdout, [False, True])
    baseline = (
        y[training] / np.minimum(y[training].sum(axis=1, keepdims=True), 3)
    ).mean(axis=0)
    print(
        f"Holdout {len(holdout)}; frequency MAP@3 {map_at_3(y[holdout], np.tile(baseline.argsort()[-3:][::-1], (len(holdout), 1))):.6f}"
    )
    print(f"Linear MAP@3 {map_at_3(y[holdout], rank(linear, None, 0)):.6f}")
    scores = []
    for use_poster, (ridge, pair) in models.items():
        for blend in (0.35, 0.60, 0.80, 1.0):
            marg = np.clip((1 - blend) * linear + blend * ridge, 0, 1)
            for strength in (0, 0.4, 0.75, 1):
                score = map_at_3(y[holdout], rank(marg, pair, strength))
                scores.append((score, use_poster, blend, strength))
    for use_poster in models:
        print(f"poster={use_poster}:")
        for record in sorted([s for s in scores if s[1] == use_poster], reverse=True)[
            :5
        ]:
            print(record)


if __name__ == "__main__":
    main()
