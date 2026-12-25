# Movie Oracle

Модель ранжирует жанры фильма по описанию, году выпуска и постеру. В [третьей версии](submissions/submission_v3.csv) пять жанров на фильм, в MAP@3 участвуют первые три. Для 1 122 отложенных фильмов локальная оценка выросла с 0,668 до 0,721.

## Запуск

Выполняйте команды из этой папки. Нужен архив `movie-oracle.zip`. Установите зависимости в отдельном окружении Python 3.12.

```bash
python -m pip install -r requirements.txt
python train_v2.py movie-oracle.zip first.csv --fit True 0.60 0.75
python improve_v2.py movie-oracle.zip --output second.csv --blend 1 0.65 1
```

Это базовая модель и улучшенный вариант с признаками текста и постеров. Сохранены [первая](submissions/submission.csv) и [вторая](submissions/submission_v2.csv) отправки.

## Ансамбль v3

Скопируйте конфигурацию, токенизатор и веса [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) в `weights/e5/`, а [веса DINOv2](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) в `weights/dino/model.safetensors`. Скрипты читают модели локально. Для запуска v3 достаточно следующих команд после установки зависимостей.

```bash
python improve.py movie-oracle.zip --output classic.csv --blend 1 0.65 1
python neural.py movie-oracle.zip --model e5 --full --output e5_full.npz --epochs 7 --batch 48 --length 152 --layers 6 --lr 4e-5 --head-lr 7e-4 --threads 3
python neural.py movie-oracle.zip --model dino --full --output dino_full.npz --epochs 6 --batch 48 --layers 4 --lr 7e-5 --threads 3
python blend_v3.py movie-oracle.zip --output third.csv --weights .35 0 .45 .20 --epochs 5,6,7 4,5 3,4 --prior -.09 --pair-strength 1.15
```

Веса ансамбля составляют 35% для классической модели, 45% для E5 и 20% для DINOv2. Для фильмов с повреждённым постером доля DINOv2 переходит классической модели. В v3 идентификатор нужен только для сопоставления записей.
