# Соревнования по машинному обучению

Два конкурса Kaggle и две олимпиадные задачи. В каждой папке есть исходный код, инструкция запуска и каталог `submissions` с сохранёнными отправками.

| Задача | Метод | Локальная проверка | Последняя версия |
|---|---|---|---|
| [Art Segmentation](art-segmentation/) | Сегментация картин с DINOv2 и YOLO | Mean Dice 0,9127 | [CSV](art-segmentation/submissions/dinov2-yolo.csv) |
| [Movie Oracle](movie-oracle/) | Жанры фильмов по описаниям и постерам с E5 и DINOv2 | MAP@3 0,721 | [CSV](movie-oracle/submissions/submission_v3.csv) |
| [Dwarf Mine](olympiad/dwarf-mine/) | Поиск препятствий в облаках точек | S = 0,7572 | [BIN](olympiad/dwarf-mine/submissions/v2.bin) |
| [Фотоархив](olympiad/photo-archive/) | Группировка фрагментов по внешнему виду и расстояниям | Выполнены все 21 986 ограничений | [CSV](olympiad/photo-archive/submissions/submission.csv) |

Метрики получены при первоначальных экспериментах на локальных выборках. У Dwarf Mine пороги подбирались на той же выборке. Для «Фотоархива» без скрытой разметки можно проверить ограничения, но нельзя вычислить итоговый F1.

## Быстрая проверка отправок

Понадобятся Python 3.12, NumPy, Pillow и SciPy. Команды выполняются из корня репозитория. Замените `archives` на путь к исходным ZIP-файлам. Архивы, веса моделей и промежуточные расчёты хранятся отдельно.

```bash
python -m pip install numpy pillow scipy
python verify.py art archives/art-segmentation.zip
python verify.py movie archives/movie-oracle.zip
python verify.py mine archives/dwarf_mine_dataset.zip
python olympiad/photo-archive/check.py archives/fragment_album.zip olympiad/photo-archive/submissions/submission.csv
```

Проверки сверяют идентификаторы и границы масок, наборы жанров, размер битовых масок и ограничения на пары фрагментов. Обучение для этих проверок не требуется.

Код Art Segmentation, Movie Oracle и Dwarf Mine восстановлен по сохранённым скриптам и правкам из истории экспериментов. Пути адаптированы для запуска из папок задач. Повторное обучение может дать другие результаты.
