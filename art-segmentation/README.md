# Art Segmentation

Для каждой из 718 картин нужно выделить объекты 12 классов. Каждая отправка содержит 8 616 строк с колонками `Id,EncodedPixel`. Маски записаны сериями пикселей (RLE), пустые маски обозначены дефисом.

| Версия | Как получены маски |
|---|---|
| [С нуля](submissions/from-scratch.csv) | U-Net, обученная на разметке конкурса |
| [Перенос обучения](submissions/transfer.csv) | LR-ASPP с предобученным MobileNetV3 |
| [Ансамбль](submissions/improved.csv) | Сочетание предсказаний сегментационных моделей |
| [DINOv2 и YOLO](submissions/dinov2-yolo.csv) | Сегментация на двух масштабах и маски отдельных объектов |

В последнем эксперименте на одних и тех же проверочных группах художников mean Dice вырос с 0,9055 до 0,9127. Если учитывать только классы, присутствующие на картине, Dice вырос с 0,230 до 0,301.

## Подготовка и обучение с нуля

Выполняйте команды из этой папки в окружении Python 3.12. Скрипты используют Apple MPS при наличии и CPU в остальных случаях.

```bash
python -m pip install numpy pillow torch torchvision
python -m zipfile -e art-segmentation.zip data
python train.py prepare
python train.py train --epochs 18 --batch 48
python train.py train --balance --epochs 16 --batch 48
python transfer.py prepare
python transfer.py scratch --batch 24
python transfer.py submit --scratch-only --batch 24
```

Итог записывается в `scratch-submission.csv`. Для отправки используйте формат из `transfer.py`. Ранний экспорт в `train.py` следует шаблону архива, в котором отсутствует класс 11.

## Предобученные модели

После подготовки данных поместите в `torch/hub/checkpoints/` веса [LR-ASPP](https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth) и [DeepLabV3](https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth) под исходными именами.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python transfer.py fit --epochs 4 --batch 48
python transfer.py scale --batch 16
python transfer.py submit --batch 16
python strong.py teacher --batch 12
python strong.py fit --epochs 5 --batch 48
python refine.py --epochs 7 --batch 72
python strong.py select --batch 16
python strong.py submit --batch 12
python check_better.py
```

## DINOv2 и YOLO

Последний этап использует результаты предыдущих шагов. Для него нужны дополнительные файлы.

- В `dino/dinov2-main/` поместите исходники [DINOv2](https://github.com/facebookresearch/dinov2).
- В `dino/` сохраните [ViT-S/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth), [линейную голову](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_voc2012_linear_head.pth) и [многомасштабную голову](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_voc2012_ms_head.pth) под исходными именами.
- В `detector/` сохраните [yolo26l-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-seg.pt).

```bash
python -m pip install ultralytics
export XFORMERS_DISABLED=1
python dino_model.py cache --batch 24
python dino_model.py fit --batch 64 --epochs 10
python detector.py val --batch 12
python dino_model.py compare --batch 16
python select_dino_objects.py
python dino_model.py export --batch 12
python check.py
```

Скрипт `select_dino_objects.py` проверяет качество выбранного сочетания на валидации. Если оно уступает лучшему варианту больше чем на 0,0001, скрипт останавливается и сохраняет прежний выбор. Экспорт записывает `dino/submission.csv`.
