import argparse
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from strong import C, CLASSES, DATA, ROOT, VAL_SIZE, frame_data

PATH = ROOT / "detector"
os.environ["YOLO_CONFIG_DIR"] = str(PATH / "conf")
os.environ["YOLO_AUTOINSTALL"] = "false"
NAME_TO_VOC = {
    "bird": 3,
    "boat": 4,
    "bottle": 5,
    "cat": 8,
    "chair": 9,
    "cow": 10,
    "dining table": 11,
    "dog": 12,
    "horse": 13,
    "person": 15,
    "potted plant": 16,
    "sheep": 17,
}


def load_detector():
    from ultralytics import YOLO

    return YOLO(str(PATH / "yolo26l-seg.pt"))


def detect(model, paths, device, imgsz=640):
    mapping = {
        key: CLASSES.index(NAME_TO_VOC[name])
        for key, name in model.names.items()
        if name in NAME_TO_VOC
    }
    assert len(mapping) == len(NAME_TO_VOC)
    # Loading via PIL handles paths whose names contain non-ASCII characters.
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    result = model.predict(
        source=images,
        imgsz=imgsz,
        conf=0.12,
        classes=list(mapping),
        retina_masks=True,
        verbose=False,
        device=device,
        max_det=40,
    )
    values = torch.zeros((len(paths), C, VAL_SIZE, VAL_SIZE))
    for i, returned in enumerate(result):
        if returned.masks is None:
            continue
        masks = returned.masks.data.float()
        assert tuple(masks.shape[1:]) == tuple(returned.orig_shape)
        masks = F.interpolate(
            masks[None], (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
        )[0].cpu()
        for mask, score, label in zip(
            masks, returned.boxes.conf.cpu(), returned.boxes.cls.cpu().long().tolist()
        ):
            j = mapping[label]
            values[i, j] = torch.maximum(values[i, j], mask * score)
    values[:, 0] = 1 - values[:, 1:].amax(1)
    return values


def run(group, batch, device):
    if group == "val":
        _, _, val = frame_data()
        files = sorted((DATA / "train_labels").rglob("*.png"))
        paths = [
            (DATA / "train" / files[i].relative_to(DATA / "train_labels")).with_suffix(
                ".jpg"
            )
            for i in val
        ]
    else:
        from transfer import test_paths

        lookup = test_paths()
        paths = [lookup[key] for key in sorted(lookup)]
    arrays = []
    model = load_detector()
    t = time.monotonic()
    for off in range(0, len(paths), batch):
        arr = detect(model, paths[off : off + batch], device)
        arrays.append(arr.half().numpy())
        if off % (batch * 25) == 0:
            print(
                f"Instance masks {off + len(arr)}/{len(paths)}, {time.monotonic() - t:.1f}s"
            )
    np.save(PATH / f"{group}.npy", np.concatenate(arrays))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["val", "test"])
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(6)
    run(args.group, args.batch, "mps" if torch.backends.mps.is_available() else "cpu")
