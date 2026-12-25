import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CLASSES = np.array([0, 3, 4, 5, 8, 9, 10, 12, 13, 15, 16, 17], dtype=np.uint8)
SIZE = 144
CHANNELS = len(CLASSES)
HEADER = ["image", "class_id", "rle"]


def block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(3, 24, 2)
        self.enc2 = block(24, 40, 2)
        self.enc3 = block(40, 64, 2)
        self.enc4 = block(64, 96, 2)
        self.center = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 96, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
        )
        self.dec3 = block(96 + 64, 48)
        self.dec2 = block(48 + 40, 32)
        self.dec1 = block(32 + 24, 24)
        self.head = nn.Conv2d(24, CHANNELS, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(a)
        c = self.enc3(b)
        d = self.enc4(c)
        d = self.center(d) + d
        c = self.dec3(torch.cat([self.up(d, c), c], dim=1))
        b = self.dec2(torch.cat([self.up(c, b), b], dim=1))
        a = self.dec1(torch.cat([self.up(b, a), a], dim=1))
        return self.up(self.head(a), x)

    @staticmethod
    def up(x, target):
        return F.interpolate(x, target.shape[-2:], mode="bilinear", align_corners=False)


def read_rgb(path):
    with Image.open(path) as image:
        size = image.size
        pixels = np.asarray(
            image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        )
    return pixels, size


def prepare():
    train = DATA / "train"
    labels = DATA / "train_labels"
    mask_files = sorted(labels.rglob("*.png"))
    pairs = [
        (train / mask.relative_to(labels).with_suffix(".jpg"), mask)
        for mask in mask_files
    ]
    assert pairs and all(image.is_file() for image, _ in pairs)
    lut = np.full(256, 255, dtype=np.uint8)
    lut[CLASSES] = np.arange(CHANNELS)
    images = np.empty((len(pairs), SIZE, SIZE, 3), dtype=np.uint8)
    masks = np.empty((len(pairs), SIZE, SIZE), dtype=np.uint8)
    native_values = Counter()
    rgb_masks = 0
    for i, (image, mask) in enumerate(pairs):
        images[i], _ = read_rgb(image)
        with Image.open(mask) as label:
            array = np.asarray(label.resize((SIZE, SIZE), Image.Resampling.NEAREST))
            if array.ndim != 2:
                if not np.all(array[..., :3] == array[..., :1]):
                    raise ValueError(f"Unexpected color mask {mask}")
                rgb_masks += 1
                array = array[..., 0]
        native_values.update(np.unique(array).tolist())
        masks[i] = lut[array]
    np.save(ROOT / "images.npy", images)
    np.save(ROOT / "masks.npy", masks)
    groups = defaultdict(list)
    for i, (image, _) in enumerate(pairs):
        groups[image.relative_to(train).parts[:2]].append(i)
    eligible = list(groups)
    # Select whole artists independently within each style.
    validation = []
    for style in sorted({name[0] for name in eligible}):
        candidates = [name for name in eligible if name[0] == style]
        candidates.sort(
            key=lambda name: hashlib.sha256(
                ("/".join(name) + "split31").encode()
            ).digest()
        )
        goal = sum(len(groups[name]) for name in candidates) * 0.12
        count = 0
        for artist in candidates:
            if count >= goal:
                break
            validation.extend(groups[artist])
            count += len(groups[artist])
    np.save(ROOT / "validation.npy", np.sort(validation))
    counts = np.bincount(masks.reshape(-1), minlength=256)
    print(
        f"Prepared {len(pairs)} pairs, {len(validation)} validation, {len(groups)} artist groups"
    )
    print(
        f"Mask source values by image: {dict(sorted(native_values.items()))}; RGB masks: {rgb_masks}"
    )
    print(f"Pixel counts: {counts[:CHANNELS].tolist()}; ignored pixels: {counts[255]}")


def normalize(images, device):
    return (
        images.to(device, dtype=torch.float32).permute(0, 3, 1, 2).div_(127.5).sub_(1)
    )


def predict(model, x):
    return (model(x) + model(x.flip((-1,))).flip((-1,))) * 0.5


def augment(x, y, rng):
    if rng.random() < 0.5:
        x, y = x.flip((-1,)), y.flip((-1,))
    shape = (x.shape[0], 1, 1, 1)
    gain = x.new_empty(shape).uniform_(0.79, 1.21)
    shift = x.new_empty((x.shape[0], 3, 1, 1)).uniform_(-0.15, 0.15)
    x = (x * gain + shift).clamp_(-1, 1)
    if rng.random() < 0.55:
        size = int(rng.integers(SIZE * 0.76, SIZE))
        top, left = rng.integers(0, SIZE - size + 1, size=2)
        x = F.interpolate(
            x[:, :, top : top + size, left : left + size],
            (SIZE, SIZE),
            mode="bilinear",
            align_corners=False,
        )
        y = F.interpolate(
            y[:, None, top : top + size, left : left + size].float(),
            (SIZE, SIZE),
            mode="nearest",
        )[:, 0].long()
    return x, y


@torch.inference_mode()
def evaluate(model, images, masks, val, batch, device):
    model.eval()
    biases = [-0.6, -0.3, 0.0, 0.3, 0.6]
    matrices = np.zeros((len(biases), CHANNELS, CHANNELS), dtype=np.int64)
    for idx in np.array_split(val, (len(val) + batch - 1) // batch):
        logits = predict(model, normalize(images[idx], device))
        values, best = logits[:, 1:].max(dim=1)
        margins = (values - logits[:, 0]).cpu().numpy()
        best = best.cpu().numpy() + 1
        y = masks[idx].numpy()
        valid = y != 255
        for i, bias in enumerate(biases):
            pred = np.where(margins > bias, best, 0)
            codes = y[valid].astype(np.int64) * CHANNELS + pred[valid]
            matrices[i] += np.bincount(codes, minlength=CHANNELS**2).reshape(
                CHANNELS, CHANNELS
            )
    tp = np.diagonal(matrices, axis1=1, axis2=2)
    union = matrices.sum(1) + matrices.sum(2) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp, dtype=float), where=union > 0)
    active = matrices[0].sum(1)[1:] > 0
    scores = iou[:, 1:][:, active].mean(axis=1)
    best = int(np.argmax(scores))
    return float(scores[best]), biases[best], iou[best, 1:]


def train(device, epochs, batch, balance):
    seed = 912 if balance else 678
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    images = torch.from_numpy(np.load(ROOT / "images.npy"))
    masks = torch.from_numpy(np.load(ROOT / "masks.npy"))
    val = np.load(ROOT / "validation.npy")
    tr = np.setdiff1d(np.arange(len(images)), val)
    counts = np.bincount(masks[tr].numpy().reshape(-1), minlength=256)[:CHANNELS]
    weights = (np.median(counts[1:]) / np.maximum(counts, 1)) ** 0.33
    weights = torch.tensor(weights.clip(0.28, 3), dtype=torch.float32, device=device)
    model = UNet().to(device=device, memory_format=torch.channels_last)
    selection = ROOT / ("balanced.pt" if balance else "checkpoint.pt")
    max_lr = 0.002
    if balance:
        initial = torch.load(ROOT / "checkpoint.pt", map_location="cpu")
        model.load_state_dict(initial["state"])
        positives_by_class = {
            cls: np.array(
                [i for i in tr if np.count_nonzero(masks[i].numpy() == cls) > 16]
            )
            for cls in range(1, CHANNELS)
        }
        max_lr = 0.0011
    opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.0005)
    steps = (len(tr) + batch - 1) // batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr, total_steps=steps * epochs, pct_start=0.17
    )
    best = -1.0
    print(f"Training {len(tr)} images on {device}; {steps} batches per epoch")
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        running = torch.zeros((), device=device)
        sampled = rng.permutation(tr)
        if balance:
            ordinary = sampled[: len(sampled) // 2]
            target_counts = rng.multinomial(
                len(sampled) - len(ordinary), [1 / (CHANNELS - 1)] * (CHANNELS - 1)
            )
            targeted = [
                rng.choice(positives_by_class[cls], size=count, replace=True)
                for cls, count in enumerate(target_counts, 1)
            ]
            sampled = rng.permutation(np.concatenate([ordinary, *targeted]))
        for step, idx in enumerate(np.array_split(sampled, steps), 1):
            x = normalize(images[idx], device)
            y = masks[idx].to(device=device, dtype=torch.long)
            x, y = augment(x, y, rng)
            logits = model(x)
            ce = F.cross_entropy(logits, y, weight=weights, ignore_index=255)
            valid = y != 255
            target = (
                F.one_hot(y.clamp(max=CHANNELS - 1), CHANNELS).permute(0, 3, 1, 2)
                * valid[:, None]
            )
            probs = logits.softmax(1) * valid[:, None]
            inter = (probs * target).sum((0, 2, 3))[1:]
            positives = target.sum((0, 2, 3))[1:]
            dice = (2 * inter + 1) / (probs.sum((0, 2, 3))[1:] + positives + 1)
            present = (positives > 0).float()
            loss = ce + 0.55 * ((1 - dice) * present).sum() / present.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
            running += loss.detach()
            if epoch == 1 and step in (1, 10, 50):
                print(
                    f"Step {step}/{steps}; loss {loss.item():.3f}; elapsed {time.monotonic() - started:.1f}s"
                )
        score, bias, per_class = evaluate(model, images, masks, val, batch, device)
        print(
            f"Epoch {epoch:02d}/{epochs} loss {running.item() / steps:.4f} val fg-mIoU {score:.4f} bias {bias:+.2f} ({time.monotonic() - started:.1f}s) per-class {per_class.round(3).tolist()}"
        )
        if score > best:
            best = score
            temporary = selection.with_suffix(".tmp")
            torch.save(
                {
                    "state": model.state_dict(),
                    "bias": bias,
                    "score": score,
                    "epoch": epoch,
                },
                temporary,
            )
            temporary.replace(selection)


def rle(mask):
    flat = mask.ravel(order="F")
    padded = np.concatenate(([False], flat, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = np.column_stack((edges[::2] + 1, edges[1::2] - edges[::2]))
    return " ".join(map(str, runs.ravel()))


def test_paths():
    root = DATA / "test"
    images = {path.relative_to(root).as_posix(): path for path in root.rglob("*.jpg")}
    manifest = {
        line.strip() + ".jpg"
        for line in (root / "dram_with_unseen.txt").read_text().splitlines()
        if line.strip()
    }
    assert manifest == images.keys(), (
        manifest - images.keys(),
        images.keys() - manifest,
    )
    with (DATA / "sample_submission.csv").open(newline="") as file:
        sample = csv.DictReader(file)
        assert sample.fieldnames == HEADER
        assert {row["image"] for row in sample} <= images.keys()
    return images


@torch.inference_mode()
def submit(device, batch):
    candidates = [
        p for p in (ROOT / "checkpoint.pt", ROOT / "balanced.pt") if p.exists()
    ]
    calibration_path = ROOT / "calibration.json"
    if calibration_path.is_file():
        calibration = json.loads(calibration_path.read_text())
        checkpoint = torch.load(ROOT / calibration["name"], map_location="cpu")
        offset = torch.tensor(calibration["offset"])
    else:
        checkpoint = max(
            (torch.load(p, map_location="cpu") for p in candidates),
            key=lambda c: c["score"],
        )
        offset = torch.zeros(CHANNELS)
        offset[0] = checkpoint["bias"]
    model = UNet().to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    paths = test_paths()
    names = sorted(paths)
    with (ROOT / "submission.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        for start_index in range(0, len(paths), batch):
            names_batch = names[start_index : start_index + batch]
            inputs, sizes = zip(*(read_rgb(paths[name]) for name in names_batch))
            logits = predict(
                model, normalize(torch.from_numpy(np.stack(inputs)), device)
            ).cpu()
            logits += offset[None, :, None, None]
            for name, scores, (w, h) in zip(names_batch, logits, sizes):
                mask = (
                    F.interpolate(
                        scores[None], (h, w), mode="bilinear", align_corners=False
                    )[0]
                    .argmax(0)
                    .numpy()
                )
                for i in np.unique(mask):
                    if i:
                        writer.writerow((name, int(CLASSES[i]), rle(mask == i)))
    print(
        f"Predicted {len(paths)} images; checkpoint epoch {checkpoint['epoch']}; local fg-mIoU {checkpoint['score']:.4f}"
    )


def verify():
    images = test_paths()
    prev_name = None
    pairs = set()
    class_counts = Counter()
    for mask in [
        np.array([[False, True, True], [False, False, True]]),
        np.ones((2, 3), dtype=bool),
        np.zeros((2, 3), dtype=bool),
    ]:
        tokens = np.fromstring(rle(mask), dtype=np.int64, sep=" ")
        decoded = np.zeros(mask.size, dtype=bool)
        for start, length in tokens.reshape(-1, 2):
            decoded[start - 1 : start - 1 + length] = True
        assert np.array_equal(mask, decoded.reshape(mask.shape, order="F"))
    with (ROOT / "submission.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == HEADER
        for row in reader:
            name = row["image"]
            cls = int(row["class_id"])
            assert name in images and cls in CLASSES[1:] and (name, cls) not in pairs
            pairs.add((name, cls))
            class_counts[cls] += 1
            if name != prev_name:
                with Image.open(images[name]) as image:
                    occupancy = np.zeros(image.width * image.height, dtype=bool)
                prev_name = name
            assert re.fullmatch(r"[0-9]+(?: [0-9]+)*", row["rle"])
            values = np.fromstring(row["rle"], dtype=np.int64, sep=" ")
            assert len(values) >= 2 and len(values) % 2 == 0
            starts = values[::2] - 1
            ends = starts + values[1::2]
            assert (
                (starts >= 0).all()
                and (ends > starts).all()
                and (ends <= len(occupancy)).all()
            )
            assert (starts[1:] > ends[:-1]).all()
            for start, end in zip(starts, ends):
                assert not occupancy[start:end].any()
                occupancy[start:end] = True
    print(
        f"Verified {len(pairs)} rows, {len({name for name, _ in pairs})}/{len(images)} images have foreground, classes {dict(sorted(class_counts.items()))}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "train", "submit", "verify"])
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--balance", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.command == "prepare":
        prepare()
    elif args.command == "train":
        train(device, args.epochs, args.batch, args.balance)
    elif args.command == "submit":
        submit(device, args.batch)
    else:
        verify()


if __name__ == "__main__":
    main()
